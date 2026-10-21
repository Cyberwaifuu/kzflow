from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from loguru import logger

import relevance_v0 as rv

SUMMARY_DIR: Path = rv.PROJECT_ROOT / "logs" / "sentiment"
FEASIBILITY_SUMMARY: Path = SUMMARY_DIR / "feasibility.json"
TRANSFORMERS: dict[str, dict[str, str]] = {
    "mbert": {"repo": "google-bert/bert-base-multilingual-cased",
              "revision": "3f076fdb1ab68d5b2880cb87a0886f315b8146f8"},
    "xlmr": {"repo": rv.TOKENIZER_REPO, "revision": rv.TOKENIZER_REVISION},
}
N_LABELS: int = 3
LABELS: tuple[int, ...] = (-1, 0, 1)
FREEZE_MODES: tuple[str, ...] = ("none", "emb", "emb+6")
THREADS: int = 4
SEED: int = 42
MICRO_BATCH: int = 4
ACCUM: int = 4
LR: float = 2e-5
WEIGHT_DECAY: float = 0.01
N_TIMED_DOCS: int = 32
INFER_BATCH: int = 16
MEMORY_MARGIN_MB: int = 400
BASE_PROCESS_MB: int = 450  # Python + torch + transformers до загрузки весов (замер смоука)
V5_DOCS: int = 283_093
# Сетка: (модель, длина, заморозка, checkpointing). Память весов и Adam - по каждой
# заморозке на 256; активации - 256 против 512 и checkpointing вкл/выкл на "emb".
GRID: tuple[tuple[str, int, str, bool], ...] = tuple(
    [(m, 256, f, False) for m in TRANSFORMERS for f in FREEZE_MODES]
    + [(m, 256, "emb", True) for m in TRANSFORMERS]
    + [(m, 512, "emb", ck) for m in TRANSFORMERS for ck in (False, True)]
    + [(m, 512, "emb+6", True) for m in TRANSFORMERS])


def config_name(model: str, max_len: int, freeze: str, ckpt: bool) -> str:
    return f"{model}-{max_len}-{freeze.replace('+', '')}{'-ckpt' if ckpt else ''}"


def parse_config_name(name: str) -> tuple[str, int, str, bool]:
    for cfg in GRID:
        if config_name(*cfg) == name:
            return cfg
    raise ValueError(f"нет такой конфигурации: {name}")


# 1. Модель / Модель
def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    spec = TRANSFORMERS[name]
    return AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"])


def load_classifier(name: str, *, seed: int = SEED):
    """Трансформер + голова на 3 класса; закреплённая ревизия, safetensors, без чужого кода."""
    import torch
    from transformers import AutoModelForSequenceClassification

    spec = TRANSFORMERS[name]
    torch.manual_seed(seed)
    return AutoModelForSequenceClassification.from_pretrained(
        spec["repo"], revision=spec["revision"], num_labels=N_LABELS, use_safetensors=True,
        trust_remote_code=False)


def meta_classifier(name: str):
    """Та же архитектура на meta-устройстве (без памяти) - для счёта параметров."""
    import torch
    from transformers import AutoConfig, AutoModelForSequenceClassification

    spec = TRANSFORMERS[name]
    cfg = AutoConfig.from_pretrained(spec["repo"], revision=spec["revision"], num_labels=N_LABELS)
    with torch.device("meta"):
        return AutoModelForSequenceClassification.from_config(cfg)


def apply_freeze(model, mode: str) -> None:
    """
    "none" - всё обучается; "emb" - заморожены эмбеддинги; "emb+6" - эмбеддинги и
    нижние 6 слоёв энкодера. / Төменгі қабаттарды қатыру.
    """
    if mode not in FREEZE_MODES:
        raise ValueError(f"неизвестная заморозка: {mode}")
    base = model.base_model
    frozen = []
    if mode in ("emb", "emb+6"):
        frozen.append(base.embeddings)
    if mode == "emb+6":
        frozen += list(base.encoder.layer[:6])
    for module in frozen:
        for p in module.parameters():
            p.requires_grad = False


def param_counts(model) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def static_memory_mb(counts: dict[str, int]) -> float:
    """Веса fp32 + градиенты и два момента AdamW обучаемых, МБ (без активаций)."""
    return (4 * counts["total"] + 12 * counts["trainable"]) / 2 ** 20


def class_weights(y: np.ndarray, n_classes: int = N_LABELS) -> np.ndarray:
    """Веса классов «balanced»: n / (k * n_c); отсутствующий класс -> 0. / Класс салмақтары."""
    y = np.asarray(y, dtype=int)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    w = np.zeros(n_classes)
    present = counts > 0
    w[present] = len(y) / (present.sum() * counts[present])
    return w


def make_optimizer(model, lr: float = LR, weight_decay: float = WEIGHT_DECAY):
    """AdamW по обучаемым параметрам; без weight decay у bias и LayerNorm."""
    import torch

    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (no_decay if n.endswith("bias") or "LayerNorm" in n or "layer_norm" in n else decay).append(p)
    return torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}], lr=lr)


def resolve_device(name: str, *, mps_available: bool | None = None) -> str:
    """cpu / mps / auto -> устройство; auto -> mps, если доступен; mps без MPS - RuntimeError."""
    if name not in ("auto", "cpu", "mps"):
        raise ValueError(f"устройство {name!r}: только auto, cpu, mps")
    if mps_available is None:
        import torch

        mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if name == "auto":
        return "mps" if mps_available else "cpu"
    if name == "mps" and not mps_available:
        raise RuntimeError("MPS недоступен")
    return name


def to_device(batch: dict, device: str) -> dict:
    """Каждый тензор батча - на device. / Батч құрылғыға."""
    return {k: v.to(device) for k, v in batch.items()}


def collate(ids: list[list[int]], pad_id: int) -> dict:
    """Динамический паддинг до самого длинного в микробатче. / Динамикалық паддинг."""
    import torch

    n = max(len(s) for s in ids)
    x = torch.full((len(ids), n), pad_id, dtype=torch.long)
    m = torch.zeros((len(ids), n), dtype=torch.long)
    for i, s in enumerate(ids):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        m[i, :len(s)] = 1
    return {"input_ids": x, "attention_mask": m}


def train_epoch(model, ids: list[list[int]], y: np.ndarray, pad_id: int, optimizer, *, weights: np.ndarray,
                micro_batch: int = MICRO_BATCH, accum: int = ACCUM, seed: int = SEED, scheduler=None,
                on_micro=None, device: str = "cpu") -> dict:
    import torch

    model.train()
    weight = to_device({"w": torch.tensor(weights, dtype=torch.float32)}, device)["w"]
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight, reduction="sum")
    order = np.random.default_rng(seed).permutation(len(ids))
    batches = [order[s:s + micro_batch] for s in range(0, len(order), micro_batch)]
    total, steps = 0.0, 0
    optimizer.zero_grad(set_to_none=True)
    for i, b in enumerate(batches):
        t0 = time.time()
        feats = to_device(collate([ids[j] for j in b], pad_id), device)
        target = to_device({"y": torch.tensor(np.asarray(y)[b], dtype=torch.long)}, device)["y"]
        group = batches[(i // accum) * accum:(i // accum) * accum + accum]
        denom = float(sum(weights[np.asarray(y)[g]].sum() for g in group))
        loss = loss_fn(model(**feats).logits, target) / max(denom, 1e-12)
        loss.backward()
        total += float(loss) * denom
        if (i + 1) % accum == 0 or i + 1 == len(batches):
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
        if on_micro is not None:
            on_micro(i, time.time() - t0)
    return {"loss_weighted_mean": total / max(float(weights[np.asarray(y)].sum()), 1e-12), "optimizer_steps": steps}


def predict_logits(model, ids: list[list[int]], pad_id: int, batch: int = INFER_BATCH, *, device: str = "cpu") -> np.ndarray:
    """Логиты [n, 3] без градиента, батчи по убыванию длины. / Логиттер."""
    import torch

    model.eval()
    out = np.zeros((len(ids), N_LABELS), dtype=np.float32)
    order = np.argsort([-len(s) for s in ids], kind="stable")
    with torch.inference_mode():
        for s in range(0, len(order), batch):
            idx = order[s:s + batch]
            out[idx] = model(**to_device(collate([ids[i] for i in idx], pad_id), device)).logits.float().cpu().numpy()
    return out


# 2. Замер осуществимости
def timing_texts(n: int, seed: int = SEED) -> list[str]:
    """
    Тексты n размеченных on-topic единиц (случайно, seed): реальное распределение
    длины. Метки не читаются в замер. / Өлшем мәтіндері.
    """
    import relevance_cv as rcv

    units = rcv.training_units()
    on = units[units["on_topic"]].reset_index(drop=True)
    idx = np.random.default_rng(seed).choice(len(on), min(n, len(on)), replace=False)
    return on.loc[np.sort(idx), "text"].astype(str).tolist()


def measure_one(model_name: str, max_len: int, freeze: str, ckpt: bool, n_docs: int, device: str = "cpu") -> dict:
    """Одна конфигурация в этом процессе: загрузка, эпоха на n_docs (+ разогрев), вывод."""
    import torch

    import relevance_encoders as renc

    torch.set_num_threads(THREADS)
    texts = timing_texts(n_docs + MICRO_BATCH)
    tok = load_tokenizer(model_name)
    ids = [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in texts]
    y = np.random.default_rng(SEED).integers(0, N_LABELS, len(ids))
    before = renc.process_memory_mb()
    t0 = time.time()
    with renc.MemorySampler(interval_s=0.05) as load_mem:
        model = load_classifier(model_name).to(device)
        apply_freeze(model, freeze)
        if ckpt:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    load_s = time.time() - t0
    counts = param_counts(model)
    opt = make_optimizer(model)
    w = class_weights(y)
    warm, timed = ids[:MICRO_BATCH], ids[MICRO_BATCH:]
    train_epoch(model, warm, y[:MICRO_BATCH], tok.pad_token_id, opt, weights=w, accum=1, device=device)  # разогрев
    micro_s: list[float] = []
    with renc.MemorySampler(interval_s=0.05) as train_mem:
        t0 = time.time()
        stats = train_epoch(model, timed, y[MICRO_BATCH:], tok.pad_token_id, opt, weights=w, device=device,
                            on_micro=lambda i, s: micro_s.append(s))
        train_s = time.time() - t0
    with renc.MemorySampler(interval_s=0.05) as infer_mem:
        t0 = time.time()
        logits = predict_logits(model, timed, tok.pad_token_id, device=device)
        infer_s = time.time() - t0
    lens = np.array([len(s) for s in timed])
    per_doc = train_s / len(timed)
    return {"model": model_name, "repo": TRANSFORMERS[model_name]["repo"],
            "revision": TRANSFORMERS[model_name]["revision"], "max_len": max_len, "freeze": freeze,
            "grad_checkpointing": ckpt, "micro_batch": MICRO_BATCH, "accum": ACCUM, "threads": torch.get_num_threads(),
            "device": device,
            "params": counts, "static_estimate_mb": round(static_memory_mb(counts), 1),
            "timed_docs": len(timed), "tokens_mean": round(float(lens.mean()), 1), "tokens_max": int(lens.max()),
            "truncated_share": round(float((lens >= max_len).mean()), 3),
            "train_seconds_per_doc": round(per_doc, 3), "train_micro_batch_s": [round(s, 2) for s in micro_s],
            "infer_seconds_per_doc": round(infer_s / len(timed), 4),
            "logits_finite": bool(np.isfinite(logits).all()), "optimizer_steps": stats["optimizer_steps"],
            "load_s": round(load_s, 1),
            "memory": {"before_load": before, "load_window": load_mem.as_dict(), "train_window": train_mem.as_dict(),
                       "infer_window": infer_mem.as_dict(), "process_end": renc.process_memory_mb()}}


def projections(rec: dict, n_train_docs: dict[str, int], epochs: int, folds: int) -> dict:
    """Часы эпохи, всей внешней CV и скоринга v5 по времени на документ. / Болжам."""
    out = {}
    for label, n in n_train_docs.items():
        epoch_h = rec["train_seconds_per_doc"] * n / 3600
        out[label] = {"train_docs_per_fold": n, "epoch_hours": round(epoch_h, 2),
                      "outer_cv_hours": round(epoch_h * epochs * folds, 1)}
    out["v5_scoring_hours"] = round(rec["infer_seconds_per_doc"] * V5_DOCS / 3600, 1)
    return out


def feasibility(names: list[str], n_docs: int, out: Path, *, force: bool, epochs: int = 4, folds: int = 5,
                device: str = "cpu") -> dict:
    """
    Каждая конфигурация - отдельным процессом (чистый пик памяти, сбой не роняет
    остальные). Не запускается, если оценка (база + веса + Adam) больше свободной
    """
    import relevance_encoders as renc

    identity = rv.run_identity()
    results = []
    for name in names:
        model_name, max_len, freeze, ckpt = parse_config_name(name)
        mc = meta_classifier(model_name)
        apply_freeze(mc, freeze)
        counts = param_counts(mc)
        estimate = BASE_PROCESS_MB + static_memory_mb(counts)
        free = renc.system_memory_mb()["free_mb"]
        rec = {"config": name, "params": counts, "estimate_mb_without_activations": round(estimate), "free_mb_at_start": free}
        if estimate > free - MEMORY_MARGIN_MB and not force:
            rec["status"] = "skipped: estimate exceeds free memory minus margin"
            logger.warning("{}: оценка {} МБ > свободно {} − {}, не запускается", name, round(estimate), free,
                           MEMORY_MARGIN_MB)
            results.append(rec)
            continue
        tmp = out.with_name(f".{name}.json")
        cmd = [sys.executable, str(Path(__file__).resolve()), "feasibility-one", name, "--n-docs", str(n_docs),
               "--out", str(tmp), "--device", device]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        rec["wall_s"] = round(time.time() - t0, 1)
        if proc.returncode != 0 or not tmp.is_file():
            rec["status"] = f"failed: exit {proc.returncode}"
            rec["stderr_tail"] = proc.stderr[-1500:]
        else:
            one = json.loads(tmp.read_text(encoding="utf-8"))
            tmp.unlink()
            rec.update(status="measured", **one)
            rec["projections"] = projections(one, {"dry_run_233": 186, "per_1000_labelled": 800}, epochs, folds)
        logger.info("{}: {}", name, rec["status"])
        results.append(rec)
    summary = {"run_identity": identity, "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
               "system": renc.system_memory_mb(), "n_timed_docs": n_docs, "labels": "random (seed), no metrics",
               "projection_assumptions": {"epochs": epochs, "outer_folds": folds,
                                          "train_docs_per_fold": "0.8 of labelled on-topic docs",
                                          "v5_docs": V5_DOCS, "infer_batch": INFER_BATCH},
               "configs": results}
    rv.write_summary(summary, out)
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Тональность: дообучение трансформеров, замер осуществимости")
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("feasibility")
    f.add_argument("--only", nargs="+", default=None, help="имена конфигураций (по умолчанию вся сетка)")
    f.add_argument("--n-docs", type=int, default=N_TIMED_DOCS)
    f.add_argument("--out", type=Path, default=FEASIBILITY_SUMMARY)
    f.add_argument("--force", action="store_true")
    f.add_argument("--device", choices=("auto", "cpu", "mps"), default="cpu")
    o = sub.add_parser("feasibility-one")
    o.add_argument("name")
    o.add_argument("--n-docs", type=int, default=N_TIMED_DOCS)
    o.add_argument("--out", type=Path, required=True)
    o.add_argument("--device", choices=("auto", "cpu", "mps"), default="cpu")
    sub.add_parser("grid")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if args.cmd == "feasibility":
        names = args.only or [config_name(*c) for c in GRID]
        s = feasibility(names, args.n_docs, args.out, force=args.force, device=resolve_device(args.device))
        logger.info("Сводка: {} ({} конфигураций)", args.out, len(s["configs"]))
    elif args.cmd == "feasibility-one":
        rec = measure_one(*parse_config_name(args.name), args.n_docs, device=resolve_device(args.device))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    elif args.cmd == "grid":
        for c in GRID:
            print(config_name(*c))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
