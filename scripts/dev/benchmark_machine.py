from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
LIST_PATH: Path = PROJECT_ROOT / "data" / "benchmark" / "benchmark_v5_doc_ids.json"
V5_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5.parquet"
OUT_DIR: Path = PROJECT_ROOT / "logs" / "benchmark"
LIST_N, LIST_SEED, LIST_WORDS = 300, 20261021, (30, 250)
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
ENCODER, ENCODER_MAX_TOKENS, ENCODE_BATCH = "labse", 256, 16
FT_CONFIG, FT_DOCS = "xlmr-512-emb-ckpt", 32
PARTS: tuple[str, ...] = ("labse_s", "ft_train_s", "ft_infer_s", "round_s")


def make_list(v5_path: Path, out_path: Path, *, n: int = LIST_N, seed: int = LIST_SEED,
              words: tuple[int, int] = LIST_WORDS) -> dict:
    """n документов v5 поровну по слоям, длина в словах в границах; пишет только id. Файл есть - отказ."""
    import numpy as np
    import pyarrow.parquet as pq

    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} уже есть")
    meta = pq.read_table(v5_path, columns=["doc_id", "actor_type", "word_count"]).to_pandas()
    meta = meta[meta["word_count"].between(*words)].sort_values("doc_id")
    rng = np.random.default_rng(seed)
    ids: list[str] = []
    for lay in LAYERS:
        pool = meta.loc[meta["actor_type"] == lay, "doc_id"].astype(str).tolist()
        ids += sorted(rng.choice(pool, n // len(LAYERS), replace=False).tolist())
    rec = {"rule": f"v5, word_count {words[0]}-{words[1]}, {n // len(LAYERS)} per layer {list(LAYERS)}, sorted",
           "seed": seed, "n": len(ids), "doc_ids": ids}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    return rec


def load_texts(list_path: Path, v5_path: Path) -> tuple[list[str], list[str]]:
    """(id, тексты) в порядке списка; документа нет в v5 - ValueError."""
    import pyarrow.parquet as pq

    ids = json.loads(Path(list_path).read_text(encoding="utf-8"))["doc_ids"]
    t = pq.read_table(v5_path, columns=["doc_id", "text"], filters=[("doc_id", "in", ids)]).to_pandas()
    found = dict(zip(t["doc_id"].astype(str), t["text"]))
    missing = [d for d in ids if not isinstance(found.get(d), str)]
    if missing:
        raise ValueError(f"в v5 нет {len(missing)} документов списка")
    return ids, [found[d] for d in ids]


def texts_sha256(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()


def resolve_device(name: str) -> str:
    import torch

    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    if name == "auto":
        return "mps" if mps else "cpu"
    if name == "mps" and not mps:
        raise RuntimeError("MPS недоступен")
    return name


def environment(device: str, threads: int | None) -> dict:
    import sentence_transformers
    import torch
    import transformers

    if threads:
        torch.set_num_threads(threads)

    def git(*a: str) -> str:
        r = subprocess.run(["git", "-C", str(PROJECT_ROOT), *a], capture_output=True, text=True, encoding="utf-8")
        return r.stdout.strip() if r.returncode == 0 else ""
    return {"os": platform.system(), "os_release": platform.release(), "os_version": platform.version(),
            "machine": platform.machine(), "processor": platform.processor(), "python": platform.python_version(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "sentence_transformers": sentence_transformers.__version__, "device": device,
            "torch_threads": torch.get_num_threads(), "cpu_count": __import__("os").cpu_count(),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def logits_sha256(logits) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(logits, dtype=np.float32).tobytes()).hexdigest()


def run_rounds(encode, train, *, min_seconds: float, min_rounds: int = 2) -> list[dict]:
    import numpy as np

    rounds: list[dict] = []
    first = None
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < min_seconds or len(rounds) < min_rounds:
        r0 = time.perf_counter()
        encode()
        r1 = time.perf_counter()
        ft = train()
        r2 = time.perf_counter()
        rec = {"round": len(rounds) + 1, "labse_s": round(r1 - r0, 3), "ft_train_s": round(ft["train_s"], 3),
               "ft_infer_s": round(ft["infer_s"], 3), "round_s": round(r2 - r0, 3), "elapsed_s": round(r2 - t0, 3)}
        if "logits" in ft:
            lg = np.asarray(ft["logits"], dtype=np.float32)
            first = lg if first is None else first
            rec.update({"ft_train_loss": float(ft["loss"]), "ft_logits_sha256": logits_sha256(lg),
                        "ft_logits_max_abs_diff_r1": float(np.max(np.abs(lg - first))) if lg.size else 0.0})
        rounds.append(rec)
    return rounds


def summarize(rounds: list[dict]) -> dict:
    out = {}
    for p in PARTS:
        v = [r[p] for r in rounds]
        out[p] = {"first": v[0], "last": v[-1], "median": statistics.median(v), "min": min(v), "max": max(v),
                  "last_over_first": round(v[-1] / v[0], 3) if v[0] else None}
    if rounds and "ft_logits_sha256" in rounds[0]:
        later, loss = rounds[1:], [r["ft_train_loss"] for r in rounds]
        out["determinism"] = {"later_rounds": len(later),
                              "later_rounds_identical_to_r1": sum(r["ft_logits_sha256"] == rounds[0]["ft_logits_sha256"]
                                                                  for r in later),
                              "distinct_logits_sha256": len({r["ft_logits_sha256"] for r in rounds}),
                              "max_abs_diff_r1": max(r["ft_logits_max_abs_diff_r1"] for r in rounds),
                              "ft_train_loss_range": [min(loss), max(loss)]}
    return out


def real_parts(texts: list[str], device: str):
    """(encode, train, сведения о настройке) для настоящих моделей; каждый раунд дообучения - с одного состояния и seed."""
    import numpy as np
    import torch

    import relevance_encoders as renc
    import sentiment_finetune as sf

    t0 = time.perf_counter()
    enc = renc.load_encoder(ENCODER)
    enc.max_seq_length = ENCODER_MAX_TOKENS
    enc.to(device)
    load_enc_s = time.perf_counter() - t0

    def encode():
        enc.encode(texts, batch_size=ENCODE_BATCH, device=device, normalize_embeddings=True, convert_to_numpy=True,
                   show_progress_bar=False)

    name, max_len, freeze, ckpt = sf.parse_config_name(FT_CONFIG)
    tok = sf.load_tokenizer(name)
    ids = [tok(t, truncation=True, max_length=max_len)["input_ids"] for t in texts[:FT_DOCS + sf.MICRO_BATCH]]
    y = np.random.default_rng(sf.SEED).integers(0, sf.N_LABELS, len(ids))
    t0 = time.perf_counter()
    model = sf.load_classifier(name).to(device)
    sf.apply_freeze(model, freeze)
    if ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    init_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    opt, w = sf.make_optimizer(model), sf.class_weights(y)
    load_ft_s = time.perf_counter() - t0
    warm, timed = ids[:sf.MICRO_BATCH], ids[sf.MICRO_BATCH:]
    sf.train_epoch(model, warm, y[:sf.MICRO_BATCH], tok.pad_token_id, opt, weights=w, accum=1, device=device)

    def train():
        model.load_state_dict(init_state)
        torch.manual_seed(sf.SEED)
        opt = sf.make_optimizer(model)
        a = time.perf_counter()
        stats = sf.train_epoch(model, timed, y[sf.MICRO_BATCH:], tok.pad_token_id, opt, weights=w, device=device)
        b = time.perf_counter()
        logits = sf.predict_logits(model, timed, tok.pad_token_id, device=device)
        return {"train_s": b - a, "infer_s": time.perf_counter() - b, "loss": stats["loss_weighted_mean"], "logits": logits}

    lens = [len(s) for s in timed]
    setup = {"encoder": ENCODER, "encoder_repo": renc.ENCODERS[ENCODER]["repo"],
             "encoder_revision": renc.ENCODERS[ENCODER]["revision"], "encoder_max_tokens": ENCODER_MAX_TOKENS,
             "encode_batch": ENCODE_BATCH, "encoder_device": device, "encoder_load_s": round(load_enc_s, 1),
             "ft_config": FT_CONFIG, "ft_repo": sf.TRANSFORMERS[name]["repo"], "ft_revision": sf.TRANSFORMERS[name]["revision"],
             "ft_device": device, "ft_docs": len(timed), "ft_tokens_mean": round(sum(lens) / len(lens), 1),
             "ft_micro_batch": sf.MICRO_BATCH, "ft_accum": sf.ACCUM, "ft_load_s": round(load_ft_s, 1),
             "ft_seed": sf.SEED, "ft_round_start": "pretrained state, fresh optimizer, torch.manual_seed(ft_seed)"}
    return encode, train, setup


def run(device: str, minutes: float, threads: int | None, out: Path | None, v5_path: Path = V5_PATH) -> dict:
    device = resolve_device(device)
    env = environment(device, threads)
    ids, texts = load_texts(LIST_PATH, v5_path)
    t0 = time.perf_counter()
    encode, train, setup = real_parts(texts, device)
    rounds = run_rounds(encode, train, min_seconds=minutes * 60)
    rec = {"environment": env, "inputs": {"list": LIST_PATH.relative_to(PROJECT_ROOT).as_posix(), "docs": len(ids),
                                          "texts_sha256": texts_sha256(texts)},
           "setup": setup, "min_minutes": minutes, "rounds": rounds, "summary": summarize(rounds),
           "wall_clock_s": round(time.perf_counter() - t0, 1)}
    out = Path(out) if out else OUT_DIR / f"benchmark_{env['os'].lower()}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(out)
    return rec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Бенчмарк машины: LaBSE + эпоха дообучения тональности")
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make-list", help="фиксированный список документов v5 (один раз)")
    m.add_argument("--v5", type=Path, default=V5_PATH)
    r = sub.add_parser("run")
    r.add_argument("--v5", type=Path, default=V5_PATH)
    r.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    r.add_argument("--minutes", type=float, default=20.0)
    r.add_argument("--threads", type=int, default=None)
    r.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    if a.cmd == "make-list":
        print(make_list(a.v5, LIST_PATH)["n"])
    else:
        run(a.device, a.minutes, a.threads, a.out, a.v5)
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
