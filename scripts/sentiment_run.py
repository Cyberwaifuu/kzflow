from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

import integrity_manifest as im
import relevance_v0 as rv
import stage_done as sd
import sentiment_cv as sc
import sentiment_select as ss
import training_labels as TL
import parquet_io as pio

OUT_DIR: Path = rv.PROJECT_ROOT / "logs" / "sentiment_v1"
PARTS_DIR: Path = OUT_DIR / "cv_parts"
DRY_DIR: Path = OUT_DIR / "dry_run"
E5_STORE: Path = rv.PROJECT_ROOT / "models" / "embeddings_v5" / "v5_e5-small_b.parquet"
MODELS: tuple[str, ...] = ss.SIMPLICITY
FT_NAMES: dict[str, str] = {"mbert_ft": "mbert", "xlmr_ft": "xlmr"}
MACHINE_KEYS: tuple[str, ...] = ("os", "machine", "processor")
METRIC_WORDS: tuple[str, ...] = ("mse", "recall_", "precision", "f1", "brier", "citl", "accuracy", "kappa", "auc")
DRY_SETTINGS: dict[str, int] = {"max_epochs": 1, "ft_epochs": 1}


# 1. Данные / Деректер
def on_topic_units(joined: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Метки + колонки v5 + группа -> on-topic единицы (parallel - kz и ru половины с меткой и группой
    документа) и документы (одна строка; y = label_sentiment). On-topic без метки - ValueError.
    """
    on = joined[joined["on_topic"].astype(bool)].copy()
    if on["label_sentiment"].isna().any():
        raise ValueError(f"on-topic без метки тональности: {int(on['label_sentiment'].isna().sum())}")
    on["y"] = on["label_sentiment"].astype(int)
    if not set(on["y"]) <= set(sc.LABELS):
        raise ValueError("метка вне {−1, 0, +1}")
    units = rv.expand_parallel(on.reset_index(drop=True)).reset_index(drop=True)
    keep = [c for c in ("doc_id_v3", "y", "label_source", "actor_type", "group", "lang_v5", "design_weight") if c in on]
    return units, on[keep].drop_duplicates("doc_id_v3").reset_index(drop=True)


def build_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    """Метки манифеста -> единицы, документы, фолды тональности, таблица правила, сведения о входах."""
    labels = TL.load_training_labels()
    joined = rv.join_v5(labels).assign(group=TL.near_dup_groups(labels).values)
    units, docs = on_topic_units(joined)
    folds = sc.sentiment_folds(docs)
    wg = rv.frame_g_weights(labels, rv.frame_g_inclusion())
    frame_g = pd.Series(wg.to_numpy(), index=labels.loc[wg.index, "doc_id_v3"].to_numpy())
    table = sc.select_docs(docs, folds, {"G": frame_g})
    manifest = TL.load_manifest()
    info = {"labels_manifest_sha256": file_sha256(TL.MANIFEST_PATH), "v5_sha256": manifest["v5"]["sha256"],
            "v5_rows": int(manifest["v5"]["rows"])}
    return units, docs, folds, table, info


def file_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def counters(units: pd.DataFrame, docs: pd.DataFrame, folds) -> dict:
    """Только числа: документы и единицы по источнику, слою, языку, метке и фолду."""
    def vc(s):
        return {str(k): int(v) for k, v in s.value_counts().sort_index().items()}
    return {"docs": int(len(docs)), "units": int(len(units)), "parallel_docs": int((units["half"] == "kz").sum()),
            "null_text": int(units["text"].isna().sum()), "by_source": vc(docs["label_source"]),
            "by_layer": vc(docs["actor_type"]), "by_lang_v5": vc(docs["lang_v5"]), "by_label": vc(docs["y"]),
            "by_fold": vc(pd.Series(np.asarray(folds)))}


# 2. Окружение и части фолдов
def environment(device: str, threads: int | None = None) -> dict:
    """ОС, процессор, Python, версии библиотек, устройство и потоки - в каждый выход (решение 3)."""
    import numpy
    import sklearn
    import torch
    import transformers

    if threads:
        torch.set_num_threads(threads)
    return {"os": platform.system(), "os_release": platform.release(), "machine": platform.machine(),
            "processor": platform.processor(), "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "sklearn": sklearn.__version__, "numpy": numpy.__version__,
            "device": device, "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count()}


def machine_of(env: dict) -> dict:
    return {k: env.get(k) for k in MACHINE_KEYS}


class FoldParts:
    """
    Части фолдов <model>_fold<f>.json: переиспользуются, только если записаны этим коммитом при чистом коде,
    на этой машине и с теми же настройками; иначе фолд считается заново. Те же условия, другие документы
    """

    def __init__(self, root: Path, model: str, identity: dict, machine: dict, settings: dict, device: str):
        self.root, self.model, self.identity, self.machine, self.settings = Path(root), model, identity, machine, settings
        self.device = device

    def path(self, f: int) -> Path:
        return self.root / f"{self.model}_fold{f}.json"

    def get(self, f: int, ids: list[str]) -> dict | None:
        p = self.path(f)
        if not p.is_file():
            return None
        saved = json.loads(p.read_text(encoding="utf-8"))
        same = (rv.artifact_is_current(saved.get("run_identity"), self.identity)
                and saved.get("machine") == self.machine
                and saved.get("settings") == self.settings)
        if not same:
            logger.warning("{}: другой коммит, машина или настройки, фолд считается заново", p.name)
            return None
        if saved.get("device") != self.device:
            raise ValueError(f"{p.name}: фолд посчитан на устройстве {saved.get('device')!r}, сейчас {self.device!r} — "
                             "продолжение отклонено; запустите на том же устройстве или удалите части кандидата")
        if saved.get("test_doc_ids") != list(ids):
            raise ValueError(f"{p.name}: другие документы фолда — удалите части и запустите заново")
        return {**saved, "info": {**saved.get("info", {}), "device": saved["device"]}}

    def put(self, f: int, ids: list[str], rec: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(f)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"run_identity": self.identity, "machine": self.machine, "settings": self.settings,
                                   "device": self.device, "model": self.model, "fold": f, "test_doc_ids": list(ids),
                                   **rec}, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)


# 3. Кандидаты / Кандидаттар
def e5_inputs(units: pd.DataFrame, store_path: Path, machine: dict):
    """Векторы единиц из хранилища эмбеддингов (doc_id, unit "" или "ru"). Хранилище другой машины или без"""

    md = json.loads((pio.read_schema(store_path).metadata or {}).get(b"embedding_store", b"{}"))
    if md.get("machine") != machine:
        raise ValueError(f"хранилище {Path(store_path).name}: машина {md.get('machine')} ≠ {machine} (решение 3)")
    t = pio.read_table(store_path, columns=["doc_id", "unit", "emb"],
                      filters=[("doc_id", "in", sorted(set(units["doc_id_v3"].astype(str))))]).to_pandas()
    vec = {(d, u): np.asarray(e, dtype=np.float32) for d, u, e in zip(t["doc_id"], t["unit"], t["emb"])}
    key = [(d, h) for d, h in zip(units["doc_id_v3"].astype(str), units["half"])]
    missing = [k for k in key if k not in vec]
    if missing:
        raise ValueError(f"в хранилище нет {len(missing)} единиц (kz-половины parallel: "
                         f"{sum(h == 'kz' for _, h in missing)})")
    by_unit = dict(zip(units["unit_id"], (vec[k] for k in key)))
    return lambda u: np.stack([by_unit[i] for i in u["unit_id"]]).astype(np.float64)


def run_candidate(model: str, units: pd.DataFrame, docs: pd.DataFrame, folds, parts: FoldParts, *, device: str,
                  settings: dict, e5_store: Path, machine: dict) -> sc.CVOut:
    if model == "tfidf_lr":
        return sc.run_lr(units, docs, folds, lambda u: u["text"].tolist(), sc.make_tfidf_lr, parts=parts)
    if model == "e5_lr":
        return sc.run_lr(units, docs, folds, e5_inputs(units, e5_store, machine), sc.make_e5_lr, parts=parts)
    if model == "bilstm":
        import relevance_bilstm as rb

        seqs = dict(zip(units["unit_id"], rb.tokenize(rb.load_tokenizer(), units["text"].tolist())))
        tp = sc.make_bilstm_tp(rb.load_full_embeddings(), seqs, max_epochs=settings["max_epochs"])
        return sc.run_neural(units, docs, folds, tp, parts=parts)
    if model in FT_NAMES:
        return sc.run_neural(units, docs, folds, sc.make_ft_tp(FT_NAMES[model], epochs=settings["ft_epochs"], device=device),
                             parts=parts)
    raise ValueError(f"неизвестная модель {model}")


def model_settings(model: str, smoke: dict | None) -> dict:
    """Настройки, от которых зависят части: модель и (в смоуке) укороченное обучение."""
    import relevance_bilstm as rb

    base = {"model": model, "max_epochs": rb.MAX_EPOCHS, "ft_epochs": sc.FT_EPOCHS}
    return {**base, **(smoke or {}), "smoke": smoke is not None}


# 4. OOF-файл и отбор
def write_oof(path: Path, model: str, out: sc.CVOut, docs: pd.DataFrame, folds, *, identity: dict, environment: dict,
              settings: dict, labels_sha: str, v5_units: int) -> Path:
    """OOF одного кандидата: окружение, коммит, документы, фолды, p, p_dec; часы скоринга v5 по времени вывода;"""
    infer = [v["infer_s"] for v in out.folds.values() if v.get("infer_s") is not None]
    n_units = sum(v["test_units"] for v in out.folds.values() if v.get("infer_s") is not None)
    fold_devices = {str(f): v.get("device", environment["device"]) for f, v in sorted(out.folds.items())}
    rec = {"run_identity": identity, "environment": environment, "environment_machine": machine_of(environment),
           "fold_devices": fold_devices,
           "model": model, "settings": settings, "labels_manifest_sha256": labels_sha,
           "doc_ids": docs["doc_id_v3"].astype(str).tolist(), "folds": [int(f) for f in np.asarray(folds)],
           "p": np.asarray(out.p).tolist(), "p_dec": np.asarray(out.p_dec).tolist(),
           "temperatures": {str(k): v for k, v in out.temperatures.items()},
           "fold_info": {str(k): v for k, v in out.folds.items()}, "seconds": out.seconds,
           "v5_hours_estimate": sum(infer) / n_units * v5_units / 3600 if n_units and len(infer) == len(out.folds) else None}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def select_command(oof_dir: Path, table: pd.DataFrame, *, out: Path) -> dict:
    """Правило sentiment_select по OOF всех кандидатов MODELS. Отказ: нет кандидата, смоук, разные машины"""
    recs = {m: json.loads((Path(oof_dir) / f"oof_{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    machines = {json.dumps(r["environment_machine"], sort_keys=True) for r in recs.values()}
    commits = {(r["run_identity"] or {}).get("git_commit") for r in recs.values()}
    devices = {m: sorted({str(v) for v in (r.get("fold_devices") or {}).values()}) for m, r in recs.items()}
    problems = [what for bad, what in (
        (len(machines) != 1, f"OOF с разных машин: {sorted(machines)}"),
        (any(len(v) != 1 for v in devices.values()),
         f"фолды кандидата на разных устройствах или без записи устройства: { {m: v for m, v in devices.items() if len(v) != 1} }"),
        (len(commits) != 1 or not all((r["run_identity"] or {}).get("code_clean") for r in recs.values()),
         f"OOF разных коммитов или незакоммиченного кода: {sorted(map(str, commits))}"),
        (any(r["settings"].get("smoke") for r in recs.values()), "среди OOF есть смоук"),
        (len({json.dumps(r["doc_ids"]) for r in recs.values()}) != 1, "разные документы"),
        (len({json.dumps(r["folds"]) for r in recs.values()}) != 1, "разные фолды"),
        (len({r["labels_manifest_sha256"] for r in recs.values()}) != 1, "разные метки"),
        (next(iter(recs.values()))["doc_ids"] != table["doc_id_v3"].astype(str).tolist(), "порядок документов ≠ таблице")) if bad]
    if problems:
        raise ValueError("select: " + "; ".join(problems))
    cands = [ss.Candidate(m, np.asarray(r["p"], dtype=float), np.asarray(r["p_dec"], dtype=float),
                          float(r["v5_hours_estimate"]) if r["v5_hours_estimate"] is not None else float("inf"))
             for m, r in recs.items()]
    result = ss.select(cands, table.reset_index(drop=True))
    rec = {"run_identity": rv.run_identity(), "machine": json.loads(machines.pop()), "oof_commit": commits.pop(),
           "inputs": {m: {"seconds": r["seconds"], "v5_hours_estimate": r["v5_hours_estimate"],
                          "environment": r["environment"]} for m, r in recs.items()},
           "result": result}
    rv.write_summary(rec, Path(out))
    return rec


# 5. Команды / Командалар
def resolve_device(model: str, device: str) -> str:
    if model in FT_NAMES:
        import sentiment_finetune as sf

        return sf.resolve_device(device)
    return "cpu"


def cv_command(model: str, *, device: str, threads: int | None, e5_store: Path, out_dir: Path = OUT_DIR,
               parts_dir: Path = PARTS_DIR, smoke: dict | None = None, data=None) -> dict:
    identity = rv.run_identity()
    if smoke is None and not identity["code_clean"]:
        raise rv.StaleArtifact("код в scripts/ или tests/ не закоммичен — CV тональности запускается чистым коммитом")
    device = resolve_device(model, device)
    env = environment(device, threads)
    units, docs, folds, _, info = data if data is not None else build_data()
    settings = model_settings(model, smoke)
    parts = FoldParts(parts_dir, model, identity, machine_of(env), settings, device)
    t0 = time.time()
    out = run_candidate(model, units, docs, folds, parts, device=device, settings=settings, e5_store=e5_store,
                        machine=machine_of(env))
    path = write_oof(Path(out_dir) / f"oof_{model}.json", model, out, docs, folds, identity=identity, environment=env,
                     settings=settings, labels_sha=info["labels_manifest_sha256"], v5_units=info["v5_rows"])
    return {"model": model, "oof": str(path), "seconds": round(time.time() - t0, 1), "device": device,
            "folds_reused": sum(v["reused"] for v in out.folds.values()), "folds": len(out.folds),
            "oof_rows": int(len(out.p)), "oof_nan": int(np.isnan(out.p).sum() + np.isnan(out.p_dec).sum()),
            "temperatures": len(out.temperatures)}


def dry_subset(units: pd.DataFrame, docs: pd.DataFrame, n_docs: int, seed: int = sc.FOLD_SEED):
    """n_docs документов поровну по метке x источнику (все их единицы)."""
    cells = docs.groupby(["y", "label_source"]).ngroups
    pick = docs.sample(frac=1.0, random_state=seed).groupby(["y", "label_source"]).head(max(1, n_docs // cells))
    d = docs[docs["doc_id_v3"].isin(pick["doc_id_v3"])].reset_index(drop=True)
    return units[units["doc_id_v3"].isin(d["doc_id_v3"])].reset_index(drop=True), d


def dry_run(n_docs: int, models: list[str], *, device: str, threads: int | None, e5_store: Path, out: Path,
            work_dir: Path = DRY_DIR) -> dict:
    """Подвыборка, укороченное обучение, каждый кандидат дважды (второй раз - из частей); только счётчики."""
    units, docs, folds, table, info = build_data()
    summary = {"run_identity": rv.run_identity(), "full": counters(units, docs, folds),
               "table_rows": int(len(table)), "table_w_null_by_frame": {str(k): int(v) for k, v in
                                                                     table["w"].isna().groupby(table["frame"]).sum().items()},
               "settings": DRY_SETTINGS, "models": {}}
    su, sd = dry_subset(units, docs, n_docs)
    sfolds = sc.sentiment_folds(sd)
    summary["subset"] = counters(su, sd, sfolds)
    for m in models:
        try:
            runs = [cv_command(m, device=device, threads=threads, e5_store=e5_store, out_dir=Path(work_dir),
                               parts_dir=Path(work_dir) / "cv_parts", smoke=DRY_SETTINGS,
                               data=(su, sd, sfolds, None, info)) for _ in range(2)]
            summary["models"][m] = {"first": runs[0], "second": runs[1]}
        except ValueError as exc:
            summary["models"][m] = {"refused": str(exc)}
    flat = json.dumps({k: v for k, v in summary.items() if k != "run_identity"}, ensure_ascii=False).lower()
    if any(w in flat for w in METRIC_WORDS):
        raise AssertionError("в сводке dry run слово метрики")
    rv.write_summary(summary, Path(out))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Обучение тональности: CV кандидата, отбор, dry run")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("cv", "dry-run"):
        s = sub.add_parser(name)
        s.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
        s.add_argument("--threads", type=int, default=None)
        s.add_argument("--e5-store", type=Path, default=E5_STORE)
        if name == "cv":
            s.add_argument("--model", choices=MODELS, required=True)
        else:
            s.add_argument("--n-docs", type=int, default=100)
            s.add_argument("--models", default="tfidf_lr,e5_lr,bilstm")
            s.add_argument("--out", type=Path, default=OUT_DIR / "dry_run.json")
    s = sub.add_parser("select")
    s.add_argument("--out", type=Path, default=OUT_DIR / "selection.json")
    return p.parse_args(argv)


def cv_output_problems(s: dict) -> list[str]:
    """Проверка выхода cv: файл OOF читается, строк как в сводке, без NaN."""
    path = Path(s["oof"])
    if not path.is_file():
        return [f"нет {path}"]
    rec = json.loads(path.read_text(encoding="utf-8"))
    problems = [] if s["oof_nan"] == 0 else [f"NaN в OOF: {s['oof_nan']}"]
    if not (len(rec["p"]) == len(rec["p_dec"]) == len(rec["doc_ids"]) == s["oof_rows"]):
        problems.append(f"строк в {path.name} ≠ {s['oof_rows']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    if a.cmd != "dry-run":
        im.require(a.cmd)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    if a.cmd == "cv":
        s = cv_command(a.model, device=a.device, threads=a.threads, e5_store=a.e5_store)
        logger.info("CV {}: {} фолдов ({} из частей), OOF {}", s["model"], s["folds"], s["folds_reused"], s["oof"])
        sd.verified(f"cv {s['model']}", cv_output_problems(s))
    elif a.cmd == "dry-run":
        dry_run(a.n_docs, [m for m in a.models.split(",") if m], device=a.device, threads=a.threads,
                e5_store=a.e5_store, out=a.out)
        logger.info("Dry run: сводка {}", a.out)
    else:
        units, docs, folds, table, _ = build_data()
        rec = select_command(OUT_DIR, table, out=a.out)
        logger.info("Отбор записан: {} (машина {})", a.out, rec["machine"])
        sd.verified("select", [] if Path(a.out).is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
