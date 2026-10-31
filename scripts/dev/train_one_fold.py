from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

import integrity_manifest as im  # noqa: E402
import relevance_v0 as rv  # noqa: E402
import sentiment_run as sr  # noqa: E402
import stage_done as sd  # noqa: E402


class _FoldDone(Exception):
    """Целевой фолд записан."""


class _OneFoldParts:
    """Части для run_candidate: целевой фолд считается и сохраняется, остальные до него - пустая заглушка."""

    def __init__(self, fold: int):
        self.fold = fold
        self.rec: dict | None = None

    def get(self, f: int, ids: list[str]) -> dict | None:
        if f == self.fold:
            return None
        return {"p": np.full((len(ids), 3), 1 / 3).tolist(), "p_dec": np.full((len(ids), 3), 1 / 3).tolist(),
                "temperature": 1.0, "info": {}}

    def put(self, f: int, ids: list[str], rec: dict) -> None:
        self.rec = {"test_doc_ids": list(ids), **rec}
        raise _FoldDone


def _sha(values) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.float64).tobytes()).hexdigest()


def train_fold(model: str, *, fold: int, device: str, threads: int | None, e5_store: Path, out_dir: Path, label: str,
               data=None) -> Path:
    """Обучает один фолд, пишет onefold_<модель>_fold<k>_<метка>.json; возвращает путь."""
    root = sr.OUT_DIR.resolve()
    target = Path(out_dir).resolve()
    if target == root or root in target.parents:
        raise ValueError(f"каталог {target} внутри корня выходов CV {root}: select не должен его видеть")
    identity = rv.run_identity()
    if not identity["code_clean"]:
        raise rv.StaleArtifact("код в scripts/ или tests/ не закоммичен — как у CV")
    device = sr.resolve_device(model, device)
    env = sr.environment(device, threads)
    units, docs, folds, _, info = data if data is not None else sr.build_data()
    if fold not in set(np.asarray(folds).tolist()):
        raise ValueError(f"нет фолда {fold}")
    settings = sr.model_settings(model, None)
    path = target / f"onefold_{model}_fold{fold}_{label}.json"
    if path.exists():
        raise FileExistsError(path)
    parts = _OneFoldParts(fold)
    try:
        sr.run_candidate(model, units, docs, folds, parts, device=device, settings=settings, e5_store=e5_store,
                         machine=sr.machine_of(env))
    except _FoldDone:
        pass
    if parts.rec is None:
        raise ValueError(f"фолд {fold} не обучен")
    rec = {"model": model, "fold": fold, "label": label, "device": device, "settings": settings, "run_identity": identity,
           "environment": env, "labels_manifest_sha256": info["labels_manifest_sha256"], **parts.rec,
           "sha256_p": _sha(parts.rec["p"]), "sha256_p_dec": _sha(parts.rec["p_dec"])}
    target.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def compare(a: Path, b: Path) -> dict:
    """Побитное сравнение OOF двух запусков одного фолда; разные модель, фолд или документы - ValueError."""
    ra, rb = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (a, b))
    for key in ("model", "fold", "test_doc_ids", "device", "settings"):
        if ra[key] != rb[key]:
            raise ValueError(f"запуски не сравнимы: {key}")
    pa_, pb_ = (np.asarray([r["p"], r["p_dec"]], dtype=np.float64) for r in (ra, rb))
    same = pa_.tobytes() == pb_.tobytes() and float(ra["temperature"]) == float(rb["temperature"])
    return {"model": ra["model"], "fold": ra["fold"], "n": len(ra["p"]), "bitwise": bool(same),
            "differing_values": int((pa_ != pb_).sum()), "max_abs_diff": float(np.abs(pa_ - pb_).max()),
            "temperature": [ra["temperature"], rb["temperature"]], "commit": [ra["run_identity"]["git_commit"], rb["run_identity"]["git_commit"]]}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Один фолд одного кандидата вне CV")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", choices=sr.MODELS, required=True)
    t.add_argument("--fold", type=int, default=0)
    t.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    t.add_argument("--threads", type=int, default=None)
    t.add_argument("--e5-store", type=Path, default=sr.E5_STORE)
    t.add_argument("--out-dir", type=Path, required=True)
    t.add_argument("--label", required=True)
    c = sub.add_parser("compare")
    c.add_argument("a", type=Path)
    c.add_argument("b", type=Path)
    a = p.parse_args(argv)
    if a.cmd == "compare":
        r = compare(a.a, a.b)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        return 0 if r["bitwise"] else 1
    im.require("cv")
    path = train_fold(a.model, fold=a.fold, device=a.device, threads=a.threads, e5_store=a.e5_store, out_dir=a.out_dir,
                      label=a.label)
    rec = json.loads(path.read_text(encoding="utf-8"))
    print(f"{path}; строк {len(rec['p'])}, sha256_p {rec['sha256_p'][:12]}", flush=True)
    sd.verified(f"onefold {a.model} fold {a.fold} {a.label}", [] if len(rec["p"]) == len(rec["test_doc_ids"]) else ["строки"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
