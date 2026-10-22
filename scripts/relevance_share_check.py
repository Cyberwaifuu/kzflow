"""
Проверка долей скоринга релевантности v1 (решение 2026-10-22, B.3; WAVE2_DECISIONS, «Final relevance
model v1: the share check»). Эталон - взвешенная по дизайну доля on-topic по слоям в W (метки волны 2 и веса 1/π,
без выходов модели) с 95 % CI: перцентильный бутстрэп групп почти-дубликатов внутри источника (rcv.bootstrap_stats),
B = 1000, seed 42, как у проверки W. Проверка - средний p_on_topic v1 по слоям на той же рамке выборки W; проходит,
если средний p каждого слоя внутри CI эталона (границы включены). Провал - стоп, отчёт, ряды не строятся до
решения.

Рамка W (build_wave2_sample.build_design): документы v5 (окно v5: 274 суток, 2025-12-01 ... 2026-08-31) без 620
документов обучения v0 (золото и выборка отказов; in_training скорингового файла v0) и без 59 почти-копий из
logs/wave2/design.json; 282 414 документов. Единица - документ; у parallel-поста p - документный балл по
ru-половине (вариант модели par=ru), метка W - метка документа.
Релеванттылық v1 үлесін тексеру: эталон - W белгілері, тексеру - рамкадағы орташа p.

  venv\\Scripts\\python scripts\\relevance_share_check.py reference   (только метки W; пишет share_reference.json)
  venv\\Scripts\\python scripts\\relevance_share_check.py check       (после finalize и коммита записи эталона)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import relevance_cv as rcv
import relevance_v0 as rv

REFERENCE_PATH: Path = rv.TRAINING_DIR / "share_reference.json"
CHECK_PATH: Path = rv.TRAINING_DIR / "share_check.json"
V0_SCORED: Path = rv.PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored.parquet"
V1_SCORED: Path = rv.PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
DESIGN_JSON: Path = rv.PROJECT_ROOT / "logs" / "wave2" / "design.json"
V1_KEY: bytes = b"relevance_v1"
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
CONSEQUENCE: str = "failure: stop, report, no series built until the owner decides"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, ids))).encode("utf-8")).hexdigest()


def frame_ids(v0_scored: Path = V0_SCORED, design_json: Path = DESIGN_JSON) -> pd.DataFrame:
    """Рамка W: doc_id и слой; число всего и по слоям ≠ записанному в design.json - ValueError."""
    design = json.loads(Path(design_json).read_text(encoding="utf-8"))
    nd = {p["doc_id"] for p in design["near_duplicates"]}
    v0 = pq.read_table(v0_scored, columns=["doc_id", "actor_type", "in_training"]).to_pandas()
    f = v0[~v0["in_training"].astype(bool) & ~v0["doc_id"].isin(nd)][["doc_id", "actor_type"]].reset_index(drop=True)
    by_layer = {k: int(v) for k, v in f["actor_type"].value_counts().items()}
    if len(f) != design["counts"]["frame"] or by_layer != {k: int(v) for k, v in design["sanity"]["frame_by_layer"].items()}:
        raise ValueError(f"рамка W: {len(f)} документов {by_layer} ≠ design.json {design['counts']['frame']}")
    return f


def w_docs(units: pd.DataFrame) -> pd.DataFrame:
    """Документы W: метка on-topic, вес дизайна, слой, группа почти-дубликатов, источник."""
    docs = units.drop_duplicates("doc_id_v3")
    docs = docs[docs["label_source"] == "wave2"]
    w = rcv.frame_w(units).reindex(docs["doc_id_v3"])
    return pd.DataFrame({"doc_id_v3": docs["doc_id_v3"].to_numpy(), "actor_type": docs["actor_type"].to_numpy(),
                         "on_topic": docs["on_topic"].to_numpy(dtype=bool), "weight": w.to_numpy(dtype=float),
                         "group": docs["group"].to_numpy(), "label_source": docs["label_source"].to_numpy()})


def share_block(docs: pd.DataFrame, *, B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    """Σ w*y / Σ w и 95 % CI бутстрэпа групп внутри источника."""
    y, w = docs["on_topic"].to_numpy(dtype=float), docs["weight"].to_numpy(dtype=float)

    def stat(idx):
        return [(w[idx] * y[idx]).sum() / w[idx].sum()]
    boot = rcv.bootstrap_stats(docs.reset_index(drop=True), stat, B=B, seed=seed)
    return {"n": int(len(docs)), "n_on": int(y.sum()), "weight_sum": round(float(w.sum()), 4),
            "share": float((w * y).sum() / w.sum()), "share_ci": rcv.ci(boot[:, 0])}


def build_reference(units: pd.DataFrame, v0_scored: Path = V0_SCORED, design_json: Path = DESIGN_JSON, *,
                    B: int = rcv.BOOTSTRAP_B, seed: int = rcv.SEED) -> dict:
    """Эталон по меткам W и рамке; выходы модели не читаются."""
    docs = w_docs(units)
    f = frame_ids(v0_scored, design_json)
    layers = {lay: {**share_block(docs[docs["actor_type"] == lay], B=B, seed=seed),
                    "frame_docs": int((f["actor_type"] == lay).sum())} for lay in LAYERS}
    return {"rule": __doc__.split("\n\n")[0].strip(), "frame": __doc__.split("\n\n")[1].strip(), "B": B, "seed": seed,
            "criterion": "mean p_on_topic of the layer over the W frame inside the reference 95 % CI (bounds included), "
                         "all three layers", "consequence": CONSEQUENCE,
            "frame_docs": int(len(f)), "frame_ids_sha256": ids_sha256(f["doc_id"]),
            "inputs_sha256": {"v0_scored": file_sha256(v0_scored), "design_json": file_sha256(design_json)},
            "layers": layers, "total": share_block(docs, B=B, seed=seed)}


def run_check(scored_path: Path, reference_path: Path, v0_scored: Path = V0_SCORED,
              design_json: Path = DESIGN_JSON) -> dict:
    """Средний p_on_topic v1 по слоям на рамке W против CI эталона."""
    ref = json.loads(Path(reference_path).read_text(encoding="utf-8"))
    f = frame_ids(v0_scored, design_json)
    if ids_sha256(f["doc_id"]) != ref["frame_ids_sha256"]:
        raise ValueError("рамка W не та, по которой записан эталон")
    md = pq.read_schema(scored_path).metadata or {}
    if V1_KEY not in md:
        raise ValueError(f"{Path(scored_path).name}: нет метаданных {V1_KEY.decode()}")
    s = pq.read_table(scored_path, columns=["doc_id", "p_on_topic"]).to_pandas().set_index("doc_id")["p_on_topic"]
    p = s.reindex(f["doc_id"]).to_numpy(dtype=np.float64)
    if np.isnan(p).any():
        raise ValueError(f"у {int(np.isnan(p).sum())} документов рамки нет p_on_topic")
    layers = {}
    for lay in LAYERS:
        m = (f["actor_type"] == lay).to_numpy()
        mean = float(p[m].mean())
        lo, hi = ref["layers"][lay]["share_ci"]
        inside = lo <= mean <= hi
        layers[lay] = {"frame_docs": int(m.sum()), "mean_p": mean, "reference_share": ref["layers"][lay]["share"],
                       "reference_ci": [lo, hi], "inside": bool(inside)}
    passed = all(r["inside"] for r in layers.values())
    return {"passed": bool(passed), "layers": layers, "total_mean_p": float(p.mean()), "frame_docs": int(len(f)),
            "scored_metadata": json.loads(md[V1_KEY]), "consequence": None if passed else CONSEQUENCE}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Проверка долей скоринга релевантности v1")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference")
    r.add_argument("--out", type=Path, default=REFERENCE_PATH)
    c = sub.add_parser("check")
    c.add_argument("--scored", type=Path, default=V1_SCORED)
    c.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    c.add_argument("--out", type=Path, default=CHECK_PATH)
    a = p.parse_args(argv)
    if a.cmd == "reference":
        rv.write_summary({"run_identity": rv.run_identity(), **build_reference(rcv.training_units())}, a.out)
        print(a.out)
        return 0
    s = run_check(a.scored, a.reference)
    rv.write_summary({"run_identity": rv.run_identity(), **s}, a.out)
    print(f"{'PASSED' if s['passed'] else 'FAILED: ' + CONSEQUENCE}; {a.out}")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
