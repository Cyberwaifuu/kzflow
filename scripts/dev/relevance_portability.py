from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import parquet_io as pio  # noqa: E402
import relevance_v0 as rv  # noqa: E402
import stage_done as sd  # noqa: E402

N_DOCS = 1000
SEED = 20261101
TOLERANCE = 0.01
SCORED: Path = ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
OUT_PATH: Path = ROOT / "logs" / "relevance_v1" / "portability_mac.json"


def sample_ids(docs: pd.DataFrame, n: int = N_DOCS, seed: int = SEED) -> list[str]:
    """Поровну по слоям (остаток - первым слоям по алфавиту), внутри слоя - случайно из отсортированных doc_id."""
    rng = np.random.default_rng(seed)
    layers = sorted(docs["actor_type"].unique())
    out: list[str] = []
    for i, lay in enumerate(layers):
        k = n // len(layers) + (1 if i < n % len(layers) else 0)
        ids = np.sort(docs.loc[docs["actor_type"] == lay, "doc_id"].astype(str).to_numpy())
        out += rng.choice(ids, size=k, replace=False).tolist()
    return out


def compare(new: np.ndarray, recorded: np.ndarray, tol: float = TOLERANCE, n: int = N_DOCS) -> dict:
    d = np.abs(np.asarray(new, dtype=float) - np.asarray(recorded, dtype=float))
    return {"documents": int(len(d)), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
            "p99_abs_diff": float(np.quantile(d, 0.99)), "tolerance": tol, "violations": int((d > tol).sum()),
            "passed": bool(len(d) >= n and (d <= tol).all())}


def main() -> int:
    import relevance_cv as rcv
    import relevance_score as rs
    import relevance_bilstm as rb
    identity = rv.run_identity()
    model = rs.load_model(rs.MODEL_DIR, identity, require_current=False)
    v5 = pio.read_parquet(rv.V5_PATH, columns=list(rcv.V5_SAMPLE_COLUMNS))
    ids = sample_ids(v5)
    docs = v5[v5["doc_id"].astype(str).isin(set(ids))].set_index("doc_id", drop=False).loc[ids].reset_index(drop=True)
    encode = rs.m2_unit_scorer(rs.m2_network(model, rb.load_full_embeddings()), rb.load_tokenizer(), model.kw)
    _, p = rs.score_docs(docs, model, encode)
    rec = pio.read_parquet(SCORED, columns=["doc_id", "p_on_topic"]).set_index("doc_id").loc[ids, "p_on_topic"].to_numpy()
    out = {"run_identity": identity, "model_sha256": model.sha256, "seed": SEED, "machine": sys.platform,
           "by_layer": {str(k): int(v) for k, v in docs["actor_type"].value_counts().items()},
           "parallel": int((docs["language"] == "parallel").sum()), **compare(p, rec)}
    rv.write_summary(out, OUT_PATH)
    print({k: out[k] for k in ("documents", "max_abs_diff", "mean_abs_diff", "p99_abs_diff", "violations", "passed", "parallel", "by_layer")})
    sd.verified("relevance portability", [] if out["passed"] else [f"допуск нарушен: {out['violations']}"])
    return 0 if out["passed"] else 1


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
