# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import integrity_manifest as im  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import stage_done as sd  # noqa: E402


def comparison(series: dict, exog=None, K: int = sc.LAG_RANGE) -> dict:
    """Те же операции, что sentiment_chain.path_details (столбец S_mass), плюс сумма лагов S_gov и разность."""
    E = sc._empty_exog(series, exog)
    X, names = sc.lagged(series, K)
    X = np.column_stack([X, E[K:]])
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    XtXi = np.linalg.inv(X.T @ X)
    B = XtXi @ (X.T @ Y)
    U = Y - X @ B
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = U / (1 - h)[:, None]
    V = XtXi @ ((X * (Ut[:, 1] ** 2)[:, None]).T @ X) @ XtXi
    vg, vb = np.zeros(X.shape[1]), np.zeros(X.shape[1])
    vg[[names.index(f"S_gov_L{j}") for j in range(1, K + 1)]] = 1.0
    vb[[names.index(f"S_blog_L{j}") for j in range(1, K + 1)]] = 1.0
    c_gov, c_blog = float(vg @ B[:, 1]), float(vb @ B[:, 1])
    v = vg - vb
    se_diff = float(np.sqrt(v @ V @ v))
    z = stats.norm.ppf(0.975)
    d = c_gov - c_blog
    return {"C7_gov": c_gov, "se_gov": float(np.sqrt(vg @ V @ vg)), "C7_blog": c_blog, "se_blog": float(np.sqrt(vb @ V @ vb)),
            "cov_gov_blog": float(vg @ V @ vb), "diff": d, "se_diff": se_diff, "ci": [float(d - z * se_diff), float(d + z * se_diff)], "n_rows": int(X.shape[0])}


def run(series_dir: Path, chain_json: Path, out: Path) -> dict:
    import relevance_v0 as rv
    path = Path(series_dir) / f"{sc.DECISION}.parquet"
    frame = sc.read_series(path)
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    r = comparison(series, sc.calendar_exog(sc.frame_periods(frame)))
    stored_all = json.loads(Path(chain_json).read_text(encoding="utf-8"))
    st = stored_all[sc.DECISION]
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if not (r["C7_blog"] == st["C7_P2"] and r["se_blog"] == st["se_C7_P2"] and sha == stored_all["inputs"][sc.DECISION]["sha256"]):
        raise SystemExit("C7_blog, его SE или файл ряда не совпадают с chain_test.json: ничего не записано")
    summary = {"run_identity": rv.run_identity(), "input": {"file": path.name, "sha256": sha}, **r,
               "note": "descriptive only, outside every family (8677fe7); MDD80 and the true-scale conversion are not computed here"}
    rv.write_summary(summary, Path(out))
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Описательное сравнение C7_gov и C7_blog")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--chain", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    run(a.series_dir, a.chain, a.out)
    print(f"сравнение: {a.out}", flush=True)
    sd.verified("chain comparison", [] if a.out.is_file() else [f"нет {a.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
