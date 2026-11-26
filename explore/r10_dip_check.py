# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import sentiment_chain as sc  # noqa: E402  (scripts/ is on the path through news_score)

SERIES = ns.ROOT / "logs" / "series_v1" / "deconvolution.parquet"
SERIES_SHA = "026899b1a4d1f13b560f59bd55f737bf469d54c5ac85b79c8e2f357f4e6d1f5c"
STORED = ns.ROOT / "logs" / "chain_v1" / "chain_test.json"
STORED_SHA = "21006f44bc0fc8604ef45dae2b86a0015f21cbe5d10dee3e4f526287b16b1e62"
DIP_DAYS = ("2026-05-26", "2026-05-27")
KEYS = ("P1_p", "P2_p", "D_p", "p_chain", "P1nc_p")
LEVERAGE_TOL = 1e-10


def rows_touching(days: tuple[str, ...], K: int) -> tuple[str, ...]:
    """R.10b (2026-11-27): dependent rows t with t or any lag t - 1 ... t - K on one of `days`."""
    d = pd.PeriodIndex(list(days), freq="D")
    out = sorted({str(x + j) for x in d for j in range(0, K + 1)})
    return tuple(out)
OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "r10" / "r10_dip_check.json"


def day_dummies(periods, days) -> np.ndarray:
    """One column per day: 1 on that day, 0 elsewhere."""
    idx = [str(p) for p in pd.PeriodIndex(periods, freq="D")]
    cols = []
    for d in days:
        if d not in idx:
            raise ValueError(f"{d} not in the series")
        v = np.zeros(len(idx))
        v[idx.index(d)] = 1.0
        cols.append(v)
    return np.column_stack(cols)


def _hc3_scale(h: np.ndarray) -> np.ndarray:
    """1 / (1 - h), and 0 where 1 - h < LEVERAGE_TOL (the only change from the recorded code)."""
    out = np.zeros_like(h)
    ok = (1 - h) >= LEVERAGE_TOL
    out[ok] = 1 / (1 - h[ok])
    return out


def cov_ols_point(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    XtXi = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Xu = X * (u * _hc3_scale(h))[:, None]
    return XtXi @ (Xu.T @ Xu) @ XtXi


def chain_tests_point(series: dict, Z: np.ndarray, K: int = sc.LAG_RANGE, alpha: float = sc.ALPHA, B: int = 0,
                      boot_rng=None, exog: np.ndarray | None = None) -> dict:
    """Copy of sentiment_chain.chain_tests with the HC3 leverage-1 rule of D5; everything else line for line."""
    T = len(series["S_mass"])
    E = np.empty((T, 0)) if exog is None else np.asarray(exog, dtype=float)
    n, k = T - K, 1 + len(sc.SERIES_ORDER) * K + E.shape[1]
    X, names = sc.lagged(series, K)
    X = np.column_stack([X, E[K:]])
    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])
    XtXi = np.linalg.inv(X.T @ X)
    Bc = XtXi @ (X.T @ Y)
    h = np.einsum("ij,jk,ik->i", X, XtXi, X)
    Ut = (Y - X @ Bc) * _hc3_scale(h)[:, None]

    def sandwich(a: int, b: int) -> np.ndarray:
        return XtXi @ ((X * (Ut[:, a] * Ut[:, b])[:, None]).T @ X) @ XtXi

    Vb, Vm, Cbm = sandwich(0, 0), sandwich(1, 1), sandwich(0, 1)
    ig = [names.index(f"S_gov_L{j}") for j in range(1, K + 1)]
    ib = [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]
    out: dict = {"n_rows": int(n), "rows_with_leverage_1": int(np.sum((1 - h) < LEVERAGE_TOL))}
    for key, (b, V, idx) in {"P1": (Bc[:, 0], Vb, ig), "P2": (Bc[:, 1], Vm, ib), "D": (Bc[:, 1], Vm, ig)}.items():
        out[key], out[f"{key}_p"], out[f"{key}_maxt"] = sc._gmax(b, V, idx, Z, alpha)
    Xn, nn = sc.lagged(series, K, ("S_gov", "S_blog"))
    Xn = np.column_stack([Xn, E[K:]])
    bn = np.linalg.lstsq(Xn, Y[:, 0], rcond=None)[0]
    out["P1nc"], out["P1nc_p"], out["P1nc_maxt"] = sc._gmax(bn, cov_ols_point(Xn, Y[:, 0] - Xn @ bn),
                                                          [nn.index(f"S_gov_L{j}") for j in range(1, K + 1)], Z, alpha)
    out["chain"] = out["P1"] and out["P2"]
    out["p_chain"] = max(out["P1_p"], out["P2_p"])
    out["holm_chain"], out["holm_direct"] = sc.holm2(out["p_chain"], out["D_p"], alpha)
    v1, v2 = np.zeros(k), np.zeros(k)
    v1[ig], v2[ib] = 1.0, 1.0
    c1, c2 = float(v1 @ Bc[:, 0]), float(v2 @ Bc[:, 1])
    out.update({"C7_P1": c1, "C7_P2": c2, "theta": c1 * c2})
    return out


def run_point(frame: pd.DataFrame, extra: np.ndarray) -> dict:
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    exog = np.column_stack([sc.calendar_exog(sc.frame_periods(frame)), extra])
    res = chain_tests_point(series, Z, exog=exog)
    return {**res, **sc.family_decisions(res), "n_exog": int(exog.shape[1])}


def run(frame: pd.DataFrame, extra: np.ndarray | None) -> dict:
    """run_chain of the record with extra columns appended to the weekday dummies."""
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    exog = sc.calendar_exog(sc.frame_periods(frame))
    if extra is not None:
        exog = np.column_stack([exog, extra])
    res = sc.chain_tests(series, Z, B=sc.B_BOOT, boot_rng=np.random.default_rng([sc.Z_SEED, 4]), exog=exog)
    return {**res, **sc.family_decisions(res), "n_exog": int(exog.shape[1])}


def guard(rerun: dict, stored: dict) -> dict:
    diffs = {k: abs(float(rerun[k]) - float(stored[k])) for k in KEYS}
    if any(v != 0 for v in diffs.values()):
        raise SystemExit(f"reproduction guard failed: {diffs} — nothing written")
    return diffs


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    for p, h in ((SERIES, SERIES_SHA), (STORED, STORED_SHA)):
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    frame = sc.read_series(SERIES)
    stored = json.loads(STORED.read_text(encoding="utf-8"))[sc.DECISION]
    base = run(frame, None)
    diffs = guard(base, stored)
    point_base = chain_tests_point({c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER},
                                   np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE)),
                                   exog=sc.calendar_exog(sc.frame_periods(frame)))
    guard(point_base, stored)                       # the copy equals the record without the day dummies
    dip = run_point(frame, day_dummies(sc.frame_periods(frame), DIP_DAYS))
    r10b_days = rows_touching(DIP_DAYS, sc.LAG_RANGE)
    dip_b = run_point(frame, day_dummies(sc.frame_periods(frame), r10b_days))
    pick = ("P1", "P1_p", "P2", "P2_p", "D", "D_p", "chain", "p_chain", "P1nc_p", "C7_P1", "C7_P2", "holm4_chain",
            "holm4_direct", "holm4_P1", "holm4_P2", "item7_outcome", "n_rows", "n_exog", "rows_with_leverage_1")
    res = {"label": "R.10 post hoc check of the capture dip; base unchanged; descriptive", "dip_days": DIP_DAYS,
           "inputs_sha256": {SERIES.name: SERIES_SHA, STORED.name: STORED_SHA},
           "guard_abs_diff_without_dip_dummies": diffs, "deviation": "D5: HC3 leverage-1 rows contribute 0 (copy of chain_tests)",
           "recorded": {k: stored.get(k) for k in pick if k in stored},
           "with_dip_dummies": {k: dip.get(k) for k in pick},
           "R10b_dropped_rows": list(r10b_days),
           "R10b_rows_dropped_as_observations": {k: dip_b.get(k) for k in pick}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
