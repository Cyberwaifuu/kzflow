# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = range(-7, 8)
BW = 7


def prewhiten(x, dow, *, raw: bool = False) -> np.ndarray:
    """Day-of-week means removed, then the residuals of the series' own AR(1) (first day NaN)."""
    x = np.asarray(x, dtype=float)
    if raw:
        return x - np.nanmean(x)
    s = pd.Series(x)
    d = s - s.groupby(np.asarray(dow)).transform("mean")
    y, z = d.to_numpy()[1:], d.to_numpy()[:-1]
    ok = np.isfinite(y) & np.isfinite(z)
    A = np.column_stack([np.ones(ok.sum()), z[ok]])
    b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    out = np.full(len(x), np.nan)
    out[1:] = y - (b[0] + b[1] * z)
    return out


def nw_se(xs: np.ndarray, e: np.ndarray, bw: int = BW) -> float:
    """Newey-West SE of the slope of y on x (x, e demeaned residual series), Bartlett weights."""
    u = xs * e
    s = np.sum(u * u)
    for L in range(1, bw + 1):
        s += 2 * (1 - L / (bw + 1)) * np.sum(u[L:] * u[:-L])
    return float(np.sqrt(s) / np.sum(xs * xs))


def xcorr(x, y, k: int, *, sign: int = 1) -> dict:
    """Correlation of y_t with x_{t-k} (k > 0: x earlier) and its Newey-West SE."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    k = sign * k
    if k >= 0:
        a, b = x[:len(x) - k] if k else x, y[k:]
    else:
        a, b = x[-k:], y[:len(y) + k]
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    r = float(np.sum(a * b) / np.sum(a * a))
    se = nw_se(a, b - r * a)
    return {"r": r, "se_nw": se, "ci95": [r - 1.96 * se, r + 1.96 * se], "n": int(ok.sum())}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    main_p = ns.ROOT / "logs" / "series_v1" / "main.parquet"
    v_p = rb.OUTS / "rs_hurst" / "v_series.parquet"
    out = rb.OUTS / "r4" / "r4_same_day.json"
    if "--out" in sys.argv:                                   # smoke: scratch directory
        out = Path(sys.argv[sys.argv.index("--out") + 1]) / out.name
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((main_p, "8dda9ac3960a2560109783ffa0c5d9ebf6212469ee667c6df3ac86e5792f596c"),
                   (v_p, "eaa2346fe8a5ce4926cc43fd731a47a678f926f2c3c212f7bfc76a9f1aa4223b"), (rb.NEWS, rb.NEWS_SHA)):
        if sha(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    S = rb.pio.read_parquet(main_p)
    V = rb.pio.read_parquet(v_p)
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1]).strftime("%Y-%m-%d")
    S = S.assign(day=S["period"].astype(str).str[:10]).set_index("day").reindex(days)
    V = V.assign(day=V["period"].astype(str).str[:10]).set_index("day").reindex(days)
    news = rb.pio.read_parquet(rb.NEWS, columns=["local_day", "p_on_topic", "S"])
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    g = news.dropna(subset=["p_on_topic"]).assign(pS=lambda d: d["p_on_topic"] * d["S"]).groupby("local_day")
    sum_p, sum_ps = g["p_on_topic"].sum().reindex(days), g["pS"].sum().reindex(days)
    series = {"S": {"gov": S["S_gov"], "blog": S["S_blog"], "mass": S["S_mass"], "news": sum_ps / sum_p},
              "V": {"gov": V["V_gov"], "blog": V["V_blog"], "mass": V["V_mass"], "news": np.log1p(sum_p.fillna(0.0))}}
    dow = pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy()
    res = {"label": "R4 same-day link between layers; descriptive, whole window; no direction from lag 0",
           "run": r12.identity(), "inputs_sha256": {"main": sha(main_p), "v_series": sha(v_p), "news_scores": rb.NEWS_SHA},
           "lag_convention": "r(k) = corr(y_t, x_{t−k}); k > 0: the first-named layer x earlier",
           "days": len(days), "missing_days": {m: {ly: int(pd.Series(s).isna().sum()) for ly, s in d.items()} for m, d in series.items()},
           "S_gov_carried_days": int(S["S_gov_carried"].fillna(False).astype(bool).sum()), "pairs": {}}
    for m, d in series.items():
        pw = {ly: prewhiten(s.to_numpy(), dow) for ly, s in d.items()}
        for x, y in itertools.combinations(("gov", "blog", "mass", "news"), 2):
            res["pairs"][f"{m}|{x}->{y}"] = {str(k): xcorr(pw[x], pw[y], k) for k in LAGS}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, sha(out))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
