# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "g3"
TOP = 0.05
BW = 7


def usd_rate(xml: str) -> float | None:
    for item in re.findall(r"<item>(.*?)</item>", xml, flags=re.S):
        if re.search(r"<title>\s*USD\s*</title>", item):
            v = float(re.search(r"<description>\s*([\d.,]+)\s*</description>", item).group(1).replace(",", "."))
            q = re.search(r"<quant>\s*(\d+)\s*</quant>", item)
            return v / (int(q.group(1)) if q else 1)
    return None


def ppml_plain(y, X, maxiter=100):
    """Poisson pseudo-ML without fixed effects (X includes the intercept)."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean())
    for _ in range(maxiter):
        mu = np.exp(X @ b)
        step = np.linalg.solve((X * mu[:, None]).T @ X, X.T @ (y - mu))
        b += step
        if np.max(np.abs(step)) < 1e-10:
            return b, np.exp(X @ b), True
    return b, np.exp(X @ b), False


def nw_cov(X, y, mu, bw: int = BW) -> np.ndarray:
    s = X * (y - mu)[:, None]
    meat = s.T @ s
    for L in range(1, bw + 1):
        g = s[L:].T @ s[:-L]
        meat += (1 - L / (bw + 1)) * (g + g.T)
    Hi = np.linalg.inv((X * mu[:, None]).T @ X)
    return Hi @ meat @ Hi


def fit(vol: pd.Series, move: pd.Series, lags, dow) -> dict:
    from scipy.stats import norm
    cols = {f"m{k:+d}": move.shift(k) for k in lags}
    D = pd.get_dummies(dow, prefix="dow", drop_first=True, dtype=float)
    Xd = pd.concat([pd.Series(1.0, index=vol.index, name="const"), pd.DataFrame(cols), D.set_index(vol.index)], axis=1)
    ok = Xd.notna().all(1) & vol.notna()
    X, y = Xd[ok].to_numpy(float), vol[ok].to_numpy(float)
    b, mu, conv = ppml_plain(y, X)
    V = nw_cov(X, y, mu)
    names = list(Xd.columns)
    idx = [names.index(f"m{k:+d}") for k in lags]
    est = {f"m{k:+d}": {"b": float(b[names.index(f'm{k:+d}')]), "se": float(np.sqrt(V[names.index(f'm{k:+d}')] [names.index(f'm{k:+d}')]))} for k in lags}
    w = np.zeros(len(b))
    w[idx] = 1
    s, se = float(w @ b), float(np.sqrt(w @ V @ w))
    return {"days": int(ok.sum()), "converged": conv, "sum": s, "se": se, "ci95": [s - 1.96 * se, s + 1.96 * se],
            "p": float(2 * norm.sf(abs(s / se))), "coefficients": est}


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    if (OUT / "g3_result.json").exists() or (OUT / "g3_big_move_days.json").exists():
        raise SystemExit("G3 outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    man = list(csv.DictReader((OUT / "raw_manifest_v2.csv").open(encoding="utf-8")))
    rates = {}
    for r in man:
        f = OUT / "raw" / f"rates_{r['date']}.xml"
        if not r["sha256"] or hashlib.sha256(f.read_bytes()).hexdigest() != r["sha256"]:
            raise SystemExit(f"raw file {f.name}: missing or SHA-256 ≠ manifest")
        rates[r["date"]] = usd_rate(f.read_text(encoding="utf-8"))
    R = pd.Series(rates).sort_index()
    if R.isna().any():
        raise SystemExit(f"dates without a USD rate: {list(R[R.isna()].index)[:5]}")
    dl = np.log(R).diff()
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1]).strftime("%Y-%m-%d")
    a = dl.reindex(days).abs()
    cut = float(a.quantile(1 - TOP))
    move = (a >= cut).astype(float)
    bm = {"label": "G3 big-move days, stated before anything else is computed", "manifest_sha256": hashlib.sha256((OUT / "raw_manifest_v2.csv").read_bytes()).hexdigest(),
          "cut_abs_dlog": cut, "big_move_days_total": int(move.sum()),
          "by_part": {"discovery": int(move[days <= rb.DISC_END].sum()), "check": int(move[days > rb.DISC_END].sum())},
          "days": sorted(move[move == 1].index.tolist()), "zero_change_days": int((dl.reindex(days) == 0).sum()),
          "rate_first_last": [float(R.loc[days[0]]), float(R.loc[days[-1]])]}
    (OUT / "g3_big_move_days.json").write_text(json.dumps(bm, ensure_ascii=False, indent=1), encoding="utf-8")
    print(OUT / "g3_big_move_days.json", hashlib.sha256((OUT / "g3_big_move_days.json").read_bytes()).hexdigest(), flush=True)
    if ns.sha256(rb.NEWS) != rb.NEWS_SHA or ns.sha256(rb.V5) != rb.V5_SHA:
        raise SystemExit("inputs: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    host = posts.set_index("source_id")["host"]
    cn = com[(com["channel"] + ":" + com["parent_post_id"].astype(str)).map(host) == "news"]
    vol = cn.groupby("local_day").size().reindex(days).fillna(0.0)
    vol[[rb.excluded(d) for d in days]] = np.nan
    vol.index = pd.Index(days)
    move.index = pd.Index(days)
    dow = pd.to_datetime(pd.Series(days)).dt.dayofweek.to_numpy()
    res = {"label": "G3 exchange-rate moves; primary (BH family); whole window, exploratory", "run": r12.identity(),
           "big_move_days": bm["by_part"], "volume_days": int(vol.notna().sum()), "comments": int(vol.sum()),
           "primary_lags_0_3": fit(vol, move, range(0, 4), dow),
           "placebo_shift_plus14": fit(vol, move.shift(14), range(0, 4), dow),
           "placebo_shift_minus14": fit(vol, move.shift(-14), range(0, 4), dow),
           "event_study": fit(vol, move, range(-7, 8), dow)}
    (OUT / "g3_result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ev = res["event_study"]["coefficients"]
    ks = list(range(-7, 8))
    b = [ev[f"m{k:+d}"]["b"] for k in ks]
    e = [1.96 * ev[f"m{k:+d}"]["se"] for k in ks]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.axhline(0, color="#888", lw=0.8)
    ax.errorbar(ks, b, yerr=e, fmt="o", color="#2f5d8a", ecolor="#9db4cc", capsize=3)
    ax.set_xlabel("days from a big-move day (k > 0: after)")
    ax.set_ylabel("log rate ratio, comments under news posts")
    ax.set_title("G3 event study (post hoc; Newey–West 95 % intervals)")
    fig.tight_layout()
    fig.savefig(OUT / "g3_event_study.png", dpi=150)
    for f in ("g3_result.json", "g3_event_study.png"):
        print(OUT / f, hashlib.sha256((OUT / f).read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
