# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"
SEED, B = 20261216, 9999
T_MAX, MIN_C = 168.0, 5
LAST, EXCL7 = "2026-08-19", ("2026-05-17", "2026-05-25")


def half_life(h: np.ndarray) -> float:
    h = np.sort(np.asarray(h, dtype=float))
    return float(h[int(np.ceil(len(h) / 2)) - 1])


def _cr1_t(Xt, y, A, cl_codes, G, k):
    b = A @ y
    e = y - Xt @ b
    S = np.zeros((G, Xt.shape[1]))
    np.add.at(S, cl_codes, Xt * e[:, None])
    bread = np.linalg.inv(Xt.T @ Xt)
    n, p = Xt.shape
    V = bread @ (S.T @ S) @ bread * G / (G - 1) * (n - 1) / (n - p)
    return b[k], np.sqrt(V[k, k])


def wcr_p(y, X, g, cl, k: int, *, B: int = B, seed: int = SEED, restricted: bool = True) -> dict:
    """Wild cluster restricted bootstrap p of the CR1 t of column k in FE OLS (Webb weights)."""
    import pc_pairs as pp
    import r_models as rm
    Xt, yt = pp.demean(np.asarray(X, float), g), pp.demean(np.asarray(y, float), g)
    codes, uniq = pd.factorize(np.asarray(cl))
    G = len(uniq)
    A = np.linalg.solve(Xt.T @ Xt, Xt.T)
    b, se = _cr1_t(Xt, yt, A, codes, G, k)
    t0 = b / se
    if restricted:
        o = [j for j in range(Xt.shape[1]) if j != k]
        fit0 = Xt[:, o] @ np.linalg.lstsq(Xt[:, o], yt, rcond=None)[0]
    else:
        fit0 = Xt @ (A @ yt)
    e0 = yt - fit0
    rng = np.random.default_rng(seed)
    ts = np.empty(B)
    for i in range(B):
        w = rm.WEBB[rng.integers(0, 6, G)][codes]
        bb, ss = _cr1_t(Xt, fit0 + w * e0, A, codes, G, k)
        ts[i] = (bb - (0.0 if restricted else b)) / ss
    return {"estimate": float(b), "se_cr1": float(se), "t": float(t0), "p": float(np.mean(np.abs(ts) >= abs(t0))), "clusters": G}


def _nll(name, th, t, T, truncated):
    if name == "exponential":
        lam = np.exp(th[0])
        ll = np.log(lam) - lam * t
        F = 1 - np.exp(-lam * T)
    elif name == "power_law_lomax":
        a, s = np.exp(th)
        ll = np.log(a / s) - (a + 1) * np.log1p(t / s)
        F = 1 - (1 + T / s) ** (-a)
    else:
        kk, lam = np.exp(th)
        z = t / lam
        ll = np.log(kk / lam) + (kk - 1) * np.log(z) - z ** kk
        F = 1 - np.exp(-(T / lam) ** kk)
    return -(ll.sum() - (len(t) * np.log(F) if truncated else 0.0))


def fit_curves(t: np.ndarray, T: float = T_MAX, *, truncated: bool = True) -> dict:
    from scipy.optimize import minimize
    t = np.asarray(t, dtype=float)
    m = t.mean()
    starts = {"exponential": [np.log(1 / m)], "power_law_lomax": [np.log(1.0), np.log(m)], "stretched_exponential_weibull": [np.log(0.7), np.log(m)]}
    out = {}
    for name, x0 in starts.items():
        r = minimize(lambda th: _nll(name, th, t, T, truncated), x0, method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 20000})
        k = len(x0)
        par = np.exp(r.x).tolist()
        out[name] = {"params": par, "param_names": {"exponential": ["rate"], "power_law_lomax": ["alpha", "scale"],
                                                    "stretched_exponential_weibull": ["shape", "scale"]}[name],
                     "loglik": float(-r.fun), "aic": float(2 * k + 2 * r.fun), "converged": bool(r.success)}
    best = min(out, key=lambda n: out[n]["aic"])
    return {"fits": out, "chosen_by_aic": best, "n": int(len(t)), "truncation_h": T}


def main() -> int:
    import g9_economic as g9
    import news_score as ns
    import pc_pairs as pp
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / f"h3_{PART}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    c = com[(com["dh"] > 0) & (com["dh"] <= T_MAX)]
    arr = c.groupby("key")["dh"].apply(lambda s: np.sort(s.to_numpy()))
    p = posts[posts["in_span"] & (posts["local_day"] <= LAST) & ~posts["local_day"].between(*EXCL7)].copy()
    keys = list(zip(p["channel"], p["id"]))
    p["n7"] = [len(arr[k]) if k in arr.index else 0 for k in keys]
    p = p[p["n7"] >= MIN_C].copy()
    p["half_life_h"] = [half_life(arr[k]) for k in zip(p["channel"], p["id"])]
    d_all = p[p["part"] == PART]
    d = d_all[d_all["host"].isin(["blogger", "news"])]
    res = {"label": f"H3 decay, economic vs other, {PART} part; primary (H family)", "run": r12.identity(),
           "counts": {"posts_with_5_plus_within_7d_all_layers": int(len(d_all)), "by_host": d_all["host"].value_counts().to_dict(),
                      "primary_posts": int(len(d)), "on_topic": int(d["on_topic"].sum())},
           "model": "log-normal AFT stratified by channel × day = FE OLS of log half-life (every half-life observed)"}

    def est(s, *, boot=True):
        X, names = g9.design_g9(s, rb)
        keep = rm.full_rank_columns(X, np.ones(len(s)), s["chday"].to_numpy())
        X, kept = X[:, keep], [n for n, k in zip(names, keep) if k]
        if "on_topic" not in kept:
            return {"note": "on_topic not estimable"}
        k = kept.index("on_topic")
        y = np.log(s["half_life_h"].to_numpy(float))
        if not boot:
            b = float(pp.fe_ols(y, X, s["chday"].to_numpy())["beta"][k])
            return {"estimate": b, "ratio_of_median_half_lives": float(np.exp(b))}
        r = wcr_p(y, X, s["chday"].to_numpy(), s["channel"].to_numpy(), k)
        b, se = r["estimate"], r["se_cr1"]
        return {**r, "ratio_of_median_half_lives": float(np.exp(b)), "ci95_cr1": [b - 1.96 * se, b + 1.96 * se],
                "ratio_ci95_cr1": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))], "posts": int(len(s)),
                "cells": int(s["chday"].nunique()), "columns_dropped_rank": [n for n, kk in zip(names, keep) if not kk]}
    res["H3_main"] = est(d)
    res["leave_one_channel_out"] = {ch: est(d[d["channel"] != ch], boot=False) for ch in sorted(d["channel"].unique())}
    if PART == "discovery":
        q = (0.1, 0.25, 0.5, 0.75, 0.9)
        res["half_life_quantiles_by_layer"] = {h: {str(x): float(g["half_life_h"].quantile(x)) for x in q} | {"posts": int(len(g))}
                                               for h, g in d_all.groupby("host")}
        res["half_life_quantiles_by_language"] = {lg: {str(x): float(g["half_life_h"].quantile(x)) for x in q} | {"posts": int(len(g))}
                                                  for lg, g in d_all.groupby("language")}
        res["half_life_median_by_topic"] = {("economic" if k else "other"): float(g["half_life_h"].median()) for k, g in d.groupby("on_topic")}
        t = np.concatenate([arr[k] for k in zip(d_all["channel"], d_all["id"])])
        res["pooled_comment_time_curve"] = fit_curves(t)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
