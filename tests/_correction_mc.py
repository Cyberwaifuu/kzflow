# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: ряды из документов и коррекции затухания (не тест - долгий прогон; части проверены в
tests/test_sentiment_estimate.py, группа E14). Реальные ряды не оцениваются: из данных берутся только
день, слой и p_on_topic (v0) каждого документа v5 и среднее и дисперсия on-topic меток по слоям.
Құжаттардан қатарлар және бәсеңдеуді түзету: Монте-Карло торы.
  venv\\Scripts\\python tests\\_correction_mc.py --smoke          5 повторений, точечные оценки
  venv\\Scripts\\python tests\\_correction_mc.py                  точечные оценки, 300 повторений
  venv\\Scripts\\python tests\\_correction_mc.py --boot           с бутстрэпом (тесты коррекций), 300 повторений
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import parquet_io as pio  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc"
SCORED = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored.parquet"
SEED0 = 8000
T = 274
BETAS = (0.0, 0.05, 0.20, 0.25)
MS = (1.0, 4.0, 16.0)
QS = (1.0, 0.7)
B_BOOT = 199
SIMEX_B_POINT, SIMEX_B_BOOT = 20, 5
C_GOV = 0.25


def inputs() -> dict:
    import relevance_cv as rcv
    import test_sentiment_estimate as t
    d = pio.read_parquet(SCORED, columns=["actor_type", "local_day", "p_on_topic"])
    day = (pd.to_datetime(d["local_day"]) - pd.Timestamp("2025-12-01")).dt.days.to_numpy()
    if day.min() != 0 or day.max() != T - 1:
        raise RuntimeError("окно не 274 дня")
    code = {lay: i for i, lay in enumerate(t.LAYER_ORDER)}
    layer = d["actor_type"].map(code).to_numpy()
    u = rcv.labelled_units()
    on = u[u["on_topic"]].drop_duplicates("doc_id")
    lab = {lay: g["label_sentiment"].astype(float) for lay, g in on.groupby("layer")}
    mu = np.array([lab[lay].mean() for lay in t.LAYER_ORDER])
    sigma = np.array([lab[lay].std(ddof=1) for lay in t.LAYER_ORDER])
    return {"day": day.astype(np.int64), "layer": layer.astype(np.int64), "p": d["p_on_topic"].to_numpy(float),
            "mu": mu, "sigma": sigma,
            "info": {"documents": len(d), "by_layer": d["actor_type"].value_counts().to_dict(),
                     "mu": dict(zip(t.LAYER_ORDER, mu.round(4).tolist())),
                     "sigma2": dict(zip(t.LAYER_ORDER, (sigma ** 2).round(4).tolist())), "labelled": len(on)}}


def sums(b: np.ndarray, idx: dict) -> tuple[float, float]:
    return float(b[idx["gov"]].sum()), float(b[idx["blog"]].sum())


def replicate(inp: dict, beta: float, m: float, qs: float, s: int, boot: bool) -> dict:
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    tr = t.dgp(s, T, beta_blog=beta)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    ds = t.doc_series(inp["day"], inp["layer"], inp["p"], qs * inp["p"], signal, inp["mu"], inp["sigma"],
                      np.random.default_rng([s, 2]), m)
    obs, tru = t.as_series(ds["R"]), t.as_series(ds["true"])
    X, names = t.lagged(obs, K)
    y = obs["S_mass"][K:]
    idx = {"gov": [names.index(f"S_gov_L{j}") for j in range(1, K + 1)],
           "blog": [names.index(f"S_blog_L{j}") for j in range(1, K + 1)]}
    n = len(y)
    sd_true = {c: float(np.std(tru[c])) for c in t.SERIES_ORDER}
    rel_sb = {c: t.split_half_reliability(ds["A"][i], ds["B"][i]) for i, c in enumerate(t.SERIES_ORDER_LAYER)}
    rel_true = {c: float(np.corrcoef(obs[c], tru[c])[0, 1] ** 2) for c in t.SERIES_ORDER}
    var_obs = {c: float(np.var(obs[c])) for c in t.SERIES_ORDER}
    out: dict = {"rel_sb": rel_sb, "rel_true": rel_true,
                 "dilution": {c: float(np.mean(ds["a"][i])) for i, c in enumerate(t.SERIES_ORDER_LAYER)}}
    z975 = 1.959964

    def record(tag, b, sd_x, sd_y):
        cg, cb = sums(b, idx)
        out[tag] = {"C_gov": cg, "C_blog": cb, "diff": cb - cg, "ratio": cb / cg if cg != 0 else np.nan,
                    "C_gov_std": cg * sd_x["S_gov"] / sd_y, "C_blog_std": cb * sd_x["S_blog"] / sd_y}

    out["truth"] = {"C_gov": C_GOV, "C_blog": beta, "diff": beta - C_GOV, "ratio": beta / C_GOV,
                    "C_gov_std": C_GOV * sd_true["S_gov"] / sd_true["S_mass"],
                    "C_blog_std": beta * sd_true["S_blog"] / sd_true["S_mass"]}
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    sd_obs = {c: float(np.sqrt(var_obs[c])) for c in t.SERIES_ORDER}
    record("ols", b, sd_obs, sd_obs["S_mass"])
    Z = np.random.default_rng(s).standard_normal((5000, K))
    rej = {}
    for kind in ("classic", "HC3", "HAC"):
        V = t.cov_ols(X, u, kind)
        Vb = V[np.ix_(idx["blog"], idx["blog"])]
        tb = b[idx["blog"]] / np.sqrt(np.diag(Vb))
        rej[f"gmax_{kind}"] = bool(np.abs(tb).max() > t.maxt_cv(Vb, Z))
        if kind in ("classic", "HC3"):
            ib = np.zeros(len(b)); ib[idx["blog"]] = 1
            ig = np.zeros(len(b)); ig[idx["gov"]] = 1
            rej[f"cumblog_{kind}"] = bool(abs(ib @ b) / np.sqrt(ib @ V @ ib) > z975)
            dv = ib - ig
            rej[f"diff_{kind}"] = bool(abs(dv @ b) / np.sqrt(dv @ V @ dv) > z975)
    sig_uu = lambda rel, var: np.concatenate([np.full(K, (1 - rel[c]) * var[c]) for c in t.SERIES_ORDER])  # noqa: E731
    sd_sig = {c: float(np.sqrt(max(rel_sb[c], 1e-9) * var_obs[c])) for c in t.SERIES_ORDER}
    Mxx = np.cov(X[:, 1:], rowvar=False, bias=True) - np.diag(sig_uu(rel_sb, var_obs))
    out["eiv_not_pd"] = bool(np.linalg.eigvalsh(Mxx).min() <= 0)
    record("eiv", t.eiv_mom(y, X, sig_uu(rel_sb, var_obs)), sd_sig, sd_sig["S_mass"])
    Vser = t.as_series(ds["V"])
    Vx, _ = t.lagged(Vser, K)
    Vx = Vx[:, 1:]
    rng_sx = np.random.default_rng([s, 3])
    record("simex", t.simex(y, X, Vx, rng_sx, B=SIMEX_B_POINT), sd_sig, sd_sig["S_mass"])
    if boot:
        blen = int(np.ceil(max(t.pw_block_length(obs[c]) for c in t.SERIES_ORDER)))
        blen = max(blen, 1)
        out["block_length"] = blen
        A = {c: ds["A"][i][K:] for i, c in enumerate(t.SERIES_ORDER_LAYER)}
        Bh = {c: ds["B"][i][K:] for i, c in enumerate(t.SERIES_ORDER_LAYER)}
        Rr = {c: obs[c][K:] for c in t.SERIES_ORDER}
        rng_b = np.random.default_rng([s, 4])
        draws = {e: [] for e in ("ols", "eiv", "simex")}
        for _ in range(B_BOOT):
            ix = t.cbb_index(n, blen, rng_b)
            yb, Xb = y[ix], X[ix]
            relb = {c: t.split_half_reliability(A[c][ix], Bh[c][ix]) for c in t.SERIES_ORDER}
            varb = {c: float(np.var(Rr[c][ix])) for c in t.SERIES_ORDER}
            for e, bb in (("ols", np.linalg.lstsq(Xb, yb, rcond=None)[0]),
                          ("eiv", t.eiv_mom(yb, Xb, sig_uu(relb, varb))),
                          ("simex", t.simex(yb, Xb, Vx[ix], rng_b, B=SIMEX_B_BOOT))):
                draws[e].append(sums(bb, idx))
        for e, v in draws.items():
            arr = np.array(v)
            for j, name in ((1, "cumblog"), (None, "diff")):
                vals = arr[:, 1] if j == 1 else arr[:, 1] - arr[:, 0]
                lo, hi = np.quantile(vals, [0.025, 0.975])
                rej[f"boot_{name}_{e}"] = bool(not lo <= 0 <= hi)
    out["reject"] = rej
    return out


def summarize(reps: list[dict], boot: bool) -> dict:
    est = {}
    for e in ("ols", "eiv", "simex", "truth"):
        est[e] = {}
        for k in ("C_gov", "C_blog", "diff", "ratio", "C_gov_std", "C_blog_std"):
            x = np.array([r[e][k] for r in reps], dtype=float)
            x = x[np.isfinite(x)]
            est[e][k] = {"median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)),
                         "q75": float(np.quantile(x, 0.75)), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1))}
        r_std = np.array([r[e]["C_blog_std"] / r[e]["C_gov_std"] if r[e]["C_gov_std"] else np.nan for r in reps])
        r_std = r_std[np.isfinite(r_std)]
        est[e]["ratio_std"] = {"median": float(np.median(r_std)), "q25": float(np.quantile(r_std, 0.25)),
                               "q75": float(np.quantile(r_std, 0.75))}
    rej = {k: float(np.mean([r["reject"][k] for r in reps])) for k in reps[0]["reject"]}
    layers = list(reps[0]["rel_sb"])
    out = {"estimates": est, "reject": rej,
           "reliability_split_half": {c: float(np.mean([r["rel_sb"][c] for r in reps])) for c in layers},
           "reliability_vs_true": {c: float(np.mean([r["rel_true"][c] for r in reps])) for c in layers},
           "dilution_mean": {c: float(np.mean([r["dilution"][c] for r in reps])) for c in layers},
           "eiv_not_pd_share": float(np.mean([r["eiv_not_pd"] for r in reps]))}
    if boot:
        bl = np.array([r["block_length"] for r in reps])
        out["block_length"] = {"median": float(np.median(bl)), "min": int(bl.min()), "max": int(bl.max())}
    return out


def run(reps: int, boot: bool, out: Path) -> dict:
    import relevance_v0 as rv
    identity = rv.run_identity()
    t0 = time.time()
    inp = inputs()
    cells, timing = {}, {}
    for qs in QS:
        for m in MS:
            for beta in BETAS:
                key = f"q{qs}_m{m}_beta{beta}"
                c0 = time.time()
                rs = [replicate(inp, beta, m, qs, s, boot) for s in range(SEED0, SEED0 + reps)]
                cells[key] = {"q_scale": qs, "m": m, "beta2": beta, "replications": reps, **summarize(rs, boot)}
                timing[key] = round(time.time() - c0, 1)
                e = cells[key]["estimates"]
                print(f"{key}: {timing[key]} с; rel_sb {cells[key]['reliability_split_half']}; ratio ols "
                      f"{e['ols']['ratio']['median']:.2f} eiv {e['eiv']['ratio']['median']:.2f} "
                      f"simex {e['simex']['ratio']['median']:.2f}", flush=True)
    summary = {"run_identity": identity, "mode": "bootstrap" if boot else "point", "seeds": [SEED0, SEED0 + reps - 1],
               "T": T, "b_boot": B_BOOT if boot else None, "simex_b": SIMEX_B_BOOT if boot else SIMEX_B_POINT,
               "inputs": inp["info"], "sanity": {"cells": len(cells), "replications_per_cell": reps},
               "cells": cells, "seconds_per_cell": timing, "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--boot", action="store_true", help="бутстрэп для тестов коррекций (долго)")
    ap.add_argument("--smoke", action="store_true", help="5 повторений, отдельная сводка")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    name = f"correction_{'boot' if a.boot else 'point'}{'_smoke' if a.smoke else ''}.json"
    out = a.out or OUT_DIR / name
    s = run(reps, a.boot, out)
    print(f"Сводка: {out} ({s['seconds_total']} с)")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
