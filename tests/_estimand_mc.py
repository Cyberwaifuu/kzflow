# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: оцениваемые величины сравнения «госорганы против блогеров» при разных формах лагов
(не тест - долгий прогон; части проверены в tests/test_sentiment_estimate.py, группы E14 и E15).
Бағаланатын шамалар: әртүрлі лаг пішіндері, Монте-Карло торы.

  venv\\Scripts\\python tests\\_estimand_mc.py --smoke [--boot]
  venv\\Scripts\\python tests\\_estimand_mc.py --boot             300 повторений
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc"
SEED0 = 8000
T = 274
MS = (1.0, 4.0)
B_BOOT = 199
SIMEX_B_POINT, SIMEX_B_BOOT = 20, 5
MDD_Z = 1.959964 + 0.841621
ESTIMANDS = ("C3", "C7", "LRM", "AlmonC7")


def cells() -> list[tuple]:
    out = []
    for m in MS:
        for s in ("L1", "L5", "U", "G"):
            out.append((m, s, s, 0.25, 0.25))
            out.append((m, s, s, 0.25, 0.05))
        for g, b in (("L5", "L1"), ("L1", "L5"), ("U", "L1"), ("G", "L5")):
            out.append((m, g, b, 0.25, 0.25))
    return out


def pick(est_g: dict, est_a: dict) -> dict:
    return {"C3": est_g["C3"], "C7": est_g["C7"], "LRM": est_g["LRM"], "AlmonC7": est_a["C7"]}


def replicate(inp: dict, m: float, sg: str, sb: str, tg: float, tb: float, s: int, boot: bool) -> dict:
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    tr = t.dgp_shapes(s, T, tg * t.lag_shape(sg), tb * t.lag_shape(sb))
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    ds = t.doc_series(inp["day"], inp["layer"], inp["p"], inp["p"], signal, inp["mu"], inp["sigma"],
                      np.random.default_rng([s, 2]), m)
    obs = t.as_series(ds["R"])
    X, names = t.lagged(obs, K)
    y = obs["S_mass"][K:]
    XA, nA = t.to_almon(X, names)
    out: dict = {}
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    bA = np.linalg.lstsq(XA, y, rcond=None)[0]
    eo = pick(t.estimands(b, t.cov_ols(X, y - X @ b, "HC3"), names, "g"),
              t.estimands(bA, t.cov_ols(XA, y - XA @ bA, "HC3"), nA, "almon"))
    out["ols"] = {e: {**v, "reject": bool(abs(v["diff"]) / v["se_diff"] > 1.959964)} for e, v in eo.items()}
    Vx = t.lagged(t.as_series(ds["V"]), K)[0][:, 1:]
    tf = [lambda M: M, lambda M: t.to_almon(M, names)[0]]
    zero = np.zeros((len(b), len(b)))
    zeroA = np.zeros((len(bA), len(bA)))

    def simex_est(yy, XX, VV, rng, B):
        sg_, sa_ = t.simex_models(yy, XX, VV, rng, tf, B=B)
        return pick(t.estimands(sg_, zero, names, "g"), t.estimands(sa_, zeroA, nA, "almon"))

    es = simex_est(y, X, Vx, np.random.default_rng([s, 3]), SIMEX_B_POINT)
    out["simex"] = {e: {k: v[k] for k in ("gov", "blog", "diff")} for e, v in es.items()}
    if boot:
        n = len(y)
        blen = max(1, int(np.ceil(max(t.pw_block_length(obs[c]) for c in t.SERIES_ORDER))))
        out["block_length"] = blen
        rng_b = np.random.default_rng([s, 4])
        diffs = {e: [] for e in ESTIMANDS}
        for _ in range(B_BOOT):
            ix = t.cbb_index(n, blen, rng_b)
            eb = simex_est(y[ix], X[ix], Vx[ix], rng_b, SIMEX_B_BOOT)
            for e in ESTIMANDS:
                diffs[e].append(eb[e]["diff"])
        for e in ESTIMANDS:
            d = np.array(diffs[e])
            lo, hi = np.quantile(d, [0.025, 0.975])
            out["simex"][e].update({"reject": bool(not lo <= 0 <= hi), "boot_sd": float(d.std(ddof=1))})
    return out


def summarize(reps: list[dict], tg: float, tb: float, boot: bool) -> dict:
    truth = {"gov": tg, "blog": tb, "diff": tb - tg}
    res = {}
    for meth in ("ols", "simex"):
        res[meth] = {}
        for e in ESTIMANDS:
            r = {}
            for k in ("gov", "blog", "diff"):
                x = np.array([rp[meth][e][k] for rp in reps])
                r[k] = {"median": float(np.median(x)), "q25": float(np.quantile(x, 0.25)),
                        "q75": float(np.quantile(x, 0.75)), "sd": float(np.std(x, ddof=1)),
                        "bias_vs_total": float(np.median(x) - truth[k])}
            if meth == "ols" or boot:
                r["reject"] = float(np.mean([rp[meth][e]["reject"] for rp in reps]))
                se = [rp[meth][e]["se_diff"] for rp in reps] if meth == "ols" else [rp[meth][e]["boot_sd"] for rp in reps]
                r["mdd80"] = float(MDD_Z * np.median(se))
            res[meth][e] = r
    out = {"truth_total": truth, "estimates": res}
    if boot:
        bl = np.array([rp["block_length"] for rp in reps])
        out["block_length"] = {"median": float(np.median(bl)), "min": int(bl.min()), "max": int(bl.max())}
    return out


def run(reps: int, boot: bool, out: Path) -> dict:
    import _correction_mc as cm
    import relevance_v0 as rv
    identity = rv.run_identity()
    t0 = time.time()
    inp = cm.inputs()
    results, timing = {}, {}
    for m, sg, sb, tg, tb in cells():
        key = f"m{m}_gov{sg}_blog{sb}_tot{tg}-{tb}"
        c0 = time.time()
        rs = [replicate(inp, m, sg, sb, tg, tb, s, boot) for s in range(SEED0, SEED0 + reps)]
        results[key] = {"m": m, "shape_gov": sg, "shape_blog": sb, "total_gov": tg, "total_blog": tb,
                        "replications": reps, **summarize(rs, tg, tb, boot)}
        timing[key] = round(time.time() - c0, 1)
        e = results[key]["estimates"]["ols"]
        print(f"{key}: {timing[key]} с; OLS reject " + ", ".join(f"{k} {e[k]['reject']:.2f}" for k in ESTIMANDS), flush=True)
    summary = {"run_identity": identity, "mode": "bootstrap" if boot else "point", "seeds": [SEED0, SEED0 + reps - 1],
               "T": T, "b_boot": B_BOOT if boot else None, "inputs": inp["info"],
               "sanity": {"cells": len(results), "replications_per_cell": reps}, "cells": results,
               "seconds_per_cell": timing, "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--boot", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    out = a.out or OUT_DIR / f"estimand_{'boot' if a.boot else 'point'}{'_smoke' if a.smoke else ''}.json"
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
