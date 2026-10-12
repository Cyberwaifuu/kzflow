# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: процедуры теста S_blog -> S_mass на процессе статьи (не тест - долгий прогон;
части процедур проверены в tests/test_sentiment_estimate.py, группы E11 и E12).
Монте-Карло торы: S_blog -> S_mass тексеру процедуралары (ұзақ прогон, тест емес).

  venv\\Scripts\\python tests\\_granger_mc.py                 полная сетка, 300 повторений
  venv\\Scripts\\python tests\\_granger_mc.py --smoke         5 повторений, сводка ..._smoke.json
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
TS_ = (200, 274)
RHOS = (0.0, 0.3)
BETAS = (0.0, 0.05, 0.20)
SEED0 = 8000
MAXT_DRAWS = 5000
# Счётчики E11 (T = 200, iid, R = 300, сиды 8000..8299) - сетка обязана их повторить.
E11_COUNTS = {0.0: {"b": 19, "c_C": 25, "c_FB": 37}, 0.05: {"b": 24, "c_C": 39, "c_FB": 47},
              0.20: {"b": 203, "c_C": 216, "c_FB": 215}}


def run(reps: int, out: Path, compare: Path | None = None) -> dict:
    import relevance_v0 as rv
    import sentiment_estimate as se
    import test_sentiment_estimate as t

    identity = rv.run_identity()
    K = t.LAG_RANGE
    t0 = time.time()
    cvs = {}
    for T in TS_:
        n = T - K
        L = se.nw_maxlags(n)
        b = (L + 1) / n
        cvs[T] = {"n": n, "L": L, "b": b, 1: t.fixed_b_cv(1, b), K: t.fixed_b_cv(K, b)}
    procs = (["b"] + [f"{blk}_{v}" for blk in t.BLOGGER_BLOCKS for v in ("C", "FB", "TS")] + ["e_C", "e_HAC"]
             + [f"{g}_{v}" for g in ("g", "g1", "g1alt") for v in ("C", "HAC")])
    cells, timing = {}, {}
    for T in TS_:
        for rho in RHOS:
            for beta in BETAS:
                key = f"T{T}_rho{rho}_beta{beta}"
                c0 = time.time()
                rej = dict.fromkeys(procs, 0)
                lb = dict.fromkeys([*t.BLOGGER_BLOCKS, "g"], 0)
                q_gov_under = 0
                for s in range(SEED0, SEED0 + reps):
                    f = t.dgp(s, T, beta_blog=beta, rho=rho)
                    Z = np.random.default_rng(s).standard_normal((MAXT_DRAWS, K))
                    r = t.blog_procedures(se, f, {1: cvs[T][1], K: cvs[T][K]}, Z)
                    rej["b"] += t._p_of(se.granger(f, K), "S_blog", "S_mass") < 0.05
                    for p in procs[1:]:
                        rej[p] += bool(r[p])
                    for blk in lb:
                        lb[blk] += bool(r[f"{blk}_lb_pass"])
                    q_gov_under += r["c_q_gov"] < 3
                cells[key] = {"T": T, "rho": rho, "beta2": beta, "replications": reps, "counts": rej,
                              "rates": {p: v / reps for p, v in rej.items()},
                              "lb_pass_rate": {blk: v / reps for blk, v in lb.items()},
                              "c_q_gov_below_3": q_gov_under}
                timing[key] = round(time.time() - c0, 1)
                print(f"{key}: {timing[key]} с; " + ", ".join(f"{p} {v / reps:.3f}" for p, v in rej.items()), flush=True)
    e11 = None
    same_as_previous = None
    if compare is not None:
        import json
        prev = json.loads(compare.read_text(encoding="utf-8"))["cells"]
        same_as_previous = {"file": str(compare), "identical": all(
            prev[key]["counts"][p] == cell["counts"][p] for key, cell in cells.items() if key in prev
            for p in prev[key]["counts"]), "cells_compared": sum(key in prev for key in cells)}
    if reps == 300:
        e11 = {str(beta): {p: cells[f"T200_rho0.0_beta{beta}"]["counts"][p] == v for p, v in exp.items()}
               for beta, exp in E11_COUNTS.items()}
    summary = {"run_identity": identity, "seeds": [SEED0, SEED0 + reps - 1], "lag_range": K,
               "lb_pretest_lag": t.LB_PRETEST_LAG, "maxt_draws": MAXT_DRAWS,
               "fixed_b": {str(T): {"n": v["n"], "L": v["L"], "b": v["b"], "cv_q1": v[1], f"cv_q{K}": v[K]}
                           for T, v in cvs.items()},
               "fixed_b_status": "simulated in the test; not yet checked against published tables",
               "sanity": {"cells": len(cells), "replications_per_cell": reps, "procedures": list(procs)},
               "e11_match": e11, "same_as_previous": same_as_previous, "cells": cells, "seconds_per_cell": timing, "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--smoke", action="store_true", help="5 повторений, отдельная сводка")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compare", type=Path, default=None, help="прошлая сводка: общие счётчики должны совпасть")
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    out = a.out or OUT_DIR / ("granger_procedures_smoke.json" if a.smoke else "granger_procedures.json")
    s = run(reps, out, a.compare)
    print(f"Сводка: {out} ({s['seconds_total']} с); сверка с E11: {s['e11_match']}; с прошлой сводкой: {s['same_as_previous']}")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
