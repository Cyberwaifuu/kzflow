# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: разбавление p-взвешенного ряда и стойкое общее настроение off-topic текстов (не тест -
долгий прогон; части проверены в tests/test_sentiment_estimate.py, группа E16).
Тақырыптан тыс мәтіндердің ортақ көңіл-күйі: Монте-Карло торы.

  venv\\Scripts\\python tests\\_dilution_mc.py --smoke
  venv\\Scripts\\python tests\\_dilution_mc.py                    300 повторений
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
SEED0 = 8000
T = 274
RHOS = (0.5, 0.8)
CALIB = {"calibrated": 1.0, "v0_miscalibrated": 0.133 / 0.197}
BETAS = (0.0, 0.20)
VARIANTS = ("true", "plain", "deconv", "thr", "ctrl", "ctrl_s")


def inputs() -> dict:
    import _correction_mc as cm
    inp = cm.inputs()
    kp = pio.read_parquet(cm.SCORED, columns=["keyword_pass"])["keyword_pass"].astype(bool).to_numpy()
    inp["keyword_pass"] = kp
    inp["info"]["keyword_pass_share"] = float(kp.mean())
    return inp


def replicate(inp: dict, rho: float, cal: float, beta: float, s: int) -> dict:
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    tr = t.dgp(s, T, beta_blog=beta)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, rho, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cal * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]))
    Z = np.random.default_rng(s).standard_normal((5000, K))
    out = {}
    for v in ("true", "plain", "deconv"):
        out[v] = t.blog_test_c7(t.as_series(ds[v]), Z)
    # Порог: пустые дни перенесены только в регрессорах; строки с пустой S_mass (зависимой) выпадают.
    out["thr"] = t.blog_test_c7(t.as_series(ds["thr"]), Z, y_raw=ds["thr_y"])
    out["thr_empty"] = ds["thr_empty"].tolist()
    for v, src in (("ctrl", "off"), ("ctrl_s", "off_s")):
        ctrl = {f"O_{c}": ds[src][i] for i, c in enumerate(("gov", "blog", "mass"))}
        out[v] = t.blog_test_c7(t.as_series(ds["plain"]), Z, controls=ctrl)
    out["ab_gap_min"] = ds["ab_gap"].min(axis=1).tolist()
    out["ab_gap_q05"] = np.quantile(ds["ab_gap"], 0.05, axis=1).tolist()
    out["a_true_mean"] = ds["a_true"].mean(axis=1).tolist()
    out["mass_offs_lt_pool"] = int((ds["n_off_s"][2] < ds["n_off"][2]).sum())
    return out


def summarize(reps: list[dict], beta: float) -> dict:
    truth = {"C7_gov": 0.25, "C7_blog": beta}
    res = {}
    for v in VARIANTS:
        r = {k: float(np.mean([rp[v][k] for rp in reps])) for k in ("gmax", "z_blog", "z_diff")}
        for k in ("C7_gov", "C7_blog"):
            x = np.array([rp[v][k] for rp in reps])
            r[k] = {"median": float(np.median(x)), "sd": float(np.std(x, ddof=1)),
                    "bias": float(np.median(x) - truth[k])}
        d = np.array([rp[v]["C7_blog"] - rp[v]["C7_gov"] for rp in reps])
        r["diff"] = {"median": float(np.median(d)), "bias": float(np.median(d) - (beta - 0.25)), "sd": float(np.std(d, ddof=1))}
        res[v] = r
    diag = {"ab_gap_min": np.min([rp["ab_gap_min"] for rp in reps], axis=0).round(3).tolist(),
            "ab_gap_q05": np.median([rp["ab_gap_q05"] for rp in reps], axis=0).round(3).tolist(),
            "a_true_mean": np.mean([rp["a_true_mean"] for rp in reps], axis=0).round(3).tolist(),
            "mass_days_sample_below_pool": int(np.median([rp["mass_offs_lt_pool"] for rp in reps])),
            "thr_empty_days_gov_blog_mass": reps[0]["thr_empty"],
            "thr_rows_used": int(np.median([rp["thr"]["n_rows"] for rp in reps]))}
    return {"variants": res, "diagnostics": diag}


def run(reps: int, out: Path) -> dict:
    import relevance_v0 as rv
    identity = rv.run_identity()
    t0 = time.time()
    inp = inputs()
    results, timing = {}, {}
    for rho in RHOS:
        for cname, cal in CALIB.items():
            for beta in BETAS:
                key = f"rho{rho}_{cname}_beta{beta}"
                c0 = time.time()
                rs = [replicate(inp, rho, cal, beta, s) for s in range(SEED0, SEED0 + reps)]
                results[key] = {"mood_rho": rho, "calibration": cname, "q_factor_rejected": cal, "beta2": beta,
                                "replications": reps, **summarize(rs, beta)}
                timing[key] = round(time.time() - c0, 1)
                v = results[key]["variants"]
                print(f"{key}: {timing[key]} с; gmax " + ", ".join(f"{k} {v[k]['gmax']:.2f}" for k in VARIANTS), flush=True)
    summary = {"run_identity": identity, "seeds": [SEED0, SEED0 + reps - 1], "T": T, "inputs": inp["info"],
               "sanity": {"cells": len(results), "replications_per_cell": reps}, "cells": results,
               "seconds_per_cell": timing, "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    out = a.out or OUT_DIR / f"dilution{'_smoke' if a.smoke else ''}.json"
    s = run(reps, out)
    print(f"Сводка: {out} ({s['seconds_total']} с)")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
