# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: выбор подтверждающего теста влияния блогеров (не тест - долгий прогон; части проверены в
tests/test_sentiment_estimate.py, группа E17).
Блогерлер ықпалының растайтын тестін таңдау: Монте-Карло торы.

  venv\\Scripts\\python tests\\_blogtest_mc.py --smoke              5 повторений, оценка времени
  venv\\Scripts\\python tests\\_blogtest_mc.py                      1000 повторений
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
REPS = 1000
T = 274
RHO = 0.8
M = 1.0
TOT_GOV, TOT_BLOG = 0.25, 0.20
SHAPES = ("L1", "L5", "U", "G")
CALIB = {"calibrated": 1.0, "v0_pattern": 0.133 / 0.197}
SERIES = ("plain", "deconv")
N_Z = 5000


def cells() -> list[dict]:
    """16 ячеек: 4 формы госорганов x 2 калибровки в нуле (блогеры 0); 4 общие формы x 2 калибровки в мощности."""
    out = []
    for cname, cal in CALIB.items():
        for s in SHAPES:
            out.append({"key": f"null_gov{s}_{cname}", "kind": "null", "shape_gov": s, "shape_blog": None,
                        "total_gov": TOT_GOV, "total_blog": 0.0, "calibration": cname, "q_factor_rejected": cal})
        for s in SHAPES:
            out.append({"key": f"power_{s}_{cname}", "kind": "power", "shape_gov": s, "shape_blog": s,
                        "total_gov": TOT_GOV, "total_blog": TOT_BLOG, "calibration": cname, "q_factor_rejected": cal})
    return out


def inputs() -> dict:
    """Документы v5 (день, слой, p, keyword_pass) и метки - как в _dilution_mc; плюс счётчики для сводки."""
    import _correction_mc as cm
    import _dilution_mc as dm
    inp = dm.inputs()
    d = pio.read_parquet(cm.SCORED, columns=["actor_type", "language", "p_on_topic", "keyword_pass"])
    inp["info"]["by_layer_language"] = {f"{a}/{lang}": int(n) for (a, lang), n
                                       in d.groupby(["actor_type", "language"], dropna=False).size().items()}
    inp["info"]["nulls"] = {c: int(d[c].isna().sum()) for c in d.columns}
    return inp


def replicate(inp: dict, cell: dict, s: int) -> dict:
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    w_gov = cell["total_gov"] * t.lag_shape(cell["shape_gov"])
    w_blog = np.zeros(K) if cell["total_blog"] == 0 else cell["total_blog"] * t.lag_shape(cell["shape_blog"])
    tr = t.dgp_shapes(s, T, w_gov, w_blog)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, RHO, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), M)
    Z = np.random.default_rng(s).standard_normal((N_Z, K))
    return {v: t.blog_tests(t.as_series(ds[v]), Z) for v in SERIES}


def summarize(reps: list[dict], cell: dict) -> dict:
    import test_sentiment_estimate as t
    R = len(reps)
    res = {}
    for v in SERIES:
        r = {k: float(np.mean([rp[v][k] for rp in reps])) for k in t.BLOG_TESTS}
        r["mcse"] = {k: float(np.sqrt(r[k] * (1 - r[k]) / R)) for k in t.BLOG_TESTS}
        for k in ("C7_blog", "C7_blog_almon"):
            x = np.array([rp[v][k] for rp in reps])
            r[k] = {"median": float(np.median(x)), "sd": float(np.std(x, ddof=1)) if R > 1 else None,
                    "bias": float(np.median(x) - cell["total_blog"])}
        r["n_rows"] = int(np.median([rp[v]["n_rows"] for rp in reps]))
        res[v] = r
    return res


def rule_inputs(cells_out: dict, series: str = "deconv") -> tuple[dict, dict]:
    """Доли для правила: размер - нулевые ячейки, мощность - ячейки мощности; только ряд series."""
    import test_sentiment_estimate as t
    size = {k: {} for k in t.BLOG_TESTS}
    power = {k: {} for k in t.BLOG_TESTS}
    for key, c in cells_out.items():
        target = size if c["kind"] == "null" else power
        for k in t.BLOG_TESTS:
            target[k][key] = c["series"][series][k]
    return size, power


def run(reps: int, out: Path, smoke: bool) -> dict:
    import relevance_v0 as rv
    import test_sentiment_estimate as t
    identity = rv.run_identity()
    t0 = time.time()
    inp = inputs()
    results, timing = {}, {}
    for cell in cells():
        c0 = time.time()
        rs = [replicate(inp, cell, s) for s in range(SEED0, SEED0 + reps)]
        results[cell["key"]] = {**{k: v for k, v in cell.items() if k != "key"}, "replications": reps,
                                "series": summarize(rs, cell)}
        timing[cell["key"]] = round(time.time() - c0, 1)
        dv = results[cell["key"]]["series"]["deconv"]
        print(f"{cell['key']}: {timing[cell['key']]} с; deconv " + ", ".join(f"{k} {dv[k]:.3f}" for k in t.BLOG_TESTS),
              flush=True)
    size, power = rule_inputs(results)
    selection = t.select_blog_test(size, power, reps)
    total = round(time.time() - t0, 1)
    per_rep = sum(timing.values()) / (len(timing) * reps)
    summary = {"run_identity": identity, "smoke": smoke, "seeds": [SEED0, SEED0 + reps - 1], "T": T, "rho": RHO, "m": M,
               "inputs": inp["info"],
               "sanity": {"cells": len(results), "series_cells": len(results) * len(SERIES), "replications_per_cell": reps,
                          "rows_per_regression": sorted({c["series"][v]["n_rows"] for c in results.values() for v in SERIES}),
                          "nonfinite_series": "0 (blog_tests refuses NaN/inf)"},
               "cells": results, "selection_deconv": selection,
               "seconds_per_cell": timing, "seconds_per_replication": round(per_rep, 4),
               "projected_seconds_at_1000": round(per_rep * len(timing) * REPS, 0), "seconds_total": total}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    reps = 5 if a.smoke else a.reps
    out = a.out or OUT_DIR / f"blogtest{'_smoke' if a.smoke else ''}.json"
    s = run(reps, out, a.smoke)
    sel = s["selection_deconv"]
    print(f"Правило (deconv): выбран {sel['selected']}; прошли размер {sel['passing']}; "
          f"{'СМОУК — не для выводов' if a.smoke else ''}")
    print(f"Время: {s['seconds_per_replication']} с на повтор; при R = {REPS}: ≈ {s['projected_seconds_at_1000'] / 3600:.2f} ч. "
          f"Сводка: {out} ({s['seconds_total']} с)")
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
