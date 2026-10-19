# -*- coding: utf-8 -*-
"""
Сетка Монте-Карло: двухшаговая цепочка «госорганы -> блогеры -> масса» (вариант (iii), §11, дизайн 2026-10-19;
не тест - долгий прогон; части проверены в tests/test_sentiment_estimate.py, группа E18).
Екі сатылы тізбек: Монте-Карло торы.

  venv\\Scripts\\python tests\\_chain_mc.py --smoke              5 повторений на ячейку, оценка времени
  venv\\Scripts\\python tests\\_chain_mc.py                      1000 повторений (только с «да» автора)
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
SEED0 = 9000
REPS = 1000
SMOKE_REPS = 5
T = 274
RHO = 0.8
M = 1.0
N_Z = 5000
B_BOOT = 199
SHAPES = ("L1", "L5", "U", "G")
F_SHAPE = "G"
CALIB = {"calibrated": 1.0, "v0_pattern": 0.133 / 0.197}
SERIES = ("plain", "deconv")
# (A1 путь 1, B2 путь 2, G прямой эффект, F обратная связь) - таблица §11, решения 2026-10-19.
CONFIGS: dict[str, tuple[float, float, float, float]] = {
    "N0": (0, 0, 0.25, 0), "N1": (0, 0.20, 0.25, 0), "N2": (0.35, 0, 0.25, 0), "P": (0.35, 0.20, 0.25, 0),
    "N1f": (0, 0.20, 0.25, 0.30), "N2f": (0.35, 0, 0.25, 0.30), "Pf": (0.35, 0.20, 0.25, 0.30), "M": (0.35, 0.20, 0, 0),
    # Стресс F = 0.60 только в ячейках обратной связи (дополнение §11, автор 2026-10-19); в R1-R2 не входит.
    "N1f6": (0, 0.20, 0.25, 0.60), "N2f6": (0.35, 0, 0.25, 0.60), "Pf6": (0.35, 0.20, 0.25, 0.60)}
PART_B_CONFIGS = ("N0", "N1", "N2", "N1f", "N2f", "M", "N1f6", "N2f6")


def cells() -> list[dict]:
    """76 ячеек: часть A - 11 конфигураций x 4 формы, калибровка, бутстрэп; часть B - 8 x 4, образец v0, без него."""
    out = []
    for part, cfgs, cal, boot in (("A", tuple(CONFIGS), "calibrated", True), ("B", PART_B_CONFIGS, "v0_pattern", False)):
        for cfg in cfgs:
            a1, b2, g, f = CONFIGS[cfg]
            for s in SHAPES:
                out.append({"key": f"{cfg}_{s}_{cal}", "part": part, "config": cfg, "shape": s, "calibration": cal,
                            "q_factor_rejected": CALIB[cal], "boot": boot, "A1": a1, "B2": b2, "G": g, "F": f})
    return out


def inputs() -> dict:
    """Документы v5 и метки - как в blogger-сетке (сводка по слоям и языкам, пустые значения)."""
    import _blogtest_mc as bm
    return bm.inputs()


def replicate(inp: dict, cell: dict, s: int) -> dict:
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    w = t.lag_shape(cell["shape"])
    tr = t.dgp_chain(s, T, cell["A1"] * w, cell["F"] * t.lag_shape(F_SHAPE), cell["G"] * w, cell["B2"] * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, RHO, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), M)
    Z = np.random.default_rng(s).standard_normal((N_Z, K))
    return {"deconv": t.chain_tests(t.as_series(ds["deconv"]), Z, B=B_BOOT if cell["boot"] else 0,
                                    boot_rng=np.random.default_rng([s, 4])),
            "plain": t.chain_tests(t.as_series(ds["plain"]), Z)}


def summarize(reps: list[dict], cell: dict) -> dict:
    import test_sentiment_estimate as t
    R = len(reps)
    truth = cell["A1"] * cell["B2"]
    res = {}
    for v in SERIES:
        r = {k: float(np.mean([rp[v][k] for rp in reps])) for k in t.CHAIN_RATES}
        r["mcse"] = {k: float(np.sqrt(r[k] * (1 - r[k]) / R)) for k in t.CHAIN_RATES}
        for k in ("C7_P1", "C7_P2", "theta"):
            x = np.array([rp[v][k] for rp in reps])
            r[k] = {"median": float(np.median(x)), "sd": float(np.std(x, ddof=1)) if R > 1 else None}
        r["theta"]["true"], r["theta"]["bias"] = truth, r["theta"]["median"] - truth
        if v == "deconv" and cell["boot"]:
            r["boot_reject"] = float(np.mean([rp[v]["boot_reject"] for rp in reps]))
            r["boot_coverage"] = float(np.mean([rp[v]["boot_lo"] <= truth <= rp[v]["boot_hi"] for rp in reps]))
            r["block_length_median"] = float(np.median([rp[v]["block_length"] for rp in reps]))
        r["n_rows"] = int(np.median([rp[v]["n_rows"] for rp in reps]))
        res[v] = r
    return res


def rule_inputs(cells_out: dict) -> dict:
    """Входы правила R1-R2: конфигурация и доли ряда deconv; plain не попадает."""
    return {k: {"config": c["config"], "series": {"deconv": c["series"]["deconv"]}} for k, c in cells_out.items()}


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
        print(f"{cell['key']}: {timing[cell['key']]} с; deconv chain {dv['chain']:.3f}, P1 {dv['P1']:.3f}, "
              f"P2 {dv['P2']:.3f}, D {dv['D']:.3f}", flush=True)
    rule = t.chain_rule(rule_inputs(results))
    total = round(time.time() - t0, 1)
    per_part = {}
    for part in ("A", "B"):
        keys = [c["key"] for c in cells() if c["part"] == part]
        per_part[part] = round(sum(timing[k] for k in keys) / (len(keys) * reps), 4)
    n_part = {p: sum(c["part"] == p for c in cells()) for p in ("A", "B")}
    projected = sum(per_part[p] * n_part[p] * REPS for p in ("A", "B"))
    summary = {"run_identity": identity, "smoke": smoke, "seeds": [SEED0, SEED0 + reps - 1], "T": T, "rho": RHO, "m": M,
               "n_z": N_Z, "b_boot": B_BOOT, "inputs": inp["info"],
               "sanity": {"cells": len(results), "cells_by_part": n_part, "series_cells": len(results) * len(SERIES),
                          "replications_per_cell": reps,
                          "rows_per_regression": sorted({c["series"][v]["n_rows"] for c in results.values() for v in SERIES}),
                          "nonfinite_series": "0 (chain_tests refuses NaN/inf)"},
               "cells": results, "rule_deconv": rule,
               "seconds_per_cell": timing, "seconds_per_replication_by_part": per_part,
               "projected_seconds_at_1000": round(projected, 0), "seconds_total": total}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_REPS} повторений на ячейку и оценка времени")
    args = p.parse_args(argv)
    reps = SMOKE_REPS if args.smoke else REPS
    out = OUT_DIR / ("chain_smoke.json" if args.smoke else "chain.json")
    s = run(reps, out, args.smoke)
    print(f"сводка: {out}; ячеек {s['sanity']['cells']}, повторений {reps}; "
          f"с/повторение A {s['seconds_per_replication_by_part']['A']}, B {s['seconds_per_replication_by_part']['B']}; "
          f"прогноз при 1000: {s['projected_seconds_at_1000'] / 3600:.2f} ч", flush=True)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
