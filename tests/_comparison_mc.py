# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import chain_comparison as cc  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "comparison"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "comparison_mdd.json"
REPS = 1000
SEED0 = cd.SEED0
G_TOTAL = 0.25
A1 = 0.35
B2_POINTS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40)
SCENARIOS = ("base", "model_cv", "model_check")
Z = stats.norm.ppf(0.975)
Z_MDD = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)


def cells() -> list[dict]:
    return [{"key": f"cmp_{sc}_{s}_{b2:.2f}", "group": "comparison", "scenario": sc, "config": "comparison", "shape": s, "T": cd.BASE_T,
             "mapping": "A", "A1": A1, "B2": b2, "G": G_TOTAL, "F": 0} for sc in SCENARIOS for s in am.SHAPES for b2 in B2_POINTS]


def replicate(inp: dict, cell: dict, s: int, E: np.ndarray) -> dict:
    _, ds = cd.scenario_series(inp, cell, s, None)
    series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
    r = cc.comparison(series, E)
    return {"diff": r["diff"], "se": r["se_diff"], "reject": bool(abs(r["diff"] / r["se_diff"]) > Z)}


def summarize(rows: list[dict]) -> dict:
    return {"rate": float(np.mean([r["reject"] for r in rows])), "median_se": float(np.median([r["se"] for r in rows])),
            "median_diff": float(np.median([r["diff"] for r in rows])), "n": len(rows)}


def mdd_observed(median_se: float) -> float:
    return float(Z_MDD * median_se)


def mdd_true(points: dict) -> dict:
    """points: истинная разность G - B2 -> сводка; по стороне - интерполированная MDD80 или наибольшая доля и где."""
    out = {}
    for side, power in (("government", {d: p["rate"] for d, p in points.items() if d > 0}),
                        ("blogger", {-d: p["rate"] for d, p in points.items() if d < 0})):
        m = am.mde(power) if power else None
        top = max(power, key=power.get) if power else None
        out[side] = {"mdd": m, "largest_rate": power[top] if top is not None else None, "at": top, "points": sorted(power)}
    return out


def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    E = cd.primary_exog(cd.BASE_T)
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        rows = [replicate(inp, cell, s, E) for s in range(SEED0, SEED0 + reps)]
        res = {**cell, "replications": reps, **summarize(rows), "seconds": round(time.time() - c0, 1)}
        if d is not None:
            am.write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def table(res: dict) -> dict:
    out = {}
    for sc in SCENARIOS:
        for s in am.SHAPES:
            cs = [c for c in res.values() if c["scenario"] == sc and c["shape"] == s]
            pts = {round(c["G"] - c["B2"], 10): c for c in cs}
            null = pts[0.0]
            out[f"{sc}|{s}"] = {"size_at_equal": null["rate"], "mdd80_observed_at_equal": mdd_observed(null["median_se"]),
                                "mdd80_observed_range": [min(mdd_observed(c["median_se"]) for c in cs), max(mdd_observed(c["median_se"]) for c in cs)],
                                "true": mdd_true(pts), "median_diff": {str(k): v["median_diff"] for k, v in sorted(pts.items())},
                                "rate": {str(k): v["rate"] for k, v in sorted(pts.items())}}
    return out


def main(argv: list[str] | None = None) -> int:
    import relevance_v0 as rv
    p = argparse.ArgumentParser(description="MDD80 сравнения C7_gov − C7_blog")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--part", required=True)
    sub.add_parser("merge")
    s = sub.add_parser("smoke")
    s.add_argument("--reps", type=int, default=20)
    a = p.parse_args(argv)
    if a.cmd == "smoke":
        got = run_cells(am.inputs_for_T(am.real_inputs(), cd.BASE_T), [c for c in cells() if c["shape"] == "L1" and c["B2"] == 0.25], a.reps, rv.run_identity(), None)
        per = {k: v["seconds"] / a.reps for k, v in got.items()}
        print(json.dumps({"seconds_per_replication": per, "process_hours_total": round(np.mean(list(per.values())) * REPS * len(cells()) / 3600, 2)}))
        return 0
    identity = rv.run_identity()
    if a.cmd == "run":
        if not identity.get("code_clean"):
            raise SystemExit("код не закоммичен — запуск чистым коммитом")
        k, n = (int(x) for x in a.part.split("/"))
        run_cells(am.inputs_for_T(am.real_inputs(), cd.BASE_T), am.part_of(cells(), k, n), REPS, identity, OUT_DIR)
        sd.verified(f"comparison part {a.part}", [])
        return 0
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in cells()}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    rv.write_summary({"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res),
                      "g_total": G_TOTAL, "a1": A1, "b2_points": list(B2_POINTS), "table": table(res), "cells": res,
                      "note": "descriptive; MDD80 observed = (z0.975 + z0.8) x median SE; true by linear interpolation of the rejection rate"}, SUMMARY)
    sd.verified("comparison merge", [])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
