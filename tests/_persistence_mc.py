# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import chain_ty  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

REPS = 200
SEED0 = cd.SEED0
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "persistence_observed.json"
REAL = PROJECT_ROOT / "logs" / "chain_v1" / "chain_ty.json"
LAYERS = ("S_gov", "S_blog", "S_mass")


def cells() -> list[dict]:
    grid = {c["key"]: c for c in cd.cells()}
    return [grid[f"{cfg}_L1_{sc}"] for cfg in ("N0", "P") for sc in ("base", "ar02", "ar05", "ar08", "model_cv", "model_check")]


def replicate(inp: dict, cell: dict, s: int, E: np.ndarray) -> dict:
    _, ds = cd.scenario_series(inp, cell, s, None)
    series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
    return chain_ty.own_lag_sums(series, E)


def summarize(rows: list[dict]) -> dict:
    out = {}
    for lay in LAYERS:
        v = np.array([r[lay] for r in rows], dtype=float)
        out[lay] = {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)), "p95": float(np.percentile(v, 95)), "n": int(len(v))}
    return out


def run_cells(reps: int, todo: list[dict]) -> dict:
    inp = am.inputs_for_T(am.real_inputs(), cd.BASE_T)
    E = cd.primary_exog(cd.BASE_T)
    out = {}
    for cell in todo:
        c0 = time.time()
        rows = [replicate(inp, cell, s, E) for s in range(SEED0, SEED0 + reps)]
        out[cell["key"]] = {"scenario": cell["scenario"], "config": cell["config"], "T": cell["T"], "replications": reps,
                            **summarize(rows), "seconds": round(time.time() - c0, 1)}
        print(f"{cell['key']}: {out[cell['key']]['seconds']} с", flush=True)
    return out


def main(argv: list[str] | None = None) -> int:
    import relevance_v0 as rv
    p = argparse.ArgumentParser(description="Наблюдаемая персистентность в ячейках сетки")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run")
    s = sub.add_parser("smoke")
    s.add_argument("--reps", type=int, default=5)
    a = p.parse_args(argv)
    if a.cmd == "smoke":
        got = run_cells(a.reps, cells()[:2])
        print(json.dumps({k: v["seconds"] / a.reps for k, v in got.items()}))
        return 0
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — запуск чистым коммитом")
    res = run_cells(REPS, cells())
    real = json.loads(REAL.read_text(encoding="utf-8"))["own_lag_sums_ar7"]
    rv.write_summary({"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells": res,
                      "real_own_lag_sums": real, "note": "post hoc, descriptive, no decision"}, SUMMARY)
    sd.verified("persistence", [] if SUMMARY.is_file() else ["нет сводки"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
