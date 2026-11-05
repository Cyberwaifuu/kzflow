# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import _chain_mc as cm  # noqa: E402
import _placebo_mc as pm  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic_calibration.json"
P_OFF = ss.P_OFF
REPS = 1000
SEED0 = cd.SEED0
GUARDED = ("P1", "P2", "chain", "holm_chain")


def off_series(day, layer, p, S, T: int) -> np.ndarray:
    """3 x T: простое среднее S документов с p < P_OFF; пустой день S_gov <- последний непустой."""
    m = p < P_OFF
    key = layer[m] * T + day[m]
    n = np.bincount(key, minlength=3 * T)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.bincount(key, S[m], 3 * T) / n).reshape(3, T)
    out[0] = pd.Series(out[0]).ffill().to_numpy()
    return out


def cells() -> list[dict]:
    return [c for c in pm.cells() if c["T"] == cd.BASE_T]


def role(cell: dict, path: str) -> str:
    return "null" if cell["A1" if path == "P1" else "B2"] == 0 else "true"


def replicate(inp: dict, cell: dict, s: int) -> dict:
    col: dict = {}
    _, ds = cd.scenario_series(inp, cell, s, None, collect=col)
    series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, am.K))
    E = cd.primary_exog(cell["T"])
    m = sc.chain_tests(series, Z, exog=E)
    fam = sc.family_decisions(m)
    oser = {k: np.asarray(v, dtype=float) for k, v in t.as_series(off_series(inp["day"], inp["layer"], inp["p"], col["S"], cell["T"])).items()}
    try:
        off = sc.chain_tests(oser, Z, exog=E)
    except ValueError:                 # пустой день blogger или mass: тест не определён и не отвергает
        off = {"P1": False, "P2": False, "P1_p": None, "P2_p": None, "defined": False}
    adds = adds_of(fam, off)
    return {"P1": m["P1"], "P2": m["P2"], "chain": m["chain"], "holm_chain": m["holm_chain"], "p_chain": m["p_chain"], **fam,
            "off_defined": off.get("defined", True), "off_P1": off["P1"], "off_P2": off["P2"], "off_P1_p": off["P1_p"], "off_P2_p": off["P2_p"], "adds": adds}


def adds_of(fam: dict, off: dict) -> list[str]:
    """Как sentiment_chain.offtopic_adds: отвержение на пути с положительным основным тестом (Holm-4)."""
    return [path for path in ("P1", "P2") if fam["holm4_" + path] and off[path]]


def _given(rows: list[dict], cond: str, what: str) -> dict:
    hit = [r for r in rows if r[cond]]
    return {"n": len(hit), "rate": float(np.mean([r[what] for r in hit])) if hit else None}


def summarize(rows: list[dict]) -> dict:
    rates = {k: float(np.mean([r[k] for r in rows])) for k in ("P1", "P2", "chain", "holm_chain", "holm4_P1", "holm4_P2", "off_P1", "off_P2")}
    rates["adds_any"] = float(np.mean([bool(r["adds"]) for r in rows]))
    return {"rates": rates, "off_undefined": int(sum(not r["off_defined"] for r in rows)), "given": {"P1": _given(rows, "P1", "off_P1"), "P2": _given(rows, "P2", "off_P2"),
                                      "holm4_P1": _given(rows, "holm4_P1", "off_P1"), "holm4_P2": _given(rows, "holm4_P2", "off_P2")}}


def guard_mismatches(got: dict, grid: dict) -> list[dict]:
    out = []
    for key, c in got.items():
        for w in GUARDED:
            a_, b_ = c["rates"][w], grid[key]["rates"]["main/HC3"][w]
            if a_ != b_:
                out.append({"cell": key, "what": w, "got": a_, "grid": b_})
    return out


def role_table(cs: dict) -> dict:
    out: dict = {}
    for c in cs.values():
        for path in ("P1", "P2"):
            g = out.setdefault(f"{path}|{role(c, path)}|{c['scenario']}", {"configs": set(), "min": 1.0, "max": 0.0, "above": 0, "cells": 0,
                                                                          "given_n": 0, "given_k": 0, "given_h4_n": 0, "given_h4_k": 0})
            v = c["rates"][f"off_{path}"]
            g["configs"].add(c["config"])
            g["min"], g["max"] = min(g["min"], v), max(g["max"], v)
            g["above"] += int(v > am.SIZE_MAX + 1e-12)
            g["cells"] += 1
            for tag, cond in (("given", path), ("given_h4", f"holm4_{path}")):
                x = c["given"][cond]
                g[f"{tag}_n"] += x["n"]
                g[f"{tag}_k"] += round(x["n"] * (x["rate"] or 0))
    return {k: {**v, "configs": sorted(v["configs"])} for k, v in sorted(out.items())}


def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        inp_t = am.inputs_for_T(inp, cell["T"])
        rows = [replicate(inp_t, cell, s) for s in range(SEED0, SEED0 + reps)]
        res = {**cell, "replications": reps, **summarize(rows), "seconds": round(time.time() - c0, 1)}
        if d is not None:
            am.write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def cmd_run(part: str) -> int:
    import relevance_v0 as rv
    k, n = (int(x) for x in part.split("/"))
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — запуск чистым коммитом")
    run_cells(am.real_inputs(), am.part_of(cells(), k, n), REPS, identity, OUT_DIR)
    sd.verified(f"offtopic part {part}", [])
    return 0


def cmd_merge() -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in cells()}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    bad = guard_mismatches(res, json.loads(pm.GRID_SUMMARY.read_text(encoding="utf-8"))["cells"])
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res), "p_off": P_OFF,
           "guard_mismatches": bad, "roles": role_table(res), "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res,
           "limit": "off-topic S in the scheme: daily mood shared by the three layers plus noise; model error changes only on-topic S"}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"cells": len(res), "guard_mismatches": len(bad)}))
    sd.verified("offtopic merge", [f"расхождений с сеткой: {len(bad)}"] if bad else [])
    return 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    got = run_cells(am.real_inputs(), [c for c in cells() if c["key"] in ("P_L1_base", "P_L1_model_cv", "N0_U_model_check")], reps, rv.run_identity(), None)
    per = {k: v["seconds"] / reps for k, v in got.items()}
    print(json.dumps({"seconds_per_replication": per, "process_hours_total": round(np.mean(list(per.values())) * REPS * len(cells()) / 3600, 2)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Калибровка off-topic")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--part", required=True)
    sub.add_parser("merge")
    a = sub.add_parser("smoke")
    a.add_argument("--reps", type=int, default=20)
    args = p.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args.part)
    if args.cmd == "merge":
        return cmd_merge()
    return cmd_smoke(args.reps)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
