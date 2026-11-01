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
import _chain_mc as cm  # noqa: E402
import _chain_subset_mc as cs  # noqa: E402
import _chain_v1_mc as cv1  # noqa: E402
import parquet_io as pio  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "subset_dummies"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "chain_subset_dummies.json"
REPS = cm.REPS
SEED0 = cm.SEED0
SIZE_MAX = cs.SIZE_MAX
GUARD_CELL = "N2_L1_calibrated"
GUARDED = ("P1", "P2", "D", "chain", "holm_chain", "holm_direct")
RATES = (*GUARDED, "holm4_chain", "holm4_P1", "holm4_P2", "holm4_direct")


def replicate(inp: dict, cell: dict, s: int, *, dummies: bool = True) -> dict:
    """_chain_subset_mc.replicate, ряд деконволюции; те же вызовы в том же порядке; с дамми основного теста."""
    K = t.LAG_RANGE
    w = t.lag_shape(cell["shape"])
    tr = t.dgp_chain(s, cm.T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(cm.T, cm.RHO, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), cm.M)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, K))
    exog = cd.primary_exog(cm.T) if dummies else None
    res = sc.chain_tests(t.as_series(cs.carry_gov(cs.deconv_defined(ds))), Z, exog=exog)
    return {**res, **sc.family_decisions(res)} if dummies else res


def all_cells() -> list[dict]:
    return [{**c, "base_key": c["key"], "subset": name, "key": f"{name.replace(':', '_')}__{c['key']}"} for name in cs.SUBSETS for c in cs.cells()]


def size_of(results: dict) -> dict:
    """Записанное правило: P2 <= SIZE_MAX во всех ячейках подмножества."""
    p2 = [{"rate": c["rates"]["P2"], "cell": k} for k, c in results.items()]
    fails = [x for x in p2 if x["rate"] > SIZE_MAX + 1e-12]
    return {"specification": "with dummies", "cells": len(results), "holds_size": bool(results) and not fails, "P2_max": cv1.worst(p2),
            "P2_mean": round(float(np.mean([x["rate"] for x in p2])), 4) if p2 else None, "P2_failures": fails,
            "chain_max": cv1.worst([{"rate": c["rates"]["chain"], "cell": k} for k, c in results.items()])}


def guard_mismatches(rates: dict, recorded: dict, key: str) -> list[dict]:
    out = []
    for w in GUARDED:
        a_, b_ = rates[w], recorded["cells"][key]["series"]["deconv"][w]
        if a_ != b_:
            out.append({"what": w, "got": a_, "recorded": b_})
    return out


def subset_inputs() -> dict:
    import _chain_length_mc as clm
    import _correction_mc as corr
    import sentiment_series as sr
    inp = cv1.v1_inputs(clm.base_inputs(clm.load_chain()))
    ids = pio.read_parquet(corr.SCORED, columns=["doc_id"])["doc_id"].to_numpy()
    v5 = pio.read_parquet(sr.V5_PATH, columns=list(cs.V5_COLS))
    flags = pio.read_parquet(sr.COORDINATED, columns=["doc_id", "coordinated"])
    masks = cs.grid_masks(v5, flags, ids)
    return {name: cs.subset_inputs(inp, masks[name]) for name in cs.SUBSETS}


def _rates(rows: list[dict], keys: tuple) -> dict:
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}


def run_cells(subs: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        rows = [replicate(subs[cell["subset"]], cell, s) for s in range(SEED0, SEED0 + reps)]
        res = {"subset": cell["subset"], "base_key": cell["base_key"], "replications": reps, "rates": _rates(rows, RATES), "n_rows": rows[0]["n_rows"], "seconds": round(time.time() - c0, 1)}
        if d is not None:
            am.write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def guard_cells() -> list[dict]:
    """Без дамми, по одной ячейке на подмножество; отдельные ключи."""
    return [{**c, "key": "guard__" + c["key"]} for c in all_cells() if c["base_key"] == GUARD_CELL]


def run_guard(subs: dict, todo: list[dict], reps: int, identity: dict, d: Path) -> None:
    for cell in todo:
        if am.read_part(d, cell, identity, reps) is not None:
            continue
        rows = [replicate(subs[cell["subset"]], cell, s, dummies=False) for s in range(SEED0, SEED0 + reps)]
        am.write_part(d, cell, {"subset": cell["subset"], "rates": _rates(rows, GUARDED)}, identity, reps)


def cmd_run(part: str) -> int:
    import relevance_v0 as rv
    k, n = (int(x) for x in part.split("/"))
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — запуск чистым коммитом")
    subs = subset_inputs()
    for name in cs.SUBSETS:
        cs.check_testable(subs[name])
    run_guard(subs, am.part_of(guard_cells(), k, n), REPS, identity, OUT_DIR)
    run_cells(subs, am.part_of(all_cells(), k, n), REPS, identity, OUT_DIR)
    sd.verified(f"subset dummies part {part}", [])
    return 0


def cmd_merge() -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in all_cells()}
    gua = {c["subset"]: am.read_part(OUT_DIR, c, identity, REPS) for c in guard_cells()}
    miss = [k for k, v in {**res, **gua}.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    guard = {}
    for name in cs.SUBSETS:
        rec = json.loads((cs.OUT_DIR / f"chain_subset_{name.replace(':', '_')}.json").read_text(encoding="utf-8"))
        guard[name] = guard_mismatches(gua[name]["rates"], rec, GUARD_CELL)
    status = {name: size_of({c["base_key"]: c for c in res.values() if c["subset"] == name}) for name in cs.SUBSETS}
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res), "rule": "P2 at most 0.075 in all 32 cells",
           "not_run": cs.NOT_RUN, "not_measured": "size under model error", "rows_per_regression": sorted({c["n_rows"] for c in res.values()}), "guard_mismatches": guard, "status": status,
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"holds_size": {k: v["holds_size"] for k, v in status.items()}, "guard_mismatches": sum(len(v) for v in guard.values())}))
    bad = [f"{k}: {len(v)} расхождений со записанной сводкой" for k, v in guard.items() if v]
    sd.verified("subset dummies merge", bad)
    return 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    subs = subset_inputs()
    picks = [c for c in all_cells() if c["base_key"] == GUARD_CELL]
    got = run_cells(subs, picks, reps, rv.run_identity(), None)
    per = {k: v["seconds"] / reps for k, v in got.items()}
    print(json.dumps({"seconds_per_replication": per, "process_hours_total": round(np.sum(list(per.values())) * 32 * REPS / 3600 * 7 / 6, 2)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Нулевые ячейки подмножеств с дамми")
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
