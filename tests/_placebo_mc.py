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
import sentiment_chain as sc  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "placebo"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "placebo_calibration.json"
GRID_SUMMARY = PROJECT_ROOT.parent / "grid_pinned" / "logs" / "estimation_mc" / "chain_dummies.json"
CONFIGS = ("N0", "N1", "N2", "M", "P")
SCENARIOS = ("base", "model_cv", "model_check")
REPS = 1000
SEED0 = cd.SEED0
SIZE_MAX = am.SIZE_MAX
GUARDED = ("P1", "P2", "chain", "holm_chain")


def lead_design(series: dict, y_name: str, lead: str, E: np.ndarray, K: int = sc.LAG_RANGE) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Регрессоры основного теста и опережения 1..K ряда lead на строках t = K..T-K-1."""
    T = len(series["S_mass"])
    if T - 2 * K <= 1 + 4 * K + E.shape[1]:
        raise ValueError(f"T = {T}: строк меньше регрессоров")
    X, names = sc.lagged(series, K)
    X = X[:T - 2 * K]
    leads = [np.asarray(series[lead])[K + j:T - K + j] for j in range(1, K + 1)]
    ex = E[K:T - K]
    return (np.column_stack([X, ex, *leads]), np.asarray(series[y_name])[K:T - K],
            names + [f"exog_{i}" for i in range(E.shape[1])] + [f"lead_{lead}_{j}" for j in range(1, K + 1)])


def lead_tests(series: dict, Z: np.ndarray, E: np.ndarray, K: int = sc.LAG_RANGE, alpha: float = sc.ALPHA) -> dict:
    """Опережения на обоих путях: свой уровень; уровень блока лагов основной регрессии."""
    out: dict = {}
    for path, y_name, lead in (("P1", "S_blog", "S_gov"), ("P2", "S_mass", "S_blog")):
        X, y, names = lead_design(series, y_name, lead, E, K)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        V = sc.cov_ols(X, y - X @ b, "HC3")
        idx = [names.index(f"lead_{lead}_{j}") for j in range(1, K + 1)]
        rej, p, tm = sc._gmax(b, V, idx, Z, alpha)
        Xl, nl = sc.lagged(series, K)
        Xl = np.column_stack([Xl, E[K:]])
        yl = np.asarray(series[y_name])[K:]
        bl = np.linalg.lstsq(Xl, yl, rcond=None)[0]
        Vl = sc.cov_ols(Xl, yl - Xl @ bl, "HC3")
        il = [nl.index(f"{lead}_L{j}") for j in range(1, K + 1)]
        cv = sc.maxt_cv(Vl[np.ix_(il, il)], Z, alpha)
        out.update({f"lead_{path}": rej, f"lead_{path}_p": p, f"lead_{path}_maxt": tm, f"lag_cv_{path}": cv, f"lead_{path}_lagcv": bool(tm > cv)})
    out["n_lead_rows"] = len(y)
    return out


def cells() -> list[dict]:
    return [c for c in cd.cells() if c["group"] == "scenario" and c["scenario"] in SCENARIOS and c["config"] in CONFIGS and c["T"] == cd.BASE_T]


def replicate(inp: dict, cell: dict, s: int) -> dict:
    _, ds = cd.scenario_series(inp, cell, s, None)
    series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, am.K))
    E = cd.primary_exog(cell["T"])
    m = sc.chain_tests(series, Z, exog=E)
    return {"P1": m["P1"], "P2": m["P2"], "chain": m["chain"], "holm_chain": m["holm_chain"], "p_chain": m["p_chain"], **sc.family_decisions(m), **lead_tests(series, Z, E)}


def _given(rows: list[dict], cond: str, lead_of) -> dict:
    hit = [r for r in rows if r[cond]]
    return {"n": len(hit), "rate": float(np.mean([lead_of(r) for r in hit])) if hit else None}


def _path(rows: list[dict], path: str) -> dict:
    hit = [r for r in rows if r[path]]
    lead = np.array([r["lead_" + path] for r in hit])
    return {"n": len(hit), "rate": float(lead.mean()) if hit else None}


def summarize(rows: list[dict]) -> dict:
    keys = ("P1", "P2", "chain", "holm_chain", "holm4_chain", "lead_P1", "lead_P2", "lead_P1_lagcv", "lead_P2_lagcv")
    rates = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    rates["lead_any"] = float(np.mean([r["lead_P1"] or r["lead_P2"] for r in rows]))
    rates["lead_any_lagcv"] = float(np.mean([r["lead_P1_lagcv"] or r["lead_P2_lagcv"] for r in rows]))
    anyl = lambda r: r["lead_P1"] or r["lead_P2"]  # noqa: E731
    return {"rates": rates, "n_lead_rows": rows[0]["n_lead_rows"],
            "downgrade": {"P1": _path(rows, "P1"), "P2": _path(rows, "P2"), "chain": _given(rows, "chain", anyl), "holm4_chain": _given(rows, "holm4_chain", anyl)}}


def guard_mismatches(got: dict, grid: dict) -> list[dict]:
    """Решения основного теста = сводке сетки, ряд main, HC3."""
    out = []
    for key, c in got.items():
        for w in GUARDED:
            a, b = c["rates"][w], grid[key]["rates"]["main/HC3"][w]
            if a != b:
                out.append({"cell": key, "what": w, "got": a, "grid": b})
    return out


def table(cs: dict) -> dict:
    """По сценарию и конфигурации: диапазон по формам и число ячеек выше SIZE_MAX."""
    out: dict = {}
    for c in cs.values():
        g = out.setdefault(f"{c['scenario']}|{c['config']}", {})
        for k, v in c["rates"].items():
            cur = g.setdefault(k, {"min": v, "max": v, "above": 0, "cells": 0})
            cur["min"], cur["max"] = min(cur["min"], v), max(cur["max"], v)
            cur["above"] += int(v > SIZE_MAX + 1e-12)
            cur["cells"] += 1
    return out


def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        inp_t = am.inputs_for_T(inp, cell["T"])
        rows = [replicate(inp_t, cell, s) for s in range(SEED0, SEED0 + reps)]
        res = {**cell, **summarize(rows), "seconds": round(time.time() - c0, 1)}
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
    sd.verified(f"placebo part {part}", [])
    return 0


def cmd_merge() -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in cells()}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    grid = json.loads(GRID_SUMMARY.read_text(encoding="utf-8"))["cells"]
    bad = guard_mismatches(res, grid)
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res),
           "rows_per_regression": sorted({c["n_lead_rows"] for c in res.values()}), "guard_mismatches": bad, "table": table(res),
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"cells": len(res), "guard_mismatches": len(bad)}))
    sd.verified("placebo merge", [f"расхождений с сеткой: {len(bad)}"] if bad else [])
    return 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    got = run_cells(am.real_inputs(), [c for c in cells() if c["key"] in ("P_L1_base", "P_L1_model_cv", "N0_U_model_check")], reps, rv.run_identity(), None)
    per = {k: v["seconds"] / reps for k, v in got.items()}
    print(json.dumps({"seconds_per_replication": per, "process_hours_total": round(np.mean(list(per.values())) * REPS * len(cells()) / 3600, 2)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Калибровка плацебо опережений")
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
