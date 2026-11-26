# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "scripts", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as dc  # noqa: E402
import _chain_mc as cm  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = Path.home() / "Projects" / "diss" / "explore_outputs" / "power_real"
GRID = Path.home() / "Projects" / "diss" / "grid_pinned" / "logs" / "estimation_mc" / "chain_dummies.json"
GRID_SHA = "fd37df37dae783599dc1c5fc25c2e21700ecba4eddffabaa14cbb319f8a0eb05"
POOLS_JSON_SHA = "0afb9815e6e514eeaf60af3effcfd4963bdd72d3d983ab78d056b50e6e8f3974"
GUARD_CELLS = ("N0_L1_base", "P_L1_base")
GUARD_RATES = ("P1", "P2", "D", "chain", "holm_chain")
GUARD_BLOCK = "main/HC3"
BRANCH = "explore/2026-11"

# The constants of t.dgp_chain / am.dgp_ar (fa6b223): latent persistence and innovation SDs.
OLD = {"phi_gov": 0.6, "phi_blog": 0.3, "sd_eta": 0.20, "sd_nu": 0.18, "sd_eps": 0.15}


# 1. DGP with its constants as inputs
def dgp(seed: int, T: int, w_p1: np.ndarray, w_fb: np.ndarray, w_gov: np.ndarray, w_blog: np.ndarray,
        rho: float, par: dict | None = None) -> pd.DataFrame:
    """
    t.dgp_chain (ρ = 0) and am.dgp_ar (ρ ≠ 0) with par in place of their constants: the same draws in the same
    order, the same clipping and burn-in. AR(1) with stationary SD acts on ν and u, as in am.dgp_ar.
    """
    p = {**OLD, **(par or {})}
    rng = np.random.default_rng(seed)
    n = T + t.BURN
    if rho == 0:
        eta, nu, eps = rng.normal(0, p["sd_eta"], n), rng.normal(0, p["sd_nu"], n), rng.normal(0, p["sd_eps"], n)
        u_all = eps
    else:
        eta = rng.normal(0, p["sd_eta"], n)
        nu, u_all = am.ar_errors(n, p["sd_nu"], rho, rng), am.ar_errors(n, p["sd_eps"], rho, rng)
    gov, blog, mass = np.zeros(n), np.zeros(n), np.zeros(n)
    K = len(w_gov)

    def lag(a, i, k):
        return a[i - k] if i >= k else 0.0

    for i in range(n):
        gov[i] = np.clip(p["phi_gov"] * lag(gov, i, 1) + eta[i], -1, 1)
        into = sum(w_p1[k - 1] * lag(gov, i, k) + w_fb[k - 1] * lag(mass, i, k) for k in range(1, K + 1))
        blog[i] = np.clip(p["phi_blog"] * lag(blog, i, 1) + into + nu[i], -1, 1)
        eff = sum(w_gov[k - 1] * lag(gov, i, k) + w_blog[k - 1] * lag(blog, i, k) for k in range(1, K + 1))
        mass[i] = np.clip(0.05 + eff + u_all[i], -1, 1)
    return pd.DataFrame({"S_gov": gov[t.BURN:], "S_blog": blog[t.BURN:], "S_mass": mass[t.BURN:]})


def cell_rho(cell: dict) -> float:
    """ρ of a cell: explicit «rho», else the grid's scenario value."""
    return float(cell["rho"]) if "rho" in cell else am.AR_RHOS.get(cell["scenario"], 0.0)


def cell_mode(cell: dict) -> str | None:
    """Model-error scenario of a cell: explicit «mode», else the grid's scenario when it is one."""
    if "mode" in cell:
        return cell["mode"]
    return cell["scenario"] if cell["scenario"] in dc.MODES else None


def scenario_series(inp: dict, cell: dict, s: int, wk: np.ndarray | None) -> tuple[dict, dict]:
    """dc.scenario_series with the DGP above; model error and AR may be combined (keys «mode» and «rho»)."""
    sc, T = cell["scenario"], cell["T"]
    if cell.get("mapping", "A") == "W":
        inp = {**inp, "mu": dc.MAP_W_MU, "neutral": dc.MAP_W_NEUTRAL}
    w = t.lag_shape(cell["shape"])
    tr = dgp(s, T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w,
             cell_rho(cell), cell.get("par"))
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, cm.RHO, np.random.default_rng([s, 5]))
    kw: dict = {}
    mode = cell_mode(cell)
    if sc in am.GOV_M:
        kw["sigma_mult"] = np.array([am.GOV_M[sc], 1.0, 1.0])
    elif sc == "weekday":
        kw["weekday"] = wk
    elif sc == "channel":
        kw["offset"] = am.channel_offsets(inp, np.random.default_rng([s, 7]))
        kw["channel_variants"] = True
    if mode is not None:
        kw["mode"] = dc.MODES[mode]
        kw["model_rng"] = np.random.default_rng([s, 8])
        kw["rank_rng"] = np.random.default_rng([s, 9])
    ds = dc.doc_series(inp, signal, mood, np.random.default_rng([s, 2]), **kw)
    return inp, ds


def replicate(inp: dict, cell: dict, s: int, wk: np.ndarray | None, bk: dict) -> dict:
    """dc.replicate (dummies = True) with scenario_series above."""
    sc, T = cell["scenario"], cell["T"]
    inp2, ds = scenario_series(inp, cell, s, wk)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, am.K))
    exog = dc.primary_exog(T)
    out = {name: am.inference(t.as_series(arr), Z, bk, exog=exog) for name, arr in ds.items()}
    if sc == "base" and T == dc.BASE_T and "floor_mask" in inp2 and cell.get("group") == "scenario":
        out["floor"] = am.inference(t.as_series(am.apply_floor(ds["main"], inp2["floor_mask"])), Z, bk, exog=exog)
    return out


def prepared_inputs() -> tuple[dict, np.ndarray]:
    """Grid inputs as dc.run_cells prepares them (pools, weekday shift, floor mask)."""
    inp = am.real_inputs()
    wk = am.weekday_shift(inp)
    return {**inp, "floor_mask": am.gap_matrix(inp) < am.GAP_FLOOR}, wk


def run_cell(inp: dict, wk: np.ndarray, cell: dict, reps: int, seed0: int = dc.SEED0) -> dict:
    inp_t = am.inputs_for_T(inp, cell["T"])
    bk = am.bank(cell["T"] - am.K)
    c0 = time.time()
    rs = [replicate(inp_t, cell, s, wk, bk) for s in range(seed0, seed0 + reps)]
    return {**dc.summarize(rs, cell), "seconds": round(time.time() - c0, 1)}


# 3. Reproduction guard (addition 4)
def mc_tolerance(p: float, reps: int) -> float:
    """2.58 Monte Carlo SE of a rejection rate at R = reps; a floor of one replication for p ∈ {0, 1}."""
    return max(2.58 * math.sqrt(p * (1 - p) / reps), 1.0 / reps)


def guard_compare(got: dict, ref: dict, reps: int, ref_reps: int) -> list[dict]:
    """Per guard rate: stored, reproduced, |Δ|, tolerance; exact only when reps equal the stored reps."""
    rows = []
    for key in GUARD_CELLS:
        r_ref = ref[key]["rates"][GUARD_BLOCK]
        r_got = got[key]["rates"][GUARD_BLOCK]
        for name in GUARD_RATES:
            a, b = float(r_ref[name]), float(r_got[name])
            tol = mc_tolerance(a, reps) + (mc_tolerance(a, ref_reps) if reps != ref_reps else 0.0)
            rows.append({"cell": key, "rate": name, "stored": a, "reproduced": b, "abs_diff": abs(a - b),
                         "tolerance": tol, "ok": abs(a - b) <= tol, "exact": a == b})
    return rows


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity() -> dict:
    def git(*a):
        return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", "explore", "tests", "scripts")
    return {"branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"),
            "explore_tests_scripts_clean": dirty == ""}


def load_grid() -> dict:
    got = sha256(GRID)
    if got != GRID_SHA:
        raise SystemExit(f"chain_dummies.json SHA-256 {got} ≠ record {GRID_SHA}")
    return json.loads(GRID.read_text(encoding="utf-8"))


def check_pools() -> str:
    pj = ROOT / "logs" / "estimation_mc" / "amend" / "pools.json"
    if sha256(pj) != POOLS_JSON_SHA:
        raise SystemExit("pools.json SHA-256 ≠ record (map row 27)")
    return sha256(am.POOLS)


def cmd_guard(reps: int) -> int:
    grid = load_grid()
    pools_npz = check_pools()
    ref_reps = int(grid["replications_per_cell"])
    inp, wk = prepared_inputs()
    got = {}
    for key in GUARD_CELLS:
        cell = {k: v for k, v in grid["cells"][key].items() if k in ("group", "scenario", "config", "shape", "T",
                                                                      "A1", "B2", "G", "F", "mapping")}
        cell["key"] = key
        got[key] = run_cell(inp, wk, cell, reps)
        print(f"{key}: {got[key]['seconds']} s", flush=True)
    rows = guard_compare(got, grid["cells"], reps, ref_reps)
    ok = all(r["ok"] for r in rows)
    out = {"label": "post hoc; simulation only; reproduction guard of item 1.1", "identity": identity(),
           "inputs": {"chain_dummies.json": GRID_SHA, "pools.json": POOLS_JSON_SHA, "pools.npz": pools_npz},
           "reps": reps, "stored_reps": ref_reps, "seeds": [dc.SEED0, dc.SEED0 + reps - 1], "old_constants": OLD,
           "rows": rows, "all_ok": ok, "seconds": {k: got[k]["seconds"] for k in got}}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"guard_reps{reps}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; outputs are never overwritten")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r['cell']:12s} {r['rate']:10s} stored {r['stored']:.3f} got {r['reproduced']:.3f} "
              f"|Δ| {r['abs_diff']:.3f} tol {r['tolerance']:.3f} {'OK' if r['ok'] else 'FAIL'}")
    print(f"guard {'OK' if ok else 'FAIL'}; {path} sha256 {sha256(path)}")
    return 0 if ok else 1


def cmd_time(reps: int) -> int:
    """Seconds per replication: a model-error x AR cell at T = 274 and T = 396 (the most expensive kinds)."""
    inp, wk = prepared_inputs()
    res = {}
    for T in (274, 396):
        cell = {"key": f"time_T{T}", "group": "bracket", "scenario": "model_cv", "mode": "model_cv", "rho": 0.5,
                "config": "P", "shape": "L1", "T": T, "A1": 0.35, "B2": 0.20, "G": 0.25, "F": 0.0, "mapping": "A"}
        r = run_cell(inp, wk, cell, reps)
        res[T] = r["seconds"] / reps
        print(f"T = {T}: {r['seconds']} s for {reps} replications, {res[T]:.3f} s per replication", flush=True)
    print(json.dumps({"seconds_per_rep": res}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("guard", "time"))
    ap.add_argument("--reps", type=int, default=1000)
    a = ap.parse_args(argv)
    if identity()["branch"] != BRANCH:
        raise SystemExit(f"branch is not {BRANCH}")
    return cmd_guard(a.reps) if a.cmd == "guard" else cmd_time(a.reps)


if __name__ == "__main__":
    sys.exit(main())
