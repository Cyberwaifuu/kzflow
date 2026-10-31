# -*- coding: utf-8 -*-
"""
Сетка цепочки на p релевантности v1 и добавленные ячейки калибровки (решение 2026-10-29, запись
WAVE2_DECISIONS 3053893; не тест - долгий прогон; проверки - tests/test_chain_v1_mc.py).
Тізбек торы: релеванттылық v1 p және калибрлеу ұяшықтары.
  venv\\Scripts\\python tests\\_chain_v1_mc.py --set recorded --smoke     5 повторений на ячейку, без стража
  venv\\Scripts\\python tests\\_chain_v1_mc.py --set recorded             1000 повторений, со стражем
  venv\\Scripts\\python tests\\_chain_v1_mc.py --set added [--smoke]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_mc as cm  # noqa: E402
import parquet_io as pio  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc"
V1_SCORED = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
V1_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"   # запись 2026-10-23
V1_KEY = b"relevance_v1"
SEED0, REPS, SMOKE_REPS = cm.SEED0, cm.REPS, cm.SMOKE_REPS
SIZE_MAX = 0.075                                                                 # R7
ALPHA = {"government": -0.0691, "blogger": -0.2978, "mass": 0.3297}              # 6649ac8
BETA = {"lo": {"government": 0.847, "blogger": 0.874, "mass": 0.967},            # запись E, c2c1bfe: 95 % ДИ наклона
        "hi": {"government": 1.578, "blogger": 1.266, "mass": 1.320}}
ADDED_CONFIGS = ("N0", "N2", "N2f", "N2f6")                                      # нулевые ячейки пути 2 (4d7f650)
# сценарий: (вход оценщика, истина q) - запись 3053893, п. 3
SCENARIOS = {"a_shift": ("raw", "shift"), "b_lo": ("raw", "slope_lo"), "b_hi": ("raw", "slope_hi"),
             "c_alpha": ("alpha", "raw"), "d_alpha": ("alpha", "alpha")}
GUARD_CELLS = ("N2_L1_calibrated", "N2_L1_v0_pattern")


def recorded_cells() -> list[dict]:
    """76 записанных ячеек - без изменений."""
    return cm.cells()


def added_cells() -> list[dict]:
    """80 ячеек: конфигурации ADDED_CONFIGS x формы x сценарии, без бутстрэпа."""
    out = []
    for sc in SCENARIOS:
        for cfg in ADDED_CONFIGS:
            a1, b2, g, f = cm.CONFIGS[cfg]
            for s in cm.SHAPES:
                out.append({"key": f"{cfg}_{s}_{sc}", "part": "added", "config": cfg, "shape": s, "scenario": sc,
                            "boot": False, "A1": a1, "B2": b2, "G": g, "F": f})
    return out


def layer_values(inp: dict, values: dict) -> np.ndarray:
    import test_sentiment_estimate as t
    return np.array([values[lay] for lay in t.LAYER_ORDER])[inp["layer"]]


def scenario_pq(inp: dict, scenario: str) -> tuple[np.ndarray, np.ndarray]:
    """(p оценщика, истина q) сценария; p′ - sentiment_series.alpha_map (формула производственного варианта α)."""
    import sentiment_series as sr
    if scenario not in SCENARIOS:
        raise ValueError(f"неизвестный сценарий {scenario!r}")
    p = np.asarray(inp["p"], dtype=float)
    z = np.log(p / (1.0 - p))
    alpha = layer_values(inp, ALPHA)
    p_alpha = sr.alpha_map(p, alpha)
    forms = {"raw": p, "alpha": p_alpha, "shift": p_alpha,
             "slope_lo": 1.0 / (1.0 + np.exp(-(layer_values(inp, BETA["lo"]) * z))),
             "slope_hi": 1.0 / (1.0 + np.exp(-(layer_values(inp, BETA["hi"]) * z)))}
    est, truth = SCENARIOS[scenario]
    return forms[est], forms[truth]


def replicate_pq(inp: dict, cell: dict, s: int, p_est: np.ndarray, q: np.ndarray) -> dict:
    """_chain_mc.replicate с заданными p оценщика и истиной q (остальное - те же вызовы в том же порядке)."""
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    w = t.lag_shape(cell["shape"])
    tr = t.dgp_chain(s, cm.T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(cm.T, cm.RHO, np.random.default_rng([s, 5]))
    ds = t.doc_series_mood(inp["day"], inp["layer"], p_est, q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), cm.M)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, K))
    return {"deconv": t.chain_tests(t.as_series(ds["deconv"]), Z, B=cm.B_BOOT if cell["boot"] else 0,
                                    boot_rng=np.random.default_rng([s, 4])),
            "plain": t.chain_tests(t.as_series(ds["plain"]), Z)}


def replicate(inp: dict, cell: dict, s: int) -> dict:
    """Добавленная ячейка: p и q её сценария."""
    p_est, q = scenario_pq(inp, cell["scenario"])
    return replicate_pq(inp, cell, s, p_est, q)


def attach_p(base: dict, v0_ids, v1_ids, v1_p) -> dict:
    v0_ids, v1_ids = pd.Index(v0_ids), pd.Index(v1_ids)
    if len(v0_ids) != len(base["p"]) or not v0_ids.is_unique or not v1_ids.is_unique:
        raise ValueError("doc_id: длина ≠ числу документов или дубликаты")
    if len(v1_ids) != len(v0_ids) or not v1_ids.isin(v0_ids).all():
        raise ValueError("doc_id v1 ≠ doc_id v0")
    p = pd.Series(v1_p, index=v1_ids).reindex(v0_ids).to_numpy(float)
    if not (np.isfinite(p).all() and (p > 0).all() and (p < 1).all()):
        raise ValueError("p v1 пустой или вне (0, 1)")
    return {**base, "p": p}


def v1_inputs(base: dict) -> dict:
    """p_on_topic v1 к входам записанной сетки; файл сверяется с записанным SHA-256 и ключом relevance_v1."""
    import _correction_mc as corr
    sha = hashlib.sha256(V1_SCORED.read_bytes()).hexdigest()
    if sha != V1_SHA:
        raise RuntimeError(f"{V1_SCORED.name}: SHA-256 {sha[:12]}… ≠ записанному {V1_SHA[:12]}…")
    meta = pio.read_schema(V1_SCORED).metadata or {}
    if V1_KEY not in meta or any(k.startswith(b"relevance") and k != V1_KEY for k in meta):
        raise RuntimeError(f"{V1_SCORED.name}: нет ключа {V1_KEY.decode()} или есть другой ключ релевантности")
    v0_ids = pio.read_parquet(corr.SCORED, columns=["doc_id"])["doc_id"].to_numpy()
    v1 = pio.read_parquet(V1_SCORED, columns=["doc_id", "p_on_topic"])
    inp = attach_p(base, v0_ids, v1["doc_id"].to_numpy(), v1["p_on_topic"].to_numpy())
    import test_sentiment_estimate as t
    by_layer = {lay: {"mean": round(float(inp["p"][inp["layer"] == i].mean()), 4),
                      "min": float(inp["p"][inp["layer"] == i].min()), "max": float(inp["p"][inp["layer"] == i].max())}
                for i, lay in enumerate(t.LAYER_ORDER)}
    inp["info"] = {**base["info"], "p_source": {"file": V1_SCORED.name, "sha256": sha, "key": V1_KEY.decode(),
                                                "same_order_as_v0": bool((v0_ids == v1["doc_id"].to_numpy()).all()),
                                                "nulls": int(v1["p_on_topic"].isna().sum()), "p_by_layer": by_layer}}
    return inp


def guard_mismatches(got: dict, ref: dict) -> list[dict]:
    """Расхождения долей CHAIN_RATES обоих рядов с chain.json: ячейка, ряд, показатель (или нет ячейки)."""
    import test_sentiment_estimate as t
    out = []
    for key, c in got.items():
        if key not in ref:
            out.append({"cell": key, "missing": "chain.json"})
            continue
        out += [{"cell": key, "series": v, "what": k} for v in cm.SERIES for k in t.CHAIN_RATES
                if c["series"][v][k] != ref[key]["series"][v][k]]
    return out


def worst(items: list[dict]) -> dict | None:
    return max(items, key=lambda x: (x["rate"], x["cell"])) if items else None


def p2_null_max(cells: dict) -> dict | None:
    """Наибольший P2 ряда deconv по нулевым ячейкам пути 2 (N0, N2, N2f, N2f6) - как в 4d7f650."""
    return worst([{"rate": c["series"]["deconv"]["P2"], "cell": k} for k, c in cells.items()
                  if c["config"] in ADDED_CONFIGS])


def scenario_sizes(results: dict) -> dict:
    """По сценарию: P2 во всех ячейках <= SIZE_MAX (R7) - держит размер; максимумы P2, цепочки и P1 в N0."""
    out = {}
    for sc in SCENARIOS:
        cs = {k: c for k, c in results.items() if c["scenario"] == sc}
        p2 = [{"rate": c["series"]["deconv"]["P2"], "cell": k} for k, c in cs.items()]
        fails = [x for x in p2 if x["rate"] > SIZE_MAX + 1e-12]
        out[sc] = {"cells": len(cs), "holds_size": bool(cs) and not fails, "P2_max": worst(p2), "P2_failures": fails,
                   "chain_max": worst([{"rate": c["series"]["deconv"]["chain"], "cell": k} for k, c in cs.items()]),
                   "P1_N0_max": worst([{"rate": c["series"]["deconv"]["P1"], "cell": k} for k, c in cs.items()
                                       if c["config"] == "N0"])}
    return out


def run_cells(inp: dict, cells: list[dict], reps: int, rep_fn) -> tuple[dict, dict]:
    results, timing = {}, {}
    for cell in cells:
        c0 = time.time()
        rs = [rep_fn(inp, cell, s) for s in range(SEED0, SEED0 + reps)]
        results[cell["key"]] = {**{k: v for k, v in cell.items() if k != "key"}, "replications": reps,
                                "series": cm.summarize(rs, cell)}
        timing[cell["key"]] = round(time.time() - c0, 1)
        dv = results[cell["key"]]["series"]["deconv"]
        print(f"{cell['key']}: {timing[cell['key']]} с; deconv chain {dv['chain']:.3f}, P1 {dv['P1']:.3f}, "
              f"P2 {dv['P2']:.3f}, D {dv['D']:.3f}", flush=True)
    return results, timing


def run(which: str, reps: int, out: Path, smoke: bool) -> tuple[dict, int]:
    import _chain_length_mc as clm
    import relevance_v0 as rv
    import test_sentiment_estimate as t
    identity = rv.run_identity()
    t0 = time.time()
    chain = clm.load_chain()
    base = clm.base_inputs(chain)
    head = {"run_identity": identity, "smoke": smoke, "set": which, "seeds": [SEED0, SEED0 + reps - 1],
            "replications_per_cell": reps, "labels_from_git": {"commit": clm.PIN_COMMIT, **{s: v[1] for s, v in clm.PINNED.items()}},
            "chain_json_sha256": clm.CHAIN_SHA}
    guard = "not run (smoke or added set)"
    if which == "recorded" and not smoke:
        std = {c["key"]: c for c in cm.cells()}
        got, _ = run_cells(base, [{**std[k], "key": k} for k in GUARD_CELLS], REPS, cm.replicate)
        bad = guard_mismatches(got, chain["cells"])
        guard = {"cells": list(GUARD_CELLS), "p": "v0", "replications": REPS, "ok": not bad, "mismatches": bad}
        if bad:
            rv.write_summary({**head, "guard": guard, "seconds_total": round(time.time() - t0, 1)}, out)
            print(f"страж: доли ≠ chain.json: {bad[:5]} — прогон остановлен", flush=True)
            return {"guard": guard}, 1
    inp = v1_inputs(base)
    if which == "recorded":
        cells, rep_fn = recorded_cells(), cm.replicate
    else:
        cells, rep_fn = added_cells(), replicate
    results, timing = run_cells(inp, cells, reps, rep_fn)
    sanity = {"cells": len(results), "series_cells": len(results) * len(cm.SERIES), "replications_per_cell": reps,
              "documents": int(len(inp["p"])), "rows_per_regression": sorted({c["series"][v]["n_rows"]
                                                                              for c in results.values() for v in cm.SERIES}),
              "nonfinite_series": "0 (chain_tests refuses NaN/inf)"}
    if which == "recorded":
        decision = {"rule_deconv": t.chain_rule(cm.rule_inputs(results)), "P2_null_max_v1": p2_null_max(results),
                    "P2_null_max_v0_chain_json": p2_null_max(chain["cells"])}
    else:
        means = {}
        for sc in SCENARIOS:
            pe, q = scenario_pq(inp, sc)
            means[sc] = {lay: {"p_est": round(float(pe[inp["layer"] == i].mean()), 4),
                               "q": round(float(q[inp["layer"] == i].mean()), 4)} for i, lay in enumerate(t.LAYER_ORDER)}
        decision = {"scenario_sizes": scenario_sizes(results), "size_max": SIZE_MAX}
        sanity["mean_p_est_and_q_by_layer"] = means
    summary = {**head, "guard": guard, "inputs": inp["info"], "sanity": sanity, **decision, "cells": results,
               "seconds_per_cell": timing,
               "seconds_per_replication": round(sum(timing.values()) / (len(cells) * reps), 4),
               "projected_seconds_at_1000": round(sum(timing.values()) / reps * REPS, 0),
               "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary, 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--set", required=True, choices=("recorded", "added"), help="записанные ячейки на p v1 или добавленные")
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_REPS} повторений на ячейку и оценка времени")
    args = p.parse_args(argv)
    reps = SMOKE_REPS if args.smoke else REPS
    name = "chain_v1" if args.set == "recorded" else "chain_v1_added"
    out = OUT_DIR / (f"{name}_smoke.json" if args.smoke else f"{name}.json")
    s, code = run(args.set, reps, out, args.smoke)
    if code == 0:
        print(f"сводка: {out}; ячеек {s['sanity']['cells']}, повторений {reps}; с/повторение {s['seconds_per_replication']}; "
              f"прогноз при 1000: {s['projected_seconds_at_1000'] / 3600:.2f} ч; страж: "
              f"{s['guard'] if isinstance(s['guard'], str) else s['guard']['ok']}", flush=True)
    return code


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
