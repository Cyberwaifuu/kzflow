# -*- coding: utf-8 -*-
"""
Мощность цепочки по длине ряда (§11, подготовлено 2026-10-19; не тест - долгий прогон, только по решению;
проверки - tests/test_chain_length_mc.py). Тізбек тестінің қуаты қатар ұзындығына қарай.

  venv\\Scripts\\python tests\\_chain_length_mc.py --smoke       5 повторений на ячейку, оценка времени
  venv\\Scripts\\python tests\\_chain_length_mc.py               1000 повторений (только по решению)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_mc as cm  # noqa: E402

OUT_DIR = cm.OUT_DIR
TS = (274, 335, 365)
BASE_T = cm.T
SHIFT = 273
MAX_T = BASE_T + 273
CONFIGS = ("P", "N1", "N2")
CAL = "calibrated"
SEED0, REPS, SMOKE_REPS = cm.SEED0, cm.REPS, cm.SMOKE_REPS
PER_DOC = ("day", "layer", "p", "keyword_pass")
CHAIN_JSON = OUT_DIR / "chain.json"
CHAIN_SHA = "86e44caf6707c670896bea1f406f257a2d526ee7ae1be4212467c2aeee7dbc3b"   # §11 «Chain grid: results»
PIN_COMMIT = "95f6f91b91c47c0b75549fe8923ead1803cf89ee"                          # коммит прогона сетки цепочки
PINNED = {"gold": ("data/annotation/sample_for_labeling.parquet",
                   "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86"),
          "recall": ("data/annotation/filter_rejected_sample_2026-09-10.parquet",
                     "ae5415578e1cc7ca3ce3d117f0c8de3614af07cdddb447c7e273e4858598de62")}


def extend_inputs(inp: dict, T: int) -> dict:
    """Окно длины T: при T > 274 добавлены документы дней 1...T-274 с днём + 273 (день недели тот же)."""
    if isinstance(T, bool) or not isinstance(T, (int, np.integer)) or not BASE_T <= T <= MAX_T:
        raise ValueError(f"T должно быть целым в {BASE_T}…{MAX_T}: {T!r}")
    if T == BASE_T:
        return inp
    src = (inp["day"] >= 1) & (inp["day"] <= T - BASE_T)
    out = dict(inp)
    for k in PER_DOC:
        add = inp[k][src] + SHIFT if k == "day" else inp[k][src]
        out[k] = np.concatenate([inp[k], add])
    out["info"] = {**inp["info"], "T": int(T), "documents_window": int(len(out["day"])), "added_documents": int(src.sum()),
                   "added_from_days": [1, int(T - BASE_T)], "shift_days": SHIFT}
    return out


def cells() -> list[dict]:
    """36 ячеек: T x (P, N1, N2) x формы; калибровка части A, без бутстрэпа."""
    out = []
    for T in TS:
        for cfg in CONFIGS:
            a1, b2, g, f = cm.CONFIGS[cfg]
            for s in cm.SHAPES:
                out.append({"key": f"{cfg}_{s}_T{T}", "T": T, "config": cfg, "shape": s, "calibration": CAL,
                            "q_factor_rejected": cm.CALIB[CAL], "boot": False, "A1": a1, "B2": b2, "G": g, "F": f})
    return out


def replicate(inp: dict, cell: dict, s: int) -> dict:
    """Как _chain_mc.replicate, но длина ряда - T ячейки и без бутстрэпа."""
    import test_sentiment_estimate as t
    T = cell["T"]
    if int(inp["day"].max()) >= T:
        raise ValueError(f"документы вне окна T = {T}")
    K = t.LAG_RANGE
    w = t.lag_shape(cell["shape"])
    tr = t.dgp_chain(s, T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, cm.RHO, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), cm.M)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, K))
    return {"deconv": t.chain_tests(t.as_series(ds["deconv"]), Z), "plain": t.chain_tests(t.as_series(ds["plain"]), Z)}


def compare_with_chain(results: dict, chain_cells: dict) -> list[dict]:
    """Ячейки T = 274 против chain.json: все доли CHAIN_RATES обоих рядов - точно. Возвращает расхождения."""
    import test_sentiment_estimate as t
    bad = []
    for key, c in results.items():
        if c["T"] != BASE_T:
            continue
        ref = chain_cells.get(f"{c['config']}_{c['shape']}_{CAL}")
        if ref is None:
            bad.append({"cell": key, "series": None, "what": "нет в chain.json"})
            continue
        for v in cm.SERIES:  # сверка
            for k in t.CHAIN_RATES:
                if c["series"][v][k] != ref["series"][v][k]:
                    bad.append({"cell": key, "series": v, "what": k, "got": c["series"][v][k], "chain_json": ref["series"][v][k]})
    n = sum(c["T"] == BASE_T for c in results.values())
    if n != len(CONFIGS) * len(cm.SHAPES):
        bad.append({"cell": None, "series": None, "what": f"ячеек T = {BASE_T}: {n}, нужно {len(CONFIGS) * len(cm.SHAPES)}"})
    return bad


def power_table(results: dict) -> dict:
    """По T (ряд deconv): мощность цепочки, P1, P2 в P по формам; наибольший размер с ячейкой."""
    out = {}
    for T in TS:
        def rate(cfg, sh, k):
            return results[f"{cfg}_{sh}_T{T}"]["series"]["deconv"][k]

        def worst(pairs):
            r, cell = max(((rate(cfg, sh, k), f"{cfg}_{sh}_T{T}") for cfg, k in pairs for sh in cm.SHAPES),
                          key=lambda x: x[0])
            return {"rate": r, "cell": cell}
        out[str(T)] = {"power_P": {k: {sh: rate("P", sh, k) for sh in cm.SHAPES} for k in ("chain", "P1", "P2")},
                       "max_size": {"chain_N1_N2": worst([("N1", "chain"), ("N2", "chain")]),
                                    "P1_N1": worst([("N1", "P1")]), "P2_N2": worst([("N2", "P2")])}}
    return out


@contextlib.contextmanager
def pinned_labels():
    """Файлы меток из git на PIN_COMMIT во временном каталоге; SHA-256 сверяется с PINNED."""
    with tempfile.TemporaryDirectory() as tmp:
        files = {}
        for source, (path, sha) in PINNED.items():
            raw = subprocess.run(["git", "-C", str(PROJECT_ROOT), "cat-file", "blob", f"{PIN_COMMIT}:{path}"],
                                 capture_output=True, check=True).stdout
            if hashlib.sha256(raw).hexdigest() != sha:
                raise RuntimeError(f"метки {source}: SHA-256 файла из git ≠ записанному")
            files[source] = Path(tmp) / Path(path).name
            files[source].write_bytes(raw)
        yield files


def load_chain() -> dict:
    raw = CHAIN_JSON.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHAIN_SHA:
        raise RuntimeError("chain.json: SHA-256 ≠ записанному в §11")
    return json.loads(raw.decode("utf-8"))


def base_inputs(chain: dict) -> dict:
    """Входы _chain_mc с метками из git; сводка входов должна совпасть с chain.json."""
    import relevance_v0 as rv
    with pinned_labels() as files, mock.patch.dict(rv.LABEL_FILES, files):
        inp = cm.inputs()
    ref = chain["inputs"]
    for k in ("documents", "by_layer", "mu", "sigma2", "labelled", "keyword_pass_share"):
        if json.loads(json.dumps(inp["info"][k], default=float)) != ref[k]:
            raise RuntimeError(f"входы ≠ chain.json: {k}")
    return inp


def run(reps: int, out: Path, smoke: bool) -> dict:
    import relevance_v0 as rv
    import test_sentiment_estimate as t
    identity = rv.run_identity()
    t0 = time.time()
    chain = load_chain()
    base = base_inputs(chain)
    std = {c["key"]: c for c in cm.cells()}
    first = []   # первая репликация каждой ячейки T = 274 = _chain_mc.replicate
    for c in (c for c in cells() if c["T"] == BASE_T):
        a, b = replicate(base, c, SEED0), cm.replicate(base, std[f"{c['config']}_{c['shape']}_{CAL}"], SEED0)
        first += [f"{c['key']}/{v}/{k}" for v in cm.SERIES for k in t.CHAIN_RATES if a[v][k] != b[v][k]]
    results, timing, sanity = {}, {}, {}
    for T in TS:
        inp = extend_inputs(base, T)
        if int(inp["day"].min()) != 0 or int(inp["day"].max()) != T - 1 or len(np.unique(inp["day"])) != T:
            raise RuntimeError(f"окно T = {T} с пропусками")
        sanity[str(T)] = {"documents": int(len(inp["day"])), "added_documents": int(len(inp["day"]) - len(base["day"]))}
        for cell in (c for c in cells() if c["T"] == T):
            c0 = time.time()
            rs = [replicate(inp, cell, s) for s in range(SEED0, SEED0 + reps)]
            results[cell["key"]] = {**{k: v for k, v in cell.items() if k != "key"}, "replications": reps,
                                    "series": cm.summarize(rs, cell)}
            timing[cell["key"]] = round(time.time() - c0, 1)
            dv = results[cell["key"]]["series"]["deconv"]
            print(f"{cell['key']}: {timing[cell['key']]} с; deconv chain {dv['chain']:.3f}, P1 {dv['P1']:.3f}, "
                  f"P2 {dv['P2']:.3f}", flush=True)
        sanity[str(T)]["rows_per_regression"] = sorted({results[c["key"]]["series"][v]["n_rows"]
                                                        for c in cells() if c["T"] == T for v in cm.SERIES})
    repro = compare_with_chain(results, chain["cells"]) if not smoke else None
    per_T = {str(T): round(sum(timing[c["key"]] for c in cells() if c["T"] == T) / (12 * reps), 4) for T in TS}
    summary = {"run_identity": identity, "smoke": smoke, "seeds": [SEED0, SEED0 + reps - 1], "Ts": list(TS),
               "shift_days": SHIFT, "labels_from_git": {"commit": PIN_COMMIT, **{s: v[1] for s, v in PINNED.items()}},
               "chain_json_sha256": CHAIN_SHA, "inputs": base["info"],
               "sanity": {"cells": len(results), "replications_per_cell": reps, "by_T": sanity,
                          "nonfinite_series": "0 (chain_tests refuses NaN/inf)"},
               "first_replication_vs_chain_mc": {"cells": 12, "mismatches": first},
               "reproduces_chain_json": ("not checked in smoke (5 replications)" if smoke else {"ok": not repro, "mismatches": repro}),
               "table": power_table(results), "cells": results, "seconds_per_cell": timing,
               "seconds_per_replication_by_T": per_T,
               "projected_seconds_at_1000": round(sum(per_T[str(T)] * 12 * REPS for T in TS), 0),
               "seconds_total": round(time.time() - t0, 1)}
    rv.write_summary(summary, out)
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--smoke", action="store_true", help=f"{SMOKE_REPS} повторений на ячейку и оценка времени")
    args = p.parse_args(argv)
    reps = SMOKE_REPS if args.smoke else REPS
    out = OUT_DIR / ("chain_length_smoke.json" if args.smoke else "chain_length.json")
    s = run(reps, out, args.smoke)
    rep = s["reproduces_chain_json"]
    print(f"сводка: {out}; ячеек {s['sanity']['cells']}, повторений {reps}; с/повторение по T "
          f"{s['seconds_per_replication_by_T']}; прогноз при 1000: {s['projected_seconds_at_1000'] / 3600:.2f} ч; "
          f"первая репликация = _chain_mc: {not s['first_replication_vs_chain_mc']['mismatches']}; "
          f"chain.json: {rep if isinstance(rep, str) else rep['ok']}", flush=True)
    bad = s["first_replication_vs_chain_mc"]["mismatches"] or (not isinstance(rep, str) and not rep["ok"])
    return 1 if bad else 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
