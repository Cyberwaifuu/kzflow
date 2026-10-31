# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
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

import _chain_mc as cm  # noqa: E402
import _chain_v1_mc as cv1  # noqa: E402
import sentiment_series as sr  # noqa: E402
import parquet_io as pio  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc"
CHAIN_V1 = OUT_DIR / "chain_v1.json"
CHAIN_V1_SHA = "2195104325ffd46f7d464ee1d20c1a172792d564657e521bbc265e83647cf6ac"   # 40dd993
SUBSETS = ("ru_only", "gov_three_bodies", "no_coordinated", "no_charity", "host:blogger", "host:news")
NOT_RUN = {"host:government": "S_mass empty on 256 of 274 days: the chain test is not defined"}
SIZE_MAX = cv1.SIZE_MAX
LAYERS_NO_CARRY = ("blogger", "mass")
DOC_ARRAYS = ("day", "layer", "p", "keyword_pass")
V5_COLS = ("doc_id", "actor_type", "language", "channel_or_portal", "source", "text")


def cells() -> list[dict]:
    """32 записанные нулевые ячейки пути 2 (обе калибровки), без CBB."""
    return [{**c, "boot": False} for c in cm.cells() if c["B2"] == 0 and c["config"] in cv1.ADDED_CONFIGS]


def carry_gov(arr: np.ndarray) -> np.ndarray:
    """Массив 3 x T: S_gov - пустой период <- последний непустой (как carry_forward рядов продакшна)."""
    import test_sentiment_estimate as t
    out = arr.copy()
    g = t.LAYER_ORDER.index("government")
    out[g] = pd.Series(out[g]).ffill().to_numpy()
    return out


def deconv_defined(ds: dict) -> np.ndarray:
    """Деконволюция 3 x T: период с a - b <= GAP_MIN пуст, как в sentiment_series.deconvolution_series."""
    return np.where(ds["ab_gap"] > sr.GAP_MIN, ds["deconv"], np.nan)


def replicate(inp: dict, cell: dict, s: int) -> dict:
    """_chain_mc.replicate - те же вызовы в том же порядке; ряды с переносом S_gov."""
    import test_sentiment_estimate as t
    K = t.LAG_RANGE
    w = t.lag_shape(cell["shape"])
    tr = t.dgp_chain(s, cm.T, cell["A1"] * w, cell["F"] * t.lag_shape(cm.F_SHAPE), cell["G"] * w, cell["B2"] * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(cm.T, cm.RHO, np.random.default_rng([s, 5]))
    q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
    ds = t.doc_series_mood(inp["day"], inp["layer"], inp["p"], q, signal, inp["mu"], inp["sigma"], mood,
                           np.random.default_rng([s, 2]), cm.M)
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, K))
    return {"deconv": t.chain_tests(t.as_series(carry_gov(deconv_defined(ds))), Z, B=cm.B_BOOT if cell["boot"] else 0,
                                    boot_rng=np.random.default_rng([s, 4])),
            "plain": t.chain_tests(t.as_series(carry_gov(ds["plain"])), Z)}


def subset_inputs(inp: dict, mask) -> dict:
    """Входы сетки по маске документов; μ, σ и остальное - полного набора."""
    mask = np.asarray(mask, dtype=bool)
    n = len(inp["p"])
    if len(mask) != n:
        raise ValueError(f"маска длины {len(mask)} при {n} документах")
    other = [k for k, v in inp.items() if k not in DOC_ARRAYS and isinstance(v, np.ndarray) and len(v) == n]
    if other:
        raise ValueError(f"документные массивы вне DOC_ARRAYS: {other}")
    return {**inp, **{k: np.asarray(inp[k])[mask] for k in DOC_ARRAYS}}


def check_testable(inp: dict) -> None:
    """Пустой или неопределённый (a - b <= GAP_MIN) день blogger или mass, такой же первый день gov - отказ."""
    import test_sentiment_estimate as t
    key = (inp["layer"] * cm.T + inp["day"]).astype(np.int64)
    r = sr.deconvolution(key, np.asarray(inp["p"], dtype=float), np.zeros(len(key)), 3 * cm.T)
    gap = (r["a"] - r["b"]).reshape(3, cm.T)
    for i, lay in enumerate(t.LAYER_ORDER):
        n = np.bincount(inp["day"][inp["layer"] == i], minlength=cm.T)
        undefined = (n > 0) & ~(gap[i] > sr.GAP_MIN)
        if lay in LAYERS_NO_CARRY and ((n == 0) | undefined).any():
            raise ValueError(f"{lay}: пустых дней {int((n == 0).sum())}, с a − b ≤ GAP_MIN {int(undefined.sum())} — "
                             "ряд не переносится, тест не определён")
        if lay == "government" and (n[0] == 0 or undefined[0]):
            raise ValueError("government: первый день пуст или a − b ≤ GAP_MIN — перенос невозможен, тест не определён")


def grid_docs(v5: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """v5 + coordinated (ровно у комментариев) + charity (sentiment_series.charity_posts), без текста."""
    comments = v5["source"] == "telegram_comment"
    fl = flags.set_index("doc_id")["coordinated"].astype(bool)
    if not fl.index.is_unique or set(fl.index) != set(v5.loc[comments, "doc_id"]):
        raise ValueError("флаг coordinated: ровно у комментариев v5")
    return v5.assign(coordinated=v5["doc_id"].map(fl).fillna(False).astype(bool),
                     charity=sr.charity_posts(v5)).drop(columns="text")


def grid_masks(v5: pd.DataFrame, flags: pd.DataFrame, ids, hosts: dict[str, str] | None = None) -> dict[str, np.ndarray]:
    """Маски sentiment_series.subset_masks в порядке ids (doc_id сетки); hosts=None - карта по постам и sources.json."""
    d = grid_docs(v5, flags)
    ids = pd.Index(ids)
    if not ids.is_unique or not ids.isin(d["doc_id"]).all():
        raise ValueError("doc_id сетки: дубли или нет в v5")
    d = d.set_index("doc_id").loc[ids].reset_index()
    hosts = hosts if hosts is not None else sr.host_map_from_posts(d, sr.news_channels())
    return sr.subset_masks(d, hosts=hosts)


def sizes(results: dict) -> dict:
    """Держит размер: P2 <= SIZE_MAX (R7) во всех ячейках; максимумы и среднее P2, максимум цепочки."""
    p2 = [{"rate": c["series"]["deconv"]["P2"], "cell": k} for k, c in results.items()]
    fails = [x for x in p2 if x["rate"] > SIZE_MAX + 1e-12]
    return {"cells": len(results), "holds_size": bool(results) and not fails, "P2_max": cv1.worst(p2),
            "P2_mean": round(float(np.mean([x["rate"] for x in p2])), 4) if p2 else None, "P2_failures": fails,
            "chain_max": cv1.worst([{"rate": c["series"]["deconv"]["chain"], "cell": k} for k, c in results.items()])}


def run(subsets: list[str], reps: int, smoke: bool) -> int:
    import _chain_length_mc as clm
    import _correction_mc as corr
    import relevance_v0 as rv
    import test_sentiment_estimate as t
    identity = rv.run_identity()
    t0 = time.time()
    bad = [s for s in subsets if s not in SUBSETS]
    if bad:
        raise ValueError(f"не подмножества сетки: {bad} (не считаются: {NOT_RUN})")
    chain = clm.load_chain()
    inp = cv1.v1_inputs(clm.base_inputs(chain))
    ids = pio.read_parquet(corr.SCORED, columns=["doc_id"])["doc_id"].to_numpy()
    v5 = pio.read_parquet(sr.V5_PATH, columns=list(V5_COLS))
    flags = pio.read_parquet(sr.COORDINATED, columns=["doc_id", "coordinated"])
    masks = grid_masks(v5, flags, ids)
    head = {"run_identity": identity, "smoke": smoke, "seeds": [cm.SEED0, cm.SEED0 + reps - 1],
            "replications_per_cell": reps, "labels_from_git": {"commit": clm.PIN_COMMIT}, "size_max": SIZE_MAX,
            "inputs": {"v5_sha256": sr.file_sha256(sr.V5_PATH), "coordinated_sha256": sr.file_sha256(sr.COORDINATED),
                       "p_source": inp["info"]["p_source"]}}
    guard = "not run (smoke)"
    if not smoke:
        sha = hashlib.sha256(CHAIN_V1.read_bytes()).hexdigest()
        if sha != CHAIN_V1_SHA:
            raise RuntimeError(f"{CHAIN_V1.name}: SHA-256 {sha[:12]}… ≠ записанному {CHAIN_V1_SHA[:12]}…")
        ref = json.loads(CHAIN_V1.read_text(encoding="utf-8"))["cells"]
        std = {c["key"]: c for c in cells()}
        got, _ = cv1.run_cells(inp, [std[k] for k in cv1.GUARD_CELLS], cm.REPS, replicate)
        mism = cv1.guard_mismatches(got, ref)
        guard = {"cells": list(cv1.GUARD_CELLS), "p": "v1, full set", "replications": cm.REPS, "ok": not mism,
                 "mismatches": mism}
        if mism:
            print(f"страж: доли ≠ chain_v1.json: {mism[:5]} — прогон остановлен", flush=True)
            for name in subsets:
                rv.write_summary({**head, "subset": name, "guard": guard}, OUT_DIR / f"chain_subset_{name.replace(':', '_')}.json")
            return 1
    for name in subsets:
        s0 = time.time()
        sub = subset_inputs(inp, masks[name])
        check_testable(sub)
        results, timing = cv1.run_cells(sub, cells(), reps, replicate)
        empty = {lay: int((np.bincount(sub["day"][sub["layer"] == i], minlength=cm.T) == 0).sum())
                 for i, lay in enumerate(t.LAYER_ORDER)}
        sanity = {"cells": len(results), "replications_per_cell": reps, "documents": int(len(sub["p"])),
                  "documents_full_set": int(len(inp["p"])),
                  "documents_by_layer": {lay: int((sub["layer"] == i).sum()) for i, lay in enumerate(t.LAYER_ORDER)},
                  "empty_layer_days": empty,
                  "rows_per_regression": sorted({c["series"][v]["n_rows"] for c in results.values() for v in cm.SERIES})}
        summary = {**head, "subset": name, "guard": guard, "sanity": sanity, "size": sizes(results), "cells": results,
                   "seconds_per_cell": timing, "seconds_per_replication": round(sum(timing.values()) / (len(results) * reps), 4),
                   "projected_seconds_at_1000": round(sum(timing.values()) / reps * cm.REPS, 0),
                   "seconds_subset": round(time.time() - s0, 1), "seconds_total": round(time.time() - t0, 1)}
        out = OUT_DIR / f"chain_subset_{name.replace(':', '_')}{'_smoke' if smoke else ''}.json"
        rv.write_summary(summary, out)
        sz = summary["size"]
        print(f"{name}: держит размер {sz['holds_size']}; P2 max {sz['P2_max']}, mean {sz['P2_mean']}; "
              f"цепочка max {sz['chain_max']}; {summary['seconds_subset']} с → {out.name}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Сетка подмножеств: 32 нулевые ячейки пути 2 на p каждого подмножества")
    p.add_argument("--subsets", default=",".join(SUBSETS), help=f"через запятую из {SUBSETS}")
    p.add_argument("--smoke", action="store_true", help=f"{cm.SMOKE_REPS} повторений на ячейку, без стража")
    a = p.parse_args(argv)
    return run([s for s in a.subsets.split(",") if s], cm.SMOKE_REPS if a.smoke else cm.REPS, a.smoke)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
