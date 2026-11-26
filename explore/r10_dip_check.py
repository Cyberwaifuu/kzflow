# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import sentiment_chain as sc  # noqa: E402  (scripts/ is on the path through news_score)

SERIES = ns.ROOT / "logs" / "series_v1" / "deconvolution.parquet"
SERIES_SHA = "026899b1a4d1f13b560f59bd55f737bf469d54c5ac85b79c8e2f357f4e6d1f5c"
STORED = ns.ROOT / "logs" / "chain_v1" / "chain_test.json"
STORED_SHA = "21006f44bc0fc8604ef45dae2b86a0015f21cbe5d10dee3e4f526287b16b1e62"
DIP_DAYS = ("2026-05-26", "2026-05-27")
KEYS = ("P1_p", "P2_p", "D_p", "p_chain", "P1nc_p")
OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "r10" / "r10_dip_check.json"


def day_dummies(periods, days) -> np.ndarray:
    """One column per day: 1 on that day, 0 elsewhere."""
    idx = [str(p) for p in pd.PeriodIndex(periods, freq="D")]
    cols = []
    for d in days:
        if d not in idx:
            raise ValueError(f"{d} not in the series")
        v = np.zeros(len(idx))
        v[idx.index(d)] = 1.0
        cols.append(v)
    return np.column_stack(cols)


def run(frame: pd.DataFrame, extra: np.ndarray | None) -> dict:
    """run_chain of the record with extra columns appended to the weekday dummies."""
    series = {c: frame[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    exog = sc.calendar_exog(sc.frame_periods(frame))
    if extra is not None:
        exog = np.column_stack([exog, extra])
    res = sc.chain_tests(series, Z, B=sc.B_BOOT, boot_rng=np.random.default_rng([sc.Z_SEED, 4]), exog=exog)
    return {**res, **sc.family_decisions(res), "n_exog": int(exog.shape[1])}


def guard(rerun: dict, stored: dict) -> dict:
    diffs = {k: abs(float(rerun[k]) - float(stored[k])) for k in KEYS}
    if any(v != 0 for v in diffs.values()):
        raise SystemExit(f"reproduction guard failed: {diffs} — nothing written")
    return diffs


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    for p, h in ((SERIES, SERIES_SHA), (STORED, STORED_SHA)):
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    frame = sc.read_series(SERIES)
    stored = json.loads(STORED.read_text(encoding="utf-8"))[sc.DECISION]
    base = run(frame, None)
    diffs = guard(base, stored)
    dip = run(frame, day_dummies(sc.frame_periods(frame), DIP_DAYS))
    pick = ("P1", "P1_p", "P2", "P2_p", "D", "D_p", "chain", "p_chain", "P1nc_p", "C7_P1", "C7_P2", "holm4_chain",
            "holm4_direct", "holm4_P1", "holm4_P2", "item7_outcome", "n_rows", "n_exog")
    res = {"label": "R.10 post hoc check of the capture dip; base unchanged; descriptive", "dip_days": DIP_DAYS,
           "inputs_sha256": {SERIES.name: SERIES_SHA, STORED.name: STORED_SHA},
           "guard_abs_diff_without_dip_dummies": diffs,
           "recorded": {k: stored.get(k) for k in pick if k in stored},
           "with_dip_dummies": {k: dip.get(k) for k in pick}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, default=str))
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
