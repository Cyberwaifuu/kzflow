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
import rs_hurst as rh  # noqa: E402
import run_rs_hurst as rr  # noqa: E402

sc = rr.sc
OUT = rr.OUT_DIR / "rs_followup.json"
V_PARQUET = rr.OUT_DIR / "v_series.parquet"
V_SHA = "eaa2346fe8a5ce4926cc43fd731a47a678f926f2c3c212f7bfc76a9f1aa4223b"
BREAKS = {"S_gov": "2026-05-12", "S_blog": "2026-04-20"}


def lo_size(x: np.ndarray, reps: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    phi, sd = rh.ar1_fit(x)
    rej = [not rh.lo_modified_rs(rh.ar1_series(len(x), phi, sd, rng))["inside_95"] for _ in range(reps)]
    return {"ar1_phi": phi, "rejection_rate_5pct": float(np.mean(rej)), "reps": reps}


def seg_stats(x: np.ndarray) -> dict:
    lo, dfa = rh.lo_modified_rs(x), rh.dfa1(x)
    sur = rh.surrogate_percentiles(x, lambda s: rh.dfa1(s)["alpha"], rr.REPS, rr.SEED)
    return {"n": len(x), "lo_V": lo["V"], "lo_q": lo["q"], "lo_p": lo["p_two_sided"], "alpha_DFA": dfa["alpha"],
            "alpha_pct_shuffle": sur["shuffle"]["percentile_of_real"], "alpha_pct_ar1": sur["ar1"]["percentile_of_real"],
            "alpha_inside_ar1_band": sur["inside_ar1_band"], "ar1_phi": sur["ar1_phi"]}


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; outputs are never overwritten")
    for p, h in list(rr.SHA.items())[:2] + [(V_PARQUET, V_SHA)]:
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    deconv = sc.read_series(rr.SERIES_DIR / "deconvolution.parquet")
    mainfr = sc.read_series(rr.SERIES_DIR / "main.parquet")
    v = rr.pio.read_parquet(V_PARQUET)
    periods = sc.frame_periods(deconv)
    days = np.array([str(d) for d in pd.PeriodIndex(periods, freq="D")])
    if days[0] != ns.WINDOW[0] or days[-1] != ns.WINDOW[1] or list(v["period"]) != list(days):
        raise SystemExit("periods ≠ old window")
    E = sc.calendar_exog(periods)
    series = {}
    for c in sc.SERIES_ORDER:
        series[f"decision/{c}"] = deconv[c].to_numpy(dtype=float)
        series[f"report/{c}"] = mainfr[c].to_numpy(dtype=float)
        series[f"V/{rr.V_NAMES[c]}"] = v[rr.V_NAMES[c]].to_numpy(dtype=float)
    size = {n: {"raw": lo_size(x, rr.REPS, rr.SEED), "weekday_residual": lo_size(rr.residualise(x, E), rr.REPS, rr.SEED)}
            for n, x in series.items()}
    segments = {}
    for c, brk in BREAKS.items():
        cut = int(np.searchsorted(days, brk))
        for src in ("decision", "report"):
            x = series[f"{src}/{c}"]
            for ver, y in (("raw", x), ("weekday_residual", None)):
                parts = {}
                for lab, sl in ((f"{days[0]}…{days[cut - 1]}", slice(0, cut)), (f"{days[cut]}…{days[-1]}", slice(cut, None))):
                    seg = x[sl] if ver == "raw" else rr.residualise(x[sl], E[sl])
                    parts[lab] = seg_stats(seg)
                segments[f"{src}/{c}/{ver}"] = parts
    res = {"label": "1.3 follow-up: Lo size on AR(1) surrogates; Lo and DFA between recorded Bai–Perron breaks; descriptive, post hoc",
           "bandwidth_rule": "Andrews (1991) AR(1) plug-in as Lo (1991): q = floor((1.5 N)^(1/3) · (2ρ/(1 − ρ²))^(2/3)), "
                             "ρ = lag-1 autocorrelation of the demeaned series clipped to ±0.99; q = 0 if ρ ≤ 0 (explore/rs_hurst.py:90-96)",
           "breaks": BREAKS, "breaks_source": "docs/WAVE2_DECISIONS_2026-10-05.md:6323-6324 (decision series)",
           "seed": rr.SEED, "reps": rr.REPS, "lo_size_on_ar1_surrogates": size, "segments": segments}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
