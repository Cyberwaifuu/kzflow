# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts"))
import exploratory_leadlag as el  # noqa: E402
import news_score as ns  # noqa: E402
import rs_hurst as rh  # noqa: E402

pio, sc, ss, ce = el.pio, el.sc, el.ss, el.ce
SERIES_DIR = ROOT / "logs" / "series_v1"
STORED_E = ROOT / "logs" / "exploratory" / "exploratory_e1_e3.json"
SCORES = Path.home() / "Projects" / "diss" / "cv_pinned" / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
SHA = {SERIES_DIR / "deconvolution.parquet": "026899b1a4d1f13b560f59bd55f737bf469d54c5ac85b79c8e2f357f4e6d1f5c",
       SERIES_DIR / "main.parquet": "8dda9ac3960a2560109783ffa0c5d9ebf6212469ee667c6df3ac86e5792f596c",
       STORED_E: "20619fd8d11b513cefc2d032740dda877cf193ad4c10bb9e36756453fe827730",
       SCORES: "051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac",
       ss.V1_SCORES: "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb",
       ss.COORDINATED: "ff826f8a030cac69ed0b78cbd9cfaaf0fc1a5172b0dcd205aac263f2d8a20a22",
       ss.V5_PATH: "a726e96db679d48752be8e8f5d3ca2fd93b4ce1501e825e31bfa9a2111048d26"}
OUT_DIR = Path.home() / "Projects" / "diss" / "explore_outputs" / "rs_hurst"
SEED = 20261127
REPS = 1000
V_NAMES = {"S_gov": "V_gov", "S_blog": "V_blog", "S_mass": "V_mass"}


def rebuild_v() -> tuple[pd.DataFrame, dict]:
    """V exactly as run() of 08cb828 builds it; stop unless panel counts and V's ADF/KPSS equal the stored E2."""
    docs = ce.load_docs(ss.V1_SCORES, SCORES, ss.COORDINATED, ss.V5_PATH)
    el.window_guard(docs)
    el.check_sum_p(docs, sc.read_series(SERIES_DIR / "main.parquet"))
    sid = pio.read_parquet(ss.V5_PATH, columns=["doc_id", "source_id"]).set_index("doc_id")["source_id"]
    docs = docs.assign(source_id=docs["doc_id"].map(sid).to_numpy())
    is_c = (docs["source"] == "telegram_comment").to_numpy()
    cm = docs.loc[is_c, ["channel_or_portal", "source_id"]]
    cid = cm["source_id"].str.rsplit(":", n=1).str[1].astype(int)
    comments = pd.DataFrame({"channel": cm["channel_or_portal"].to_numpy(), "cid": cid.to_numpy()})
    rc, rp = el.load_raw(ROOT / "data" / "raw" / "telegram", set(zip(comments["channel"], comments["cid"])))
    parent = np.full(len(docs), None, dtype=object)
    parent[is_c] = el.parent_layers(comments, rc, rp)
    keep, removed = el.v_mask(docs, parent, el.channel_spans(docs))
    vfr = el.v_series(docs[keep])
    stored = json.loads(STORED_E.read_text(encoding="utf-8"))
    stat = el.stationarity_v(vfr)
    same_stat = json.dumps(stat["series"], sort_keys=True, default=str) == \
        json.dumps(stored["E2"]["stationarity"]["series"], sort_keys=True, default=str)
    if removed != stored["v_panel"] or not same_stat:
        raise SystemExit("rebuilt V ≠ stored E2 (panel counts or ADF/KPSS of V): nothing written")
    return vfr, {"v_panel_equal": True, "adf_kpss_equal": True, "documents_in": int(len(docs)), "kept": int(keep.sum())}


def residualise(x: np.ndarray, E: np.ndarray) -> np.ndarray:
    X = np.column_stack([np.ones(len(x)), E])
    b, *_ = np.linalg.lstsq(X, x, rcond=None)
    return x - X @ b


def describe(x: np.ndarray) -> dict:
    rs, dfa, lo = rh.rs_hurst(x), rh.dfa1(x), rh.lo_modified_rs(x)
    return {"H_RS": rs["H"], "H_AL": rs["H_AL"], "alpha_DFA": dfa["alpha"],
            "lo_V": lo["V"], "lo_q": lo["q"], "lo_p": lo["p_two_sided"], "lo_inside_95": lo["inside_95"],
            "surrogates_H_AL": rh.surrogate_percentiles(x, lambda s: rh.rs_hurst(s)["H_AL"], REPS, SEED),
            "surrogates_alpha_DFA": rh.surrogate_percentiles(x, lambda s: rh.dfa1(s)["alpha"], REPS, SEED)}


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    out_json = OUT_DIR / "rs_hurst.json"
    out_v = OUT_DIR / "v_series.parquet"
    if out_json.exists() or out_v.exists():
        raise SystemExit("outputs exist; never overwritten")
    for p, h in SHA.items():
        if ns.sha256(p) != h:
            raise SystemExit(f"{p.name}: SHA-256 ≠ record")
    t0 = time.time()
    deconv, mainfr = sc.read_series(SERIES_DIR / "deconvolution.parquet"), sc.read_series(SERIES_DIR / "main.parquet")
    periods = sc.frame_periods(deconv)
    days = pd.PeriodIndex(periods, freq="D")
    if str(days.min()) != ns.WINDOW[0] or str(days.max()) != ns.WINDOW[1] or len(days) != 274:
        raise SystemExit("series period ≠ old window")
    if not np.array_equal(np.asarray(sc.frame_periods(mainfr)), np.asarray(periods)):
        raise SystemExit("report and decision series periods differ")
    E = sc.calendar_exog(periods)
    if E.shape[1] != 6:
        raise SystemExit("expected six weekday dummies at T = 274")
    vfr, vcheck = rebuild_v()
    series = {}
    for c in sc.SERIES_ORDER:
        series[f"decision/{c}"] = deconv[c].to_numpy(dtype=float)
        series[f"report/{c}"] = mainfr[c].to_numpy(dtype=float)
        series[f"V/{V_NAMES[c]}"] = vfr[c].to_numpy(dtype=float)
    rows = {}
    for name, x in series.items():
        if not np.all(np.isfinite(x)):
            raise SystemExit(f"{name}: non-finite values")
        rows[name] = {"raw": describe(x), "weekday_residual": describe(residualise(x, E))}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vout = pd.DataFrame({"period": [str(d) for d in days], **{V_NAMES[c]: vfr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}})
    pio.to_parquet(vout, out_v, index=False)
    res = {"label": "1.3 R/S and Hurst exponents of the daily series; descriptive, post hoc", "seed": SEED, "reps": REPS,
           "n": int(len(days)), "inputs_sha256": {p.name: h for p, h in SHA.items()}, "v_rebuild": vcheck,
           "v_series_parquet_sha256": ns.sha256(out_v),
           "carried_S_gov_days_decision": int(deconv["S_gov_carried"].sum()),
           "carried_S_gov_days_report": int(mainfr["S_gov_carried"].sum()),
           "bias_note_from_tests_N274": "fGn H 0.7 → R/S H_AL 0.651, 0.9 → 0.757; DFA 0.8 → 0.788, 0.9 → 0.876",
           "series": rows, "seconds": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out_json, ns.sha256(out_json))
    print(out_v, res["v_series_parquet_sha256"])
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
