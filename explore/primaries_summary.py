# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

O = Path.home() / "Projects" / "diss" / "explore_outputs"
FILES = {"r1_r3": ("r_block/discovery/r1_r3.json", "0fa27c821b777221290678ff4a83772c5d305a6baf773457752255a033f733b8"),
         "d11": ("r_block/followup/d11_intervals.json", "61920c9ef80c5aec179ba3ef2b6c3b62a0b7c180f42ab5b943736d9c8eb233db"),
         "f2": ("r_block/discovery/f2.json", "342e91f25d8b38fe2600f568a327e7e15c8d93ada3f114c96f1ff5b6a281ecdc"),
         "f3": ("1_2/discovery/f3_main.json", "d34f0cc0e3b6a416f6379156fec7bffcea0fe14e663ac622b5be13fb62d5c96e"),
         "labels": ("r_block/check/labels.json", "ade2c8840160e3550c5395b3edf7b539cda507341c2890db3b42d2f94040632e"),
         "f2c": ("r_block/check/f2_check.json", "9c514153de29f45ad7bf20f341862d445418de0b8ea36bbbfd967b183916938c"),
         "f3c": ("r_block/check/f3_check.json", "f163cace8d2eb34f252baa8cb69dd80fd27155806a49e30186bc6c272bae27c2"),
         "g5": ("g5/g5_discovery.json", "425610dcbb364fdf0dddb8f62b22eefd40e3c53c1c05e5f9d289946d2a1de764"),
         "g7": ("g7/g7_discovery.json", "9b182d927577fd99159f387512c383f1be039eb0502f9832a07721d40cd62809"),
         "g7c": ("g7/g7c_discovery.json", "f82ce6dcbcc4520b4ab43a893736507554d8c1cf560f5642f20805be1529849b"),
         "g3": ("g3/g3_result.json", "d187a13dbe142ee6ce4609a0c848a0ea8aaf7df04dc72331e1eb2b77c6fbc726"),
         "g2": ("g2/g2_discovery.json", "5292ef748e269cb4c9deea51900982afc653d3b5872ee6a5b7d0aa437bed7fa9")}


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import r_models as rm
    import run_1_2 as r12
    out = O / "primaries_summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    J = {}
    for k, (f, h) in FILES.items():
        b = (O / f).read_bytes()
        if hashlib.sha256(b).hexdigest() != h:
            raise SystemExit(f"{f}: SHA-256 ≠ record")
        J[k] = json.loads(b)
    f1 = J["d11"]["rows"]["F1_and_R3_cxd"]["coef"]["neg"]
    f2 = J["f2"]["F2_pooled"]
    f3 = J["f3"]["F3"]
    g5 = J["g5"]["G5_main"]["coef"]["neg"]
    g7a, g7b = J["g7"]["G7a_government_to_bloggers"]["x_lag_sum"], J["g7"]["G7b_bloggers_to_mass"]["x_lag_sum"]
    g7c = J["g7c"]["G7c_government_to_bloggers"]["x_lag_sum"]
    g3 = J["g3"]["primary_lags_0_3"]
    rows = [
        {"id": "F1", "what": "R1 neg → comments 24 h (PPML ch×day)", "estimate": f1["estimate"], "ci95": f1["ci95_score_inverted"], "p": f1["p_recorded"], "part": "discovery", "kind": "message"},
        {"id": "F2", "what": "R3 kz within sister pairs", "estimate": f2["estimate"], "ci95": f2["ci95"], "p": max(f2["p"], 1 / 10000), "p_note": "0 of 9,999 draws", "part": "discovery", "kind": "message"},
        {"id": "F3", "what": "1.2 post → comment tone b", "estimate": f3["b"], "ci95": f3["ci95_post"], "p": f3["p_perm"], "part": "discovery", "kind": "message"},
        {"id": "G5", "what": "neg → hours to 90th-pct comment", "estimate": g5["estimate"], "ci95": g5.get("ci95_score_inverted"), "p": g5["p"], "part": "discovery", "kind": "message"},
        {"id": "G7a", "what": "gov → bloggers, hourly lags 1–6", "estimate": g7a["estimate"], "ci95": g7a["ci95_day"], "p": g7a["p_day"], "part": "discovery", "kind": "message"},
        {"id": "G7b", "what": "bloggers → mass, hourly lags 1–6", "estimate": g7b["estimate"], "ci95": g7b["ci95_day"], "p": g7b["p_day"], "part": "discovery", "kind": "message"},
        {"id": "G7c", "what": "gov → bloggers, 10-min lags 1–6", "estimate": g7c["estimate"], "ci95": g7c["ci95_day"], "p": g7c["p_day"], "part": "discovery", "kind": "message"},
        {"id": "G3", "what": "big USD/KZT moves → comments under news, lags 0–3", "estimate": g3["sum"], "ci95": g3["ci95"], "p": g3["p"], "part": "whole window", "kind": "series"}]
    q = rm.bh([r["p"] for r in rows])
    lab = J["labels"]
    for r, qq in zip(rows, q):
        r["bh_q"] = float(qq)
        if r["id"] in ("F2", "F3"):
            L = lab[r["id"]]
            r["label"] = L["label"] if qq <= 0.05 else "not detected"
            r["check"] = {"estimate": L["check_estimate"], "p": L["check_p"], "bh_q_carried": L["check_bh_q_among_F2_F3"]}
        elif r["kind"] == "series":
            r["label"] = "exploratory, q ≤ .05" if qq <= 0.05 else "not detected"
        else:
            r["label"] = "not detected" if qq > 0.05 else "carried forward (check part due)"
    extra = [{"id": "F4", "label": "not computable: one theme passed the precision rule"},
             {"id": "F5", "label": "not computable: one theme passed the precision rule"},
             {"id": "G2", "label": "not run: " + J["g2"].get("status", "")}]
    res = {"label": "primary statistics of block R and R.11 with BH q over the family", "run": r12.identity(),
           "family_size": len(rows), "rows": rows, "without_p": extra,
           "inputs_sha256": {k: v[1] for k, v in FILES.items()}}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
