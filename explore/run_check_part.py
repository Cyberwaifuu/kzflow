# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import r_block_followup as fu  # noqa: E402
import r_models as rm  # noqa: E402
import run_1_2 as r12  # noqa: E402
import run_r_block as rb  # noqa: E402

SMOKE = "--smoke" in sys.argv
OUT_DIR = rb.OUTS / "r_block" / "check"
ANALYSES = ("f2_check", "f3_check", "labels")
F2_DISC = rb.OUTS / "r_block" / "discovery" / "f2.json"
F2_DISC_SHA = "342e91f25d8b38fe2600f568a327e7e15c8d93ada3f114c96f1ff5b6a281ecdc"
F3_DISC = rb.OUTS / "1_2" / "discovery" / "f3_main.json"
F3_DISC_SHA = "d34f0cc0e3b6a416f6379156fec7bffcea0fe14e663ac622b5be13fb62d5c96e"
F1_DISC_P = 0.1612
PERIOD_NOTE = ("A «discovery part only» label can reflect a different period or channel mix, not only noise "
               "(comments switch on or off mid-window in some channels; the base-rate cuts start in June).")


def f2_point(sub) -> float:
    X, names = fu.f2_design(sub, False)
    y, g = sub["y24"].to_numpy(float), sub["pair"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    ok = rm.full_rank_columns(X[~sep], y[~sep], g[~sep])
    return float(rm.ppml_fe(y[~sep], X[~sep][:, ok], g[~sep])["beta"][0])


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not SMOKE:
        there = [a for a in ANALYSES if (OUT_DIR / f"{a}.json").exists()]
        if there:
            raise SystemExit(f"{OUT_DIR} already holds {there}; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.PAIRS, rb.PAIRS_SHA),
                   (F2_DISC, F2_DISC_SHA), (F3_DISC, F3_DISC_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    if SMOKE:
        fu.B_PAIR = 9
    ident = r12.identity()
    rec2 = json.loads(F2_DISC.read_text(encoding="utf-8"))["F2_pooled"]
    rec3 = json.loads(F3_DISC.read_text(encoding="utf-8"))["F3"]

    def save(name, obj):
        if SMOKE:
            return
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        f = OUT_DIR / f"{name}.json"
        f.write_text(json.dumps({"label": "block R check part (2026-06-01 … 08-31; R1/R3/1.2 posts to 08-26); computed once",
                                 "run": ident, **obj}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f, ns.sha256(f), flush=True)

    posts, com, _ = rb.load()
    # F2
    d = rb.f2_table(posts)
    disc2 = d[(d["part"] == "discovery") & d["newsroom"].isin(["atameken", "zakon"])]
    b_disc = f2_point(disc2)
    if abs(b_disc - rec2["estimate"]) > 1e-9:
        raise SystemExit("F2 discovery point estimate not reproduced")
    chk2 = d[(d["part"] == "check") & d["newsroom"].isin(["atameken", "zakon"])]
    t = time.time()
    f2 = fu.f2_fit(chk2, chk2["y24"].to_numpy(float), False, ("kz",), "F2_check")
    f2c = f2["coef"]["kz"]
    save("f2_check", {"F2_check": f2, "discovery_estimate": rec2["estimate"], "discovery_p": rec2["p"],
                      "pairs_by_newsroom": chk2.groupby("newsroom")["pair"].nunique().to_dict(),
                      "interval": "2.5/97.5 percentiles of the week bootstrap", "seconds": round(time.time() - t, 1)})
    # F3
    c, counts = r12.pairs_table(posts, com)
    main_d = c[(c["part"] == "discovery") & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
    if abs(r12.fit(main_d, "F3_discovery_guard")["b"] - rec3["b"]) > 1e-9:
        raise SystemExit("F3 discovery b not reproduced")
    chk = c[c["part"] == "check"]
    main_c = chk[(chk["p_p"] >= rb.THR) & (chk["p_c"] >= rb.THR)]
    t = time.time()
    f3 = r12.fit(main_c, "F3_check", perm=True)
    save("f3_check", {"F3_check": f3, "discovery_b": rec3["b"], "discovery_p_perm": rec3["p_perm"],
                      "check_pairs_all": int(len(chk)), "seconds": round(time.time() - t, 1)})
    if SMOKE:
        print(json.dumps({"smoke": "ok", "f2_check_pairs": f2["pairs"], "f3_check_pairs": f3["pairs"]}), flush=True)
        return 0
    p = np.array([f2c["p"], f3["p_perm"]])
    q = rm.bh(p)
    same = [np.sign(f2c["estimate"]) == np.sign(rec2["estimate"]), np.sign(f3["b"]) == np.sign(rec3["b"])]
    lab = {}
    for i, (k, e_d, e_c) in enumerate((("F2", rec2["estimate"], f2c["estimate"]), ("F3", rec3["b"], f3["b"]))):
        held = bool(same[i] and q[i] <= 0.05)
        lab[k] = {"discovery_estimate": e_d, "check_estimate": e_c, "check_p": float(p[i]), "check_bh_q_among_F2_F3": float(q[i]),
                  "same_sign": bool(same[i]), "label": "held in both parts" if held else "discovery part only",
                  **({} if held else {"period_note": PERIOD_NOTE})}
    lab["F1"] = {"discovery_p": F1_DISC_P, "label": "not detected",
                 "reason": "BH step 1: q ≥ p = .161 > .05 whatever F4 and F5 are; the check-part value is not computed"}
    lab["note"] = "F4, F5 (R2, whole window) not yet computed; they cannot change the carried-forward set"
    save("labels", lab)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
