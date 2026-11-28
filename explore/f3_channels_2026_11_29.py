# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

MIN_PAIRS = 500
DOMINANT = "@zakonkz"


def main() -> int:
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    O = rb.OUTS
    out = O / "robustness_2026-11-29" / "f3_channels.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    if r12.B_PERM != 1000 or r12.SEED_PERM != 20261126:
        raise SystemExit("permutation settings differ from the recorded F3")
    rec = {"discovery": json.loads((O / "1_2" / "discovery" / "f3_main.json").read_text(encoding="utf-8"))["F3"],
           "check": json.loads((O / "r_block" / "check" / "f3_check.json").read_text(encoding="utf-8"))["F3_check"]}
    posts, com, _ = rb.load()
    c, _ = r12.pairs_table(posts, com)
    pick = ("pairs", "posts", "cells", "b", "se_post", "ci95_post", "p_perm", "B_perm", "cells_permuted", "note")
    res = {"label": "F3 by channel; report on an existing fit (no new hypothesis, no label change)", "run": r12.identity(), "parts": {}}
    for part in ("discovery", "check"):
        s = c[(c["part"] == part) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
        full = r12.fit(s, f"F3|{part}|all")
        if abs(full["b"] - rec[part]["b"]) > 1e-9:
            raise SystemExit(f"F3 {part}: b {full['b']} ≠ recorded {rec[part]['b']}")
        n_by = s["channel"].value_counts()
        loo = {}
        for ch in sorted(n_by.index):
            f = r12.fit(s[s["channel"] != ch], f"F3|{part}|without {ch}")
            loo[ch] = {"pairs_dropped": int(n_by[ch]), "b": f.get("b"), **({"note": f["note"]} if "note" in f else {})}
        wz = r12.fit(s[s["channel"] != DOMINANT], f"F3|{part}|without {DOMINANT}", perm=True)
        per = {}
        for ch in sorted(n_by[n_by >= MIN_PAIRS].index):
            f = r12.fit(s[s["channel"] == ch], f"F3|{part}|{ch}")
            per[ch] = {k: f[k] for k in pick if k in f}
        res["parts"][part] = {"all_channels": {k: full[k] for k in pick if k in full}, "recorded_p_perm": rec[part]["p_perm"],
                              "pairs_by_channel": {k: int(v) for k, v in n_by.items()},
                              "leave_one_channel_out": loo,
                              f"without_{DOMINANT}": {k: wz[k] for k in pick if k in wz},
                              f"per_channel_min_{MIN_PAIRS}_pairs": per}
        print(part, json.dumps({"all": full["b"], "without": {k: wz.get(k) for k in ("pairs", "b", "p_perm")},
                                "per": {k: v.get("b") for k, v in per.items()}}, default=str), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
