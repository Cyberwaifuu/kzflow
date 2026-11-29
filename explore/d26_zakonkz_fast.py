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

FAST_H = 60 / 3600
F3CH_SHA = "7edaae3ba45a02f1a2e46044e570d182ca0930158eaf2daa67d412e83e33f77b"
PICK = ("pairs", "posts", "cells", "b", "se_post", "ci95_post", "note")


def main() -> int:
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    import zakonkz_check_2026_11_29 as zk
    O = rb.OUTS
    out = O / "robustness_2026-11-29" / "d26_zakonkz_fast.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    f3ch = O / "robustness_2026-11-29" / "f3_channels.json"
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (f3ch, F3CH_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    rec = json.loads(f3ch.read_text(encoding="utf-8"))
    posts, com, _ = rb.load()
    c, _ = r12.pairs_table(posts, com)
    res = {"label": "D26: @zakonkz F3 slope, comments within 60 s vs later (descriptive, post hoc, no test)", "run": r12.identity(), "parts": {}}
    for part in ("discovery", "check"):
        z = c[(c["part"] == part) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR) & (c["channel"] == "@zakonkz")]
        full = r12.fit(z, f"zakonkz|{part}")
        want = rec["parts"][part]["per_channel_min_500_pairs"]["@zakonkz"]["b"]
        if abs(full["b"] - want) > 1e-9:
            raise SystemExit(f"@zakonkz {part}: b {full['b']} ≠ recorded {want}")
        fast = z["delay_h"] <= FAST_H
        res["parts"][part] = {"all": {**{k: full[k] for k in PICK if k in full}, **zk.sd_block(z)},
                              "within_60s": {**{k: v for k, v in r12.fit(z[fast], f"zakonkz|{part}|fast").items() if k in PICK}, **zk.sd_block(z[fast])},
                              "later": {**{k: v for k, v in r12.fit(z[~fast], f"zakonkz|{part}|later").items() if k in PICK}, **zk.sd_block(z[~fast])}}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
