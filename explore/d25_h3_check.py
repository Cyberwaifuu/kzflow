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


def main() -> int:
    import d25_fast_comments as d25
    import g9_economic as g9
    import h3_decay as h3
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / "d25_h3_check.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    rec = json.loads((rb.OUTS / "h" / "h3_check.json").read_text(encoding="utf-8"))["H3_main"]
    posts, com, _ = rb.load()
    com = com[com["dh"] >= 0]
    base = d25.h3_rerun(posts, com, h3, g9, rb, rm, part="check")
    if abs(base["estimate"] - rec["estimate"]) > 1e-9 or base["p"] != rec["p"]:
        raise SystemExit("recorded H3 check part not reproduced")
    res = {"label": "D25 sensitivity of H3, check part (descriptive, once)", "run": r12.identity(),
           "recorded": base, "without_fast": d25.h3_rerun(posts, com[com["dh"] > d25.FAST_H], h3, g9, rb, rm, part="check")}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
