# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

PINS = {"primaries_summary_v2.json": "55b97f752d259721c189a3b716098dbc3baa02f9aa4b16bfb38bc7497916c964",
        "g9/g9_discovery.json": "a3de743c7dd92514a02842a0ed3af73a68c30e64ea38152fec313a1e04999651",
        "g10/g10_discovery.json": "158ea327ca0250d9bc2c2e1bedec5b58fc4d1e27b44c83de82964eb38f2ce428",
        "h/h1_discovery.json": "66a292761d79b3b2718836f536515209c962f1176b71843f52d3337ba05f1e4f",
        "h/h2_discovery.json": "3cb11ec8215d855c288196cbd7b5759edd0b869950cbab34f7ccbc43b8b76478",
        "h/h3_discovery.json": "f87be283a1ee03f52e125145a650fbd74154e55a90262aa59e7afc87d4fcdd8d",
        "h/h4_discovery.json": "550655b1719a5239402d158513e98ecdf0232ecd55da5c544a490ca48ac048dc"}


def h_values(J, part: str) -> dict:
    h1 = J(f"h/h1_{part}.json")["H1_primary"]
    h3 = J(f"h/h3_{part}.json")["H3_main"]
    h4 = J(f"h/h4_{part}.json")["H4_main"]["on_topic"]
    return {"H1": {"estimate": h1["median_share"], "sign": 1 if h1["sign"] == "majority positive" else -1, "p": h1["p_sign"]},
            "H3": {"estimate": h3["estimate"], "sign": int(np.sign(h3["estimate"])), "p": h3["p"]},
            "H4": {"estimate": h4["estimate"], "sign": int(np.sign(h4["estimate"])), "p": h4["p"]}}


def main() -> int:
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    O = rb.OUTS
    out = O / "h" / "h_family_summary.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for f, h in PINS.items():
        if hashlib.sha256((O / f).read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f}: SHA-256 ≠ record")
    J = lambda f: json.loads((O / f).read_text(encoding="utf-8"))   # noqa: E731
    d = h_values(J, "discovery")
    h2 = J("h/h2_discovery.json")["H2_main"]["after_x_treated"]
    d["H2"] = {"estimate": h2["estimate"], "sign": int(np.sign(h2["estimate"])), "p": h2["p"]}
    ids = ["H1", "H2", "H3", "H4"]
    q = rm.bh([d[i]["p"] for i in ids])
    step1 = {i: float(x) for i, x in zip(ids, q)}
    passed = [i for i in ids if step1[i] <= 0.05]
    c = h_values(J, "check")
    qc = dict(zip(passed, (float(x) for x in rm.bh([c[i]["p"] for i in passed])))) if passed else {}
    labels = {}
    for i in ids:
        if i not in passed:
            labels[i] = "not detected"
        else:
            labels[i] = "held in both parts" if (c[i]["sign"] == d[i]["sign"] and qc[i] <= 0.05) else "discovery part only"
    v2 = J("primaries_summary_v2.json")
    pooled = {r["id"]: r["p"] for r in v2["rows"] if r.get("p") is not None}
    pooled["G9"] = J("g9/g9_discovery.json")["G9_main"]["coef"]["on_topic"]["p"]
    pooled["G10"] = J("g10/g10_discovery.json")["G10_main"]["p"]
    pooled.update({i: d[i]["p"] for i in ids})
    qp = dict(zip(pooled, (float(x) for x in rm.bh(list(pooled.values())))))
    res = {"label": "H-family labels (BH within H1–H4) with the pooled 14-primary q as a sensitivity line", "run": r12.identity(),
           "discovery": d, "step1_bh_q": step1, "carried_forward": passed,
           "check": {i: c[i] for i in passed}, "step2_bh_q": qc, "labels": labels,
           "H2_reading": "uninformative (fixed rule: 5 clusters, test-inversion interval not bounded)",
           "pooled_14": {"p": pooled, "bh_q": qp, "n": len(pooled)},
           "period_note": "a «discovery part only» label can reflect a different period or channel mix, not only noise"}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
