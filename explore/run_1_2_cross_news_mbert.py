# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import run_1_2 as r12  # noqa: E402
import run_1_2_cross as rc  # noqa: E402
import run_r_block as rb  # noqa: E402

NEWS_MB = rb.OUTS / "news_scores_mbert_ft" / "news_mbert_ft.parquet"
CROSS = rc.OUT_DIR / "cross_scorer.json"
CROSS_SHA = "0f3c1b8894d9e468c388b617a4af1bbe1c6c07b5c32a9d380b330c925db6e36c"
OUT = rc.OUT_DIR / "news_mbert.json"


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (CROSS, CROSS_SHA),
                   (rc.ROB["mbert_ft"], rc.ROB_SHA["mbert_ft"])):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    prev = json.loads(CROSS.read_text(encoding="utf-8"))["results"]
    posts, com, _ = rb.load()
    c, _ = r12.pairs_table(posts, com)
    c = c[c["host"] == "news"].copy()
    c["post_doc"] = posts.set_index("source_id")["doc_id"].reindex(c["post"]).to_numpy()
    v5c = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source_id"], filters=[("source", "==", "telegram_comment")])
    c["comment_doc"] = (c["channel"] + ":" + c["id"].astype(str)).map(v5c.set_index("source_id")["doc_id"]).to_numpy()
    mb_c = rb.pio.read_parquet(rc.ROB["mbert_ft"], columns=["doc_id", "S"]).set_index("doc_id")["S"]
    mb_p = rb.pio.read_parquet(NEWS_MB, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    c["S_c_mbert_ft"] = c["comment_doc"].map(mb_c).to_numpy()
    c["S_p_mbert_ft"] = c["post_doc"].map(mb_p).to_numpy()
    out = {"label": "1.2 shared scorer error, news-hosted pairs, mBERT columns; post hoc", "run": r12.identity(),
           "inputs_sha256": {"news_mbert_ft": ns.sha256(NEWS_MB), "v5_mbert_ft": rc.ROB_SHA["mbert_ft"], "cross_scorer": CROSS_SHA},
           "missing": {k: int(c[k].isna().sum()) for k in ("S_c_mbert_ft", "S_p_mbert_ft")}, "results": {}}
    for part in ("discovery", "check"):
        m = c[(c["part"] == part) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
        res = {}
        for mp, mc, sp, scn in (("xlmr_ft", "mbert_ft", "S_p", "S_c_mbert_ft"), ("mbert_ft", "xlmr_ft", "S_p_mbert_ft", "S_c")):
            s = m.assign(S_p=m[sp], S_c=m[scn]).dropna(subset=["S_p", "S_c"])
            r = r12.fit(s, f"{part}|news|post {mp}|comment {mc}")
            r["rows_missing_score"] = int(len(m) - len(s))
            res[f"post {mp} | comment {mc}"] = r
        e5 = {k: v for k, v in prev[f"{part}|news"].items() if k != "reading" and "e5_lr" in k}
        base = prev[f"{part}|news"]["post xlmr_ft | comment xlmr_ft"]["b"]
        four = list(res.values()) + list(e5.values())
        ok = all(np.sign(v["b"]) == np.sign(base) and (v["ci95_post"][0] > 0 or v["ci95_post"][1] < 0) for v in four)
        res["same_model_b_from_cross_scorer_json"] = base
        res["reading_over_four_cross_b"] = "robust to shared scorer error" if ok else "not separable from shared scorer error"
        out["results"][f"{part}|news"] = res
    rc.OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, ns.sha256(OUT), flush=True)
    return 0


if __name__ == "__main__":
    rc_ = main()
    sys.stdout.flush()
    os._exit(rc_)
