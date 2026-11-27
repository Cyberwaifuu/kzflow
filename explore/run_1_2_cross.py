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
import run_r_block as rb  # noqa: E402

SMOKE = "--smoke" in sys.argv
ROB = {m: ns.ROOT / "logs" / "scores_robustness" / f"all_documents_v5_sentiment_v1_{m}.parquet" for m in ("mbert_ft", "e5_lr")}
ROB_SHA = {"mbert_ft": "e10cfa4d3ed438ec067bb40f7bc5f057b90621e033ddf4b46bed0c0d60456b05",   # the earlier results map
           "e5_lr": "7c46da40112fea3e06875738b805bc75e23b27c28ffb2a88b83ce378b4cecfd8"}      # WAVE2_DECISIONS:6499 (7c46da40...)
NEWS_E5 = rb.OUTS / "news_scores_e5_lr" / "news_e5_lr.parquet"
OUT_DIR = rb.OUTS / "1_2" / "cross_scorer"
ANALYSES = ("cross_scorer",)


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not SMOKE and (OUT_DIR / "cross_scorer.json").exists():
        raise SystemExit("cross_scorer.json exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    shas = {m: ns.sha256(p) for m, p in ROB.items()}
    if shas != ROB_SHA:
        raise SystemExit(f"robustness scores: SHA-256 ≠ record {shas}")
    smoke_no_news = SMOKE and not NEWS_E5.exists()
    shas["news_e5_lr"] = None if smoke_no_news else ns.sha256(NEWS_E5)
    posts, com, _ = rb.load()
    c, counts = r12.pairs_table(posts, com)
    doc_of_post = posts.set_index("source_id")["doc_id"]
    c["post_doc"] = doc_of_post.reindex(c["post"]).to_numpy()
    v5c = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source_id"], filters=[("source", "==", "telegram_comment")])
    c["comment_doc"] = (c["channel"] + ":" + c["id"].astype(str)).map(v5c.set_index("source_id")["doc_id"]).to_numpy()
    sc = {m: rb.pio.read_parquet(p, columns=["doc_id", "S"]).set_index("doc_id")["S"] for m, p in ROB.items()}
    news_e5 = (rb.pio.read_parquet(NEWS_E5, columns=["doc_id", "S"]).set_index("doc_id")["S"] if not smoke_no_news
               else rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "S"]).set_index("doc_id")["S"])   # smoke stand-in
    for m in ("mbert_ft", "e5_lr"):
        c[f"S_c_{m}"] = c["comment_doc"].map(sc[m]).to_numpy()
        c[f"S_p_{m}"] = c["post_doc"].map(sc[m]).to_numpy()
    news = c["host"] == "news"
    c.loc[news, "S_p_e5_lr"] = c.loc[news, "post_doc"].map(news_e5).to_numpy()
    c.loc[news, "S_p_mbert_ft"] = np.nan                       # news posts are not in v5; mbert_ft not applied
    out = {"label": "1.2 shared scorer error; main specification; post hoc", "run": r12.identity(), "inputs_sha256": shas,
           "missing": {k: int(c[k].isna().sum()) for k in c.columns if k.startswith("S_")}, "results": {}}
    combos = {"blogger": [("xlmr_ft", "xlmr_ft"), ("xlmr_ft", "mbert_ft"), ("mbert_ft", "xlmr_ft"),
                          ("xlmr_ft", "e5_lr"), ("e5_lr", "xlmr_ft")],
              "news": [("xlmr_ft", "xlmr_ft"), ("xlmr_ft", "e5_lr"), ("e5_lr", "xlmr_ft")]}
    for part in ("discovery", "check"):
        for host, pairs in combos.items():
            m = c[(c["part"] == part) & (c["host"] == host) & (c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR)]
            res = {}
            for mp, mc in pairs:
                sp = "S_p" if mp == "xlmr_ft" else f"S_p_{mp}"
                scn = "S_c" if mc == "xlmr_ft" else f"S_c_{mc}"
                s = m.assign(S_p=m[sp], S_c=m[scn]).dropna(subset=["S_p", "S_c"])
                r = r12.fit(s, f"{part}|{host}|post {mp}|comment {mc}")
                r["rows_missing_score"] = int(len(m) - len(s))
                res[f"post {mp} | comment {mc}"] = r
            base = res["post xlmr_ft | comment xlmr_ft"]["b"]
            cross = [v for k, v in res.items() if k != "post xlmr_ft | comment xlmr_ft"]
            ok = all(np.sign(v["b"]) == np.sign(base) and (v["ci95_post"][0] > 0 or v["ci95_post"][1] < 0) for v in cross)
            res["reading"] = ("robust to shared scorer error" if ok else "not separable from shared scorer error") + \
                (" (e5_lr only; mbert_ft not applied to news posts)" if host == "news" else "")
            out["results"][f"{part}|{host}"] = res
    if SMOKE:
        print(json.dumps({"smoke": "ok", "missing": out["missing"]}), flush=True)
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f = OUT_DIR / "cross_scorer.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f, ns.sha256(f), flush=True)
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
