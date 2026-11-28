# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THEMES = {"wages and pensions": {"weighted_precision": 0.70, "government_weighted_precision": 0.70},
          "base rate": {"weighted_precision": 0.80, "government_weighted_precision": 0.80}}
if "--currency" in sys.argv:                                   # G11 (R.12, 2026-11-29)
    THEMES = {"exchange rate": {"weighted_precision": 0.66, "government_weighted_precision": 0.56}}
OUT_NAME = "g6_persistence_currency.json" if "--currency" in sys.argv else "g6_persistence.json"
COV_V2_SHA = "728767c9335f26b5ef0db974ee44755d7edac8dc3a3c078d461c4a5142f193ae"


def half_life(v: np.ndarray, *, baseline: bool = True, q: float = 0.95, merge: int = 7) -> dict:
    v = np.asarray(v, dtype=float)
    med = np.median(v) if baseline else 0.0
    cut = np.quantile(v, q)
    spikes, last = [], -10 ** 9
    for t in np.flatnonzero(v > cut):
        if t - last > merge:
            spikes.append(t)
            last = t
    hl, open_ = [], 0
    for t in spikes:
        top = v[t] - med
        j = next((j for j in range(1, len(v) - t) if v[t + j] - med < 0.5 * top), None)
        if j is None:
            open_ += 1
        else:
            hl.append(j)
    return {"spikes": len(spikes), "resolved": len(hl), "not_resolved_by_window_end": open_,
            "median_half_life_days": float(np.median(hl)) if hl else None, "cut_95": float(cut), "median_V": float(med)}


def lag1(v: np.ndarray) -> float:
    v = np.asarray(v, dtype=float)
    return float(np.corrcoef(v[1:], v[:-1])[0, 1]) if v.std() > 0 else None


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r2_keywords as rk
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "g6" / OUT_NAME
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    covf = rb.OUTS / "topics_checks" / "keyword_coverage_v2.json"
    if ns.sha256(covf) != COV_V2_SHA or ns.sha256(rb.V5) != rb.V5_SHA or ns.sha256(rb.NEWS) != rb.NEWS_SHA:
        raise SystemExit("inputs: SHA-256 ≠ record")
    cov = json.loads(covf.read_text(encoding="utf-8"))
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "actor_type", "language", "local_day", "p_on_topic", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    fr = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        assert dn["local_day"].min() >= ns.WINDOW[0] and dn["local_day"].max() <= ns.WINDOW[1]
        fr.append(dn[["doc_id", "source_id", "language", "local_day", "text"]])
    news = pd.concat(fr, ignore_index=True)
    news = news.assign(p_on_topic=news["doc_id"].map(rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "p_on_topic"]).set_index("doc_id")["p_on_topic"]),
                       actor_type="news", source="news_post")
    on = v5[v5["p_on_topic"] >= rb.THR]
    posts = pd.concat([on[on["source"] == "telegram_post"], news[news["p_on_topic"] >= rb.THR]], ignore_index=True)
    sel = {t: rk.PATTERNS[t] for t in THEMES}
    posts["themes"] = [rk.match(t, sel) for t in posts["text"]]
    P, com, _ = rb.load()
    sid2doc = v5[v5["source"] == "telegram_comment"].set_index("source_id")["doc_id"]
    com = com.assign(comment_doc=(com["channel"] + ":" + com["id"].astype(str)).map(sid2doc))
    cmt = on[on["source"] == "telegram_comment"].set_index("doc_id")
    com = com[com["comment_doc"].isin(cmt.index)]
    psid = com["channel"] + ":" + com["parent_post_id"].astype(str)
    pinfo = P.set_index("source_id")
    com = com.assign(parent_doc=pinfo["doc_id"].reindex(psid).to_numpy(), parent_host=pinfo["host"].reindex(psid).to_numpy())
    under = com[com["parent_host"].isin(["government", "news"]) & com["parent_doc"].notna()]
    texts = pd.concat([v5[["doc_id", "text"]], news[["doc_id", "text"]]]).drop_duplicates("doc_id").set_index("doc_id")["text"]
    pth = {d: rk.match(texts.get(d), sel) for d in under["parent_doc"].unique()}
    mass = pd.DataFrame({"layer": "mass", "local_day": cmt["local_day"].reindex(under["comment_doc"]).to_numpy(),
                         "themes": [pth[d] for d in under["parent_doc"]]})
    allx = pd.concat([pd.DataFrame({"layer": posts["actor_type"], "local_day": posts["local_day"], "themes": posts["themes"]}), mass], ignore_index=True)
    days = pd.date_range(ns.WINDOW[0], ns.WINDOW[1]).strftime("%Y-%m-%d")
    res = {"label": ("G11 currency" if "--currency" in sys.argv else "G6") + " attention persistence, keyword version; descriptive, post hoc",
           "run": r12.identity(), "themes": {}}
    for t, prec in THEMES.items():
        row = {"precision": prec}
        for ly in ("government", "blogger", "mass"):
            s = allx[(allx["layer"] == ly) & allx["themes"].map(lambda d, t=t: t in d)]
            if len(s) != cov["size_table"][t][ly]["documents"]:
                raise SystemExit(f"{t}|{ly}: {len(s)} documents ≠ coverage v2 {cov['size_table'][t][ly]['documents']}")
            v = np.log1p(s.groupby("local_day").size().reindex(days).fillna(0).to_numpy(float))
            row[ly] = {"documents": int(len(s)), "days_with_documents": int((v > 0).sum()), "lag1_autocorrelation": lag1(v),
                       **half_life(v)}
        res["themes"][t] = row
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
