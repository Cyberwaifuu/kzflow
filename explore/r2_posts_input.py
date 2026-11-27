# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import r3_pairs as r3  # noqa: E402
import run_1_2 as r12  # noqa: E402
import run_r_block as rb  # noqa: E402

REC_IN = rb.OUTS / "topics" / "input" / "topic_input.parquet"
REC_IN_SHA = "ce3d554f09130e049d594a3ffb3bb3fa0a87c0c223142f4c591293d20a7a0771"
BASE = rb.OUTS / "topics_posts_only"
OUT_DIR = BASE / "input"
SEED = 20261129


def coverage_inputs(base: Path = BASE, inp: Path = OUT_DIR) -> dict:
    return {"posts_only_doc_topics": ns.sha256(base / "doc_topics.parquet"),
            "comment_parents": ns.sha256(inp / "comment_parents.parquet")}


def coverage_frame(base: Path = BASE, inp: Path = OUT_DIR, smoke_ok: bool = False) -> pd.DataFrame:
    """Documents of the posts-only version with their topic: on-topic government and blogger posts, on-topic news
    posts, and on-topic comments under government and news posts with their parent's topic (mass)."""
    dt = rb.pio.read_parquet(base / "doc_topics.parquet")
    cp = rb.pio.read_parquet(inp / "comment_parents.parquet")
    role = rb.pio.read_parquet(inp / "topic_input.parquet", columns=["doc_id", "role"]).set_index("doc_id")["role"]
    dt = dt.assign(role=dt["doc_id"].map(role))
    posts = dt[dt["role"] != "parent_only"][["doc_id", "layer", "local_day", "language", "topic"]]
    top = dt.set_index("doc_id")["topic"]
    cm = cp[cp["parent_host"].isin(["government", "news"])]
    no_doc = cm["parent_doc"].isna()                      # parent post without a document (not scored): dropped, counted
    n_no_doc = int(no_doc.sum())
    cm = cm[~no_doc]
    cm = cm.assign(topic=cm["parent_doc"].map(top).astype("Int64"))
    if smoke_ok:
        cm = cm[cm["topic"].notna()]
    if cm["topic"].isna().any():
        raise SystemExit(f"{int(cm['topic'].isna().sum())} comments without a parent topic")
    mass = pd.DataFrame({"doc_id": cm["comment_doc"], "layer": "mass", "local_day": cm["local_day"],
                         "language": cm["language"], "topic": cm["topic"].astype(int)})
    out = pd.concat([posts, mass], ignore_index=True)
    out.attrs["comments_dropped_parent_without_document"] = n_no_doc
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, help="smoke: scratch directory")
    ap.add_argument("--limit-news", type=int, help="smoke: encode only this many news posts")
    a = ap.parse_args(argv)
    global OUT_DIR
    if a.limit_news and not a.out:
        raise SystemExit("--limit-news needs --out")
    OUT_DIR = a.out or OUT_DIR
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if (OUT_DIR / "topic_input.parquet").exists():
        raise SystemExit("posts-only input exists; never overwritten")
    for pth, h in ((REC_IN, REC_IN_SHA), (rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA), (r3.STORE, r3.STORE_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    import embed_store as es
    import pyarrow as pa
    t0 = time.time()
    rec = rb.pio.read_table(REC_IN)
    meta = rec.drop(["emb"]).to_pandas()
    E_rec = np.asarray(rec.column("emb").combine_chunks().flatten().to_numpy(zero_copy_only=False), dtype=np.float32).reshape(len(meta), -1)
    is_post = meta["layer"].isin(["government", "blogger"]).to_numpy()
    posts = meta[is_post].assign(role=np.where(meta.loc[is_post, "is_fit"], "fit", "assign_on_topic"))
    E_posts = E_rec[is_post]
    # comments -> parent posts
    P, com, _ = rb.load()
    v5c = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source_id", "language", "local_day"], filters=[("source", "==", "telegram_comment")])
    c_on = meta[meta["layer"] == "mass"][["doc_id", "language", "local_day"]]
    sid2doc = v5c.set_index("source_id")["doc_id"]
    com = com.assign(comment_doc=(com["channel"] + ":" + com["id"].astype(str)).map(sid2doc))
    com = com[com["comment_doc"].isin(set(c_on["doc_id"]))]
    pinfo = P.set_index("source_id")
    psid = com["channel"] + ":" + com["parent_post_id"].astype(str)
    cp = pd.DataFrame({"comment_doc": com["comment_doc"].to_numpy(), "parent_doc": pinfo["doc_id"].reindex(psid).to_numpy(),
                       "parent_host": pinfo["host"].reindex(psid).to_numpy()})
    cp = cp.merge(c_on, left_on="comment_doc", right_on="doc_id", how="left").drop(columns="doc_id")
    counts = {"on_topic_comments": int(len(c_on)), "with_in_window_parent": int(len(cp)),
              "by_parent_host": cp["parent_host"].value_counts(dropna=False).to_dict()}
    # parents needed (government and news hosts) that are not already on-topic posts
    need = cp[cp["parent_host"].isin(["government", "news"])]["parent_doc"].dropna().unique()
    have = set(posts["doc_id"])
    # news posts: on-topic ones and needed parents
    nsc = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "p_on_topic"])
    news_on = set(nsc.loc[nsc["p_on_topic"] >= rb.THR, "doc_id"])
    all_news = set(nsc["doc_id"])
    news_ids = news_on | {d for d in need if d in all_news}
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    frames = []
    for f in ns.news_files():
        dn, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        frames.append(dn[dn["doc_id"].isin(news_ids)][["doc_id", "language", "text", "local_day"]])
    news = pd.concat(frames, ignore_index=True).sort_values("doc_id").reset_index(drop=True)
    if a.limit_news:
        news = news.iloc[:a.limit_news].reset_index(drop=True)
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    t_enc = time.time()
    E_news = r3.encode_docs(news)
    t_enc = time.time() - t_enc
    texts_news, units_news = es.doc_units(news[["doc_id", "language", "text"]])
    news_rows = pd.DataFrame({"doc_id": news["doc_id"], "layer": "news", "source": "news_post", "language": news["language"],
                              "local_day": news["local_day"], "p_on_topic": news["doc_id"].map(nsc.set_index("doc_id")["p_on_topic"]),
                              "group": -1, "agreement": False, "is_fit": False, "unit": units_news, "text_unit": texts_news,
                              "role": np.where(news["doc_id"].isin(news_on), "news_on_topic", "parent_only")})
    # government parent posts outside the on-topic set (v5, any relevance)
    gov_need = [d for d in need if d not in have and d not in news_ids]
    v5p = rb.pio.read_parquet(rb.V5, columns=["doc_id", "actor_type", "source", "language", "local_day", "p_on_topic", "text"],
                              filters=[("doc_id", "in", sorted(gov_need))]) if gov_need else pd.DataFrame()
    if len(v5p):
        assert v5p["local_day"].min() >= ns.WINDOW[0] and v5p["local_day"].max() <= ns.WINDOW[1]
        v5p = v5p.sort_values("doc_id").reset_index(drop=True)
        tx, un = es.doc_units(v5p[["doc_id", "language", "text"]])
        st = r3.store_rows(v5p["doc_id"].tolist())
        E_gov = np.stack(st.reindex(v5p["doc_id"]).to_numpy()).astype(np.float32)
        gov_rows = pd.DataFrame({"doc_id": v5p["doc_id"], "layer": v5p["actor_type"], "source": v5p["source"],
                                 "language": v5p["language"], "local_day": v5p["local_day"], "p_on_topic": v5p["p_on_topic"],
                                 "group": -1, "agreement": False, "is_fit": False, "unit": un, "text_unit": tx, "role": "parent_only"})
    else:
        E_gov, gov_rows = np.zeros((0, E_rec.shape[1]), np.float32), pd.DataFrame()
    missing = sorted(set(need) - have - set(news["doc_id"]) - set(gov_rows["doc_id"] if len(gov_rows) else []))
    if missing and not a.limit_news:
        raise SystemExit(f"{len(missing)} needed parent posts not found, e.g. {missing[:5]}")
    # encoder guard
    v5posts = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "language", "text"], filters=[("source", "==", "telegram_post")])
    pick = v5posts.iloc[np.random.default_rng(SEED).choice(len(v5posts), size=r3.N_CONTROL, replace=False)]
    ctl = r3.control(pick, r3.store_rows(pick["doc_id"].tolist()), np.random.default_rng(SEED + 1))
    if ctl["share_within_store_tolerance"] < 1.0:
        raise SystemExit(f"encoder control failed: {ctl}")
    cols = ["doc_id", "layer", "source", "language", "local_day", "p_on_topic", "group", "agreement", "is_fit", "unit",
            "text_unit", "role"]
    tbl = pd.concat([posts[cols], news_rows[cols]] + ([gov_rows[cols]] if len(gov_rows) else []), ignore_index=True)
    E = np.vstack([E_posts, E_news, E_gov]).astype(np.float32)
    if tbl["doc_id"].duplicated().any():
        raise SystemExit("duplicate documents in the posts-only input")
    table = pa.Table.from_pandas(tbl, preserve_index=False).append_column(
        "emb", pa.FixedSizeListArray.from_arrays(pa.array(E.reshape(-1), pa.float32()), E.shape[1]))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rb.pio.write_table(table, OUT_DIR / "topic_input.parquet")
    rb.pio.to_parquet(cp, OUT_DIR / "comment_parents.parquet", index=False)
    summary = {"label": "R2 posts-only input (D18 fallback, stage A)", "run": r12.identity(),
               "inputs_sha256": {"record_input": REC_IN_SHA, "v5_scored_v1": rb.V5_SHA, "news_scores": rb.NEWS_SHA, "store": r3.STORE_SHA},
               "rows": int(len(tbl)), "by_role": tbl["role"].value_counts().to_dict(),
               "fit_by_layer": tbl[tbl["is_fit"]]["layer"].value_counts().to_dict(),
               "fit_by_language": tbl[tbl["is_fit"]]["language"].value_counts().to_dict(),
               "by_layer_role": {f"{a}|{b}": int(v) for (a, b), v in tbl.groupby(["layer", "role"]).size().items()},
               "comments": counts, "news_encoded": int(len(news)), "seconds_encode": round(t_enc, 1),
               "encoder_control": ctl, "nulls": tbl.drop(columns=["text_unit"]).isna().sum().to_dict(),
               "seconds": round(time.time() - t0, 1)}
    summary["output_sha256"] = ns.sha256(OUT_DIR / "topic_input.parquet")
    summary["comment_parents_sha256"] = ns.sha256(OUT_DIR / "comment_parents.parquet")
    (OUT_DIR / "topic_input_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "run"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
