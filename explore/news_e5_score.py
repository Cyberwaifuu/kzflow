# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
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

FINAL = ns.ROOT / "models" / "sentiment_v1" / "robustness" / "e5_lr"
REC_E5 = ns.ROOT / "logs" / "scores_robustness" / "all_documents_v5_sentiment_v1_e5_lr.parquet"
OUT_DIR = rb.OUTS / "news_scores_e5_lr"
OUT = OUT_DIR / "news_e5_lr.parquet"
SEED = 20261127
N_GUARD = 300


def scorer():
    import sentiment_cv as sc
    import sentiment_final as sf
    emb: dict[str, np.ndarray] = {}
    builder = sf.lr_builder(lambda units: (lambda u: np.stack([emb[i] for i in u["unit_id"]]).astype(np.float64)),
                            sc.make_e5_lr)
    rec, fitted = sf.load_final(FINAL, builder)

    def score(docs: pd.DataFrame, E: np.ndarray) -> pd.DataFrame:
        """docs (doc_id, language, text) in order, E their whole-text unit vectors (store convention)."""
        units = sf.v5_units(docs[["doc_id", "language", "text"]])
        emb.clear()
        emb.update(dict(zip(units["unit_id"], (E[k] for k in range(len(E))))))
        if units["doc_id_v3"].astype(str).tolist() != docs["doc_id"].astype(str).tolist():
            raise ValueError("units out of document order")
        p, _ = sf.score_units(builder, fitted, units, docs["doc_id"].tolist())
        return pd.DataFrame({"doc_id": docs["doc_id"].to_numpy(), "p_neg": p[:, 0], "p_neu": p[:, 1], "p_pos": p[:, 2],
                             "S": p[:, 2] - p[:, 0]})
    return rec, score


def needed_news_posts() -> tuple[pd.DataFrame, dict]:
    posts, com, _ = rb.load()
    c, _ = r12.pairs_table(posts, com)
    src = posts.set_index("source_id")["doc_id"]
    ids = set(src.reindex(c.loc[c["host"] == "news", "post"]).dropna())
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    frames = []
    for f in ns.news_files():
        d, _ = ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)
        frames.append(d[d["doc_id"].isin(ids)][["doc_id", "language", "text", "local_day"]])
    docs = pd.concat(frames, ignore_index=True)
    assert docs["local_day"].min() >= ns.WINDOW[0] and docs["local_day"].max() <= ns.WINDOW[1]
    return docs, {"news_posts_hosting_pairs": len(ids), "found_in_news_files": int(len(docs)),
                  "by_language": docs["language"].value_counts().to_dict()}


def guards(score) -> dict:
    rng = np.random.default_rng(SEED)
    rec = rb.pio.read_parquet(REC_E5, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "language", "text", "local_day"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    v5 = v5[v5["text"].map(lambda t: isinstance(t, str))]
    pick = v5.iloc[rng.choice(len(v5), size=N_GUARD, replace=False)].reset_index(drop=True)
    store = r3.store_rows(pick["doc_id"].tolist())
    E = np.stack(store.reindex(pick["doc_id"]).to_numpy())
    s = score(pick, E).set_index("doc_id")["S"]
    dS = float(np.max(np.abs(s - rec.reindex(s.index))))
    posts = v5[v5["source"] == "telegram_post"]
    pick2 = posts.iloc[rng.choice(len(posts), size=r3.N_CONTROL, replace=False)]
    ctl = r3.control(pick2, r3.store_rows(pick2["doc_id"].tolist()), np.random.default_rng(SEED + 1))
    out = {"scoring_path_v5_docs": N_GUARD, "scoring_path_max_abs_dS_vs_recorded": dS,
           "by_source": pick["source"].value_counts().to_dict(), "encoder_control": ctl}
    if dS > 1e-6 or ctl["share_within_store_tolerance"] < 1.0:
        raise SystemExit(f"guard failed: {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not a.limit and OUT.exists():
        raise SystemExit(f"{OUT} exists; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (r3.STORE, r3.STORE_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    t0 = time.time()
    rec, score = scorer()
    g = guards(score)
    docs, counts = needed_news_posts()
    if a.limit:
        docs = docs.iloc[:a.limit]
    t1 = time.time()
    E = r3.encode_docs(docs)
    t_enc = time.time() - t1
    out = score(docs, E)
    summary = {"label": "e5_lr scores of news posts hosting 1.2 pairs; inference only, nothing trained",
               "run": r12.identity(), "final_model": {"dir": str(FINAL.relative_to(ns.ROOT)), "files": rec["files"],
                                                      "final_commit": rec.get("run_identity", {}).get("git_commit")},
               "guards": g, **counts, "scored": int(len(out)), "nulls_S": int(out["S"].isna().sum()),
               "seconds_encode": round(t_enc, 1), "seconds_per_post": round(t_enc / max(len(docs), 1), 4),
               "seconds_total": round(time.time() - t0, 1)}
    if a.limit:
        print(json.dumps({k: v for k, v in summary.items() if k not in ("run", "final_model")}, ensure_ascii=False, default=str))
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rb.pio.to_parquet(out, OUT, index=False)
    summary["output_sha256"] = ns.sha256(OUT)
    (OUT_DIR / "news_e5_lr_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, summary["output_sha256"], OUT_DIR / "news_e5_lr_summary.json", ns.sha256(OUT_DIR / "news_e5_lr_summary.json"))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
