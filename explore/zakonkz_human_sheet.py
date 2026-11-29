# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

SEED = 20261211
N_DRAW = 100
CH = "@zakonkz"
GOLD = HERE.parent / "data" / "annotation" / "sample_for_labeling.parquet"
WAVE2 = HERE.parent / "data" / "annotation" / "wave2" / "wave2_training_labels_extract.parquet"


def allocate(sizes: list[int], n: int, *, proportional: bool = True) -> list[int]:
    if not proportional:
        return [n // len(sizes) + (1 if i < n % len(sizes) else 0) for i in range(len(sizes))]
    q = np.array(sizes, dtype=float) * n / sum(sizes)
    a = np.floor(q).astype(int)
    for i in np.argsort(-(q - a), kind="stable")[: n - a.sum()]:
        a[i] += 1
    return a.tolist()


def labelled_comments(rb) -> pd.DataFrame:
    g = rb.pio.read_parquet(GOLD, columns=["doc_id_v3", "label_sentiment", "label_topic"]).assign(src="gold")
    w = rb.pio.read_parquet(WAVE2, columns=["doc_id_v3", "label_sentiment", "label_topic"]).assign(src="wave2")
    lab = pd.concat([g, w], ignore_index=True)
    lab = lab[lab["label_sentiment"].notna()]
    return lab.sort_values("src").drop_duplicates("doc_id_v3", keep="last")      # wave 2 wins over gold


def main() -> int:
    import news_score as ns
    import r3_pairs as r3
    import run_1_2 as r12
    import run_r_block as rb
    od = rb.OUTS / "zakonkz_human"
    sheet, key = od / "post_tone_sheet.csv", od / "post_tone_key.csv"
    if sheet.exists() or key.exists():
        raise SystemExit("outputs exist; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    lab = labelled_comments(rb)
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "channel_or_portal", "local_day"])
    L = lab.merge(v5, left_on="doc_id_v3", right_on="doc_id", how="inner")
    assert L["local_day"].between(*ns.WINDOW).all()
    zc = L[(L["channel_or_portal"] == CH) & (L["source"] == "telegram_comment")]
    raw = rb.pio.read_parquet(ns.RAW / "zakonkz_comments.parquet", columns=["id", "parent_post_id"]).set_index("id")["parent_post_id"]
    parent = zc["source_id"].str.rsplit(":", n=1).str[1].astype(int).map(raw)
    frame_sids = sorted({f"{CH}:{int(p)}" for p in parent.dropna()})
    if len(zc) != 300 or len(frame_sids) != 272:
        raise SystemExit(f"frame not reproduced: {len(zc)} comments, {len(frame_sids)} posts")
    news = rb.pio.read_parquet(rb.NEWS, columns=["doc_id", "source_id", "local_day", "S"])
    F = news[news["source_id"].isin(frame_sids)].copy()
    if len(F) != 272:
        raise SystemExit(f"{len(F)} frame posts found in the news scores, not 272")
    assert F["local_day"].between(*ns.WINDOW).all()
    F["tercile"] = pd.qcut(F["S"].rank(method="first"), 3, labels=[1, 2, 3]).astype(int)
    sizes = F.groupby("tercile").size().tolist()
    alloc = allocate(sizes, N_DRAW)
    rng = np.random.default_rng(SEED)
    parts = []
    for t, n in zip((1, 2, 3), alloc):
        s = F[F["tercile"] == t].sort_values("doc_id")
        parts.append(s.iloc[rng.choice(len(s), size=n, replace=False)])
    D = pd.concat(parts).iloc[rng.permutation(N_DRAW)].reset_index(drop=True)
    docs = r3.news_posts(None)
    docs = docs[docs["doc_id"].isin(set(D["doc_id"]))]
    assert docs["local_day"].between(*ns.WINDOW).all()
    if len(docs) != N_DRAW:
        raise SystemExit("post texts not found for every drawn post")
    D["text"] = D["doc_id"].map(docs.set_index("doc_id")["text"])
    D["item"] = [f"Z{i + 1:03d}" for i in range(N_DRAW)]
    od.mkdir(parents=True, exist_ok=True)
    D[["item", "text"]].assign(tone="", doubt="").to_csv(sheet, index=False, encoding="utf-8")
    D[["item", "doc_id", "source_id", "tercile"]].to_csv(key, index=False, encoding="utf-8")
    rep = {"label": "@zakonkz post-tone sheet (optional human check of F3); descriptive", "run": r12.identity(),
           "labelled_comments": int(len(zc)), "by_source": zc["src"].value_counts().to_dict(), "frame_posts": 272,
           "tercile_sizes": sizes, "allocation": alloc, "drawn": N_DRAW,
           "comments_under_drawn_posts": int(parent.map(lambda p: f"{CH}:{int(p)}").isin(set(D["source_id"])).sum()),
           "text_chars_quartiles": [float(D["text"].str.len().quantile(q)) for q in (0.25, 0.5, 0.75)],
           "sheet_sha256": hashlib.sha256(sheet.read_bytes()).hexdigest(), "key_sha256": hashlib.sha256(key.read_bytes()).hexdigest()}
    (od / "post_tone_sheet_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in rep.items() if k != "run"}, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
