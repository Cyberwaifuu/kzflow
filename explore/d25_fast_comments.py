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

FAST_H = 60 / 3600
SHARE_MIN, FIRST_K = 0.2, 3
H3_SHA = "f87be283a1ee03f52e125145a650fbd74154e55a90262aa59e7afc87d4fcdd8d"
R5_SHA_FILE = "r_block/discovery/r5.json"


def regular_first(c: pd.DataFrame, *, first_k: int = FIRST_K, share_min: float = SHARE_MIN, by_channel: bool = True) -> set:
    """c: comments with channel, key, ts, user_hash. Returns {(channel, hash)} (by_channel) of regular first commenters."""
    c = c[c["user_hash"] != "anon"].sort_values("ts")
    first = c.groupby("key").head(first_k).drop_duplicates(["key", "user_hash"])
    if by_channel:
        n_posts = c.groupby("channel")["key"].nunique()
        cnt = first.groupby(["channel", "user_hash"]).size()
        share = cnt / n_posts.reindex(cnt.index.get_level_values(0)).to_numpy()
        return set(share[share >= share_min].index)
    cnt = first.groupby("user_hash").size() / c["key"].nunique()
    return {(ch, h) for h in cnt[cnt >= share_min].index for ch in c["channel"].unique()}


def h3_rerun(posts, com, h3, g9, rb, rm, part: str = "discovery"):
    c = com[(com["dh"] > 0) & (com["dh"] <= h3.T_MAX)]
    arr = c.groupby("key")["dh"].apply(lambda s: np.sort(s.to_numpy()))
    p = posts[posts["in_span"] & (posts["local_day"] <= h3.LAST) & ~posts["local_day"].between(*h3.EXCL7)].copy()
    p["n7"] = [len(arr[k]) if k in arr.index else 0 for k in zip(p["channel"], p["id"])]
    p = p[(p["n7"] >= h3.MIN_C) & (p["part"] == part)].copy()
    p["half_life_h"] = [h3.half_life(arr[k]) for k in zip(p["channel"], p["id"])]
    d = p[p["host"].isin(["blogger", "news"])]
    X, names = g9.design_g9(d, rb)
    keep = rm.full_rank_columns(X, np.ones(len(d)), d["chday"].to_numpy())
    X, kept = X[:, keep], [n for n, k in zip(names, keep) if k]
    r = h3.wcr_p(np.log(d["half_life_h"].to_numpy(float)), X, d["chday"].to_numpy(), d["channel"].to_numpy(), kept.index("on_topic"))
    q = (0.1, 0.25, 0.5, 0.75, 0.9)
    return {"posts": int(len(d)), "estimate": r["estimate"], "ratio_of_median_half_lives": float(np.exp(r["estimate"])), "p": r["p"],
            "quantiles_by_layer": {h: {str(x): float(g["half_life_h"].quantile(x)) for x in q} for h, g in d.groupby("host")}}


def r5_short(r: dict) -> dict:
    return {"posts": r["posts"], "comments": r["comments"],
            "by_host": {h: {"median_t_median_h": v["median_t_median_h"], "mean_share_0_1h": v["mean_share_0_1h"]}
                        for h, v in r["by_host"].items()},
            "cumulative_1h": {k: v["1h"] for k, v in r["cumulative_arrival_share"].items() if k.startswith("host=")}}


def main() -> int:
    import g9_economic as g9
    import h3_decay as h3
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    O = rb.OUTS
    out = O / "h" / "d25_fast_comments.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (O / "h" / "h3_discovery.json", H3_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    host = posts.set_index(["channel", "id"])["host"]
    com = com[com["dh"] >= 0].copy()
    com["host"] = host.reindex(pd.MultiIndex.from_tuples(com["key"])).to_numpy()
    com["fast"] = com["dh"] <= FAST_H
    res = {"label": "D25: comments within 60 s of their post; sensitivity of R5 and H3 (no new primary)", "run": r12.identity()}
    res["item1"] = {"comments": int(len(com)), "fast": int(com["fast"].sum()), "share_fast": float(com["fast"].mean()),
                    "by_layer": {h: {"comments": int(len(g)), "share_fast": float(g["fast"].mean())} for h, g in com.groupby("host")},
                    "by_channel": {ch: {"layer": g["host"].iloc[0], "comments": int(len(g)), "fast": int(g["fast"].sum()),
                                        "share_fast": float(g["fast"].mean())} for ch, g in com.groupby("channel")}}
    f = com[com["fast"]].copy()
    texts = []
    for ch, g in f.groupby("channel"):
        raw = rb.pio.read_parquet(ns.RAW / f"{ch.lstrip('@')}_comments.parquet", columns=["id", "date", "text"])
        raw = raw[raw["id"].isin(set(g["id"]))]
        assert pd.to_datetime(raw["date"], utc=True).dt.tz_convert("Etc/GMT-5").dt.strftime("%Y-%m-%d").between(*ns.WINDOW).all()
        texts.append(raw.assign(channel=ch)[["channel", "id", "text"]])
    T = pd.concat(texts).drop_duplicates(["channel", "id"])
    f = f.merge(T, on=["channel", "id"], how="left")
    txt = f["text"].fillna("").str.strip()
    vc = f["user_hash"].value_counts()
    reg = regular_first(com)
    is_reg = pd.Series([(c, h) in reg for c, h in zip(com["channel"], com["user_hash"])], index=com.index)
    fr = pd.Series([(c, h) in reg for c, h in zip(f["channel"], f["user_hash"])])
    res["item2"] = {"fast_comments": int(len(f)), "anon_share": float((f["user_hash"] == "anon").mean()),
                    "authors": int(vc.size), "top1_author_share": float(vc.iloc[0] / len(f)), "top10_authors_share": float(vc.iloc[:10].sum() / len(f)),
                    "median_text_chars": float(txt.str.len().median()), "empty_text_share": float((txt == "").mean()),
                    "exact_duplicate_text_share": float(txt[txt != ""].duplicated(keep=False).mean()),
                    "regular_first_commenters": {"rule": f"non-anon hash among the first {FIRST_K} commenters on ≥ {SHARE_MIN:.0%} of a channel's posts with comments",
                                                 "count": len(reg), "channels": sorted({c for c, _ in reg}),
                                                 "by_channel": pd.Series([c for c, _ in reg]).value_counts().to_dict() if reg else {},
                                                 "share_of_all_comments": float(is_reg.mean()), "share_of_fast_comments": float(fr.mean())}}
    rec5 = json.loads((O / R5_SHA_FILE).read_text(encoding="utf-8"))
    base5 = rb.r5(posts, com)
    if base5["posts"] != rec5["posts"] or base5["comments"] != rec5["comments"]:
        raise SystemExit("recorded R5 not reproduced")
    rec3 = json.loads((O / "h" / "h3_discovery.json").read_text(encoding="utf-8"))["H3_main"]
    base3 = h3_rerun(posts, com, h3, g9, rb, rm)
    if abs(base3["estimate"] - rec3["estimate"]) > 1e-9 or base3["p"] != rec3["p"]:
        raise SystemExit("recorded H3 not reproduced")
    res["item3"] = {"R5": {"recorded": r5_short(base5), "without_fast": r5_short(rb.r5(posts, com[~com["fast"]])),
                           "without_regular_first": r5_short(rb.r5(posts, com[~is_reg]))},
                    "H3": {"recorded": base3, "without_fast": h3_rerun(posts, com[~com["fast"]], h3, g9, rb, rm),
                           "without_regular_first": h3_rerun(posts, com[~is_reg], h3, g9, rb, rm)}}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
