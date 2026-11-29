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

PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"
SEED, B = 20261213, 9999


def gov_or_news_first(fl: pd.Series) -> pd.Series:
    return fl.map(lambda s: "blogger" not in s.split("+"))


def primary(sh: pd.Series, *, boot: bool = True) -> dict:
    from scipy.stats import binomtest
    x = sh.dropna().to_numpy(float)
    pos = int((x > 0).sum())
    out = {"stories": int(len(x)), "median_share": float(np.median(x)), "mean_share": float(np.mean(x)),
           "stories_with_positive_share": pos, "share_of_stories_positive": float(pos / len(x)),
           "p_sign": float(binomtest(pos, len(x), 0.5).pvalue), "sign": "majority positive" if pos * 2 > len(x) else "majority zero"}
    if boot:
        rng = np.random.default_rng(SEED)
        med = np.array([np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(B)])
        out["ci95_median"] = [float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))]
    return out


def describe(t: pd.DataFrame) -> dict:
    return {"stories": int(len(t)), "median_share_before": float(t["share_before_first_blogger"].median()),
            "mean_share_before": float(t["share_before_first_blogger"].mean()),
            "median_share_under_blogger": float(t["share_under_blogger"].median()),
            "mean_share_under_blogger": float(t["share_under_blogger"].mean()), "comments": int(t["comments"].sum())}


def main() -> int:
    import h_stories as hs
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / f"h1_{PART}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    mem = hs.story_posts(rb)
    key = posts.dropna(subset=["doc_id"]).set_index("doc_id")[["channel", "id"]]
    mem = mem[mem["doc_id"].isin(key.index)].copy()
    mem["key"] = list(zip(key.loc[mem["doc_id"], "channel"], key.loc[mem["doc_id"], "id"]))
    C = com[["key", "ts", "channel"]]
    S, c = hs.story_table(mem, C)
    T = hs.h1_shares(S, c)
    T["part"] = T["day0"].map(rb.part)
    T = T[(T["part"] == PART) & (T["comments"] > 0)]
    G = T[gov_or_news_first(T["first_layer"])]
    res = {"label": f"H1 mass talk before bloggers, {PART} part; primary (H family)", "run": r12.identity(),
           "counts": {"g1_posts_with_key": int(len(mem)), "stories": int(S.index.size), "stories_news_and_blogger": int((S["has_news"] & S["has_blogger"]).sum()),
                      "dropped_touching_exclusions": int((S["has_news"] & S["has_blogger"] & S["excl"]).sum()),
                      f"{PART}_stories_with_comments": int(len(T)), "first_layer": T["first_layer"].value_counts().to_dict()},
           "H1_primary": primary(G["share_before_first_blogger"]),
           "secondary_by_first_layer": {fl: describe(t) for fl, t in T.groupby("first_layer")},
           "secondary_gov_or_news_first": describe(G)}
    loo = {}
    for ch in sorted(mem["channel"].unique()):
        S2, c2 = hs.story_table(mem[mem["channel"] != ch], C[C["channel"] != ch])
        T2 = hs.h1_shares(S2, c2)
        T2 = T2[(T2["day0"].map(rb.part) == PART) & (T2["comments"] > 0)]
        G2 = T2[gov_or_news_first(T2["first_layer"])]
        loo[ch] = primary(G2["share_before_first_blogger"], boot=False) if len(G2) else None
    res["leave_one_channel_out"] = {ch: (None if v is None else {k: v[k] for k in ("stories", "median_share", "share_of_stories_positive", "p_sign")})
                                    for ch, v in loo.items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
