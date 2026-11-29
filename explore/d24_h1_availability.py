# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

H1_SHA = "66a292761d79b3b2718836f536515209c962f1176b71843f52d3337ba05f1e4f"
PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"


def first_had_comments(P: pd.DataFrame, *, any_first: bool = True) -> pd.Series:
    """P: story posts within 48 h with hstory, ts, t0, in_span; per story: a first post in its channel's comment span."""
    f = P[P["ts"] == P["t0"]]
    if not any_first:
        f = f.sort_values(["hstory", "doc_id"]).groupby("hstory").head(1)
    return f.groupby("hstory")["in_span"].any()


def main() -> int:
    import h1_mass_first as h1
    import h_stories as hs
    import news_score as ns
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / ("d24_h1_availability.json" if PART == "discovery" else f"d24_h1_availability_{PART}.json")
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    pins = ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)) + (((rb.OUTS / "h" / "h1_discovery.json", H1_SHA),) if PART == "discovery" else ())
    for pth, h in pins:
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    rec = json.loads((rb.OUTS / "h" / f"h1_{PART}.json").read_text(encoding="utf-8"))["H1_primary"]
    posts, com, info = rb.load()
    mem = hs.story_posts(rb)
    pk = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    mem = mem[mem["doc_id"].isin(pk.index)].copy()
    mem["key"] = list(zip(pk.loc[mem["doc_id"], "channel"], pk.loc[mem["doc_id"], "id"]))
    mem["in_span"] = pk.loc[mem["doc_id"], "in_span"].to_numpy()
    C = com[["key", "ts", "channel"]]

    def run(m, c_):
        S, c = hs.story_table(m, c_)
        T = hs.h1_shares(S, c)
        P = m.assign(t0=m.groupby("hstory")["ts"].transform("min"))
        T["first_had_comments"] = first_had_comments(P[P["ts"] <= P["t0"] + hs.H48]).reindex(T.index).to_numpy()
        T = T[(T["day0"].map(rb.part) == PART) & (T["comments"] > 0)]
        return T[h1.gov_or_news_first(T["first_layer"])]
    G = run(mem, C)
    full = h1.primary(G["share_before_first_blogger"], boot=False)
    if full["stories"] != rec["stories"] or abs(full["median_share"] - rec["median_share"]) > 1e-12:
        raise SystemExit("recorded H1 not reproduced")
    res = {"part": PART, "label": "D24: H1 by comment availability of the first channel; venue shares (descriptive, no new primary)", "run": r12.identity(),
           "h1_reproduced": {k: full[k] for k in ("stories", "median_share", "share_of_stories_positive")}, "groups": {}}
    for flag, name in ((True, "first_channel_had_comments"), (False, "first_channel_had_no_comments")):
        g = G[G["first_had_comments"] == flag]
        res["groups"][name] = {**(h1.primary(g["share_before_first_blogger"]) if len(g) else {"stories": 0}),
                               "by_first_layer": g["first_layer"].value_counts().to_dict(),
                               "median_share_under_blogger": float(g["share_under_blogger"].median()) if len(g) else None}
    loo = {}
    for ch in sorted(mem["channel"].unique()):
        g2 = run(mem[mem["channel"] != ch], C[C["channel"] != ch])
        g2 = g2[g2["first_had_comments"] == True]                                      # noqa: E712
        loo[ch] = None if g2.empty else {k: v for k, v in h1.primary(g2["share_before_first_blogger"], boot=False).items()
                                         if k in ("stories", "median_share", "share_of_stories_positive", "p_sign", "sign")}
    res["groups"]["first_channel_had_comments"]["leave_one_channel_out"] = loo
    spans = info["channels_with_span"]
    news_ch = sorted(posts.loc[posts["host"] == "news", "channel"].unique())
    res["news_channels"] = {"with_comment_span": {c: spans[c] for c in news_ch if c in spans},
                            "without_comment_span": [c for c in news_ch if c not in spans]}
    host = posts.set_index(["channel", "id"])["host"]
    ch = host.reindex(pd.MultiIndex.from_tuples(com["key"])).to_numpy()
    pc, cc = posts["host"].value_counts(), pd.Series(ch).value_counts()
    res["venue"] = {h: {"posts": int(pc.get(h, 0)), "share_of_posts": float(pc.get(h, 0) / pc.sum()),
                        "comments": int(cc.get(h, 0)), "share_of_comments": float(cc.get(h, 0) / cc.sum())} for h in ("government", "news", "blogger")}
    res["venue_reference_R0"] = "R0: 196 comments under 27,473 government posts"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
