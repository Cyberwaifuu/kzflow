# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

MEM_SHA = "4a7ba07bd0eca3c49ed59cc886128ae5e9020ebcd0fc4c7469483b6e3d7709a7"
LINKS_SHA = "53fbd837d4f142a7019e2f6e159dfd663f9b3dea2c87669da91f53b3667f7fc6"
H48 = pd.Timedelta(hours=48)
EXCL = (("2026-05-24", "2026-05-25"), ("2026-08-27", "2026-08-31"))


def local_day(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.tz_convert("Etc/GMT-5").dt.strftime("%Y-%m-%d")


def touches_excl(d0: pd.Series, d1: pd.Series) -> np.ndarray:
    return np.array([any(not (b < lo or a > hi) for lo, hi in EXCL) for a, b in zip(d0, d1)])


def story_posts(rb) -> pd.DataFrame:
    """G1 posts with the H story id (copy groups + G10 links)."""
    import g10_paraphrase as g10
    mp, lp = rb.OUTS / "g1" / "story_membership.parquet", rb.OUTS / "g10" / "links.parquet"
    for f, h in ((mp, MEM_SHA), (lp, LINKS_SHA)):
        if hashlib.sha256(f.read_bytes()).hexdigest() != h:
            raise SystemExit(f"{f.name}: SHA-256 ≠ record")
    mem = rb.pio.read_parquet(mp)
    import news_score as ns
    assert mem["local_day"].between(*ns.WINDOW).all()
    mem["ts"] = pd.to_datetime(mem["ts"], utc=True)
    mem = mem.sort_values("ts").reset_index(drop=True)
    links = rb.pio.read_parquet(lp)
    pos = pd.Series(np.arange(len(mem)), index=mem["doc_id"])
    pairs = list(zip(pos[links["doc_a"]].to_numpy(), pos[links["doc_b"]].to_numpy()))
    cc = pd.factorize(mem["story"])[0]
    first = pd.Series(np.arange(len(mem))).groupby(cc).first()
    mem["hstory"] = g10.components(len(mem), pairs + [(i, int(first[cc[i]])) for i in range(len(mem))])
    return mem[["doc_id", "hstory", "channel", "host", "ts", "local_day"]]


def story_table(P: pd.DataFrame, C: pd.DataFrame, *, first_blogger: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """P: story posts (hstory, doc_id, channel, host, ts, key); C: comments (key, ts). Returns the stories (t0, first layer,"""
    P = P.copy()
    P["t0"] = P.groupby("hstory")["ts"].transform("min")
    P = P[P["ts"] <= P["t0"] + H48]
    fl = P[P["ts"] == P["t0"]].groupby("hstory")["host"].agg(lambda s: "+".join(sorted(set(s))))
    g = P.groupby("hstory")
    S = pd.DataFrame({"t0": g["t0"].first(), "first_layer": fl, "n_posts": g.size(),
                      "has_news": g["host"].agg(lambda s: (s == "news").any()),
                      "has_blogger": g["host"].agg(lambda s: (s == "blogger").any())})
    b = P[P["host"] == "blogger"].groupby("hstory")["ts"]
    S["t_blogger"] = (b.min() if first_blogger else b.max()).reindex(S.index)
    S["day0"] = local_day(S["t0"]).to_numpy()
    S["excl"] = touches_excl(S["day0"], local_day(S["t0"] + H48).to_numpy())
    c = C.merge(P[["key", "hstory", "host", "ts", "t0"]].rename(columns={"ts": "post_ts"}), on="key", how="inner")
    c = c[(c["ts"] >= c["post_ts"]) & (c["ts"] <= c["t0"] + H48)]
    return S, c


def h1_shares(S: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Per story with news and blogger posts: share of comments (under news and blogger posts) before the first blogger
    post, share under blogger posts, number of such comments."""
    k = S[S["has_news"] & S["has_blogger"] & ~S["excl"]]
    cc = c[c["host"].isin(["news", "blogger"]) & c["hstory"].isin(k.index)]
    cc = cc.assign(before=(cc["ts"] < k["t_blogger"].reindex(cc["hstory"]).to_numpy()), under_blogger=cc["host"] == "blogger")
    g = cc.groupby("hstory")
    out = k[["first_layer", "day0", "n_posts"]].copy()
    out["comments"] = g.size().reindex(out.index).fillna(0).astype(int)
    out["share_before_first_blogger"] = g["before"].mean().reindex(out.index)
    out["share_under_blogger"] = g["under_blogger"].mean().reindex(out.index)
    return out
