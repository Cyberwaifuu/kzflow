# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402

pio, cfg = ns.pio, ns.cfg
V5_SCORED = ns.ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
V5_SCORED_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"
OUT = Path.home() / "Projects" / "diss" / "explore_outputs" / "r0" / "r0_inventory.json"
COMPARE_LAST_DAY = "2026-08-24"     # stored counter vs collected comments: posts at least 7 days before the window end
DISCOVERY_END = "2026-05-31"        # split of the old window (addendum 2026-11-26)


def part(day: str) -> str:
    return "discovery" if day <= DISCOVERY_END else "check"


def stories(posts_meta: pd.DataFrame) -> dict:
    """R7 count: near-duplicate groups of in-window posts (government, blogger, news) present in >= 2 channels."""
    import build_wave2_sample as bws
    v5 = pio.read_parquet(V5_SCORED, columns=["doc_id", "source", "source_id", "channel_or_portal", "actor_type",
                                              "local_day", "date", "text", "p_on_topic"], filters=[("source", "==", "telegram_post")])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    news = []
    for f in ns.news_files():
        ids, _ = ns.in_window_ids(f)
        d, _ = ns.build_docs(ns.read_in_window(f, ids), rx_ru, rx_kz)
        news.append(d)
    news = pd.concat(news, ignore_index=True)
    docs = pd.DataFrame({"doc_id": np.concatenate([v5["doc_id"].to_numpy(), news["doc_id"].to_numpy()]),
                         "channel": np.concatenate([v5["channel_or_portal"].to_numpy(), news["channel_or_portal"].to_numpy()]),
                         "layer": np.concatenate([v5["actor_type"].to_numpy(), np.full(len(news), "news")]),
                         "text": np.concatenate([v5["text"].to_numpy(), news["text"].to_numpy()])})
    import coordination_flag as cf
    sets_all = [bws.shingle_set(t) for t in docs["text"]]
    nonempty = np.array([len(a) > 0 for a in sets_all])
    empty_text = int((~nonempty).sum())          # nothing left after normalize_for_hash: no shingles, no story
    docs = docs[nonempty].reset_index(drop=True)
    sets = [a for a, k in zip(sets_all, nonempty) if k]
    del sets_all
    sig = cf.signatures([set(a) for a in sets])
    cand = cf.candidate_pairs(sig)
    pairs = [(i, j) for i, j in cand
             if bws._jaccard_at_least(len(sets[i] & sets[j]), len(sets[i] | sets[j]), bws.NEAR_DUP_JACCARD)]
    pos = {i: i for i in range(len(docs))}
    parent = list(range(len(docs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(pos[a]), find(pos[b])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    docs = docs.assign(group=[find(i) for i in range(len(docs))])
    g = docs.groupby("group").agg(n=("doc_id", "size"), channels=("channel", "nunique"), layers=("layer", "nunique"))
    multi = g[g["channels"] >= 2]
    layer_sets = docs[docs["group"].isin(multi.index)].groupby("group")["layer"].agg(lambda s: "+".join(sorted(set(s))))
    return {"posts": int(len(docs)), "posts_empty_after_normalisation": empty_text, "posts_by_layer": docs["layer"].value_counts().to_dict(),
            "candidate_pairs": len(cand), "pairs": len(pairs), "groups_size_ge2": int((g["n"] >= 2).sum()),
            "stories_ge2_channels": int(len(multi)), "posts_in_stories": int(multi["n"].sum()),
            "stories_by_layer_set": layer_sets.value_counts().to_dict(),
            "stories_cross_layer": int((multi["layers"] >= 2).sum()),
            "channels_per_story": multi["channels"].describe().to_dict()}


def days_of(dates: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(dates, utc=True, errors="coerce")
    return np.array([None if pd.isna(x) else cfg.local_day(x.to_pydatetime()) for x in ts], dtype=object)


def window_split(days: np.ndarray) -> tuple[np.ndarray, dict]:
    keep = np.array([d is not None and ns.in_window(d) for d in days])
    return keep, {"rows": int(len(days)), "in_window": int(keep.sum()),
                  "after": int(sum(d is not None and d > ns.WINDOW[1] for d in days)),
                  "before": int(sum(d is not None and d < ns.WINDOW[0] for d in days)),
                  "bad_date": int(sum(d is None for d in days))}


def load_posts() -> tuple[pd.DataFrame, dict]:
    frames, counts = [], {}
    for f in sorted(ns.RAW.glob("*_posts.parquet")):        # *_posts and *_news_posts
        t = pio.read_parquet(f, columns=["id", "channel", "date", "actor_type", "views", "forwards", "replies_count"])
        d = days_of(t["date"])
        keep, c = window_split(d)
        counts[f.name] = c
        t = t.assign(local_day=d, file_kind="news_posts" if f.name.endswith("_news_posts.parquet") else "posts")
        frames.append(t[keep])
    return pd.concat(frames, ignore_index=True), counts


def load_comments() -> tuple[pd.DataFrame, dict]:
    frames, counts = [], {}
    for f in sorted(ns.RAW.glob("*_comments.parquet")):
        t = pio.read_parquet(f, columns=["id", "parent_post_id", "channel", "date", "user_hash"])
        d = days_of(t["date"])
        keep, c = window_split(d)
        counts[f.name] = c
        frames.append(t.assign(local_day=d)[keep])
    return pd.concat(frames, ignore_index=True), counts


def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; outputs are never overwritten")
    if ns.sha256(V5_SCORED) != V5_SCORED_SHA:
        raise SystemExit("v5 scored: SHA-256 ≠ record")
    posts, post_counts = load_posts()
    com, com_counts = load_comments()
    host = posts["actor_type"].map({"government": "government", "blogger": "blogger", "news_source": "news"})
    posts = posts.assign(host=host.fillna(posts["actor_type"]))

    # comments per post (in-window comments only)
    key_c = list(zip(com["channel"], com["parent_post_id"]))
    com = com.assign(key=key_c)
    n_c = com.groupby(["channel", "parent_post_id"]).size()
    n_u = com.groupby(["channel", "parent_post_id"])["user_hash"].nunique()
    idx = pd.MultiIndex.from_arrays([posts["channel"], posts["id"]])
    posts = posts.assign(n_comments=n_c.reindex(idx).fillna(0).astype(int).to_numpy(),
                         n_commenters=n_u.reindex(idx).fillna(0).astype(int).to_numpy())
    orphan = int(len(com) - n_c.reindex(idx).fillna(0).sum())

    # v5 language of posts and comments (metadata only)
    v5 = pio.read_parquet(V5_SCORED, columns=["source", "source_id", "actor_type", "local_day", "language", "p_on_topic"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    vp = v5[v5["source"] == "telegram_post"].set_index("source_id")
    posts = posts.assign(language=pd.Series(posts["channel"] + ":" + posts["id"].astype(str)).map(vp["language"])
                         .fillna("not_in_v5").to_numpy())
    posts.loc[posts["host"] == "news", "language"] = "pending_news_scoring"
    vc = v5[v5["source"] == "telegram_comment"]

    per_channel = []
    for (ch, h), g in posts.groupby(["channel", "host"]):
        early = g[g["local_day"] <= COMPARE_LAST_DAY]
        on = g[g["replies_count"] > 0]
        per_channel.append({
            "channel": ch, "host": h, "posts": int(len(g)), "first_day": g["local_day"].min(), "last_day": g["local_day"].max(),
            "posts_counter_gt0": int(len(on)),
            "first_day_counter_gt0": on["local_day"].min() if len(on) else None,
            "last_day_counter_gt0": on["local_day"].max() if len(on) else None,
            "posts_with_collected_comment": int((g["n_comments"] > 0).sum()),
            "comments_collected_in_window": int(g["n_comments"].sum()),
            "counter_sum": int(g["replies_count"].fillna(0).sum()),
            "compare_posts_to_" + COMPARE_LAST_DAY: int(len(early)),
            "counter_eq_collected": int((early["replies_count"] == early["n_comments"]).sum()),
            "counter_gt_collected": int((early["replies_count"] > early["n_comments"]).sum()),
            "counter_lt_collected": int((early["replies_count"] < early["n_comments"]).sum()),
            "views_null": int(g["views"].isna().sum()), "forwards_null": int(g["forwards"].isna().sum()),
            "comments_enabled_in_window": bool(len(on) > 0 or (g["n_comments"] > 0).any())})

    by_host_lang = (posts.assign(has_comment=posts["n_comments"] > 0)
                    .groupby(["host", "language"]).agg(posts=("id", "size"), with_comment=("has_comment", "sum"))
                    .reset_index().to_dict("records"))
    enabled = {r["channel"] for r in per_channel if r["comments_enabled_in_window"]}
    res = {
        "label": "R0 inventory (metadata columns only, old window); descriptive",
        "inputs_sha256": {V5_SCORED.name: V5_SCORED_SHA},
        "raw_posts_window": post_counts, "raw_comments_window": com_counts,
        "posts_in_window_by_host": posts["host"].value_counts().to_dict(),
        "comments_in_window": int(len(com)), "comments_without_in_window_parent": orphan,
        "comment_parent_hosts": posts.loc[posts["n_comments"] > 0].groupby("host")["n_comments"].sum().to_dict(),
        "per_channel": per_channel,
        "posts_by_host_language": by_host_lang,
        "channels_comments_enabled": sorted(enabled),
        "posts_in_comment_enabled_channels_by_host": posts[posts["channel"].isin(enabled)]["host"].value_counts().to_dict(),
        "structural_zero_posts_by_host": posts[~posts["channel"].isin(enabled)]["host"].value_counts().to_dict(),
        "v5_comment_language": vc["language"].value_counts().to_dict(),
        "v5_comment_language_by_parent_host": None,
        "engagement_fields": {"views_nonnull": int(posts["views"].notna().sum()),
                              "forwards_nonnull": int(posts["forwards"].notna().sum()),
                              "replies_count_nonnull": int(posts["replies_count"].notna().sum()), "posts": int(len(posts))},
        "comment_counts_share_zero_by_host": posts.groupby("host")["n_comments"].apply(lambda s: float((s == 0).mean())).to_dict(),
    }
    # comment language by host of the parent post (v5 comments >= MIN_CHARS only)
    vcs = vc.assign(channel=vc["source_id"].str.rsplit(":", n=1).str[0],
                    cid=vc["source_id"].str.rsplit(":", n=1).str[1].astype(int))
    cmap = com.set_index(["channel", "id"])["parent_post_id"]
    vcs = vcs.assign(parent=cmap.reindex(pd.MultiIndex.from_arrays([vcs["channel"], vcs["cid"]])).to_numpy())
    phost = posts.set_index(["channel", "id"])["host"]
    vcs = vcs.assign(parent_host=phost.reindex(pd.MultiIndex.from_arrays([vcs["channel"], vcs["parent"]])).to_numpy())
    res["v5_comment_language_by_parent_host"] = (vcs.groupby([vcs["parent_host"].fillna("no_parent_in_window"), "language"])
                                                 .size().unstack(fill_value=0).to_dict("index"))
    posts = posts.assign(part=[part(d) for d in posts["local_day"]])
    com = com.assign(part=[part(d) for d in com["local_day"]])
    chost = posts.drop_duplicates("channel").set_index("channel")["host"]
    com = com.assign(host=com["channel"].map(chost))
    res["split"] = {pt: {"posts_by_host": posts[posts["part"] == pt]["host"].value_counts().to_dict(),
                         "channels_with_posts_by_host": posts[posts["part"] == pt].groupby("host")["channel"].nunique().to_dict(),
                         "comments_by_host": com[com["part"] == pt]["host"].value_counts().to_dict(),
                         "channels_with_comments_by_host": com[com["part"] == pt].groupby("host")["channel"].nunique().to_dict(),
                         "days": int(posts[posts["part"] == pt]["local_day"].nunique())}
                    for pt in ("discovery", "check")}
    res["r7_stories"] = stories(posts)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(OUT, ns.sha256(OUT))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
