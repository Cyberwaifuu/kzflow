# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R3_SHARES = {"discovery": 0.099, "check": 0.249}


def evidenced(kz_ok: pd.Series, ru_ok: pd.Series, *, require_both: bool = True) -> pd.Series:
    return (kz_ok & ru_ok) if require_both else (kz_ok | ru_ok)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r_block_followup as fu
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "checks_2026-11-29" / "checks.json"
    if out.exists() and "--smoke" not in sys.argv:
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.PAIRS, rb.PAIRS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    if "--smoke" in sys.argv:
        fu.B_PAIR = 9
    posts, com, _ = rb.load()
    res = {"label": "checks of 2026-11-29 (C1 F2, C2 R3); secondary, outside BH", "run": r12.identity()}
    # --- C1
    ev = posts.assign(ok=(posts["replies_count"].fillna(0) > 0) | (posts["n_all"] > 0)).groupby(["channel", "local_day"])["ok"].any()
    d = rb.f2_table(posts)
    pi = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    kz_doc, ru_doc = d["pair"].str.split("|").str[0], d["pair"].str.split("|").str[1]
    kz_key = list(zip(pi.loc[kz_doc, "channel"], pi.loc[kz_doc, "local_day"]))
    ru_key = list(zip(pi.loc[ru_doc, "channel"], pi.loc[ru_doc, "local_day"]))
    d["kz_day_ok"] = ev.reindex(kz_key).fillna(False).to_numpy()
    d["ru_day_ok"] = ev.reindex(ru_key).fillna(False).to_numpy()
    d["both_ok"] = evidenced(d["kz_day_ok"], d["ru_day_ok"]).to_numpy()
    c1 = {"how_known": "a channel-day counts as open when the channel has ≥ 1 in-window post that day with replies_count > 0 or a "
                       "collected comment; F2 already required both posts inside their channel's comment span",
          "parts": {}}
    for part in ("discovery", "check"):
        sub = d[(d["part"] == part) & d["newsroom"].isin(["atameken", "zakon"])]
        keep = sub[sub["both_ok"]]
        pairs_all, pairs_keep = sub["pair"].nunique(), keep["pair"].nunique()
        f = fu.f2_fit(keep, keep["y24"].to_numpy(float), False, ("kz",), f"C1a|{part}")
        w = keep.pivot_table(index="pair", columns="kz", values=["y24", "views"], aggfunc="first")
        rate = 1000 * w["y24"] / w["views"]
        okv = (w["views"] > 0).all(axis=1)
        c1["parts"][part] = {
            "pairs_F2_sample": int(pairs_all), "pairs_both_days_open": int(pairs_keep),
            "pairs_dropped_by_side": {"kz_day_not_open": int((~sub.groupby("pair")["kz_day_ok"].first()).sum()),
                                      "ru_day_not_open": int((~sub.groupby("pair")["ru_day_ok"].first()).sum())},
            "by_newsroom": keep.groupby("newsroom")["pair"].nunique().to_dict(),
            "a_refit": f,
            "b_per_1000_views": {"pairs_with_views": int(okv.sum()),
                                 "mean_kz": float(rate.loc[okv, 1.0].mean()), "mean_ru": float(rate.loc[okv, 0.0].mean()),
                                 "median_kz": float(rate.loc[okv, 1.0].median()), "median_ru": float(rate.loc[okv, 0.0].median()),
                                 "ratio_of_sums_kz_over_ru": float((w.loc[okv, ("y24", 1.0)].sum() / w.loc[okv, ("views", 1.0)].sum())
                                                                   / (w.loc[okv, ("y24", 0.0)].sum() / w.loc[okv, ("views", 0.0)].sum())),
                                 "share_pairs_kz_rate_higher": float((rate.loc[okv, 1.0] > rate.loc[okv, 0.0]).mean()),
                                 "note": "views are a one-time snapshot; capture time known for 39 % of posts (G2)"}}
    res["C1_F2"] = c1
    # --- C2
    sample, _ = rb.r1_sample(posts)
    plang = sample.set_index(["channel", "id"])["language"]
    ppart = sample.set_index(["channel", "id"])["part"]
    keys = set(zip(sample["channel"], sample["id"]))
    c = com[np.array([k in keys for k in com["key"]]) & com["language"].notna().to_numpy()].copy()
    idx = pd.MultiIndex.from_tuples(c["key"])
    c["post_language"] = plang.reindex(idx).to_numpy()
    c["part"] = ppart.reindex(idx).to_numpy()
    k = c[c["post_language"] == "kz"]
    share = k.groupby("part")["language"].apply(lambda s: float((s == "ru").mean())).to_dict()
    if any(abs(share[p] - v) > 0.0005 for p, v in R3_SHARES.items()):
        raise SystemExit(f"R3 shares not reproduced: {share}")
    by = k.groupby(["channel", "part"])["language"].agg(n="size", ru=lambda s: int((s == "ru").sum())).reset_index()
    tab = {}
    for ch, g in by.groupby("channel"):
        tab[ch] = {r["part"]: {"comments_under_kz_posts": int(r["n"]), "russian": int(r["ru"]), "share_russian": float(r["ru"] / r["n"])}
                   for _, r in g.iterrows()}
    both = [ch for ch, v in tab.items() if {"discovery", "check"} <= set(v)]
    kb = k[k["channel"].isin(both)]
    res["C2_R3"] = {"overall_share": share, "by_channel": tab, "channels_in_both_parts": both,
                    "share_channels_in_both_parts": kb.groupby("part")["language"].apply(lambda s: float((s == "ru").mean())).to_dict(),
                    "comments_channels_in_both_parts": kb.groupby("part").size().to_dict()}
    if "--smoke" in sys.argv:
        print(json.dumps({"smoke": "ok", "C1_parts": {k: {a: b for a, b in v.items() if a in ("pairs_F2_sample", "pairs_both_days_open")}
                                                      for k, v in res["C1_F2"]["parts"].items()},
                          "C2_channels_both": len(res["C2_R3"]["channels_in_both_parts"])}))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
