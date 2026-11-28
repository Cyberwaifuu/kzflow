# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "scripts"))

CH = "@zakonkz"
COS = 0.9
STEM = 5
F3CH_SHA = "7edaae3ba45a02f1a2e46044e570d182ca0930158eaf2daa67d412e83e33f77b"
WORD = re.compile(r"[^\W\d_]+")


def stems(text, *, prefix: bool = True) -> set[str]:
    w = [x for x in WORD.findall(str(text or "").lower()) if len(x) >= STEM]
    return {x[:STEM] for x in w} if prefix else set(w)


def shares_stem(a, b, *, prefix: bool = True) -> bool:
    return bool(stems(a, prefix=prefix) & stems(b, prefix=prefix))


def sd_block(d: pd.DataFrame) -> dict:
    import pc_pairs as pp
    xp, xc = pp.demean(d["S_p"].to_numpy(float), d["cell"].to_numpy()), pp.demean(d["S_c"].to_numpy(float), d["cell"].to_numpy())
    r = float(np.corrcoef(xp, xc)[0, 1])
    return {"pairs": int(len(d)), "posts": int(d["post"].nunique()),
            "sd_post_tone_posts": float(d.drop_duplicates("post")["S_p"].std()), "sd_comment_tone": float(d["S_c"].std()),
            "sd_post_tone_within_cell": float(xp.std()), "sd_comment_tone_within_cell": float(xc.std()),
            "corr_within_cell": r, "corr_x_sd_ratio": float(r * xc.std() / xp.std())}


def main() -> int:
    import news_score as ns
    import r3_pairs as r3
    import run_1_2 as r12
    import run_r_block as rb
    O = rb.OUTS
    out = O / "robustness_2026-11-29" / "zakonkz_check.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    f3ch = O / "robustness_2026-11-29" / "f3_channels.json"
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (r3.STORE, r3.STORE_SHA), (f3ch, F3CH_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    rec = json.loads(f3ch.read_text(encoding="utf-8"))
    posts, com, _ = rb.load()
    c, _ = r12.pairs_table(posts, com)
    c = c[(c["p_p"] >= rb.THR) & (c["p_c"] >= rb.THR) & c["part"].isin(["discovery", "check"])].copy()
    z = c[c["channel"] == CH].copy()
    # texts and vectors
    v5 = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source", "source_id", "local_day", "language", "text"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    sid2doc = v5[v5["source"] == "telegram_comment"].set_index("source_id")["doc_id"]
    z["c_doc"] = (z["channel"] + ":" + z["id"].astype(str)).map(sid2doc)
    pdoc = posts.set_index(["channel", "id"])["doc_id"]
    z["p_doc"] = pdoc.reindex(pd.MultiIndex.from_tuples(z["key"])).to_numpy()
    if z["c_doc"].isna().any() or z["p_doc"].isna().any():
        raise SystemExit("a comment or post doc_id is missing")
    news = r3.news_posts(None)
    news = news[news["doc_id"].isin(set(z["p_doc"]))]
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    if set(news["doc_id"]) != set(z["p_doc"]):
        raise SystemExit("post texts not found for every @zakonkz post")
    v5t = v5.set_index("doc_id")["text"]
    z["c_text"] = z["c_doc"].map(v5t).to_numpy()
    z["p_text"] = z["p_doc"].map(news.set_index("doc_id")["text"]).to_numpy()
    store = r3.store_rows(sorted(set(z["c_doc"])))
    ctrl_v5 = v5[v5["source"] == "telegram_post"][["doc_id", "language", "text"]]
    pick = ctrl_v5.sample(n=r3.N_CONTROL, random_state=20261210)
    ctrl = r3.control(pick, r3.store_rows(list(pick["doc_id"])), np.random.default_rng(0))
    if ctrl["share_within_store_tolerance"] < 1.0:
        raise SystemExit(f"encoder control failed: {ctrl}")
    Ep = r3.norm(r3.encode_docs(news[["doc_id", "language", "text"]]))
    ep = pd.Series(list(Ep), index=news["doc_id"].to_numpy())
    Ec = r3.norm(np.stack(store.reindex(z["c_doc"]).to_numpy()))
    Pz = np.stack(ep.reindex(z["p_doc"]).to_numpy())
    z["cos"] = (Ec * Pz).sum(axis=1)
    z["anon"] = z["user_hash"] == "anon"
    z["copy"] = z["anon"] | (z["cos"] >= COS)
    z["stem"] = [shares_stem(a, b) for a, b in zip(z["p_text"], z["c_text"])]
    res = {"label": "@zakonkz check of 2026-11-29; report on the F3 fit (no label change)", "run": r12.identity(),
           "encoder_control": ctrl,
           "identity_note": ("no author identity or forward flag is stored (user_hash = salted hash; salt not read); the parser "
                             "collects replies only, so the auto-forwarded thread root is not a comment; marked: user_hash «anon» "
                             "and cosine ≥ 0.9"), "parts": {}}
    pick_f = ("pairs", "posts", "cells", "b", "se_post", "ci95_post", "note")
    for part in ("discovery", "check"):
        zp = z[z["part"] == part]
        full = r12.fit(zp, f"{CH}|{part}")
        want = rec["parts"][part]["per_channel_min_500_pairs"][CH]["b"]
        if abs(full["b"] - want) > 1e-9:
            raise SystemExit(f"{CH} {part}: b {full['b']} ≠ recorded {want}")
        vc = zp["user_hash"].value_counts()
        top = zp[zp["user_hash"] == vc.index[0]]
        oth = c[(c["part"] == part) & (c["channel"] != CH)]
        res["parts"][part] = {
            "item1": {"comments": int(len(zp)), "anon": int(zp["anon"].sum()), "cos_ge_0_9": int((zp["cos"] >= COS).sum()),
                      "marked_any": int(zp["copy"].sum()), "share_marked": float(zp["copy"].mean()),
                      "cosine_quantiles": {q: float(zp["cos"].quantile(q)) for q in (0.5, 0.9, 0.99)},
                      "authors": int(vc.size), "top_author_share": float(vc.iloc[0] / len(zp)),
                      "top_author_posts_reached_share": float(top["post"].nunique() / zp["post"].nunique()),
                      "top_author_median_cosine": float(top["cos"].median()), "top5_authors_share": float(vc.iloc[:5].sum() / len(zp))},
            "item2": {"all": {k: full[k] for k in pick_f if k in full},
                      "without_marked": {k: v for k, v in r12.fit(zp[~zp["copy"]], f"{CH}|{part}|-marked").items() if k in pick_f},
                      "comments_sharing_a_stem": int(zp["stem"].sum()), "share_sharing_a_stem": float(zp["stem"].mean()),
                      "without_shared_stem": {k: v for k, v in r12.fit(zp[~zp["stem"]], f"{CH}|{part}|-stem").items() if k in pick_f},
                      "without_top_author": {k: v for k, v in r12.fit(zp[zp["user_hash"] != vc.index[0]], f"{CH}|{part}|-top").items() if k in pick_f}},
            "item3": {CH: sd_block(zp), "other_channels": sd_block(oth)}}
        print(part, json.dumps(res["parts"][part], default=str)[:1500], flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
