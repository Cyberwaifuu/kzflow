# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SMOKE = "--smoke" in sys.argv
SEED_PLACEBO = 20261206
MIN_COMMENTS = 5


def sample(posts: pd.DataFrame, com: pd.DataFrame, rb, rm) -> tuple[pd.DataFrame, dict]:
    p = posts[posts["host"].isin(["blogger", "news"]) & posts["on_topic"] & posts["in_span"] & posts["S"].notna()
              & (posts["local_day"] <= rb.R5_LAST) & ~posts["local_day"].between(*rb.R5_EXCL)]
    counts = {"posts": int(len(p))}
    c = com[com["dh"] >= 0]
    keys = set(zip(p["channel"], p["id"]))
    c = c[[k in keys for k in c["key"]]]
    st = {k: rm.decay_stats(v.to_numpy()) for k, v in c.groupby("key")["dh"]}
    idx = list(zip(p["channel"], p["id"]))
    p = p.assign(n14=[st.get(k, {"n": 0})["n"] for k in idx],
                 p90h=[st.get(k, {}).get("t_p90_h", np.nan) for k in idx])
    counts["with_comments"] = int((p["n14"] > 0).sum())
    p = p[p["n14"] >= MIN_COMMENTS].copy()
    counts["with_5_plus_comments"] = int(len(p))
    counts["by_part_host"] = {f"{a}|{b}": int(v) for (a, b), v in p.groupby(["part", "host"]).size().items()}
    counts["p90h_quartiles"] = [float(p["p90h"].quantile(q)) for q in (0.25, 0.5, 0.75)]
    return p, counts


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    if SMOKE:
        rb.B_SCORE = 9
        rb.SMOKE = True
    out = rb.OUTS / "g5" / "g5_discovery.json"
    if not SMOKE and out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    p, counts = sample(posts, com, rb, rm)
    disc = p[p["part"] == "discovery"]
    res = {"label": "G5 discussion length, discovery part; primary (BH family with F1–F5)", "run": r12.identity(),
           "counts": counts, "discovery_posts": int(len(disc))}
    f = rb.fit_coef(disc, "p90h", "chday", ("neg", "pos"), label="G5_main")
    res["G5_main"] = f
    if f and isinstance(f["coef"].get("neg"), dict) and not SMOKE:
        X, names = rb.design(disc)
        y = disc["p90h"].to_numpy(float)
        sep = rm.separated_rows(X, y, disc["chday"].to_numpy())
        d2, X2, y2 = disc[~sep], X[~sep], y[~sep]
        ok = rm.full_rank_columns(X2, y2, d2["chday"].to_numpy())
        names2 = [n for n, k in zip(names, ok) if k]
        k = names2.index("neg")
        c = f["coef"]["neg"]
        ci = rm.score_boot_ci(y2, X2[:, ok], d2["chday"].to_numpy(), d2["channel"].to_numpy(), k, c["estimate"], c["se_cr1"],
                              B=rb.B_SCORE, seed=rb.SEED_SCORE)
        res["G5_main"]["coef"]["neg"]["ci95_score_inverted"] = ci["ci"]
        res["G5_main"]["coef"]["neg"]["ci_ends"] = {"lower": ci["lower"]["status"], "upper": ci["upper"]["status"]}
    pl = rb.placebo(disc, np.random.default_rng(SEED_PLACEBO))
    res["placebo_other_post_same_channel_day"] = rb.fit_coef(pl, "p90h", "chday", ("neg", "pos"), label="G5_placebo")
    if SMOKE:
        print(json.dumps({"smoke": "ok", "counts": counts}, default=str))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
