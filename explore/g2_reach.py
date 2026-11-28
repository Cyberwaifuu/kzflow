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
SEED_PLACEBO = 20261207
MIN_AGE_D = 7


def capture_times(posts: pd.DataFrame, r3, ns) -> pd.Series:
    """Completion timestamp (local, UTC+5, naive) of the run that first downloaded each post; NaT if unplaced."""
    runs = []
    for f in sorted((ns.ROOT / "logs").glob("telegram_2026-*.log")):
        we = ws = None
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = r3.RUN.search(line)
            if m:
                ws, we = m.group(1), m.group(2)
                continue
            m = r3.DONE.match(line)
            if m and we:
                runs.append((m.group(1), m.group(2), ws, we, int(m.group(3))))
    out = pd.Series(pd.NaT, index=posts.index, dtype="datetime64[ns]")
    utc_day = posts["ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%d")
    for ch, g in posts.groupby("channel"):
        present: set = set()
        for done, _, ws, we, n in sorted(r for r in runs if r[1] == ch):
            d = utc_day[g.index]
            cand = g[(d >= ws) & (d <= we) & ~g.index.isin(list(present))].sort_values("ts", ascending=False)
            took = cand.index[:n]
            out[took] = pd.Timestamp(done)
            present.update(took)
    return out


def fit(d: pd.DataFrame, rb, rm, label: str, *, inverted: bool) -> dict:
    X, names = rb.design(d)
    X = np.column_stack([X, np.log(d["age_d"].to_numpy(float))])
    names = names + ["log_age"]
    y, g, cl = d["forwards"].to_numpy(float), d["chday"].to_numpy(), d["channel"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    X, y, g, cl = X[~sep], y[~sep], g[~sep], cl[~sep]
    ok = rm.full_rank_columns(X, y, g)
    X, kept = X[:, ok], [n for n, k in zip(names, ok) if k]
    f = rm.ppml_fe(y, X, g)
    out = {"posts": int(len(d)), "n_used": f["n_used"], "fe_groups_used": f["groups_used"], "converged": f["converged"],
           "clusters": int(pd.Series(cl[f["keep"]]).nunique()), "separated_rows_dropped": int(sep.sum()),
           "columns_dropped_rank": [n for n, k in zip(names, ok) if not k], "coef": {}}
    if SMOKE:
        print(json.dumps({"fit": label, **{k: v for k, v in out.items() if k != "coef"}}), flush=True)
    if not f["converged"]:
        out["coef"] = rb.NOT_READ
        return out
    V = rm.cluster_vcov(f, cl)
    for c in ("neg", "pos", "log_age"):
        if c not in kept:
            out["coef"][c] = None
            continue
        k = kept.index(c)
        b, se = float(f["beta"][k]), float(np.sqrt(V[k, k]))
        sb = rm.score_boot_p(y, X, g, cl, k, B=rb.B_SCORE, seed=rb.SEED_SCORE)
        r = {"estimate": b, "se_cr1": se, "ci95_cr1": [b - 1.96 * se, b + 1.96 * se], "p": sb["p"]}
        if inverted and c == "neg" and not SMOKE:
            ci = rm.score_boot_ci(y, X, g, cl, k, b, se, B=rb.B_SCORE, seed=rb.SEED_SCORE)
            r.update({"ci95_score_inverted": ci["ci"], "ci_ends": {"lower": ci["lower"]["status"], "upper": ci["upper"]["status"]}})
        out["coef"][c] = r
    return out


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r3_pairs as r3
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    if SMOKE:
        rb.B_SCORE = 9
    out = rb.OUTS / "g2" / "g2_discovery.json"
    if not SMOKE and out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, _, _ = rb.load()
    el = posts[posts["host"].isin(["blogger", "news"]) & posts["on_topic"] & ~posts["local_day"].map(rb.excluded)
               & posts["S"].notna() & posts["forwards"].notna()].copy()
    cap = capture_times(posts, r3, ns).reindex(el.index)
    el["capture_local"] = cap
    post_local = el["ts"].dt.tz_convert("Etc/GMT-5").dt.tz_localize(None)
    el["age_d"] = (el["capture_local"] - post_local).dt.total_seconds() / 86400
    placed = el["capture_local"].notna()
    counts = {"eligible": int(len(el)), "placed": int(placed.sum()), "placed_share": float(placed.mean()),
              "unplaced_by_layer": el.loc[~placed, "host"].value_counts().to_dict(),
              "eligible_by_layer": el["host"].value_counts().to_dict(),
              "negative_age": int((el["age_d"] < 0).sum())}
    res = {"label": "G2 reach (forwards), discovery part; primary (BH family)", "run": r12.identity(), "counts": counts}
    if placed.mean() < 0.5:
        res["status"] = "not run: fewer than half of the eligible posts can be placed"
    else:
        s = el[placed & (el["age_d"] >= MIN_AGE_D)]
        counts.update({"age_7d_plus": int(len(s)), "age_quartiles_d": [float(s["age_d"].quantile(q)) for q in (0.25, 0.5, 0.75)],
                       "by_part_host": {f"{a}|{b}": int(v) for (a, b), v in s.groupby(["part", "host"]).size().items()}})
        disc = s[s["part"] == "discovery"]
        res["G2_main"] = fit(disc, rb, rm, "G2_main", inverted=True)
        pl = rb.placebo(disc, np.random.default_rng(SEED_PLACEBO))
        res["placebo_other_post_same_channel_day"] = fit(pl, rb, rm, "G2_placebo", inverted=False)
    if SMOKE:
        print(json.dumps({"smoke": "ok", "counts": counts, "status": res.get("status")}, default=str))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
