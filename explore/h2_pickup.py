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
COUNT = "--count" in sys.argv
SEED_MATCH, SEED_PLACEBO, N_CTRL, MIN_TREATED = 20261214, 20261215, 5, 100
W = pd.Timedelta(minutes=60)


def window_counts(ts_by_key: dict, keys, starts, mids, ends, *, closed_end: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Comments of each key in [start, mid) and [mid, end) (closed_end=True counts [mid, end])."""
    before, after = np.zeros(len(keys), int), np.zeros(len(keys), int)
    for i, (k, s, m, e) in enumerate(zip(keys, starts, mids, ends)):
        t = ts_by_key.get(k)
        if t is None:
            continue
        before[i] = np.searchsorted(t, m.value, "left") - np.searchsorted(t, s.value, "left")
        after[i] = np.searchsorted(t, e.value, "right" if closed_end else "left") - np.searchsorted(t, m.value, "left")
    return before, after


def match(treated: pd.DataFrame, pool: pd.DataFrame, rng, *, n: int = N_CTRL, by_hour: bool = True) -> pd.DataFrame:
    """Up to n controls per treated row from pool rows of the same channel, (hour) and part, without replacement per
    treated row; each control row gets the treated row's delay and an id of its treated row."""
    cell = ["channel", "hour", "part"] if by_hour else ["channel", "part"]
    groups = {k: g for k, g in pool.groupby(cell)}
    rows = []
    for i, r in treated.iterrows():
        g = groups.get(tuple(r[c] for c in cell))
        if g is None or g.empty:
            continue
        pick = g.iloc[rng.choice(len(g), size=min(n, len(g)), replace=False)]
        rows.append(pick.assign(delay=r["delay"], treated_row=i))
    return pd.concat(rows) if rows else pool.iloc[:0].assign(delay=pd.Timedelta(0), treated_row=-1)


def main() -> int:
    import h_stories as hs
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / (f"h2_counts_{PART}.json" if COUNT else f"h2_{PART}.json")
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    mem = hs.story_posts(rb)
    pk = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    mem = mem[mem["doc_id"].isin(pk.index)].copy()
    mem["key"] = list(zip(pk.loc[mem["doc_id"], "channel"], pk.loc[mem["doc_id"], "id"]))
    mem["in_span"] = pk.loc[mem["doc_id"], "in_span"].to_numpy()
    mem["hour"] = mem["ts"].dt.tz_convert("Etc/GMT-5").dt.hour
    mem["t0"] = mem.groupby("hstory")["ts"].transform("min")
    m48 = mem[mem["ts"] <= mem["t0"] + hs.H48].copy()
    has_b = m48.groupby("hstory")["host"].agg(lambda s: (s == "blogger").any())
    P = m48[m48["host"] == "blogger"].groupby("hstory")["ts"].min()
    news = m48[m48["host"] == "news"].copy()
    news["part"] = news["local_day"].map(rb.part)
    news["story_has_blogger"] = news["hstory"].map(has_b).to_numpy()
    tr = news[news["story_has_blogger"]].copy()
    tr["P"] = tr["hstory"].map(P).to_numpy()
    tr["delay"] = tr["P"] - tr["ts"]
    ok = (tr["delay"] >= W) & (tr["delay"] + W <= hs.H48)
    ok &= ~hs.touches_excl(hs.local_day(tr["P"] - W), hs.local_day(tr["P"] + W))
    tr = tr[ok & (tr["part"] == PART)]
    pool = news[~news["story_has_blogger"] & (news["part"] == PART)]
    ts_by_key = {k: np.sort(g.to_numpy(dtype="datetime64[ns]").astype("int64")) for k, g in com.groupby("key")["ts"]}
    b, a = window_counts(ts_by_key, tr["key"], tr["P"] - W, tr["P"], tr["P"] + W)
    counts = {"part": PART, "treated_posts": int(len(tr)), "treated_in_comment_span": int(tr["in_span"].sum()),
              "treated_with_a_comment_in_either_window": int(((b + a) > 0).sum()),
              "treated_by_channel": tr["channel"].value_counts().to_dict(), "control_pool_posts": int(len(pool)),
              "control_pool_in_comment_span": int(pool["in_span"].sum()),
              "delay_h_quartiles": [float(tr["delay"].dt.total_seconds().quantile(q) / 3600) for q in (0.25, 0.5, 0.75)] if len(tr) else None,
              "rule": f"below {MIN_TREATED} treated posts → descriptive only"}
    if COUNT:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"label": "H2 treated-post count (before any test)", "run": r12.identity(), **counts},
                                  ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        print(json.dumps(counts, default=str))
        return 0

    def design(trt, ctl):
        t = trt.assign(treated=1.0, unit=[f"T{i}" for i in range(len(trt))], mid=trt["ts"] + trt["delay"])
        c = ctl.assign(treated=0.0, unit=[f"C{i}" for i in range(len(ctl))], mid=ctl["ts"] + ctl["delay"])
        u = pd.concat([t, c], ignore_index=True)
        keep = ~hs.touches_excl(hs.local_day(u["mid"] - W), hs.local_day(u["mid"] + W))
        u = u[keep]
        bb, aa = window_counts(ts_by_key, u["key"], u["mid"] - W, u["mid"], u["mid"] + W)
        y = np.concatenate([bb, aa]).astype(float)
        after = np.concatenate([np.zeros(len(u)), np.ones(len(u))])
        X = np.column_stack([after, after * np.concatenate([u["treated"], u["treated"]])])
        g = np.concatenate([u["unit"], u["unit"]])
        cl = np.concatenate([u["channel"], u["channel"]])
        return y, X, g, cl, u, bb, aa

    def fit(y, X, g, cl, *, boot=True, inverted=False):
        f = rm.ppml_fe(y, X, g)
        o = {"rows": int(len(y)), "units_used": int(f["groups_used"]), "converged": f["converged"],
             "clusters": int(pd.Series(cl[f["keep"]]).nunique())}
        if not f["converged"]:
            return {**o, "after_x_treated": rb.NOT_READ}
        bhat = float(f["beta"][1])
        r = {"estimate": bhat, "ratio_of_ratios": float(np.exp(bhat))}
        if boot:
            V = rm.cluster_vcov(f, cl)
            se = float(np.sqrt(V[1, 1]))
            r.update({"se_cr1": se, "p": rm.score_boot_p(y, X, g, cl, 1, B=rb.B_SCORE, seed=rb.SEED_SCORE)["p"]})
            if inverted:
                ci = rm.score_boot_ci(y, X, g, cl, 1, bhat, se, B=rb.B_SCORE, seed=rb.SEED_SCORE)
                r.update({"ci95_score_inverted": ci["ci"], "ratio_ci95": [None if x is None else float(np.exp(x)) for x in ci["ci"]],
                          "ci_ends": {"lower": ci["lower"]["status"], "upper": ci["upper"]["status"]}})
        return {**o, "after_x_treated": r}
    res = {"label": f"H2 blogger pickup, {PART} part; primary (H family)", "run": r12.identity(), "counts": counts}
    if len(tr) < MIN_TREATED:
        res["H2"] = f"descriptive only: {len(tr)} treated posts (< {MIN_TREATED})"
    ctl = match(tr, pool, np.random.default_rng(SEED_MATCH))
    y, X, g, cl, u, bb, aa = design(tr, ctl)
    res["descriptive"] = {"treated_units": int((u["treated"] == 1).sum()), "control_units": int((u["treated"] == 0).sum()),
                          "treated_before_after": [int(bb[u["treated"].to_numpy() == 1].sum()), int(aa[u["treated"].to_numpy() == 1].sum())],
                          "control_before_after": [int(bb[u["treated"].to_numpy() == 0].sum()), int(aa[u["treated"].to_numpy() == 0].sum())]}
    if len(tr) >= MIN_TREATED:
        res["H2_main"] = fit(y, X, g, cl, inverted=True)
        rng = np.random.default_rng(SEED_PLACEBO)
        delays = tr["delay"].to_numpy()
        fake = match(tr, pool, rng, n=1).drop(columns=["delay"]).drop_duplicates("doc_id")
        fake = fake.assign(delay=pd.to_timedelta(rng.choice(delays, size=len(fake))))
        fake = fake[fake["delay"] + W <= hs.H48]
        fctl = match(fake, pool[~pool["doc_id"].isin(fake["doc_id"])], rng)
        yp, Xp, gp, clp, *_ = design(fake, fctl)
        res["placebo_fake_pickup_on_control_posts"] = fit(yp, Xp, gp, clp)
        res["leave_one_channel_out"] = {}
        for ch in sorted(tr["channel"].unique()):
            m = cl != ch
            res["leave_one_channel_out"][ch] = fit(y[m], X[m], g[m], cl[m], boot=False)["after_x_treated"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
