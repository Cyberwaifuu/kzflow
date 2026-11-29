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

PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"
SEED_PLACEBO = 20261218
HEX16 = re.compile(r"^[0-9a-f]{16}$")


def hash_ok(h: pd.Series, *, strict: bool = True) -> pd.Series:
    if not strict:
        return h.notna()
    return h.map(lambda x: isinstance(x, str) and (x == "anon" or bool(HEX16.match(x))))


def carry_over(weeks: pd.Series, authors: pd.Series) -> pd.Series:
    d = pd.DataFrame({"w": weeks.to_numpy(), "a": authors.to_numpy()}).drop_duplicates()
    seen, out = set(), {}
    for w in sorted(d["w"].unique()):
        a = set(d.loc[d["w"] == w, "a"])
        out[w] = len(a & seen) / len(a) if a else np.nan
        seen |= a
    return pd.Series(out)


def collapse_weeks(co: pd.Series, *, factor: float = 0.5, skip: int = 4) -> list[str]:
    s = co.iloc[skip:]
    bad = []
    for w, v in s.items():
        if v < factor * s.drop(w).median():
            bad.append(w)
    return bad


def fit(d: pd.DataFrame, rb, rm, g9, *, inverted: bool, boot: bool = True) -> dict:
    X, names = g9.design_g9(d, rb)
    y, g, cl = d["u24"].to_numpy(float), d["chday"].to_numpy(), d["channel"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    X, y, g, cl = X[~sep], y[~sep], g[~sep], cl[~sep]
    ok = rm.full_rank_columns(X, y, g)
    X, kept = X[:, ok], [n for n, k in zip(names, ok) if k]
    f = rm.ppml_fe(y, X, g)
    out = {"posts": int(len(d)), "n_used": f["n_used"], "fe_groups_used": f["groups_used"], "converged": f["converged"],
           "clusters": int(pd.Series(cl[f["keep"]]).nunique()), "separated_rows_dropped": int(sep.sum()),
           "columns_dropped_rank": [n for n, k in zip(names, ok) if not k]}
    if not f["converged"] or "on_topic" not in kept:
        out["on_topic"] = rb.NOT_READ if not f["converged"] else "on_topic not estimable"
        return out
    k = kept.index("on_topic")
    b = float(f["beta"][k])
    r = {"estimate": b, "rate_ratio": float(np.exp(b))}
    if boot:
        V = rm.cluster_vcov(f, cl)
        se = float(np.sqrt(V[k, k]))
        r.update({"se_cr1": se, "ci95_cr1": [b - 1.96 * se, b + 1.96 * se],
                  "p": rm.score_boot_p(y, X, g, cl, k, B=rb.B_SCORE, seed=rb.SEED_SCORE)["p"]})
        if inverted:
            ci = rm.score_boot_ci(y, X, g, cl, k, b, se, B=rb.B_SCORE, seed=rb.SEED_SCORE)
            r.update({"ci95_score_inverted": ci["ci"], "rate_ratio_ci95": [float(np.exp(x)) for x in ci["ci"]],
                      "ci_ends": {"lower": ci["lower"]["status"], "upper": ci["upper"]["status"]}})
    out["on_topic"] = r
    return out


def main() -> int:
    import g9_economic as g9
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    out = rb.OUTS / "h" / f"h4_{PART}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    day = com["ts"].dt.tz_convert("Etc/GMT-5")
    c = com[day.dt.strftime("%Y-%m-%d") <= ns.WINDOW[1]]
    ok = hash_ok(c["user_hash"])
    co = carry_over(day[c.index].dt.strftime("%G-W%V"), c["user_hash"])
    bad = collapse_weeks(co)
    check = {"comments": int(len(c)), "hash_format_ok": int(ok.sum()), "hash_format_bad": int((~ok).sum()),
             "anon": int((c["user_hash"] == "anon").sum()), "anon_share": float((c["user_hash"] == "anon").mean()),
             "distinct_authors": int(c["user_hash"].nunique()), "weeks": int(len(co)),
             "carry_over_by_week": {k: float(v) for k, v in co.items()}, "collapse_weeks": bad,
             "passed": bool(ok.all() and not bad)}
    res = {"label": f"H4 breadth (distinct commenters within 24 h), {PART} part; primary (H family)", "run": r12.identity(),
           "hash_check": check}
    if not check["passed"]:
        res["H4"] = "stopped: the author hash check failed"
    else:
        sample, _ = rb.r1_sample(posts)
        d = sample[sample["part"] == PART]
        res["counts"] = {f"{PART}_posts": int(len(d)), "on_topic": int(d["on_topic"].sum()), "u24_total": int(d["u24"].sum()),
                         "y24_total": int(d["y24"].sum())}
        res["H4_main"] = fit(d, rb, rm, g9, inverted=True)
        res["placebo_on_topic_of_another_post_same_channel_day"] = fit(g9.placebo_on_topic(d, np.random.default_rng(SEED_PLACEBO)), rb, rm, g9, inverted=False)
        res["leave_one_channel_out"] = {ch: fit(d[d["channel"] != ch], rb, rm, g9, inverted=False, boot=False)["on_topic"]
                                        for ch in sorted(d["channel"].unique())}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
