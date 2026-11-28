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
PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "discovery"
SEED_PLACEBO = 20261208


def design_g9(d: pd.DataFrame, rb) -> tuple[np.ndarray, list[str]]:
    X, names = rb.design(d)
    keep = [i for i, n in enumerate(names) if n not in ("neg", "pos", "p_on_topic")]
    X = np.column_stack([d["on_topic"].to_numpy(float), X[:, keep]])
    return X, ["on_topic"] + [names[i] for i in keep]


def fit(d: pd.DataFrame, rb, rm, label: str, *, inverted: bool) -> dict:
    X, names = design_g9(d, rb)
    y, g, cl = d["y24"].to_numpy(float), d["chday"].to_numpy(), d["channel"].to_numpy()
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
    if not f["converged"] or "on_topic" not in kept:
        out["coef"] = rb.NOT_READ if not f["converged"] else "on_topic not estimable"
        return out
    V = rm.cluster_vcov(f, cl)
    k = kept.index("on_topic")
    b, se = float(f["beta"][k]), float(np.sqrt(V[k, k]))
    sb = rm.score_boot_p(y, X, g, cl, k, B=rb.B_SCORE, seed=rb.SEED_SCORE)
    r = {"estimate": b, "rate_ratio": float(np.exp(b)), "se_cr1": se, "ci95_cr1": [b - 1.96 * se, b + 1.96 * se], "p": sb["p"]}
    if inverted and not SMOKE:
        ci = rm.score_boot_ci(y, X, g, cl, k, b, se, B=rb.B_SCORE, seed=rb.SEED_SCORE)
        r.update({"ci95_score_inverted": ci["ci"], "ci_ends": {"lower": ci["lower"]["status"], "upper": ci["upper"]["status"]}})
    out["coef"]["on_topic"] = r
    return out


def placebo_on_topic(d: pd.DataFrame, rng) -> pd.DataFrame:
    d = d[d.groupby("chday")["id"].transform("size") > 1].copy()
    v = d["on_topic"].to_numpy().copy()
    new = v.copy()
    for _, idx in d.groupby("chday").indices.items():
        for i in idx:
            new[i] = v[rng.choice(idx[idx != i])]
    return d.assign(on_topic=new)


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import news_score as ns
    import r_models as rm
    import run_1_2 as r12
    import run_r_block as rb
    if SMOKE:
        rb.B_SCORE = 9
    out = rb.OUTS / "g9" / f"g9_{PART}.json"
    if not SMOKE and out.exists():
        raise SystemExit(f"{out} exists; never overwritten")
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    posts, com, _ = rb.load()
    sample, counts = rb.r1_sample(posts)
    disc = sample[sample["part"] == PART]
    res = {"label": f"G9 economic vs other posts, {PART} part; primary (BH family)", "run": r12.identity(),
           "counts": {"discovery_posts": int(len(disc)), "on_topic": int(disc["on_topic"].sum()),
                      "by_host_on_topic": {f"{a}|{b}": int(v) for (a, b), v in disc.groupby(["host", "on_topic"]).size().items()}}}
    res["G9_main"] = fit(disc, rb, rm, "G9_main", inverted=True)
    res["placebo_on_topic_of_another_post_same_channel_day"] = fit(placebo_on_topic(disc, np.random.default_rng(SEED_PLACEBO)), rb, rm,
                                                                   "G9_placebo", inverted=False)
    if PART != "discovery":
        if not SMOKE:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            print(out, hashlib.sha256(out.read_bytes()).hexdigest())
        return 0
    # secondary: non-neutral comments by group
    sent = rb.pio.read_parquet(rb.SENT, columns=["doc_id", "p_neg", "p_neu", "p_pos"]).set_index("doc_id")
    v5c = rb.pio.read_parquet(rb.V5, columns=["doc_id", "source_id"], filters=[("source", "==", "telegram_comment")]).set_index("source_id")["doc_id"]
    on = sample.set_index(["channel", "id"])["on_topic"]
    part = sample.set_index(["channel", "id"])["part"]
    keys = set(zip(sample["channel"], sample["id"]))
    c = com[np.array([k in keys for k in com["key"]])].copy()
    c["doc"] = (c["channel"] + ":" + c["id"].astype(str)).map(v5c)
    c = c[c["doc"].notna()]
    p = sent.reindex(c["doc"])[["p_neg", "p_neu", "p_pos"]].to_numpy()
    c["non_neutral"] = p.argmax(1) != 1
    idx = pd.MultiIndex.from_tuples(c["key"])
    c["post_on_topic"] = on.reindex(idx).to_numpy()
    c["part"] = part.reindex(idx).to_numpy()
    res["secondary_non_neutral_comments"] = {
        f"{a}|{'economic' if b else 'other'}": {"comments": int(len(g)), "share_non_neutral": float(g["non_neutral"].mean())}
        for (a, b), g in c.groupby(["part", "post_on_topic"])}
    res["secondary_warning"] = "the tone model (xlmr_ft) was trained on economic texts; its error on comments under other posts is unknown"
    if SMOKE:
        print(json.dumps({"smoke": "ok", "counts": res["counts"], "secondary_keys": list(res["secondary_non_neutral_comments"])}, default=str))
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(out, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
