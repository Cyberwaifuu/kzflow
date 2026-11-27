# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import r_models as rm  # noqa: E402
import run_r_block as rb  # noqa: E402

SMOKE = "--smoke" in sys.argv
B_SCORE = 9 if SMOKE else rb.B_SCORE
B_PAIR = 9 if SMOKE else rb.B_PAIR
B_R8 = 9 if SMOKE else 1000
OUT_DIR = rb.OUTS / "r_block" / "followup"
ANALYSES = ("d11_intervals", "f2_views", "r8_full", "r7_lag")
R1R3 = rb.OUTS / "r_block" / "discovery" / "r1_r3.json"
R1R3_SHA = "0fa27c821b777221290678ff4a83772c5d305a6baf773457752255a033f733b8"
F2 = rb.OUTS / "r_block" / "discovery" / "f2.json"
F2_SHA = "342e91f25d8b38fe2600f568a327e7e15c8d93ada3f114c96f1ff5b6a281ecdc"
MIN_CELL = 30


def identity() -> dict:
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ns.ROOT).stdout.strip()
    return {"branch": ns.branch(), "commit": head, "clean_tree": not dirty, "smoke": SMOKE}


# --- D11
def prep(d: pd.DataFrame, y_col: str, fe: str, interaction: bool = False):
    """The fit of run_r_block.fit_coef, step for step (D6/D9 separation, D7 rank)."""
    X, names = rb.design(d, interaction=interaction)
    y = d[y_col].to_numpy(float)
    sep = rm.separated_rows(X, y, d[fe].to_numpy())
    d, X, y = d[~sep], X[~sep], y[~sep]
    ok = rm.full_rank_columns(X, y, d[fe].to_numpy())
    X, names = X[:, ok], [n for n, k in zip(names, ok) if k]
    return d, X, y, names, rm.ppml_fe(y, X, d[fe].to_numpy())


def d11_intervals(sample: pd.DataFrame) -> dict:
    rec = json.loads(R1R3.read_text(encoding="utf-8"))
    disc = sample[sample["part"] == "discovery"]
    on = disc[disc["on_topic"]]
    pl = rb.placebo(on, np.random.default_rng(rb.SEED_PLACEBO))
    gap = on[~on["channel"].isin(rb.GAP_EIGHT)]
    rows = [("F1_and_R3_cxd", on, "y24", "chday", ("neg", "pos", "lang_kz"), False, rec["F1_and_R3_cxd"]),
            ("host_interaction", on, "y24", "chday", ("news_x_neg",), True, None),
            ("channel_x_week_fe", on, "y24", "chweek", ("neg", "lang_kz"), False, None),
            ("outcome_48h", on, "y48", "chday", ("neg", "lang_kz"), False, None),
            ("outcome_unique_24h", on, "u24", "chday", ("neg", "lang_kz"), False, None),
            ("outcome_v5_only_24h", on, "v24", "chday", ("neg", "lang_kz"), False, None),
            ("all_posts", disc, "y24", "chday", ("neg", "lang_kz"), False, None),
            ("without_eight_gap_channels", gap, "y24", "chday", ("neg", "lang_kz"), False, None),
            ("placebo_other_post_same_channel_day", pl, "y24", "chday", ("neg", "pos"), False, None)]
    out = {"note": "D11: interval = {β0 : wild cluster score bootstrap p(β0) ≥ .05}, same Webb weights, B and seed as "
                   "the p; CR1 with 19 or fewer clusters is unreliable; p and labels unchanged", "rows": {}}
    for label, d, y_col, fe, coefs, inter, r in rows:
        r = r or rec["secondaries_discovery"][label]
        d2, X, y, names, fit = prep(d, y_col, fe, inter)
        g, cl = d2[fe].to_numpy(), d2["channel"].to_numpy()
        res = {"clusters": int(d2.loc[fit["keep"], "channel"].nunique()), "converged": fit["converged"], "coef": {}}
        for c in coefs:
            k = names.index(c)
            b = float(fit["beta"][k])
            se = float(np.sqrt(rm.cluster_vcov(fit, cl)[k, k]))
            p0 = rm.score_boot_p(y, X, g, cl, k, B=B_SCORE, seed=rb.SEED_SCORE)["p"]
            if not SMOKE and (abs(b - r["coef"][c]["estimate"]) > 1e-9 or p0 != r["coef"][c]["p"]):
                raise SystemExit(f"{label}/{c}: estimate or p differs from r1_r3.json")
            t = time.time()
            ci = rm.score_boot_ci(y, X, g, cl, k, b, se, B=B_SCORE, seed=rb.SEED_SCORE)
            res["coef"][c] = {"estimate": b, "p_recorded": r["coef"][c]["p"], "p_reproduced": p0,
                              "ci95_score_inverted": ci["ci"], "lower": ci["lower"], "upper": ci["upper"],
                              "ci95_cr1_replaced": r["coef"][c]["ci95"], "se_cr1": se,
                              "evaluations": ci["evaluations"], "seconds": round(time.time() - t, 1)}
            if SMOKE:
                print(json.dumps({"fit": f"{label}|{c}", "clusters": res["clusters"], "lower_status": ci["lower"]["status"],
                                  "upper_status": ci["upper"]["status"], "evaluations": ci["evaluations"],
                                  "seconds": res["coef"][c]["seconds"]}), flush=True)
        out["rows"][label] = res
    return out


# --- F2 (g)
def f2_design(sub: pd.DataFrame, views: bool):
    X, names = rb.design(sub.assign(language="ru"))
    X = np.column_stack([sub["kz"].to_numpy(float), X[:, [names.index(n) for n in names if not n.startswith("lang_")]]])
    names = ["kz"] + [n for n in names if not n.startswith("lang_")]
    if views:
        X = np.column_stack([X, np.log1p(sub["views"].to_numpy(float))])
        names.append("log1p_views")
    return X, names


def f2_fit(sub: pd.DataFrame, y: np.ndarray, views: bool, ks: tuple[str, ...], label: str) -> dict:
    """run_r_block.f2.est with a given outcome, bootstrapping each named column (same B and seed)."""
    X, names = f2_design(sub, views)
    g, w = sub["pair"].to_numpy(), sub["week_kz"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    X, y, g, w = X[~sep], y[~sep], g[~sep], w[~sep]
    ok = rm.full_rank_columns(X, y, g)
    X, kept = X[:, ok], [n for n, k in zip(names, ok) if k]
    out = {"pairs": int(sub["pair"].nunique()), "separated_rows_dropped": int(sep.sum()),
           "columns_dropped_rank": [n for n, k in zip(names, ok) if not k], "rank": int(ok.sum()), "coef": {}}
    for c in ks:
        if c not in kept:
            out["coef"][c] = "not estimable"
            continue
        r = rm.pair_week_boot(y, X, g, w, kept.index(c), B=B_PAIR, seed=rb.SEED_PAIR)
        out.update({"pairs_used": r["pairs_used"], "weeks": r["clusters"], "converged": r["converged"]})
        out["coef"][c] = NOT_READ if not r["converged"] else {
            "estimate": r["beta"], "ci95_week_percentile": r["ci"], "p": r["p"], "se_boot": r["se_boot"], "B_ok": r["B_ok"],
            "draws_with_separated_rows": r["draws_with_separated_rows"], "draws_not_converged": r["draws_not_converged"]}
    if SMOKE:
        print(json.dumps({"fit": label, **{k: v for k, v in out.items() if k != "coef"}}), flush=True)
    return out


NOT_READ = rb.NOT_READ


def f2_views(posts: pd.DataFrame) -> dict:
    rec = json.loads(F2.read_text(encoding="utf-8"))
    d = rb.f2_table(posts)
    disc = d[(d["part"] == "discovery") & d["newsroom"].isin(["atameken", "zakon"])]
    vw = disc[disc["same_run"] | (disc["both_september"] & (disc["max_day"] <= rb.R5_LAST))]
    out = {"note": "F2 (g) on views-comparable pairs; intervals are 2.5/97.5 percentiles of the week bootstrap; "
                   "the contrast is language plus audience", "pairs_views_comparable": int(vw["pair"].nunique())}
    # covariate model: reproduces the recorded kz coefficient, adds the log-views coefficient
    cov = f2_fit(vw, vw["y24"].to_numpy(float), True, ("kz", "log1p_views"), "views_covariate")
    rk = rec["secondaries"]["views_comparable_with_log_views"]["estimate"]
    if not SMOKE and abs(cov["coef"]["kz"]["estimate"] - rk) > 1e-9:
        raise SystemExit("kz with log views differs from f2.json")
    out["log_views_covariate"] = cov
    # comments per view as the outcome (posts with views > 0; a pair enters only with both posts)
    ok_v = vw["views"].notna() & (vw["views"] > 0)
    full = vw.groupby("pair")["views"].transform(lambda v: v.notna().all() and (v > 0).all()).astype(bool)
    cv = vw[full]
    out["comments_per_view_outcome"] = {"pairs_dropped_missing_or_zero_views": int(vw["pair"].nunique() - cv["pair"].nunique()),
                                        "posts_missing_or_zero_views": int((~ok_v).sum()),
                                        **f2_fit(cv, (cv["y24"] / cv["views"]).to_numpy(float), False, ("kz",), "comments_per_view")}
    # diagnostics
    wide = vw.pivot_table(index="pair", columns="kz", values="views", aggfunc="first")
    lr = np.log1p(wide[1.0]) - np.log1p(wide[0.0])
    X, names = f2_design(vw, True)
    y, g = vw["y24"].to_numpy(float), vw["pair"].to_numpy()
    sep = rm.separated_rows(X, y, g)
    used = np.zeros(len(y), dtype=bool)
    used[~sep] = rm.used_rows(y[~sep], g[~sep])
    ok = rm.full_rank_columns(X[~sep], y[~sep], g[~sep])
    others = [j for j in range(X.shape[1]) if ok[j] and names[j] != "kz"]
    out["diagnostics"] = {
        "pairs_with_views_on_both_posts": int(wide.notna().all(1).sum()),
        "share_pairs_kz_more_views": float((wide[1.0] > wide[0.0]).mean()),
        "share_pairs_kz_fewer_views": float((wide[1.0] < wide[0.0]).mean()),
        "share_pairs_equal_views": float((wide[1.0] == wide[0.0]).mean()),
        "median_views_kz": float(wide[1.0].median()), "median_views_ru": float(wide[0.0].median()),
        "median_log_view_gap_kz_minus_ru": float(lr.median()),
        "quartiles_log_view_gap": [float(lr.quantile(0.25)), float(lr.quantile(0.75))],
        "vif_kz_given_log_views_within_pairs": rm.within_vif(X[used, 0], X[used][:, [names.index("log1p_views")]], g[used]),
        "vif_kz_given_all_other_columns_within_pairs": rm.within_vif(X[used, 0], X[used][:, others], g[used]),
        "rows_used": int(used.sum())}
    if SMOKE:
        print(json.dumps({"fit": "views_diagnostics", "rows_used": int(used.sum())}), flush=True)
    return out


# --- R.8
def r8_full() -> dict:
    import relevance_cv as rcv
    t = rb.r8_table()

    def metrics(sub: pd.DataFrame) -> dict:
        out = {"n": int(len(sub)), "read": len(sub) >= MIN_CELL,
               "labels": {int(k): int(v) for k, v in sub["y"].value_counts().sort_index().items()}}
        if len(sub) < MIN_CELL:
            out["note"] = f"under {MIN_CELL} documents: not read"
        fns = {"kappa_argmax_p": lambda x: rm.cohen_kappa(x["y"], x["hard_p"]),
               "kappa_argmax_q": lambda x: rm.cohen_kappa(x["y"], x["hard_q"]),
               "mse_S": lambda x: float(np.mean((x["S"] - x["y"]) ** 2))}
        for name, fn in fns.items():
            b = rcv.bootstrap_stats(sub.reset_index(drop=True), (lambda f, s: lambda idx: f(s.iloc[idx]))(fn, sub.reset_index(drop=True)),
                                    B=B_R8, seed=42, strata_col="stratum", group_col="group")
            b = b[np.isfinite(b)]
            out[name] = {"estimate": float(fn(sub)),
                         "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None}
        return out
    return {"note": "OOF of the pinned xlmr_ft on the 722 training documents; bootstrap B 1,000, seed 42, CV groups "
                    "within label × source strata; argmax q is the pre-registered hard label",
            "all": metrics(t), "by_language": {k: metrics(v) for k, v in t.groupby("language")},
            "by_layer_language": {f"{a}|{b}": metrics(v) for (a, b), v in t.groupby(["layer", "language"])}}


# --- R7 item 11
def r7_lag(posts: pd.DataFrame) -> dict:
    S = rb.r7(posts, stories=True)
    gb = S[S["gov_blog_lag_h"].notna()]
    lag = gb["gov_blog_lag_h"]
    return {"note": "lag (h) = first blogger post − first government post, in stories with both layers; positive = "
                    "government first", "stories": int(len(gb)),
            "first_of_the_two": {"government": int((lag > 0).sum()), "blogger": int((lag < 0).sum()),
                                 "same_time": int((lag == 0).sum())},
            "median_lag_h": float(lag.median()), "iqr_lag_h": [float(lag.quantile(0.25)), float(lag.quantile(0.75))],
            "median_abs_lag_h": float(lag.abs().median()),
            "by_layer_set": {k: {"stories": int(len(v)), "median_lag_h": float(v["gov_blog_lag_h"].median()),
                                 "iqr_lag_h": [float(v["gov_blog_lag_h"].quantile(0.25)), float(v["gov_blog_lag_h"].quantile(0.75))]}
                             for k, v in gb.groupby("layers")}}


# --- main
def main() -> int:
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not SMOKE:
        there = [a for a in ANALYSES if (OUT_DIR / f"{a}.json").exists()]
        if there:
            raise SystemExit(f"{OUT_DIR} already holds {there}; never overwritten")
    for pth, h in ((rb.V5, rb.V5_SHA), (rb.SENT, rb.SENT_SHA), (rb.NEWS, rb.NEWS_SHA), (rb.PAIRS, rb.PAIRS_SHA),
                   (rb.OOF, rb.OOF_SHA), (R1R3, R1R3_SHA), (F2, F2_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    ident = identity()
    posts, com, info = rb.load()
    sample, _ = rb.r1_sample(posts)
    errors = []
    for name, fn, args in (("d11_intervals", d11_intervals, (sample,)), ("f2_views", f2_views, (posts,)),
                           ("r8_full", r8_full, ()), ("r7_lag", r7_lag, (posts,))):
        t = time.time()
        if SMOKE:
            try:
                r = fn(*args)
                print(json.dumps({"analysis": name, "ok": True, "seconds": round(time.time() - t, 1)}), flush=True)
            except Exception as e:  # noqa: BLE001 - smoke collects every error
                import traceback
                errors.append(name)
                print(json.dumps({"analysis": name, "ERROR": repr(e)[:400],
                                  "where": [f"{f.name}:{f.lineno}" for f in traceback.extract_tb(e.__traceback__)][-5:]}), flush=True)
            continue
        r = {"label": "block R follow-up (owner 2026-11-27); discovery part; post hoc reporting", "run": ident,
             **fn(*args), "seconds": round(time.time() - t, 1)}
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        f = OUT_DIR / f"{name}.json"
        f.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        print(f, ns.sha256(f), flush=True)
    if SMOKE:
        print(json.dumps({"smoke_errors": errors}))
        return 1 if errors else 0
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
