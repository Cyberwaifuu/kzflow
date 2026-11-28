# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import news_score as ns  # noqa: E402
import r0_inventory as r0  # noqa: E402
import r_models as rm  # noqa: E402

pio, cfg = ns.pio, ns.cfg
V5 = ns.ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
V5_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"
SENT = Path.home() / "Projects" / "diss" / "cv_pinned" / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
SENT_SHA = "051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac"
OUTS = Path.home() / "Projects" / "diss" / "explore_outputs"
NEWS = OUTS / "news_scores" / "news_scores.parquet"
NEWS_SHA = "6f4a87167d93333ceaca68862b9548f61f8327d99937d3002c1edff96bd20a4d"
PAIRS = OUTS / "r3_pairs" / "r3_pairs_full.parquet"
PAIRS_SHA = "ef897cf1c0df536233f50f5f600b4c883ae824e2742b344b09f337560d73b690"
OOF = Path.home() / "Projects" / "diss" / "cv_pinned" / "logs" / "sentiment_v1" / "oof_xlmr_ft.json"
OOF_SHA = "300568fd2e03c9a1afb398f358c33a60aa028936c24bd925d9b4c7a051491199"
OUT_DIR = OUTS / "r_block" / "discovery"
ANALYSES = ("sample_counts", "r1_r3", "f2", "r3_tables", "r5", "r8", "r7", "seconds")

THR = 0.1861023650264916
DISC_END = "2026-05-31"
R1_LAST = "2026-08-26"
EXCL = (("2026-05-24", "2026-05-25"), ("2026-08-27", "2026-08-31"))
R5_LAST, R5_EXCL = "2026-08-15", ("2026-05-12", "2026-05-25")
CAP = 1000
B_SCORE, SEED_SCORE = 9999, 20261128
B_PAIR, SEED_PAIR = 9999, 20261202
B_R8 = 1000
SMOKE = "--smoke" in sys.argv
if SMOKE:
    B_SCORE = B_PAIR = B_R8 = 9
ERRORS: list[str] = []
SEED_PLACEBO = 20261129
GAP_EIGHT = ("@qumash_kz", "@Zanamiviehali", "@tengri_live", "@commentariuskz", "@atamekenbusiness", "@zakonkz",
             "@kursivm", "@ulysmediatg")
LANGS = ("kz", "parallel", "mixed", "other")           # Russian is the reference
GRID_H = (1, 6, 24, 48, 168, 336)
PER_LANG_NOTE = "per-language model error is measured only out of fold on the 722 training documents; Phase 2 is paused"


def excluded(day: str) -> bool:
    return any(a <= day <= b for a, b in EXCL)


def part(day: str) -> str:
    return "discovery" if day <= DISC_END else "check"


# --- data
def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    posts, _ = r0.load_posts()
    com, _ = r0.load_comments()
    posts = posts.assign(host=posts["actor_type"].map({"government": "government", "blogger": "blogger",
                                                       "news_source": "news"}),
                         source_id=posts["channel"] + ":" + posts["id"].astype(str),
                         ts=pd.to_datetime(posts["date"], utc=True))
    v5 = pio.read_parquet(V5, columns=["doc_id", "source", "source_id", "local_day", "language", "p_on_topic",
                                       "char_length_original"])
    assert v5["local_day"].min() >= ns.WINDOW[0] and v5["local_day"].max() <= ns.WINDOW[1]
    sent = pio.read_parquet(SENT, columns=["doc_id", "S"]).set_index("doc_id")["S"]
    vp = v5[v5["source"] == "telegram_post"].assign(S=lambda d: d["doc_id"].map(sent))
    news = pio.read_parquet(NEWS, columns=["doc_id", "source_id", "local_day", "language", "p_on_topic", "S",
                                           "char_length_original"])
    assert news["local_day"].min() >= ns.WINDOW[0] and news["local_day"].max() <= ns.WINDOW[1]
    meta = pd.concat([vp[["doc_id", "source_id", "language", "p_on_topic", "S", "char_length_original"]],
                      news[["doc_id", "source_id", "language", "p_on_topic", "S", "char_length_original"]]]).set_index("source_id")
    posts = posts.join(meta, on="source_id")
    # comments relative to their parent post
    pk = posts.set_index(["channel", "id"])
    idx = pd.MultiIndex.from_arrays([com["channel"], com["parent_post_id"]])
    com = com.assign(p_ts=pk["ts"].reindex(idx).to_numpy(), ts=pd.to_datetime(com["date"], utc=True))
    com = com[com["p_ts"].notna()].copy()
    com["dh"] = (com["ts"] - pd.to_datetime(com["p_ts"], utc=True)).dt.total_seconds() / 3600
    v5c = set(v5.loc[v5["source"] == "telegram_comment", "source_id"])
    com["in_v5"] = (com["channel"] + ":" + com["id"].astype(str)).isin(v5c)
    vc = v5[v5["source"] == "telegram_comment"].set_index("source_id")["language"]
    com["language"] = (com["channel"] + ":" + com["id"].astype(str)).map(vc)
    key = list(zip(com["channel"], com["parent_post_id"]))
    com["key"] = key
    w24 = (com["dh"] >= 0) & (com["dh"] <= 24)
    w48 = (com["dh"] >= 0) & (com["dh"] <= 48)
    g = com.groupby(["channel", "parent_post_id"])
    cnt = pd.DataFrame({"n_all": g.size(), "y24": com[w24].groupby(["channel", "parent_post_id"]).size(),
                        "y48": com[w48].groupby(["channel", "parent_post_id"]).size(),
                        "u24": com[w24].groupby(["channel", "parent_post_id"])["user_hash"].nunique(),
                        "v24": com[w24 & com["in_v5"]].groupby(["channel", "parent_post_id"]).size()})
    pidx = pd.MultiIndex.from_arrays([posts["channel"], posts["id"]])
    for c in cnt.columns:
        posts[c] = cnt[c].reindex(pidx).fillna(0).astype(int).to_numpy()
    # comment-enabled span: first to last in-window day with counter > 0 or a collected comment
    on = posts[(posts["replies_count"].fillna(0) > 0) | (posts["n_all"] > 0)]
    span = on.groupby("channel")["local_day"].agg(["min", "max"])
    posts["in_span"] = [(c in span.index) and span.loc[c, "min"] <= d <= span.loc[c, "max"]
                        for c, d in zip(posts["channel"], posts["local_day"])]
    posts["hour"] = posts["ts"].dt.tz_convert("Etc/GMT-5").dt.hour
    posts["week"] = posts["ts"].dt.tz_convert("Etc/GMT-5").dt.strftime("%G-W%V")
    posts["chday"] = posts["channel"] + "|" + posts["local_day"]
    posts["chweek"] = posts["channel"] + "|" + posts["week"]
    posts["part"] = [part(d) for d in posts["local_day"]]
    posts["on_topic"] = posts["p_on_topic"] >= THR
    info = {"posts_in_window": int(len(posts)), "comments_with_in_window_parent": int(len(com)),
            "channels_with_span": {c: [span.loc[c, "min"], span.loc[c, "max"]] for c in span.index}}
    return posts, com, info


def design(d: pd.DataFrame, *, interaction: bool = False) -> tuple[np.ndarray, list[str]]:
    S = d["S"].to_numpy(float)
    cols = {"neg": np.maximum(-S, 0), "pos": np.maximum(S, 0), "p_on_topic": d["p_on_topic"].to_numpy(float),
            "log1p_chars": np.log1p(d["char_length_original"].to_numpy(float))}
    for lg in LANGS:
        cols[f"lang_{lg}"] = (d["language"] == lg).to_numpy(float)
    for h in range(1, 24):
        cols[f"hour_{h}"] = (d["hour"] == h).to_numpy(float)
    if interaction:
        cols["news_x_neg"] = (d["host"] == "news").to_numpy(float) * cols["neg"]
    names = list(cols)
    return np.column_stack([cols[n] for n in names]), names


varying = rm.varying
NOT_READ = "not converged; not read"


def show(label: str, struct: dict) -> None:
    """Smoke mode: per-fit structure only, never an estimate."""
    if SMOKE:
        print(json.dumps({"fit": label, **struct}, ensure_ascii=False, default=str), flush=True)


def smoke_safe(fn):
    """Smoke mode: an error is printed with the fit's label and the run goes on; real run: errors stop it."""
    def wrapped(*a, label: str, **k):
        if not SMOKE:
            return fn(*a, label=label, **k)
        try:
            return fn(*a, label=label, **k)
        except Exception as e:  # noqa: BLE001 - smoke mode collects every error
            ERRORS.append(label)
            print(json.dumps({"fit": label, "ERROR": repr(e)[:400]}, ensure_ascii=False), flush=True)
            return None
    return wrapped


@smoke_safe
def fit_coef(d: pd.DataFrame, y_col: str, fe: str, coefs: tuple[str, ...], *, label: str, interaction=False,
             boot=True) -> dict:
    X, names = design(d, interaction=interaction)
    y = d[y_col].to_numpy(float)
    sep = rm.separated_rows(X, y, d[fe].to_numpy())           # D6: separated rows out before the fit
    d, X, y = d[~sep], X[~sep], y[~sep]
    ok = rm.full_rank_columns(X, y, d[fe].to_numpy())         # D7: full rank after within-group demeaning
    dropped_cols = [n for n, k in zip(names, ok) if not k]
    X, names = X[:, ok], [n for n, k in zip(names, ok) if k]
    fit = rm.ppml_fe(y, X, d[fe].to_numpy())
    out = {"n_posts": int(len(d)), "n_used": fit["n_used"], "fe_groups_used": fit["groups_used"],
           "dropped_singleton_groups": fit["dropped_singleton_groups"], "dropped_all_zero_groups": fit["dropped_all_zero_groups"],
           "clusters": int(d.loc[fit["keep"], "channel"].nunique()), "separated_rows_dropped": int(sep.sum()),
           "columns_dropped_rank": dropped_cols, "rank": int(ok.sum()),
           "hessian_full_rank": bool(np.linalg.matrix_rank(fit["H"]) == X.shape[1]),
           "converged": fit["converged"], "iterations": fit["iterations"], "coef": {}}
    struct = {k: v for k, v in out.items() if k != "coef"}
    V = rm.cluster_vcov(fit, d["channel"].to_numpy()) if fit["converged"] else None
    for c in coefs:
        if c not in names:
            out["coef"][c] = None
            continue
        if not fit["converged"]:                              # D8
            out["coef"][c] = NOT_READ
            continue
        k = names.index(c)
        b, se = float(fit["beta"][k]), float(np.sqrt(V[k, k]))
        r = {"estimate": b, "se_cr1": se, "ci95": [b - 1.96 * se, b + 1.96 * se]}
        if boot:
            sb = rm.score_boot_p(y, X, d[fe].to_numpy(), d["channel"].to_numpy(), k, B=B_SCORE, seed=SEED_SCORE)
            r.update({"p": sb["p"], "score_T": sb["T"], "bootstrap": f"wild cluster score, Webb, B {B_SCORE:,}",
                      "restricted_fit_converged": sb["restricted_converged"]})
            struct[f"restricted_fit_converged_{c}"] = sb["restricted_converged"]
        out["coef"][c] = r
    show(label, struct)
    return out


# --- R1 and R3 (channel x day)
def r1_sample(posts: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    p = posts[posts["host"].isin(["blogger", "news"]) & (posts["local_day"] <= R1_LAST)]
    c = {"posts_blogger_news_to_08_26": int(len(p))}
    p = p[~p["local_day"].map(excluded)]
    c["after_capture_exclusions"] = int(len(p))
    c["structural_zeros_excluded"] = int((~p["in_span"]).sum())
    p = p[p["in_span"]]
    c["no_S_excluded"] = int(p["S"].isna().sum())
    p = p[p["S"].notna()]
    cap = (p["n_all"] >= CAP) | (p["replies_count"].fillna(0) >= CAP)
    c["cap_excluded"] = int(cap.sum())
    p = p[~cap]
    c["sample_all_posts"] = int(len(p))
    c["sample_on_topic"] = int(p["on_topic"].sum())
    c["by_part_on_topic"] = p[p["on_topic"]]["part"].value_counts().to_dict()
    c["by_part_host_on_topic"] = {f"{a}|{b}": int(v) for (a, b), v in p[p["on_topic"]].groupby(["part", "host"]).size().items()}
    return p, {str(k): v for k, v in c.items()}


def placebo(d: pd.DataFrame, rng) -> pd.DataFrame:
    """S of another random post of the same channel-day; singleton channel-days drop."""
    d = d[d.groupby("chday")["id"].transform("size") > 1].copy()
    newS = d["S"].to_numpy().copy()
    for _, idx in d.groupby("chday").indices.items():
        for i in idx:
            others = idx[idx != i]
            newS[i] = d["S"].to_numpy()[rng.choice(others)]
    return d.assign(S=newS)


def r1_r3(sample: pd.DataFrame) -> dict:
    disc = sample[sample["part"] == "discovery"]
    on = disc[disc["on_topic"]]
    res = {"F1_and_R3_cxd": fit_coef(on, "y24", "chday", ("neg", "pos", "lang_kz"), label="F1_and_R3_cxd")}
    res["channel_days_with_kz_and_ru_post"] = int(on.groupby("chday")["language"].agg(lambda s: {"kz", "ru"} <= set(s)).sum())
    sec = {}
    sec["host_interaction"] = fit_coef(on, "y24", "chday", ("news_x_neg",), interaction=True, label="host_interaction")
    sec["channel_x_week_fe"] = fit_coef(on, "y24", "chweek", ("neg", "lang_kz"), label="channel_x_week_fe")
    sec["outcome_48h"] = fit_coef(on, "y48", "chday", ("neg", "lang_kz"), label="outcome_48h")
    sec["outcome_unique_24h"] = fit_coef(on, "u24", "chday", ("neg", "lang_kz"), label="outcome_unique_24h")
    sec["outcome_v5_only_24h"] = fit_coef(on, "v24", "chday", ("neg", "lang_kz"), label="outcome_v5_only_24h")
    sec["all_posts"] = fit_coef(disc, "y24", "chday", ("neg", "lang_kz"), label="all_posts")
    sec["without_eight_gap_channels"] = fit_coef(on[~on["channel"].isin(GAP_EIGHT)], "y24", "chday", ("neg", "lang_kz"), label="without_eight_gap_channels")
    pl = placebo(on, np.random.default_rng(SEED_PLACEBO))
    sec["placebo_other_post_same_channel_day"] = fit_coef(pl, "y24", "chday", ("neg", "pos"), label="placebo_other_post_same_channel_day")
    loo = {}
    for ch in sorted(on["channel"].unique()):
        f = fit_coef(on[on["channel"] != ch], "y24", "chday", ("neg", "lang_kz"), boot=False, label=f"leave_out|{ch}")
        loo[ch] = None if f is None else {k: (v["estimate"] if isinstance(v, dict) else v) for k, v in f["coef"].items()}
    sec["leave_one_channel_out_estimates"] = loo
    sec["negative_binomial_nb2"] = nb2(on, label="negative_binomial_nb2")
    res["secondaries_discovery"] = sec
    return res


@smoke_safe
def nb2(d: pd.DataFrame, *, label: str) -> dict:
    import statsmodels.api as sm
    X0, _ = design(d)
    Dm = pd.get_dummies(d["channel"].astype(str), dtype=float).to_numpy()
    Wm = pd.get_dummies(d["week"].astype(str), dtype=float).to_numpy()
    sep = rm.separated_rows(np.column_stack([X0, Dm, Wm]), d["y24"].to_numpy(float), np.zeros(len(d)))   # D6
    d = d[~sep]
    X, names = design(d)
    D = pd.get_dummies(d["channel"].astype(str), dtype=float)
    W = pd.get_dummies(d["week"].astype(str), dtype=float)
    A = np.column_stack([X, D.to_numpy(), W.to_numpy()])
    anames = names + [f"ch|{c}" for c in D.columns] + [f"wk|{c}" for c in W.columns]
    y = d["y24"].to_numpy(float)
    ok = rm.full_rank_columns(A, y, np.zeros(len(d)))        # D7; one group = the intercept
    kept = [n for n, k in zip(anames, ok) if k]
    Z = np.column_stack([np.ones(len(d)), A[:, ok]])
    struct = {"fe": "channel and week dummies", "n_posts": int(len(d)), "separated_rows_dropped": int(sep.sum()),
              "columns_dropped_rank": [n for n, k in zip(anames, ok) if not k], "rank": int(ok.sum()) + 1}
    try:
        m = sm.NegativeBinomial(y, Z).fit(disp=0, maxiter=200, cov_type="cluster",
                                          cov_kwds={"groups": pd.factorize(d["channel"])[0]})
    except Exception as e:      # reported, not hidden
        show(label, {**struct, "error": repr(e)[:300]})
        return {**struct, "error": repr(e)}
    struct["converged"] = bool(m.mle_retvals.get("converged", False))
    show(label, struct)
    if not struct["converged"]:                              # D8: not read, no retuning
        return {**struct, "coef": NOT_READ}
    out = {}
    for c in ("neg", "lang_kz"):
        if c in kept:
            k = 1 + kept.index(c)
            out[c] = {"estimate": float(m.params[k]), "se_cluster": float(m.bse[k]), "p_cluster": float(m.pvalues[k])}
    return {**struct, "coef": out}


# --- F2 sister pairs
def f2_table(posts: pd.DataFrame) -> pd.DataFrame:
    pairs = pio.read_parquet(PAIRS)
    pairs = pairs[pairs["kz_on_topic"] & pairs["ru_on_topic"] & pairs["both_comment_span"]]
    pairs = pairs[~(pairs["kz_day"].map(excluded) | pairs["ru_day"].map(excluded))]
    by_doc = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    rows = []
    for _, r in pairs.iterrows():
        for side, doc in (("kz", r["kz_doc"]), ("ru", r["ru_doc"])):
            p = by_doc.loc[doc]
            rows.append({"pair": f"{r['kz_doc']}|{r['ru_doc']}", "newsroom": r["newsroom"], "part": r["part"],
                         "kz": 1.0 if side == "kz" else 0.0, "week_kz": by_doc.loc[r["kz_doc"], "week"],
                         "digits_agree": r["digits_agree"], "same_run": r["same_run"], "both_september": r["both_september"],
                         "max_day": max(r["kz_day"], r["ru_day"]), "views": p["views"], **{c: p[c] for c in
                         ("y24", "S", "p_on_topic", "char_length_original", "hour", "language", "channel", "host")}})
    return pd.DataFrame(rows)


def f2(posts: pd.DataFrame) -> dict:
    d = f2_table(posts)

    @smoke_safe
    def est(sub: pd.DataFrame, views: bool = False, *, label: str) -> dict:
        X, names = design(sub.assign(language="ru"))          # language enters as the kz column below
        X = np.column_stack([sub["kz"].to_numpy(float), X[:, [names.index(n) for n in names if not n.startswith("lang_")]]])
        names = ["kz"] + [n for n in names if not n.startswith("lang_")]
        if views:
            X = np.column_stack([X, np.log1p(sub["views"].to_numpy(float))])
            names.append("log1p_views")
        n_pairs = int(sub["pair"].nunique())
        sep = rm.separated_rows(X, sub["y24"].to_numpy(float), sub["pair"].to_numpy())   # D6
        sub, X = sub[~sep], X[~sep]
        ok = rm.full_rank_columns(X, sub["y24"].to_numpy(float), sub["pair"].to_numpy())   # D7, kz first
        struct = {"pairs": n_pairs, "separated_rows_dropped": int(sep.sum()),
                  "columns_dropped_rank": [n for n, k in zip(names, ok) if not k], "rank": int(ok.sum())}
        if not ok[0]:                                  # the kz column is the tested one
            show(label, {**struct, "kz": "not estimable"})
            return {**struct, "estimate": None, "note": "kz column not estimable"}
        X = X[:, ok]
        r = rm.pair_week_boot(sub["y24"].to_numpy(float), X, sub["pair"].to_numpy(), sub["week_kz"].to_numpy(), 0,
                              B=B_PAIR, seed=SEED_PAIR)
        struct.update({"pairs_used_y_gt_0": r["pairs_used"], "weeks": r["clusters"], "converged": r["converged"],
                       "iterations": r["iterations"], "B": B_PAIR, "B_ok": r["B_ok"],
                       "draws_with_separated_rows": r["draws_with_separated_rows"], "draws_not_converged": r["draws_not_converged"]})
        show(label, struct)
        if not r["converged"]:                         # D8
            return {**struct, "estimate": NOT_READ}
        return {**struct, "estimate": r["beta"], "ci95": r["ci"], "p": r["p"], "se_boot": r["se_boot"]}

    disc = d[(d["part"] == "discovery") & d["newsroom"].isin(["atameken", "zakon"])]
    out = {"F2_pooled": est(disc, label="F2_pooled"),
           "per_newsroom": {n: est(disc[disc["newsroom"] == n], label=f"F2|{n}") for n in ("atameken", "zakon")}}
    dg = disc[disc["digits_agree"].astype("boolean").fillna(False)]
    vw = disc[disc["same_run"] | (disc["both_september"] & (disc["max_day"] <= R5_LAST))]
    out["secondaries"] = {"digits_agree_pairs": est(dg, label="F2|digits_agree") if dg["pair"].nunique() >= 30 else {"pairs": int(dg["pair"].nunique())},
                          "views_comparable_with_log_views": est(vw, views=True, label="F2|views_comparable") if vw["pair"].nunique() >= 30 else {"pairs": int(vw["pair"].nunique())},
                          "ulys_check_part_only": est(d[d["newsroom"] == "ulys"], label="F2|ulys_check") if (d["newsroom"] == "ulys").any() else None}
    out["counts"] = d.groupby(["newsroom", "part"])["pair"].nunique().to_dict()
    out["counts"] = {f"{a}|{b}": int(v) for (a, b), v in out["counts"].items()}
    return out


# --- R3 tables
def r3_tables(sample: pd.DataFrame, com: pd.DataFrame, posts: pd.DataFrame) -> dict:
    out = {}
    for pt in ("discovery", "check", "all"):
        s = sample if pt == "all" else sample[sample["part"] == pt]
        keys = set(zip(s["channel"], s["id"]))
        c = com[np.array([k in keys for k in com["key"]]) & com["language"].notna().to_numpy()]   # pandas 3 (D10)
        plang = s.set_index(["channel", "id"])["language"]
        c = c.assign(post_language=plang.reindex(pd.MultiIndex.from_tuples(c["key"])).to_numpy(),
                     host=s.set_index(["channel", "id"])["host"].reindex(pd.MultiIndex.from_tuples(c["key"])).to_numpy())
        tab = c.groupby(["host", "post_language", "language"]).size()
        out[pt] = {"post_x_comment_language_by_host": {"|".join(k): int(v) for k, v in tab.items()},
                   "share_ru_comments_under_kz_posts": float((c.loc[c["post_language"] == "kz", "language"] == "ru").mean())
                   if (c["post_language"] == "kz").any() else None,
                   "share_commented_posts_by_language": s.groupby(["host", "language"])["n_all"].apply(lambda v: float((v > 0).mean()))
                   .rename(lambda x: x).to_dict()}
        out[pt]["share_commented_posts_by_language"] = {"|".join(k): v for k, v in out[pt]["share_commented_posts_by_language"].items()}
        bych = c.groupby(["channel", "post_language", "language"]).size()
        out[pt]["post_x_comment_language_by_channel"] = {"|".join(k): int(v) for k, v in bych.items()}
    gov = posts[posts["host"] == "government"]
    gk = set(zip(gov["channel"], gov["id"]))
    gc = com[[k in gk for k in com["key"]]]
    out["government_descriptive"] = {"comments": int(len(gc)), "in_v5": int(gc["in_v5"].sum()),
                                     "comment_language_v5": gc["language"].value_counts().to_dict()}
    return out


# --- R5
def r5(posts: pd.DataFrame, com: pd.DataFrame) -> dict:
    p = posts[(posts["local_day"] <= R5_LAST) & ~posts["local_day"].between(*R5_EXCL) & posts["in_span"] & (posts["n_all"] > 0)]
    keys = set(zip(p["channel"], p["id"]))
    c = com[np.array([k in keys for k in com["key"]]) & (com["dh"] >= 0).to_numpy()]   # pandas 3 (D10)
    meta = p.set_index(pd.MultiIndex.from_arrays([p["channel"], p["id"]]))[["host", "language", "part"]]
    rows = []
    for k, v in c.groupby("key")["dh"]:
        r = rm.decay_stats(v.to_numpy())
        if r["n"]:
            rows.append({**r, **meta.loc[k].to_dict()})
    st = pd.DataFrame(rows)
    out = {"posts": int(len(st)), "comments": int(len(c))}
    for by in ("host", "language", "part"):
        out[f"by_{by}"] = {str(k): {"posts": int(len(v)), "median_t_median_h": float(v["t_median_h"].median()),
                                    "median_t_p90_h": float(v["t_p90_h"].median()),
                                    **{f"mean_{b}": float(v[b].mean()) for b in v.columns if str(b).startswith("share_")}}
                           for k, v in st.groupby(by)}
    idx = pd.MultiIndex.from_tuples(c["key"])
    cc = c.assign(host=meta["host"].reindex(idx).to_numpy(), language_post=meta["language"].reindex(idx).to_numpy())
    cc = cc[cc["dh"] <= 14 * 24]
    out["cumulative_arrival_share"] = {f"{by}={k}": {f"{h}h": float((v["dh"] <= h).mean()) for h in GRID_H}
                                       for by in ("host", "language_post") for k, v in cc.groupby(by)}
    return out


# --- R7
def r7(posts: pd.DataFrame, *, stories: bool = False, members: bool = False):
    """R7 summary; stories=True returns the per-story table instead (used by r_block_followup.py); members=True
    returns the post-level table with every post's component (G1, 2026-11-28)."""
    import build_wave2_sample as bws
    import coordination_flag as cf
    v5 = pio.read_parquet(V5, columns=["doc_id", "source", "text"], filters=[("source", "==", "telegram_post")])
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    news = pd.concat([ns.build_docs(ns.read_in_window(f, ns.in_window_ids(f)[0]), rx_ru, rx_kz)[0][["doc_id", "text"]]
                      for f in ns.news_files()], ignore_index=True)
    texts = pd.concat([v5[["doc_id", "text"]], news], ignore_index=True)
    p = posts.dropna(subset=["doc_id"]).set_index("doc_id")
    texts = texts[texts["doc_id"].isin(p.index)]
    sets = [bws.shingle_set(t) for t in texts["text"]]
    ok = np.array([len(a) > 0 for a in sets])
    texts = texts[ok].reset_index(drop=True)
    sets = [a for a, k in zip(sets, ok) if k]
    sig = cf.signatures([set(a) for a in sets])
    pairs = [(i, j) for i, j in cf.candidate_pairs(sig)
             if bws._jaccard_at_least(len(sets[i] & sets[j]), len(sets[i] | sets[j]), bws.NEAR_DUP_JACCARD)]
    del sets, sig
    comp = cf.components(len(texts), pairs)
    d = p.loc[texts["doc_id"], ["channel", "host", "ts", "local_day", "on_topic", "y24"]].reset_index()
    d["story"] = comp
    d["y24_ok"] = np.where(d["local_day"].map(excluded), np.nan, d["y24"])
    if members:
        return d
    st = d.groupby("story").agg(channels=("channel", "nunique"), layers=("host", "nunique"), n=("doc_id", "size"))
    multi = st[st["channels"] >= 2].index
    dm = d[d["story"].isin(multi)].sort_values("ts")
    rows = []
    for s, g in dm.groupby("story"):
        t0 = g["ts"].iloc[0]
        first_layers = sorted(set(g.loc[g["ts"] == t0, "host"]))
        gb = g[g["host"] == "government"]["ts"]
        bb = g[g["host"] == "blogger"]["ts"]
        rows.append({"story": s, "channels": g["channel"].nunique(), "layers": "+".join(sorted(set(g["host"]))),
                     "hours_first_to_last": (g["ts"].iloc[-1] - t0).total_seconds() / 3600,
                     "first_layer": "+".join(first_layers), "comments_24h": float(np.nansum(g["y24_ok"])),
                     "on_topic_first": bool(g["on_topic"].iloc[0]), "part": part(g["local_day"].iloc[0]),
                     "gov_blog_lag_h": (bb.min() - gb.min()).total_seconds() / 3600 if len(gb) and len(bb) else np.nan})
    S = pd.DataFrame(rows)
    if stories:
        return S

    def summ(x: pd.DataFrame) -> dict:
        return {"stories": int(len(x)), "median_channels": float(x["channels"].median()) if len(x) else None,
                "median_hours_first_to_last": float(x["hours_first_to_last"].median()) if len(x) else None,
                "first_layer": x["first_layer"].value_counts().to_dict(), "layer_sets": x["layers"].value_counts().to_dict(),
                "median_comments_24h": float(x["comments_24h"].median()) if len(x) else None}
    gb = S[S["gov_blog_lag_h"].notna()]
    return {"posts": int(len(d)), "pairs": len(pairs), "all": summ(S), "on_topic_first": summ(S[S["on_topic_first"]]),
            "by_part": {k: summ(v) for k, v in S.groupby("part")},
            "gov_and_blogger_stories": {"stories": int(len(gb)),
                                        "first_of_the_two": {"government": int((gb["gov_blog_lag_h"] > 0).sum()),
                                                             "blogger": int((gb["gov_blog_lag_h"] < 0).sum()),
                                                             "same_time": int((gb["gov_blog_lag_h"] == 0).sum())},
                                        "median_lag_h_gov_to_blog": float(gb["gov_blog_lag_h"].median()),
                                        "median_abs_lag_h": float(gb["gov_blog_lag_h"].abs().median())}}


# --- R.8
def r8_table() -> pd.DataFrame:
    import sentiment_run as sr
    _, _, folds, table, _ = sr.build_data()
    oof = json.loads(OOF.read_text(encoding="utf-8"))
    t = table.set_index("doc_id_v3").loc[oof["doc_ids"]].reset_index()
    if [int(f) for f in t["fold"]] != [int(f) for f in oof["folds"]]:
        raise SystemExit("OOF folds ≠ the table's folds")
    p, q = np.asarray(oof["p"]), np.asarray(oof["p_dec"])
    return t.assign(S=p[:, 2] - p[:, 0], hard_p=np.array([-1, 0, 1])[p.argmax(1)], hard_q=np.array([-1, 0, 1])[q.argmax(1)])


def r8() -> dict:
    import relevance_cv as rcv
    t = r8_table()

    def metrics(sub: pd.DataFrame) -> dict:
        y = sub["y"].to_numpy()

        def stat_fn(fn):
            return lambda idx: fn(sub.iloc[idx])
        mse = lambda x: float(np.mean((x["S"] - x["y"]) ** 2))  # noqa: E731
        kp = lambda x: rm.cohen_kappa(x["y"], x["hard_p"])     # noqa: E731
        kq = lambda x: rm.cohen_kappa(x["y"], x["hard_q"])     # noqa: E731
        out = {"n": int(len(sub)), "by_fold": sub["fold"].value_counts().sort_index().to_dict(),
               "labels": {int(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()}}
        for name, fn in (("mse_S", mse), ("kappa_argmax_p", kp), ("kappa_argmax_q", kq)):
            b = rcv.bootstrap_stats(sub.reset_index(drop=True), stat_fn(fn), B=B_R8, seed=42, strata_col="stratum", group_col="group")
            b = b[np.isfinite(b)]
            out[name] = {"estimate": float(fn(sub)), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None}
        return out
    res = {"all": metrics(t), "by_language": {k: metrics(v) for k, v in t.groupby("language")},
           "by_layer_language": {f"{a}|{b}": metrics(v) for (a, b), v in t.groupby(["layer", "language"]) if len(v) >= 10},
           "note": "OOF of the pinned xlmr_ft; S = p(+1) − p(−1) with p as the series build it; argmax q is the pre-registered hard label; small cells (< 10) are not reported"}
    return res


# --- main
def plumbing() -> int:
    """Counts and shapes only, no estimate: data load, R1 sample filters, F2 pair table, R.8 join."""
    posts, com, info = load()
    sample, counts = r1_sample(posts)
    on = sample[(sample["part"] == "discovery") & sample["on_topic"]]
    X, names = design(on)
    d = f2_table(posts)
    t = r8_table()
    print(json.dumps({"posts": info["posts_in_window"], "comments": info["comments_with_in_window_parent"],
                      "r1_counts": counts, "r1_discovery_on_topic_design": list(X.shape), "columns": len(names),
                      "f2_rows": len(d), "f2_pairs_by_newsroom_part": {f"{a}|{b}": int(v) for (a, b), v in
                                                    d.groupby(["newsroom", "part"])["pair"].nunique().items()}, "f2_missing_values": int(d[["y24", "S", "hour"]].isna().sum().sum()),
                      "r8_rows": len(t), "r8_languages": t["language"].value_counts().to_dict(),
                      "r8_layers": t["layer"].value_counts().to_dict()}, ensure_ascii=False, default=str))
    return 0


def main() -> int:
    if "--plumbing" in sys.argv:
        return plumbing()
    if ns.branch() != ns.BRANCH:
        raise SystemExit(f"branch is not {ns.BRANCH}")
    if not SMOKE:
        there = [a for a in ANALYSES if (OUT_DIR / f"{a}.json").exists()]
        if there:
            raise SystemExit(f"{OUT_DIR} already holds {there}; never overwritten")
    for pth, h in ((V5, V5_SHA), (SENT, SENT_SHA), (NEWS, NEWS_SHA), (PAIRS, PAIRS_SHA), (OOF, OOF_SHA)):
        if ns.sha256(pth) != h:
            raise SystemExit(f"{pth.name}: SHA-256 ≠ record")
    tm = {}

    def step(name: str, fn, *a):
        """Runs one analysis; real run: writes it to its own file at once; smoke: structure only, nothing saved."""
        t = time.time()
        if SMOKE:
            try:
                r = fn(*a)
                print(json.dumps({"analysis": name, "ok": True, "top_keys": list(r)[:12]}, ensure_ascii=False), flush=True)
            except Exception as e:  # noqa: BLE001
                ERRORS.append(name)
                print(json.dumps({"analysis": name, "ERROR": repr(e)[:400]}, ensure_ascii=False), flush=True)
                r = None
        else:
            r = fn(*a)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            f = OUT_DIR / f"{name}.json"
            f.write_text(json.dumps(r, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
            print(f, ns.sha256(f), flush=True)
        tm[name] = round(time.time() - t, 1)
        return r

    t0 = time.time()
    posts, com, info = load()
    tm["load"] = round(time.time() - t0, 1)
    sample, counts = r1_sample(posts)
    step("sample_counts", lambda: {"label": "block R first run: discovery part of F1 and F2, secondaries, R3 tables, "
                                            "R5, R7, R.8; post hoc", "per_language_note": PER_LANG_NOTE, "info": info,
                                   "r1_sample_counts": counts})
    step("r1_r3", r1_r3, sample)
    step("f2", f2, posts)
    step("r3_tables", r3_tables, sample, com, posts)
    step("r5", r5, posts, com)
    step("r8", r8)
    step("r7", r7, posts)
    if SMOKE:
        print(json.dumps({"smoke_errors": ERRORS, "seconds": tm}), flush=True)
        return 1 if ERRORS else 0
    step("seconds", lambda: dict(tm))
    return 0


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
