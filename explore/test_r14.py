# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _toy():
    t = lambda h: pd.Timestamp("2026-02-02 06:00", tz="UTC") + pd.Timedelta(hours=h)   # noqa: E731
    P = pd.DataFrame({"hstory": [1, 1, 1, 1, 2, 2], "doc_id": list("abcdef"), "channel": ["g", "n", "b1", "b2", "n", "n2"],
                      "host": ["government", "news", "blogger", "blogger", "news", "news"],
                      "ts": [t(0), t(1), t(3), t(5), t(0), t(60)], "key": [("g", 1), ("n", 1), ("b1", 1), ("b2", 1), ("n", 2), ("n2", 2)]})
    C = pd.DataFrame({"key": [("n", 1)] * 4 + [("b1", 1)] * 2 + [("b2", 1)] + [("n", 1)],
                      "ts": [t(1.5), t(2), t(4), t(6), t(3.5), t(4), t(5.5), t(50)]})
    return P, C


def test_story_table_and_h1_shares_first_blogger_and_48h_and_broken_last_blogger():
    import h_stories as hs
    P, C = _toy()
    S, c = hs.story_table(P, C)
    assert S.loc[1, "first_layer"] == "government" and bool(S.loc[1, "has_news"]) and bool(S.loc[1, "has_blogger"])
    assert int(S.loc[2, "n_posts"]) == 1                                   # the post 60 h later is outside 48 h
    T = hs.h1_shares(S, c)
    assert list(T.index) == [1]
    assert T.loc[1, "comments"] == 7                                       # the comment at 50 h is dropped
    assert abs(T.loc[1, "share_before_first_blogger"] - 2 / 7) < 1e-12    # 1.5 h and 2 h are before the blogger post at 3 h
    assert abs(T.loc[1, "share_under_blogger"] - 3 / 7) < 1e-12
    Sb, cb = hs.story_table(P, C, first_blogger=False)
    assert abs(hs.h1_shares(Sb, cb).loc[1, "share_before_first_blogger"] - 2 / 7) > 1e-3


def test_touches_excl_and_h1_primary_sign_test():
    import h1_mass_first as h1
    import h_stories as hs
    assert list(hs.touches_excl(pd.Series(["2026-05-22", "2026-05-26"]), pd.Series(["2026-05-24", "2026-05-28"]))) == [True, False]
    r = h1.primary(pd.Series([0.0] * 3 + [0.2] * 7), boot=False)
    assert r["stories_with_positive_share"] == 7 and abs(r["p_sign"] - 0.34375) < 1e-9 and r["median_share"] == 0.2
    assert list(h1.gov_or_news_first(pd.Series(["government", "news", "blogger+news", "government+news"]))) == [True, True, False, True]


def test_first_had_comments_uses_any_tied_first_post_and_broken_version_does_not():
    import d24_h1_availability as d24
    t0 = pd.Timestamp("2026-02-02 06:00", tz="UTC")
    P = pd.DataFrame({"hstory": [1, 1, 1, 2], "doc_id": ["a", "b", "c", "d"], "ts": [t0, t0, t0 + pd.Timedelta(hours=1), t0],
                      "t0": [t0, t0, t0, t0], "in_span": [False, True, True, False]})
    f = d24.first_had_comments(P)
    assert bool(f.loc[1]) and not bool(f.loc[2])
    assert not bool(d24.first_had_comments(P, any_first=False).loc[1])          # only «a» (not in span) is read


def test_h4_hash_check_and_collapse_detection_with_broken_versions():
    import h4_breadth as h4
    h = pd.Series(["0123456789abcdef", "anon", "xyz", None])
    assert list(h4.hash_ok(h)) == [True, True, False, False]
    assert list(h4.hash_ok(h, strict=False)) == [True, True, True, False]
    rng = np.random.default_rng(0)
    pool = [f"u{i}" for i in range(300)]
    weeks, authors = [], []
    for w in range(12):
        names = rng.choice(pool, 80, replace=False) if w != 8 else [f"new{w}_{i}" for i in range(80)]   # week 8: new salt
        weeks += [f"W{w:02d}"] * 80
        authors += list(names)
    co = h4.carry_over(pd.Series(weeks), pd.Series(authors))
    assert co.loc["W08"] == 0 and co.loc["W00"] == 0
    assert h4.collapse_weeks(co) == ["W08"]
    assert h4.collapse_weeks(co, factor=0) == []


def _ols_panel(beta, seed):
    rng = np.random.default_rng(seed)
    G, per = 12, 60
    cl = np.repeat(np.arange(G), per)
    g = cl * 10 + rng.integers(0, 6, len(cl))
    X = np.column_stack([rng.normal(size=len(cl)), rng.normal(size=len(cl))])
    y = beta * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 1, G)[cl] * 0.5 + rng.normal(size=len(cl))
    return y, X, g, cl


def test_wcr_p_matches_a_naive_loop_and_broken_unrestricted_version_differs():
    import pc_pairs as pp
    import r_models as rm
    import h3_decay as h3
    y, X, g, cl = _ols_panel(0.15, 1)
    r = h3.wcr_p(y, X, g, cl, 0, B=199, seed=7)
    f = pp.fe_ols(y, X, g)
    V, G = pp.cluster_vcov(f, cl)
    assert abs(r["t"] - f["beta"][0] / np.sqrt(V[0, 0])) < 1e-9
    f0 = pp.fe_ols(y, X[:, [1]], g)                                     # naive restricted loop
    Xt, yt = pp.demean(X, g), pp.demean(y, g)
    fit0 = Xt[:, [1]] @ f0["beta"]
    e0 = yt - fit0
    rng = np.random.default_rng(7)
    codes = pd.factorize(cl)[0]
    hits = 0
    for _ in range(199):
        w = rm.WEBB[rng.integers(0, 6, 12)][codes]
        fb = pp.fe_ols(fit0 + w * e0, Xt, np.zeros(len(y)))
        Vb, _ = pp.cluster_vcov(fb, cl)
        hits += abs(fb["beta"][0] / np.sqrt(Vb[0, 0])) >= abs(r["t"])
    assert abs(r["p"] - hits / 199) < 1e-12
    assert h3.wcr_p(y, X, g, cl, 0, B=199, seed=7, restricted=False)["p"] != r["p"]


def test_fit_curves_recovers_truncated_exponential_and_picks_weibull_and_broken_untruncated_is_biased():
    import h3_decay as h3
    rng = np.random.default_rng(3)
    t = rng.exponential(1 / 0.01, 200000)
    t = t[t <= 168][:20000]
    r = h3.fit_curves(t)
    assert abs(r["fits"]["exponential"]["params"][0] - 0.01) < 0.001
    rb_ = h3.fit_curves(t, truncated=False)
    assert abs(rb_["fits"]["exponential"]["params"][0] - 0.01) > 0.003
    w = 20 * rng.weibull(0.5, 100000)
    w = w[(w > 0) & (w <= 168)][:20000]
    assert h3.fit_curves(w)["chosen_by_aic"] == "stretched_exponential_weibull"
    assert h3.half_life(np.array([5.0, 1.0, 3.0, 2.0])) == 2.0


def test_regular_first_commenters_by_channel_and_broken_pooled_version():
    import d25_fast_comments as d25
    t0 = pd.Timestamp("2026-02-02", tz="UTC")
    rows = []
    for p in range(10):                                   # channel A: «r» is first on 3 of 10 posts (30 %)
        authors = (["r"] if p < 3 else []) + [f"a{p}_{j}" for j in range(4)]
        rows += [{"channel": "A", "key": ("A", p), "ts": t0 + pd.Timedelta(minutes=p * 60 + j), "user_hash": a} for j, a in enumerate(authors)]
    for p in range(40):                                   # channel B: «r» never; «anon» first everywhere
        authors = ["anon"] + [f"b{p}_{j}" for j in range(3)]
        rows += [{"channel": "B", "key": ("B", p), "ts": t0 + pd.Timedelta(minutes=p * 60 + j), "user_hash": a} for j, a in enumerate(authors)]
    c = pd.DataFrame(rows)
    assert d25.regular_first(c) == {("A", "r")}
    assert d25.regular_first(c, by_channel=False) != {("A", "r")}        # pooled: 3 of 50 posts = 6 % -> none


def test_h2_window_counts_and_matching_with_broken_versions():
    import h2_pickup as h2
    t = lambda m: pd.Timestamp("2026-02-02 06:00", tz="UTC") + pd.Timedelta(minutes=m)   # noqa: E731
    ts = {("n", 1): np.sort(np.array([t(x).value for x in (-61, -30, -1, 0, 30, 60)]))}
    b, a = h2.window_counts(ts, [("n", 1)], [t(-60)], [t(0)], [t(60)])
    assert (b[0], a[0]) == (2, 2)                                  # [-60, 0): -30, -1;  [0, 60): 0, 30
    assert h2.window_counts(ts, [("n", 1)], [t(-60)], [t(0)], [t(60)], closed_end=True)[1][0] == 3
    tr = pd.DataFrame({"channel": ["A"], "hour": [10], "part": ["discovery"], "delay": [pd.Timedelta(hours=2)]})
    pool = pd.DataFrame({"channel": ["A"] * 4 + ["B"], "hour": [10, 10, 11, 11, 10], "part": ["discovery"] * 5, "doc_id": list("abcde")})
    m = h2.match(tr, pool, np.random.default_rng(0))
    assert sorted(m["doc_id"]) == ["a", "b"] and (m["delay"] == pd.Timedelta(hours=2)).all()
    assert sorted(h2.match(tr, pool, np.random.default_rng(0), by_hour=False)["doc_id"]) == ["a", "b", "c", "d"]


def test_decision_day_perm_p_one_sided_and_broken_two_sided():
    import h_decision_days as dd
    comp = np.array([1.0] * 50 + [2.0] * 50)
    hi = np.array([5.0] * 5)
    lo = np.array([0.0] * 5)
    assert dd.perm_p(hi, comp, rng=np.random.default_rng(1), B=999) == 1 / 1000
    assert dd.perm_p(lo, comp, rng=np.random.default_rng(1), B=999) == 1.0
    assert dd.perm_p(lo, comp, rng=np.random.default_rng(1), B=999, greater=False) < 0.01
