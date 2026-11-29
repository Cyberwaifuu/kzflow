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
