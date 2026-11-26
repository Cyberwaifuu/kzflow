# -*- coding: utf-8 -*-
from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import news_score as ns  # noqa: E402


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"channel": ["@x", "@x"], "id": [1, 2], "date": ["2026-03-02T05:00:00+00:00"] * 2,
                         "actor_type": ["news_source"] * 2, "text": ["Курс тенге к доллару снова вырос на бирже"] * 2,
                         "views": [float("nan"), 120.0], "forwards": [float("nan"), 3.0], "replies_count": [0, 5],
                         "local_day": ["2026-03-02"] * 2})


def test_missing_counters_stay_missing():
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    docs, short = ns.build_docs(_frame(), rx_ru, rx_kz)
    assert short == 0 and len(docs) == 2
    assert docs.loc[0, "views"] is None or pd.isna(docs.loc[0, "views"])
    assert int(docs.loc[1, "views"]) == 120 and int(docs.loc[1, "replies_count"]) == 5


def test_broken_v5_expression_fails_on_nan():
    with pytest.raises(ValueError):
        int(float("nan") or 0)
    assert ns._count(float("nan")) is None and ns._count(7.0) == 7 and not math.isnan(ns._count(0) or 0)


def test_build_docs_with_broken_count_fails(monkeypatch):
    """Negative control: with the v5 build's int(x or 0) in place of _count, build_docs fails on the NaN row."""
    monkeypatch.setattr(ns, "_count", lambda x: int(x or 0))
    rx_ru, rx_kz = (ns.fa.build_matcher(k) for k in ns.fa.load_keywords())
    with pytest.raises(ValueError):
        ns.build_docs(_frame(), rx_ru, rx_kz)
