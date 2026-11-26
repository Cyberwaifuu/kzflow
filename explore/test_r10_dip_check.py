# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r10_dip_check as rd  # noqa: E402

PERIODS = pd.period_range("2026-05-20", "2026-06-05", freq="D")


def test_day_dummies_mark_the_named_days():
    D = rd.day_dummies(PERIODS, rd.DIP_DAYS)
    idx = [str(p) for p in PERIODS]
    assert D.shape == (len(PERIODS), 2) and D.sum() == 2
    assert D[idx.index("2026-05-26"), 0] == 1 and D[idx.index("2026-05-27"), 1] == 1


def test_shifted_dummy_is_not_the_named_day():
    D = rd.day_dummies(PERIODS, rd.DIP_DAYS)
    shifted = np.roll(D, 1, axis=0)             # planted broken version: one day late
    assert not np.array_equal(D, shifted)


def test_missing_day_raises():
    with pytest.raises(ValueError):
        rd.day_dummies(PERIODS, ("2026-09-01",))


def test_guard_stops_on_any_difference():
    stored = {k: 0.1 for k in rd.KEYS}
    assert all(v == 0 for v in rd.guard(dict(stored), stored).values())
    with pytest.raises(SystemExit):
        rd.guard({**stored, "D_p": 0.1000001}, stored)
