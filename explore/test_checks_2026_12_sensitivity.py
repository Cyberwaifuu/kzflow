# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_keep_mask_cuts_only_same_language_discovery_links_below_the_cut_and_broken_version_cuts_kz_ru_too():
    import checks_2026_12_sensitivity as se
    pair = np.array(["ru-ru", "kz-kz", "kz-ru", "parallel-ru", "ru-ru", "ru-ru", "kz-kz"])
    cos = np.array([0.90, 0.919, 0.90, 0.90, 0.92, 0.90, 0.95])
    disc = np.array([True, True, True, True, True, False, True])
    assert se.keep_mask(pair, cos, disc).tolist() == [False, False, True, True, True, True, True]
    assert se.keep_mask(pair, cos, disc, same_language_only=False).tolist() == [False, False, False, False, True, True, True]


def test_story_ids_join_copy_groups_and_links_and_broken_version_drops_copy_groups():
    import checks_2026_12_sensitivity as se
    mem = pd.DataFrame({"doc_id": list("abcde"), "story": [0, 0, 1, 2, 3]})
    links = pd.DataFrame({"doc_a": ["b"], "doc_b": ["c"]})
    ids = se.story_ids(mem, links)
    assert len({ids[0], ids[1], ids[2]}) == 1 and len(set(ids)) == 3
    bad = se.story_ids(mem, links, with_copies=False)
    assert bad[0] != bad[1] and bad[1] == bad[2]


def test_story_ids_with_fewer_links_only_split_stories():
    import checks_2026_12_sensitivity as se
    mem = pd.DataFrame({"doc_id": list("abcdef"), "story": [0, 0, 1, 2, 3, 3]})
    links = pd.DataFrame({"doc_a": ["b", "c", "d"], "doc_b": ["c", "d", "e"]})
    full, part = se.story_ids(mem, links), se.story_ids(mem, links.iloc[[0, 2]])
    assert len(set(full)) == 1 and len(set(part)) == 2
    assert all(full[i] == full[j] for i in range(6) for j in range(6) if part[i] == part[j])


def test_median_ci_is_a_percentile_interval_and_the_stream_is_new():
    import checks_2026_12 as ck
    import checks_2026_12_followup as fu
    import checks_2026_12_sensitivity as se
    x = np.array([0.0] * 40 + [0.5] * 60)
    lo, hi = se.median_ci(x, np.random.default_rng(3), 499)
    r = np.random.default_rng(3)
    med = [np.median(x[r.integers(0, 100, 100)]) for _ in range(499)]
    assert [lo, hi] == [np.percentile(med, 2.5), np.percentile(med, 97.5)] and lo <= 0.5 <= hi
    used = [r.random() for r in ck.streams().values()] + [fu.boot_rng().random()]
    assert se.boot_rng().random() not in used and se.BOOT_STREAM not in (*range(len(ck.STREAMS)), fu.BOOT_STREAM)
