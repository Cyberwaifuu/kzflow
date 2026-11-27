# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))

import r2_topic_fit as tf  # noqa: E402


def _docs():
    # tokens under the CountVectorizer default pattern)
    return (["тенге на курс"] * 6) + (["нефть на бензин"] * 4) + (["на налог"] * 3)


def test_vocabulary_counts_documents():
    v = tf.vocabulary(_docs())
    assert "тенге" in v and "курс" in v and "на" in v and "нефть" not in v and "налог" not in v


def test_vocabulary_on_topic_documents_keeps_single_topic_words_and_broken_reading_fails():
    topic_docs = [" ".join(["тенге на курс"] * 6), " ".join(["нефть на бензин"] * 4), " ".join(["на налог"] * 3)]
    vec = CountVectorizer(ngram_range=(1, 1), vocabulary=tf.vocabulary(_docs()), min_df=1)
    assert "тенге" in vec.fit(topic_docs).get_feature_names_out()          # kept although it is in one topic only
    assert tf.vocabulary(_docs(), per_document=False) is None               # broken reading: min_df on topic docs
    with pytest.raises(ValueError):                                          # ... which fails with < 5 topics
        CountVectorizer(ngram_range=(1, 1), min_df=5).fit(topic_docs)


def test_panel_rule_counts_days_and_broken_version_counts_documents():
    import pandas as pd
    import r2_themes as th
    days = pd.date_range("2025-12-01", periods=274).strftime("%Y-%m-%d")
    rows = []
    for ly in ("government", "blogger", "mass"):
        rows += [("taxes", ly, days[k]) for k in range(100)]                    # 100 of 274 days: 36 % -> pass
        rows += [("exchange rate", ly, days[k]) for k in range(50)]             # 50 days: 18 % -> fail
        rows += [("oil and fuel", ly, days[0])] * 5000                          # many documents on one day -> fail
        rows += [("other", ly, days[k]) for k in range(274)] * 3
    d = pd.DataFrame(rows, columns=["theme", "layer", "local_day"])
    r = th.panel_check(d)
    assert r["themes"]["taxes"]["fails_in"] == [] and r["themes"]["exchange rate"]["fails_in"] == ["government", "blogger", "mass"]
    assert r["themes"]["oil and fuel"]["fails_in"] and r["themes"]["base rate"]["fails_in"]
    assert r["n_failing"] == 6 and r["triggers"]
    bad = th.panel_check(d, by_days=False)                                       # broken: share of documents
    assert not bad["themes"]["oil and fuel"]["fails_in"]


def test_base_rate_matcher_and_broken_bare_word():
    import r2_base_rate as br
    for t in ("Нацбанк сохранил базовую ставку", "решение по базовой\xa0ставке", "базовая ставка 18%",
              "Ұлттық банк базалық мөлшерлемені төмендетті", "базалық мөлшерлеме 16,75%"):
        assert br.matches(t), t
    for t in ("ставки на спорт", "налоговая ставка НДС", "ставка по депозиту"):
        assert not br.matches(t), t
        assert br.matches(t, bare=True)                                           # broken version catches them
