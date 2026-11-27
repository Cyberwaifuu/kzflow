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
