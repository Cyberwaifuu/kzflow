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


def test_keyword_stems_cover_endings_and_broken_no_stem_version_misses_them():
    import r2_keywords as rk
    texts = {"taxes": "Салықтарды төлеу мерзімі ұзартылды", "wages and pensions": "Зейнетақының мөлшері өсті",
             "oil and fuel": "цены на бензина АИ-92 выросли", "exchange rate": "курса тенге к доллару"}
    for th, t in texts.items():
        assert th in rk.match(t), (th, t)
    broken = rk.build(stems=False)
    assert "taxes" not in rk.match(texts["taxes"], broken)
    assert "wages and pensions" not in rk.match(texts["wages and pensions"], broken)


def test_keyword_owner_edits():
    import r2_keywords as rk
    # a: base rate next to VAT words is not the base rate
    assert "base rate" not in rk.match("По новому кодексу базовая ставка НДС составит 16%")
    assert "base rate" not in rk.match("ҚҚС базалық мөлшерлемесі 16 пайыз")
    assert "base rate" in rk.match("Нацбанк сохранил базовую ставку на уровне 18%")
    # b: trade tariffs
    assert "tariffs and utilities" not in rk.match("Трамп ввёл новые тарифы и пошлины")
    assert "tariffs and utilities" in rk.match("Тарифы на коммунальные услуги вырастут")
    # c: бағамдау is «to assess», not the exchange rate
    assert "exchange rate" not in rk.match("жағдайды бағамдау керек")
    assert "exchange rate" in rk.match("теңге бағамы әлсіреді")
    # d: added inflation terms
    for t in ("повышение цен на хлеб", "продукты дорожают", "цены выросли на 5%"):
        assert "inflation and prices" in rk.match(t), t


def test_bagam_narrowing():
    import r2_keywords as rk
    assert "exchange rate" in rk.match("теңге бағаммен есептелді") and "exchange rate" in rk.match("ресми бағамы")
    for t in ("төмен бағамен сатылды", "біздің бағамыз арзан", "жағдайды бағамдау"):
        assert "exchange rate" not in rk.match(t), t
    assert "exchange rate" in rk.match("төмен бағамен сатылды", rk.build(bagam_v1=True))      # first list caught it


def test_weighted_precision_and_broken_plain_mean():
    import r2_precision as rp
    prec, shares = {"ru": 0.9, "kz": 0.4}, {"ru": 0.8, "kz": 0.2}
    assert abs(rp.weighted(prec, shares) - 0.80) < 1e-12
    assert abs(rp.weighted(prec, shares, by_share=False) - 0.65) < 1e-12       # broken: plain mean, below .70


def test_marked_file_check():
    import pandas as pd
    import r2_precision as rp
    o = pd.DataFrame({"sample_id": [1, 2, 3], "theme": ["taxes"] * 3, "text": ["a", "b", "c"], "correct": ["", "", ""]})
    good = o.assign(correct=["1", "0", ""])
    still = pd.Series({1: True, 2: True, 3: False})
    assert rp.check(o, good, still) == []
    assert rp.check(o, o.assign(correct=["1", "", ""]), still)                  # a still-matching row unmarked
    assert rp.check(o, good.assign(text=["a", "B", "c"]), still)                # another column changed


def test_rule_4d_f4_needs_government_weighted_precision():
    import r2_precision as rp
    prec = {"ru": 0.95, "kz": 0.55}
    w_all = rp.weighted(prec, {"ru": 0.85, "kz": 0.15})          # 0.89
    w_gov = rp.weighted(prec, {"ru": 0.35, "kz": 0.65})          # 0.69
    e = rp.entry(w_all, w_gov)
    assert e == {"enters_F5_by_precision": True, "enters_F4_by_precision": False}
    assert rp.entry(w_all, rp.weighted(prec, {"ru": 0.35, "kz": 0.65}, by_share=False))["enters_F4_by_precision"]  # broken: plain mean .75


def test_parallel_posts_enter_weights_by_list_origin():
    import r2_precision as rp
    langs = ["ru", "kz", "parallel", "parallel", "parallel", "mixed"]
    themes = [{"taxes": ["налог*"]}, {"taxes": ["салық*"]}, {"taxes": ["налог*"]}, {"taxes": ["салық*"]},
              {"oil and fuel": ["бензин*"]}, {"taxes": ["НДС"]}]
    assert rp.pools(langs, themes, "taxes") == {"ru": 2.0, "kz": 2.0}                    # parallel by list; mixed out
    assert rp.pools(langs, themes, "taxes", parallel=False) == {"ru": 1.0, "kz": 1.0}   # broken/first rule: parallel out
    both = rp.pools(["parallel"], [{"oil and fuel": ["бензин*"]}], "oil and fuel")       # term in both lists: half and half
    assert both == {"ru": 0.5, "kz": 0.5}


def test_human_topic_weighted_negative_share_and_broken_plain_share():
    import r2_human_topics as ht
    s, w = [-1, 0, 0, 1], [3.0, 1.0, 1.0, 1.0]
    assert abs(ht.neg_share(s, w) - 0.5) < 1e-12
    assert abs(ht.neg_share(s, w, weighted=False) - 0.25) < 1e-12
    assert ht.topics_of('["taxes", "wages"]') == ["taxes", "wages"] and ht.topics_of(None) == []


def test_wilson_interval_and_broken_wald():
    import r2_human_topics as ht
    lo, hi = ht.wilson(0.0, 8)
    assert lo == 0.0 and abs(hi - 0.3244) < 1e-3                       # Wilson: non-degenerate at p = 0
    assert ht.wilson(0.0, 8, normal=True) == [0.0, 0.0]               # broken: Wald collapses
    assert abs(ht.kish_n([1, 1, 1, 1]) - 4) < 1e-12 and ht.kish_n([3, 1]) < 2


def test_lexical_rule_five_letters_and_broken_four():
    import f3_lexical_check as fl
    assert fl.shares_nothing("цены опять выросли", "Тариф вырос на 10%")      # «вырос» ≠ «выросли» as words
    assert not fl.shares_nothing("Тарифы снова тарифы", "тарифы ЖКХ")
    assert fl.shares_nothing("как так?", "как же так")                        # no word of >= 5 letters
    assert not fl.shares_nothing("цена газа", "газа нет", min_len=4)         # broken: 4 letters catch «газа»
    assert fl.shares_nothing("цена газа", "газа нет")
    assert fl.words("Ёлка ЕЛКА ёлками") == {"елками"}


def test_breadth_48h_and_broken_no_limit():
    import pandas as pd
    import g1_breadth as gb
    g = pd.DataFrame({"ts": pd.to_datetime(["2026-01-01 10:00", "2026-01-01 12:00", "2026-01-04 10:00"]),
                      "channel": ["a", "b", "c"], "host": ["government", "blogger", "blogger"]})
    assert gb.breadth(g) == 2 and gb.breadth(g, window_h=None) == 3
    assert gb.first_layer(g) == "government"
