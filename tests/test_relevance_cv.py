# -*- coding: utf-8 -*-
from __future__ import annotations

import inspect
import sys
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

import relevance_v0 as rv  # noqa: E402
from _relevance_synth import synth_units  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    """Текст исключения или None. / Ерекшелік мәтіні немесе None."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def _rcv():
    import relevance_cv as rcv
    return rcv


class FitSpy(BaseEstimator, TransformerMixin):
    """Пропускает признаки дальше и записывает, на каких unit_id его обучали."""
    log: list = []

    def fit(self, X, y=None):
        FitSpy.log.append(frozenset(X["unit_id"]))
        return self

    def transform(self, X):
        return X.drop(columns=["unit_id"])


class SpyLR(BaseEstimator, ClassifierMixin):
    """LogisticRegression, записывающая, передан ли sample_weight."""
    log: list = []

    def __init__(self, C: float = 1.0, class_weight=None):
        self.C = C
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        SpyLR.log.append(sample_weight is not None)
        self.model_ = LogisticRegression(C=self.C, class_weight=self.class_weight, solver="liblinear")
        self.model_.fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def spy_m1() -> Pipeline:
    return Pipeline([("spy", FitSpy()), ("features", rv.make_transformer(False)),
                     ("clf", SpyLR(C=1.0, class_weight="balanced"))])


def m1_X(units: pd.DataFrame, rcv) -> pd.DataFrame:
    return rcv.m1_inputs(units, "self").assign(unit_id=units["unit_id"].values)


def v1_threshold() -> None:
    print("\n[V1] Порог: наибольший t с полнотой on-topic ≥ 0.90")
    rcv = _rcv()

    def brute(scores: np.ndarray, y: np.ndarray) -> float:
        best = -np.inf
        for t in np.unique(scores):
            if (scores[y] >= t).mean() >= 0.90:
                best = max(best, t)
        return float(best)

    rng = np.random.default_rng(0)
    for case in range(30):
        n = int(rng.integers(5, 60))
        s = np.round(rng.random(n), 2)  # округление даёт равные баллы
        y = rng.random(n) < 0.5
        if not y.any():
            y[0] = True
        got = rcv.choose_threshold(pd.Series(s), pd.Series(y))
        if got != brute(s, y):
            check(False, f"случай {case}: {got} ≠ перебор {brute(s, y)}")
            break
    else:
        check(True, "30 случайных случаев: порог = перебор")
    s = pd.Series([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    check(rcv.choose_threshold(s, pd.Series([True] * 10)) == 0.1, "10 on-topic → порог = 9-й балл 0.1")
    check(raises(rcv.choose_threshold, s, pd.Series([False] * 10)) is not None, "ни одного on-topic → ошибка")


def v2_parallel_variants() -> None:
    print("\n[V2] Варианты parallel: (a) среднее половин, (b) русская половина")
    rcv = _rcv()
    units = pd.DataFrame({
        "doc_id_v3": ["A", "B", "B", "C"], "half": ["", "kz", "ru", ""],
        "unit_id": ["A", "B#kz", "B#ru", "C"]})
    p = np.array([0.3, 0.2, 0.8, 0.6])
    mean = rcv.doc_scores(units, p, "mean")
    ru = rcv.doc_scores(units, p, "ru")
    check(mean.to_dict() == {"A": 0.3, "B": 0.5, "C": 0.6} and list(mean.index) == ["A", "B", "C"],
          f"mean: {mean.round(6).to_dict()}")
    check(ru.to_dict() == {"A": 0.3, "B": 0.8, "C": 0.6}, f"ru: {ru.to_dict()}")
    check(tuple(rcv.PARALLEL_VARIANTS) == ("mean", "ru"), f"варианты {rcv.PARALLEL_VARIANTS}")
    check(raises(rcv.doc_scores, units.iloc[[0, 1, 3]], p[[0, 1, 3]], "mean") is not None,
          "документ без русской половины → ошибка")
    check(raises(rcv.doc_scores, units, p, "kz") is not None, "неизвестный вариант → ошибка")

    def swapped(u, scores, variant):
        flipped = u.assign(half=u["half"].map({"kz": "ru", "ru": "kz", "": ""}))
        return rcv.doc_scores(flipped, scores, variant)

    check(swapped(units, p, "ru").to_dict() != ru.to_dict(),
          "отрицательный контроль: переставленные половины ловятся")


def run_m1(units: pd.DataFrame, rcv, **kw):
    FitSpy.log.clear()
    SpyLR.log.clear()
    return rcv.run_cv(units, m1_X(units, rcv), spy_m1, keep_models=True, **kw)


def leak_defects(units: pd.DataFrame, res, rcv) -> list[str]:
    """Нарушения изоляции фолдов M1-пайплайна со шпионом. / Фолд оқшаулығының бұзылуы."""
    bad = []
    folds = sorted(units["fold"].unique())
    if len(FitSpy.log) != len(folds) * (rcv.INNER_SPLITS + 1):
        bad.append(f"обучений {len(FitSpy.log)} ≠ {len(folds) * (rcv.INNER_SPLITS + 1)}")
        return bad
    for k, f in enumerate(folds):
        train = frozenset(units.loc[units["fold"] != f, "unit_id"])
        test = frozenset(units.loc[units["fold"] == f, "unit_id"])
        fits = FitSpy.log[k * (rcv.INNER_SPLITS + 1):(k + 1) * (rcv.INNER_SPLITS + 1)]
        if fits[-1] != train:
            bad.append(f"фолд {f}: финальное обучение ≠ обучающий фолд")
        if any(fit & test for fit in fits):
            bad.append(f"фолд {f}: обучение видело тестовый фолд")
        if any(not (fit < train) for fit in fits[:-1]):
            bad.append(f"фолд {f}: внутреннее обучение не строго внутри обучающего фолда")
        vocab = res.models[f].named_steps["features"].named_transformers_["word"].vocabulary_
        if f"foldmark{f}" in vocab:
            bad.append(f"фолд {f}: маркер тестового фолда в словаре TF-IDF")
        if any(f"foldmark{g}" not in vocab for g in folds if g != f):
            bad.append(f"фолд {f}: нет маркера обучающего фолда (проверка слепа)")
        chars = res.models[f].named_steps["features"].named_transformers_["char"].vocabulary_
        if any(f"rk{f}" in c for c in chars):
            bad.append(f"фолд {f}: символьные n-граммы маркера тестового фолда")
    return bad


def v3_leakage() -> None:
    print("\n[V3] Утечка: TF-IDF и StandardScaler — только на обучающем фолде")
    rcv = _rcv()
    units = synth_units()
    res = run_m1(units, rcv)
    bad = leak_defects(units, res, rcv)
    check(not bad, f"M1: 5 × (5 внутренних + 1 финальное), тестовый фолд не виден, словарь чист {bad[:3]}")

    rng = np.random.default_rng(1)
    X = np.column_stack([units["fold"].to_numpy() * 10.0 + rng.normal(size=len(units)),
                         units["on_topic"].to_numpy() + rng.normal(scale=0.5, size=len(units))])

    def scaler_defects(r) -> list[str]:
        out = []
        for f in sorted(units["fold"].unique()):
            mean = r.models[f].named_steps["scale"].mean_
            expected = X[(units["fold"] != f).to_numpy()].mean(axis=0)
            if not np.allclose(mean, expected) or np.allclose(mean, X.mean(axis=0)):
                out.append(f"фолд {f}: mean_ {mean.round(3)} ≠ обучающее {expected.round(3)}")
        return out

    res3 = rcv.run_cv(units, X, rcv.make_m3, keep_models=True)
    bad3 = scaler_defects(res3)
    check(not bad3, f"M3: StandardScaler.mean_ = среднее обучающего фолда {bad3[:2]}")

    with mock.patch.object(rcv, "train_mask", lambda u, f: np.ones(len(u), dtype=bool)):
        leaked = run_m1(units, rcv)
        leaked_bad = leak_defects(units, leaked, rcv)
        leaked3 = scaler_defects(rcv.run_cv(units, X, rcv.make_m3, keep_models=True))
    check(any("тестовый фолд" in b for b in leaked_bad), f"отрицательный контроль: шпион ловит утечку {leaked_bad[:1]}")
    check(any("маркер тестового фолда" in b for b in leaked_bad), "отрицательный контроль: словарь TF-IDF ловит утечку")
    check(bool(leaked3), "отрицательный контроль: StandardScaler ловит утечку")


def v4_threshold_isolated() -> None:
    print("\n[V4] Порог выбирается без внешнего фолда")
    rcv = _rcv()
    units = synth_units()
    f0 = units["fold"] == 0
    flipped = units.assign(on_topic=np.where(f0, ~units["on_topic"], units["on_topic"]))

    def fold0(us):
        r = rcv.run_cv(us, rcv.m1_inputs(us, "self+parent"), lambda: rcv.make_m1("self+parent"))
        return r.thresholds[0], r.unit_oof[f0.to_numpy()]

    t_a, p_a = fold0(units)
    t_b, p_b = fold0(flipped)
    check(set(t_a) >= {"mean", "ru", "unit"}, f"пороги фолда: {sorted(t_a)}")
    check(t_a == t_b and np.array_equal(p_a, p_b),
          f"метки фолда 0 перевёрнуты → порог и прогнозы фолда 0 те же ({t_a} / {t_b})")
    with mock.patch.object(rcv, "train_mask", lambda u, f: np.ones(len(u), dtype=bool)):
        t_c, _ = fold0(units)
        t_d, _ = fold0(flipped)
    check(t_c != t_d, f"отрицательный контроль: фолд 0 в обучении → порог меняется ({t_c} / {t_d})")
    FitSpy.log.clear()
    final = rcv.final_thresholds(units, m1_X(units, rcv), spy_m1)
    every = frozenset(units["unit_id"])
    check(set(final) == {"mean", "ru", "unit"} and len(FitSpy.log) == rcv.INNER_SPLITS
          and all(fit < every for fit in FitSpy.log) and frozenset().union(*FitSpy.log) == every,
          f"финальный порог: {rcv.INNER_SPLITS} внутренних обучений на всех единицах, каждое без своей части")


def v5_groups() -> None:
    print("\n[V5] Внутренние фолды не разрывают группы")
    rcv = _rcv()
    units = synth_units()
    train = units[units["fold"] != 0].reset_index(drop=True)
    inner = rcv.inner_folds(train)

    def violations(assign: np.ndarray) -> list[str]:
        return rv.group_violations(train.assign(fold=assign))

    check(len(inner) == len(train) and sorted(set(inner)) == list(range(rcv.INNER_SPLITS)),
          f"{rcv.INNER_SPLITS} внутренних фолдов на {len(train)} единицах")
    check(not violations(inner), "половины parallel и near-dup — в одном внутреннем фолде")
    check(np.array_equal(inner, rcv.inner_folds(train)), "детерминированы")
    from sklearn.model_selection import StratifiedKFold

    class NoGroups(StratifiedKFold):
        def __init__(self, n_splits, shuffle, random_state):
            super().__init__(n_splits=n_splits, shuffle=shuffle, random_state=random_state)

        def split(self, X, y, groups=None):
            return super().split(X, y)

    with mock.patch.object(rcv, "StratifiedGroupKFold", NoGroups):
        broken = rcv.inner_folds(train)
    check(bool(violations(broken)), "отрицательный контроль: фолды без групп ловятся")


def v6_no_weights() -> None:
    print("\n[V6] Веса оценки не попадают в обучение")
    rcv = _rcv()
    params = inspect.signature(rcv.run_cv).parameters
    check(not [p for p in params if "weight" in p.lower()], f"у run_cv нет параметра весов: {list(params)}")
    units = synth_units()
    run_m1(units, rcv)
    check(len(SpyLR.log) == 30 and not any(SpyLR.log), f"30 обучений классификатора, sample_weight ни разу ({sum(SpyLR.log)})")
    for name, make in (("M1", lambda: rcv.make_m1("self+parent")), ("M3", rcv.make_m3)):
        clf = make().named_steps["clf"]
        check(clf.class_weight == "balanced" and clf.C == 1.0, f"{name}: class_weight balanced, C = 1")
    with mock.patch.object(rcv, "fit_model",
                           lambda model, X, y: model.fit(X, y, clf__sample_weight=np.ones(len(y)))):
        run_m1(units, rcv)
    check(any(SpyLR.log), "отрицательный контроль: fit с sample_weight ловится шпионом")


def v7_metrics() -> None:
    print("\n[V7] Метрики, бутстрэп, правило длинных текстов, калибровка")
    rcv = _rcv()
    y = np.array([1, 1, 1, 0, 0], dtype=bool)
    pred = np.array([1, 0, 1, 1, 0], dtype=bool)
    m = rcv.binary_metrics(y, pred)
    expected = {"tp": 2, "fp": 1, "fn": 1, "tn": 1, "precision_on": 2 / 3, "recall_on": 2 / 3,
                "f1_on": 2 / 3, "f1_off": 0.5, "macro_f1": (2 / 3 + 0.5) / 2}
    check(all(abs(m[k] - v) < 1e-12 for k, v in expected.items()), f"матрица ошибок → {m}")
    w = np.array([2.0, 1, 1, 1, 1])
    dup = rcv.binary_metrics(np.r_[y, y[:1]], np.r_[pred, pred[:1]])
    mw = rcv.binary_metrics(y, pred, w)
    check(all(abs(mw[k] - dup[k]) < 1e-12 for k in ("precision_on", "recall_on", "macro_f1")),
          "вес 2 = дублированная строка")
    check(rcv.k_of_k(pd.Series([True, True, False, True]), pd.Series([True, False, True, True]),
                     pd.Series([True, True, True, False])) == (1, 2), "k/K: пойман 1 из 2")

    docs = pd.DataFrame({"group": ["g1", "g1", "g2", "g3", "g4", "g5"],
                         "label_source": ["gold"] * 4 + ["recall"] * 2,
                         "y": [1, 1, 0, 1, 0, 1]})

    def completeness(idx: np.ndarray) -> float:
        g1 = docs["group"].to_numpy()[idx] == "g1"
        return float(g1.sum() % 2)  # g1 - два элемента: целая группа даёт чётное число

    stats = rcv.bootstrap_stats(docs, completeness, B=300, seed=0)
    check(stats.shape == (300,) and (stats == 0).all(), "бутстрэп переносит группу целиком")
    by_row = docs.assign(group=[f"r{i}" for i in range(len(docs))])
    check((rcv.bootstrap_stats(by_row, completeness, B=300, seed=0) != 0).any(),
          "отрицательный контроль: построчный бутстрэп ловится")
    src = rcv.bootstrap_stats(docs, lambda idx: float((docs["label_source"].to_numpy()[idx] == "recall").sum()),
                              B=100, seed=0)
    check((src == 2).all(), "стратификация по источнику: recall всегда 2 документа")

    rng = np.random.default_rng(3)
    yy = rng.random(200) < 0.4
    groups = np.array([f"g{i // 2}" for i in range(200)])
    strata = np.where(np.arange(200) % 5 == 0, "recall", "gold")
    noise = rng.random(200)
    same = rcv.paired_ap_diff(yy, noise, noise, groups, strata, B=200, seed=0)
    check(same["diff"] == 0 and same["lo"] == 0 and same["hi"] == 0, f"одинаковые баллы → разность 0 {same}")
    better = rcv.paired_ap_diff(yy, noise, yy + 0.1 * noise, groups, strata, B=200, seed=0)
    check(better["lo"] > 0, f"разделяющие баллы → нижняя граница > 0 ({better['lo']:.3f})")

    rule = rcv.choose_long_variant
    cost = {"b": 2.0, "c": 1.5}
    cases = [
        ({"b": -0.01, "c": 0.0}, {"b": True, "c": True}, "a", "ни один не выше 0 → (a)"),
        ({"b": 0.02, "c": -0.1}, {"b": True, "c": True}, "b", "только (b) → (b)"),
        ({"b": 0.02, "c": 0.01}, {"b": True, "c": True}, "c", "оба → дешевле (c)"),
        ({"b": 0.02, "c": 0.01}, {"b": True, "c": False}, "b", "оба, (c) не влезает в память → (b)"),
        ({"b": 0.02, "c": 0.01}, {"b": False, "c": False}, "c", "оба не влезают → дешевле (c)"),
        ({"b": -0.5, "c": 0.03}, {"b": True, "c": False}, "c", "только (c), не влезает → всё равно (c)"),
    ]
    for lo, fits, expected_v, name in cases:
        got = rule(lo, cost, fits)
        check(got == expected_v, f"правило: {name} (получено {got})")

    s = np.array([0.1, 0.4, 0.35, 0.8])
    t = np.array([0, 0, 1, 1], dtype=bool)
    check(abs(rcv.brier(t, s) - np.mean((s - t) ** 2)) < 1e-12, "Brier = среднее квадрата")
    # ECE, 2 бина [0, .5), [.5, 1]: бин 1 - 3 документа, ср. 0.2833, доля 1/3; бин 2 - 1, 0.8 vs 1.
    ece = rcv.ece(t, s, bins=2)
    check(abs(ece - (3 / 4 * abs(0.85 / 3 - 1 / 3) + 1 / 4 * 0.2)) < 1e-12, f"ECE на литерале {ece:.4f}")
    rng = np.random.default_rng(5)
    raw = rng.random(400)
    truth = rng.random(400) < raw ** 3  # перекос: сырые баллы завышены
    a, b = rcv.platt_fit(raw, truth)
    cal = rcv.platt_apply(raw, a, b)
    check(rcv.brier(truth, cal) < rcv.brier(truth, raw) and a > 0,
          f"Platt: Brier {rcv.brier(truth, raw):.3f} → {rcv.brier(truth, cal):.3f}, монотонно")


def v8_keyword_sets() -> None:
    print("\n[V8] Наборы ключевых признаков: self+parent, self, none")
    rcv = _rcv()
    units = synth_units()
    check(tuple(rcv.KW_SETS) == ("self+parent", "self", "none"), f"наборы {rcv.KW_SETS}")
    widths = {kw: rcv.keyword_columns(units, kw).shape for kw in rcv.KW_SETS}
    check(widths == {"self+parent": (len(units), 2), "self": (len(units), 1), "none": (len(units), 0)},
          f"ширина ключевых колонок: {widths}")
    check({kw: rcv.n_keyword_features(kw) for kw in rcv.KW_SETS} == {"self+parent": 2, "self": 1, "none": 0},
          "число ключевых признаков 2 / 1 / 0")
    emb = np.ones((len(units), 4))
    check(rcv.m3_inputs(emb, units, "none").shape == (len(units), 4), "M3 none: только эмбеддинг")
    names = rcv.make_m1("none").fit(rcv.m1_inputs(units, "none"), units["on_topic"]).named_steps[
        "features"].get_feature_names_out()
    check(all(n.startswith(("word__", "char__")) for n in names), "M1 none: только TF-IDF")
    check(raises(rcv.m1_inputs, units, "kw") is not None, "неизвестный набор → ошибка")


def synth_sample(seed: int = 3) -> tuple[pd.DataFrame, dict]:
    """Выборка «v5»: две ячейки, документы и половины, как у настоящей."""
    s = synth_units(n_docs=40, n_parallel=4, seed=seed)
    s = s.assign(doc_id_v3="v5" + s["doc_id_v3"], unit_id="v5" + s["unit_id"],
                 cell=np.where(s["doc_id_v3"].str[-1].astype(int) % 2 == 0, "mass|nokw", "blogger|kw"))
    return s, {"mass|nokw": 1000, "blogger|kw": 3000}


def v9_sample_scoring() -> None:
    print("\n[V9] Выборка v5: каждая фолд-модель скорит одни и те же единицы")
    rcv = _rcv()
    units = synth_units()
    sample, _ = synth_sample()
    res = rcv.run_cv(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self"),
                     sample_X=rcv.m1_inputs(sample, "self"), keep_models=True)
    folds = sorted(units["fold"].unique())
    check(sorted(res.sample_scores) == folds and all(len(res.sample_scores[f]) == len(sample) for f in folds),
          f"{len(folds)} фолдов × {len(sample)} единиц выборки")
    same = all(np.allclose(res.sample_scores[f], rcv.predict(res.models[f], rcv.m1_inputs(sample, "self")))
               for f in folds)
    check(same, "балл выборки = прогноз финальной модели фолда")
    check(all(res.sample_seconds[f] >= 0 for f in folds), "время скоринга выборки записано по фолдам")
    check(rcv.run_cv(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self")).sample_scores is None,
          "без выборки — sample_scores нет")


def v10_operating_point() -> None:
    print("\n[V10] Метрики при выбранном пороге (п. 4, п. 8 ревью)")
    rcv = _rcv()
    units = synth_units()
    docs = units.drop_duplicates("doc_id_v3").reset_index(drop=True)
    sample, cell_n = synth_sample()
    res = rcv.run_cv(units, rcv.m1_inputs(units, "self"), lambda: rcv.make_m1("self"),
                     sample_X=rcv.m1_inputs(sample, "self"))
    w_r = pd.Series(np.arange(1.0, 1 + (docs["label_source"] == "recall").sum()),
                    index=docs.loc[docs["label_source"] == "recall", "doc_id_v3"].to_numpy())
    frames = {"G": pd.Series(1.0, index=docs.loc[docs["label_source"] == "gold", "doc_id_v3"].to_numpy()), "R": w_r}
    out = rcv.evaluate(units, res, "mean", frames, sample=(sample, cell_n), B=50)
    dp = rcv.doc_predictions(units, res, "mean")
    by_fold = {int(f): rcv.binary_metrics(g["on_topic"], g["pred"])["precision_on"] for f, g in dp.groupby("fold")}
    check(out["precision_on_by_fold"] == {f: round(v, 4) for f, v in by_fold.items()},
          f"precision по фолдам = пересчёт по фолдам {out['precision_on_by_fold']}")
    rec = dp[dp["label_source"] == "recall"]
    off = rec[~rec["on_topic"]]
    check(out["recall_sample_offtopic_flagged"] == [int(off["pred"].sum()), len(off)],
          f"recall: off-topic с флагом {out['recall_sample_offtopic_flagged']}")
    w = w_r.reindex(rec.index).to_numpy()
    flagged = float((w * rec["pred"]).sum() / w.sum())
    fp = float((w * (rec["pred"] & ~rec["on_topic"])).sum() / w.sum())
    check(abs(out["frame_R"]["flagged_share"] - round(flagged, 4)) < 1e-9
          and abs(out["frame_R"]["fp_share"] - round(fp, 4)) < 1e-9,
          f"Frame R: доля пула с флагом {flagged:.3f}, доля ложных {fp:.3f}")
    m05 = rcv.binary_metrics(dp["on_topic"], dp["score"] >= 0.5)["macro_f1"]
    check(out["macro_f1_at_0.5"] == round(m05, 4), "macro-F1 при 0.5 — вторичная колонка")
    shares = {}
    for f in sorted(res.thresholds):
        ds = rcv.doc_scores(sample, res.sample_scores[f], "mean")
        cells = sample.drop_duplicates("doc_id_v3").set_index("doc_id_v3")["cell"].reindex(ds.index)
        flags = ds >= res.thresholds[f]["mean"]
        shares[f] = round(rcv.poststratified_share(flags.to_numpy(), cells.to_numpy(), cell_n), 4)
    check(out["v5_sample"]["share_by_fold"] == shares, f"доля выборки v5 выше порога по фолдам {shares}")
    check(rcv.poststratified_share(np.array([1, 0, 1, 1, 1, 0], bool), np.array(list("AABBBB")),
                                   {"A": 100, "B": 300}) == (0.5 * 100 + 0.75 * 300) / 400,
          "постстратификация: литеральный пример 0.6875")
    check(raises(rcv.poststratified_share, np.array([True]), np.array(["C"]), {"A": 1}) is not None,
          "ячейка выборки без N → ошибка")
    check("reliability_raw" in out["calibration"] and "reliability_platt" in out["calibration"],
          "надёжность до и после калибровки")


def v11_stratified_pick() -> None:
    print("\n[V11] Отбор выборки v5: по ячейкам, без размеченных, не зависит от порядка строк")
    rcv = _rcv()
    rng = np.random.default_rng(0)
    meta = pd.DataFrame({"doc_id": [f"d{i:04d}" for i in range(900)],
                         "cell": rng.choice(["A", "B", "C"], 900, p=[0.6, 0.3, 0.1])})
    exclude = {"d0001", "d0002", "d0500"}
    pick = rcv.stratified_pick(meta, 50, 42, exclude)
    sizes = pick["cell"].value_counts().to_dict()
    check(sizes == {"A": 50, "B": 50, "C": 50}, f"по 50 в ячейке {sizes}")
    check(not set(pick["doc_id"]) & exclude, "размеченные исключены")
    again = rcv.stratified_pick(meta.sample(frac=1.0, random_state=9), 50, 42, exclude)
    check(pick["doc_id"].tolist() == again["doc_id"].tolist(), "тот же отбор при перемешанном вводе")
    small = rcv.stratified_pick(meta[meta["cell"] != "A"].head(40), 50, 42)
    check(len(small) == 40, "ячейка меньше квоты → вся ячейка")

    def unsorted_pick(m, per_cell, seed, excl=()):
        pool = m[~m["doc_id"].isin(set(excl))]
        return pool.sample(frac=1.0, random_state=seed).groupby("cell").head(per_cell)

    check(set(unsorted_pick(meta, 50, 42, exclude)["doc_id"])
          != set(unsorted_pick(meta.sample(frac=1.0, random_state=9), 50, 42, exclude)["doc_id"]),
          "отрицательный контроль: отбор без сортировки зависит от порядка строк")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    rcv = _rcv()
    check(rcv.choose_threshold(pd.Series([0.5, 0.5, 0.5]), pd.Series([True, True, False])) == 0.5,
          "равные баллы → этот балл")
    m = rcv.binary_metrics(np.array([True, False]), np.array([False, False]))
    check(m["precision_on"] == 0.0 and m["recall_on"] == 0.0, "нет предсказанных on-topic → precision 0 (zero_division)")
    empty = pd.DataFrame({"doc_id_v3": [], "half": [], "unit_id": []})
    check(rcv.doc_scores(empty, np.zeros(0), "mean").empty, "пустой кадр → пусто")
    one = pd.DataFrame({"group": ["g"], "label_source": ["gold"]})
    check(rcv.bootstrap_stats(one, lambda idx: float(len(idx)), B=5, seed=0).tolist() == [1.0] * 5,
          "одна группа → та же выборка")
    check(raises(rcv.binary_metrics, np.array([True]), np.array([True, False])) is not None,
          "разная длина → ошибка")


def main() -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    FAILURES.clear()
    print("=" * 78)
    print("Классификатор релевантности v0: кросс-валидация и оценка")
    print("=" * 78)
    try:
        _rcv()
    except ImportError as exc:
        check(False, f"relevance_cv импортируется ({exc})")
    else:
        v1_threshold()
        v2_parallel_variants()
        v3_leakage()
        v4_threshold_isolated()
        v5_groups()
        v6_no_weights()
        v7_metrics()
        v8_keyword_sets()
        v9_sample_scoring()
        v10_operating_point()
        v11_stratified_pick()
        d1_degenerate()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_relevance_cv() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main()


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
