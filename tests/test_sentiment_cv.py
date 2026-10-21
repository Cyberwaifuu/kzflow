# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "sentiment_cv.py"
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FAILURES: list[str] = []
QUIET = False


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    return None


def load(name: str, text: str | None = None):
    path = SCRIPT
    if text is not None:
        path = Path(tempfile.mkdtemp(prefix="scv_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def cell_docs(cells: dict[str, int]) -> pd.DataFrame:
    rows = []
    for cell, n in cells.items():
        y, s, layer = cell.split("|")
        rows += [{"doc_id_v3": f"{cell}:{i}", "y": int(y), "label_source": s, "actor_type": layer,
                  "group": f"{cell}:{i}"} for i in range(n)]
    return pd.DataFrame(rows, columns=["doc_id_v3", "y", "label_source", "actor_type", "group"])


def c1_strata(sc) -> None:
    cells = {"1|wave2|blogger": 2, "1|gold|blogger": 6, "1|recall|blogger": 6, "-1|recall|mass": 3, "-1|wave2|mass": 7,
             "1|recall|government": 2, "0|recall|government": 6, "0|gold|mass": 9, "0|wave2|blogger": 8,
             "1|recall|mass": 2, "1|gold|mass": 6, "1|wave2|mass": 6}
    key, merges = sc.sentiment_strata(cell_docs(cells))
    want = {"1|wave2|blogger": "1|gold|blogger", "-1|recall|mass": "-1|wave2|mass", "1|recall|government": "0|recall|government",
            "1|recall|mass": "1|gold|mass"}
    check(merges == want, f"C1 слияния: та же метка другого источника, иначе нейтральная того же источника: {merges}")
    check(key.value_counts().min() >= 5, "C1 после слияний ячеек меньше 5 нет")
    lone = cell_docs({"0|gold|mass": 3, "1|gold|blogger": 9})
    check(isinstance(raises(lambda: sc.sentiment_strata(lone)), ValueError), "C1 нейтральной ячейке не с кем слиться → ValueError")


def c2_folds(sc) -> None:
    rows = []
    for s in ("gold", "recall", "wave2"):
        for layer in ("government", "blogger", "mass"):
            for y in (-1, 0, 1):
                rows += [{"doc_id_v3": f"{s}{layer}{y}:{i}", "y": y, "label_source": s, "actor_type": layer,
                          "group": f"{s}{layer}{y}:{i}"} for i in range(8)]
    docs = pd.DataFrame(rows)
    docs.loc[:5, "group"] = "dupA"
    fold = sc.sentiment_folds(docs)
    check(list(fold.index) == list(docs.index) and set(fold) == {0, 1, 2, 3, 4}, "C2 фолд у каждого документа, 0–4")
    check(fold[docs["group"] == "dupA"].nunique() == 1, "C2 группа почти-дубликатов в одном фолде")
    check(fold.equals(sc.sentiment_folds(docs)), "C2 повтор — те же фолды")


def c3_uncorrect(sc) -> None:
    p = sc.uncorrect(np.array([[0.5, 0.3, 0.2]]), np.array([2.0, 1.0, 0.5]))
    check(np.allclose(p, [[0.25 / 0.95, 0.3 / 0.95, 0.4 / 0.95]]), f"C3 p ∝ q / w: {np.round(p, 4).tolist()}")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def c4_temperature(sc) -> None:
    p = sc.apply_temperature(np.array([[0.7, 0.2, 0.1]]), 2.0)
    want = np.sqrt([0.7, 0.2, 0.1]) / np.sqrt([0.7, 0.2, 0.1]).sum()
    check(np.allclose(p, [want]), f"C4 softmax(log p / 2) = литерал: {np.round(p, 4).tolist()}")
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, (4000, 3))
    for true_t in (2.0, 1.0):
        probs = softmax(z / true_t)
        y = np.array([rng.choice(3, p=r) for r in probs])
        t = sc.fit_temperature(softmax(z), y)
        check(abs(t - true_t) < 0.15 * true_t, f"C4 подобранная температура {t:.3f} около {true_t}")


def c5_doc_level(sc) -> None:
    units = pd.DataFrame({"doc_id_v3": ["A", "A", "B", "C"], "half": ["kz", "ru", "", ""]})
    p = np.array([[0.9, 0.05, 0.05], [0.1, 0.1, 0.8], [0.3, 0.4, 0.3], [0.2, 0.2, 0.6]])
    out = sc.doc_level(units, p, ["C", "A", "B"])
    check(np.allclose(out, p[[3, 1, 2]]), "C5 у parallel — ru-половина, порядок — документов")


def c6_docs_table(sc) -> None:
    import sentiment_select as ss
    docs = pd.DataFrame({"doc_id_v3": ["g1", "g2", "r1", "w1", "w2", "w3"], "y": [1, 0, -1, 1, -1, 0],
                         "label_source": ["gold", "gold", "recall", "wave2", "wave2", "wave2"],
                         "actor_type": ["mass", "blogger", "mass", "government", "mass", "blogger"],
                         "lang_v5": ["ru", "kz", "ru", "ru", "kz", "ru"], "group": ["g1", "g2", "r1", "w1", "w2", "w3"],
                         "design_weight": [np.nan, np.nan, np.nan, 10.0, 20.0, 30.0]})
    frames = {"G": pd.Series([5.0, 7.0], index=["g1", "g2"])}
    folds = pd.Series([0, 1, 2, 3, 4, 0])
    t = sc.select_docs(docs, folds, frames)
    check(ss.REQUIRED <= set(t.columns), f"C6 колонки правила: нет {sorted(ss.REQUIRED - set(t.columns))}")
    check(t["w"].tolist()[:2] == [5.0, 7.0] and np.isnan(t["w"].iloc[2]) and t["w"].tolist()[3:] == [10.0, 20.0, 30.0],
          "C6 веса: gold — рамка G, wave2 — дизайн, recall — пусто")
    check(t["stratum"].tolist() == ["1|gold", "0|gold", "-1|recall", "1|wave2", "-1|wave2", "0|wave2"]
          and t["frame"].tolist() == docs["label_source"].tolist(), "C6 strata — метка × источник; frame — источник")
    cand = ss.Candidate(name="tfidf_lr", p=np.full((6, 3), 1 / 3), p_dec=np.full((6, 3), 1 / 3), cost_hours=0.1)
    check(raises(lambda: ss.select([cand], t, b=20)) is None, "C6 sentiment_select принимает таблицу")


WORDS = {-1: ("плохо", "дорого", "кризис", "падение"), 0: ("сообщил", "отчёт", "заседание", "данные"),
         1: ("рост", "успех", "выгодно", "поддержка")}


def synth_lr(n_per: int = 30, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Документы трёх классов (слова класса + шум), три источника, слои по кругу; каждый 10-й - parallel."""
    rng = np.random.default_rng(seed)
    docs, units = [], []
    i = 0
    for y in (-1, 0, 1):
        for k in range(n_per):
            src = ("gold", "recall", "wave2")[k % 3]
            layer = ("government", "blogger", "mass")[(k // 3) % 3]
            words = list(rng.choice(WORDS[y], 4)) + list(rng.choice(sum(WORDS.values(), ()), 2))
            d = f"d{i:03d}"
            docs.append({"doc_id_v3": d, "y": y, "label_source": src, "actor_type": layer, "group": d, "lang_v5": "ru"})
            halves = [("kz", " ".join(words) + " kz"), ("ru", " ".join(words))] if i % 10 == 0 else [("", " ".join(words))]
            units += [{"doc_id_v3": d, "unit_id": f"{d}#{h}" if h else d, "half": h, "text": t, "y": y} for h, t in halves]
            i += 1
    return pd.DataFrame(docs), pd.DataFrame(units)


class FitSpy:
    log: list = []


def c7_run_lr(sc) -> None:
    from sklearn.base import BaseEstimator, ClassifierMixin
    docs, units = synth_lr()
    folds = sc.sentiment_folds(docs)
    base = sc.make_tfidf_lr
    text = dict(zip(units["unit_id"], units["text"]))

    class Spy(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            FitSpy.log.append(frozenset(X))
            self.m_ = base().fit([text[i] for i in X], y)
            self.classes_ = self.m_.classes_
            return self

        def predict_proba(self, X):
            return self.m_.predict_proba([text[i] for i in X])
    FitSpy.log = []
    exc = None
    try:
        out = sc.run_lr(units, docs, folds, lambda u: u["unit_id"].tolist(), Spy)
    except Exception as e:  # noqa: BLE001
        exc, out = e, None
    check(exc is None, f"C7 run_lr проходит{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if out is None:
        return
    check(out.p.shape == (len(docs), 3) and np.allclose(out.p.sum(axis=1), 1) and np.allclose(out.p_dec.sum(axis=1), 1),
          "C7 у каждого документа два распределения: p (для S) и p_dec (решения)")
    check(not np.allclose(out.p, out.p_dec), "C7 p — со снятыми весами и температурой, не равно p_dec")
    check(sorted(out.temperatures) == [0, 1, 2, 3, 4] and all(sc.T_BOUNDS[0] <= t <= sc.T_BOUNDS[1] for t in out.temperatures.values()),
          "C7 температура подобрана в каждом фолде")
    uf = units["doc_id_v3"].map(dict(zip(docs["doc_id_v3"], folds))).to_numpy()
    per = 5 + 1
    leak = [f for f in range(5) for s in FitSpy.log[f * per:(f + 1) * per]
            if s & set(units.loc[uf == f, "unit_id"])]
    check(len(FitSpy.log) == 5 * per and not leak, f"C7 ни одна модель фолда не видела его внешнюю часть (утечки: {leak})")
    acc = float((np.asarray(sc.LABELS)[out.p.argmax(axis=1)] == docs["y"].to_numpy()).mean())
    check(acc > 0.6, f"C7 модель учится на словах класса (доля верных argmax {acc:.2f})")


def c8_run_neural(sc) -> None:
    """Внешняя CV нейросетей: валидационная часть обучающего фолда, температура по ней; BiLSTM на токенах."""
    import torch
    docs, units = synth_lr(n_per=24, seed=9)
    folds = sc.sentiment_folds(docs)
    tok = {w: i + 2 for i, w in enumerate(sorted({w for t in units["text"] for w in t.split()}))}
    seqs = {u: [tok[w] for w in t.split()] for u, t in zip(units["unit_id"], units["text"])}
    torch.manual_seed(0)
    emb = torch.randn(len(tok) + 2, 8, dtype=torch.float16)
    seen = []
    base_tp = sc.make_bilstm_tp(emb, seqs, max_epochs=8, patience=3)

    def tp(u_fit, u_val, u_te):
        seen.append((set(u_fit["doc_id_v3"]), set(u_val["doc_id_v3"]), set(u_te["doc_id_v3"])))
        return base_tp(u_fit, u_val, u_te)
    exc = None
    try:
        out = sc.run_neural(units, docs, folds, tp)
    except Exception as e:  # noqa: BLE001
        exc, out = e, None
    check(exc is None, f"C8 run_neural с BiLSTM проходит{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if out is None:
        return
    fold_of = dict(zip(docs["doc_id_v3"], folds))
    ok_parts = all(not (a & b) and not (a & c) and not (b & c) and b and all(fold_of[d] != fold_of[next(iter(c))] for d in a | b)
                   for a, b, c in seen)
    check(len(seen) == 5 and ok_parts, "C8 в каждом фолде обучение, валидация и внешний фолд не пересекаются")
    check(out.p.shape == (len(docs), 3) and np.allclose(out.p.sum(axis=1), 1) and sorted(out.temperatures) == [0, 1, 2, 3, 4],
          "C8 p у каждого документа, температура в каждом фолде")
    acc = float((np.asarray(sc.LABELS)[out.p_dec.argmax(axis=1)] == docs["y"].to_numpy()).mean())
    check(acc > 0.5, f"C8 BiLSTM учится на токенах класса (доля верных argmax q {acc:.2f})")
    with torch.no_grad():
        m = sc.BiLSTMSentiment(emb, 0)
        logits = m(torch.tensor([[2, 3, 4]]), torch.tensor([3]), torch.zeros((1, 0)))
    check(tuple(logits.shape) == (1, 3), f"C8 BiLSTM даёт 3 логита: {tuple(logits.shape)}")


MUTANTS = [("порядок источников при слиянии", "\"recall\": (\"gold\", \"wave2\")", "\"recall\": (\"wave2\", \"gold\")", c1_strata),
           ("умножение вместо деления", "    p = q / w", "    p = q * w", c3_uncorrect),
           ("kz-половина", "    pick = units[units[\"half\"] != \"kz\"]", "    pick = units[units[\"half\"] != \"ru\"]", c5_doc_level),
           ("финальная модель на всех единицах", "        final = fit(make_model(), inputs(u_tr), yi[tr])",
            "        final = fit(make_model(), inputs(u), yi)", c7_run_lr),
           ("валидация внутри обучения", "        u_fit = u_tr[~u_tr[\"doc_id_v3\"].isin(val_ids)]",
            "        u_fit = u_tr", c8_run_neural)]


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    for i, (name, anchor, repl, group) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            group(load(f"scv_mut{i}", src.replace(anchor, repl)))
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("sentiment_cv: страты, фолды, вероятности, документный уровень, таблица правила")
    print("=" * 78)
    check(SCRIPT.is_file(), "scripts/sentiment_cv.py есть")
    if FAILURES:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    sc = load("sentiment_cv_t")
    for title, fn in (("C1 страты", lambda: c1_strata(sc)), ("C2 фолды", lambda: c2_folds(sc)),
                      ("C3 снятие весов", lambda: c3_uncorrect(sc)), ("C4 температура", lambda: c4_temperature(sc)),
                      ("C5 документный уровень", lambda: c5_doc_level(sc)), ("C6 таблица правила", lambda: c6_docs_table(sc)),
                      ("C7 раннер LR", lambda: c7_run_lr(sc)), ("C8 раннер нейросетей (BiLSTM)", lambda: c8_run_neural(sc)),
                      ("N1 мутанты", n1_mutants)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_sentiment_cv(tmp_path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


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
