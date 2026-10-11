# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

FAILURES: list[str] = []
B_TEST = 200


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def _ss():
    import sentiment_select as ss
    return ss


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def world(n: int = 600, seed: int = 3) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Документы с латентной тональностью z; истинные вероятности; метки ∈ {-1, 0, 1}."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1, n)
    logits = np.column_stack([-2.5 * z - 0.3, np.zeros(n), 2.5 * z - 0.8])
    p = softmax(logits)
    y = np.array([rng.choice([-1, 0, 1], p=row) for row in p])
    docs = pd.DataFrame({"y": y, "fold": rng.integers(0, 5, n), "group": [f"g{i // 2}" for i in range(n)],
                         "layer": rng.choice(["government", "blogger", "mass"], n),
                         "language": rng.choice(["ru", "kz"], n),
                         "frame": rng.choice(["gold", "wave2", "recall"], n, p=[0.6, 0.35, 0.05])})
    docs["w"] = np.where(docs["frame"] == "recall", np.nan, rng.lognormal(0, 0.5, n))
    docs["stratum"] = docs["y"].astype(str) + "|" + docs["frame"]
    return docs, p, logits


def balanced(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Вероятности «модели с весами классов»: p_c / доля_c, нормировка."""
    freq = np.array([(y == c).mean() for c in (-1, 0, 1)])
    q = p / freq
    return q / q.sum(axis=1, keepdims=True)


def cand(name, p, y, cost=1.0):
    return _ss().Candidate(name=name, p=p, p_dec=balanced(p, y), cost_hours=cost)


def t1_metrics() -> None:
    print("\n[T1] Метрики")
    ss = _ss()
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.2, 0.6, 0.2], [0.5, 0.1, 0.4]])
    y = np.array([-1, 1, 0, 1])
    s = np.array([0.1 - 0.7, 0.6 - 0.1, 0.0, 0.4 - 0.5])
    check(np.allclose(ss.s_score(p), s), "S = P(+1) − P(−1)")
    check(abs(ss.mse_s(y, s) - np.mean((s - y) ** 2)) < 1e-12, "MSE(S)")
    pred = ss.decision(p)
    check(pred.tolist() == [-1, 1, 0, -1], f"решение argmax {pred.tolist()}")
    m = ss.class_metrics(y, pred)
    check(abs(m["1"]["recall"] - 0.5) < 1e-12 and abs(m["-1"]["precision"] - 0.5) < 1e-12
          and abs(m["macro_f1"] - (2 / 3 + 2 / 3 + 1) / 3) < 1e-12, f"полнота/точность/macro-F1 {m['macro_f1']:.4f}")
    onehot = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=float)
    check(abs(ss.brier_multi(y, p) - ((p - onehot) ** 2).sum(axis=1).mean()) < 1e-12, "многоклассовый Brier")
    check(abs(ss.citl(y, s) - (s - y).mean()) < 1e-12, "CITL")
    ys = np.array([0.0, 1.0, 2.0, 3.0])
    check(abs(ss.calibration_slope(ys / 2, ys) - 0.5) < 1e-12, "наклон: y = S/2 → 0.5")


def t2_clear_winner() -> None:
    print("\n[T2] Явный победитель")
    ss = _ss()
    docs, p, logits = world()
    y = docs["y"].to_numpy()
    noisy = softmax(logits * 0.2 + np.random.default_rng(9).normal(0, 1.5, logits.shape))
    r = ss.select([cand("bilstm", p, y, 2.0), cand("tfidf_lr", noisy, y, 0.5)], docs, b=B_TEST)
    check(r["winner"] == "bilstm" and r["selected"] == "bilstm" and not r["indistinguishable"],
          f"точная модель выбрана, неотличимых нет ({r['selected']}, {r['indistinguishable']})")


def t3_tie() -> None:
    print("\n[T3] Ничья → простая")
    ss = _ss()
    docs, p, logits = world()
    y = docs["y"].to_numpy()
    almost = softmax(logits + np.random.default_rng(5).normal(0, 0.05, logits.shape))
    r = ss.select([cand("mbert_ft", p, y, 9.0), cand("e5_lr", almost, y, 2.3)], docs, b=B_TEST)
    check(r["winner"] == "mbert_ft" and "e5_lr" in r["indistinguishable"] and r["selected"] == "e5_lr",
          f"сложная чуть лучше → выбрана простая ({r['winner']} → {r['selected']})")
    far = softmax(logits * 0.15)
    r = ss.select([cand("mbert_ft", p, y, 9.0), cand("e5_lr", far, y, 2.3)], docs, b=B_TEST)
    eligible = set(r["eligible"])
    check(r["selected"] == "mbert_ft" and ("e5_lr" not in eligible or "e5_lr" not in r["indistinguishable"]),
          f"отр. контроль: разница большая → выбрана сложная ({r['selected']})")


def t4_guards() -> None:
    print("\n[T4] Стражи")
    ss = _ss()
    docs, p, logits = world()
    y = docs["y"].to_numpy()
    const = np.tile([(y == c).mean() for c in (-1, 0, 1)], (len(y), 1))
    r = ss.select([cand("tfidf_lr", const, y)], docs, b=B_TEST)
    check(not r["guards"]["tfidf_lr"]["G0_skill"]["ok"] and r["selected"] is None, "константа: G0 не пройден, выбора нет")
    no_pos = ss.Candidate("e5_lr", p, p_dec=np.column_stack([p[:, 0], p[:, 1] + p[:, 2], np.zeros(len(p))]), cost_hours=1)
    r = ss.select([no_pos], docs, b=B_TEST)
    g = r["guards"]["e5_lr"]
    check(not g["G1_recall"]["ok"] and g["G0_skill"]["ok"] and not g["eligible"]
          and r["selected"] == "e5_lr" and r["fallback"] is True and "owner" in r["flag"],
          "без +1 в решениях: G1 не пройден (G0 пройден) → выбор только запасной, с флагом")
    shifted = p.copy()
    mass = (docs["layer"] == "mass").to_numpy()
    shifted[mass] = softmax(logits[mass] + np.array([-1.5, 0.0, 1.5]))
    r = ss.select([cand("bilstm", shifted, y)], docs, b=B_TEST)
    g = r["guards"]["bilstm"]
    cells = g["G2_citl"]["cells"]
    check(not cells["gold|mass"]["ok"] and not cells["wave2|mass"]["ok"] and cells["gold|blogger"]["ok"]
          and not g["G2_citl"]["ok"] and not g["eligible"] and r["fallback"] is True,
          f"сдвиг S в mass: G2 падает в gold|mass и wave2|mass, не в blogger; выбор запасной "
          f"({cells['gold|mass']['citl_weighted']:.3f})")
    check(set(g["G2_citl"]["other_frames_unweighted"]) == {f"recall|{lay}" for lay in ("blogger", "government", "mass")}
          and not any(k.startswith("recall") for k in cells), "рамка recall — только отчёт без весов, не в G2")
    r = ss.select([cand("bilstm", p, y)], docs, b=B_TEST)
    check(r["guards"]["bilstm"]["eligible"] and r["fallback"] is False and r["flag"] is None,
          "отр. контроль: истинные вероятности проходят все стражи, без флага")


def t7_weighted_g2() -> None:
    print("\n[T7] G2 решает взвешенный CITL")
    ss = _ss()
    docs, p, logits = world(900, seed=11)
    y = docs["y"].to_numpy()
    rng = np.random.default_rng(2)
    heavy = rng.random(len(docs)) < 0.5
    docs["w"] = np.where(docs["frame"] == "recall", np.nan, np.where(heavy, 50.0, 0.02))
    target = (docs["frame"] == "gold").to_numpy() & (docs["layer"] == "mass").to_numpy()

    def biased(where):
        q = p.copy()
        m = target & where
        q[m] = softmax(logits[m] + np.array([-2.0, 0.0, 2.0]))
        return q
    cell = ss.select([cand("bilstm", biased(~heavy), y)], docs, b=B_TEST)["guards"]["bilstm"]["G2_citl"]["cells"]["gold|mass"]
    check(cell["ok"] and abs(cell["citl_unweighted"]) > ss.CITL_TOL and cell["ci_unweighted"][0] > 0,
          f"сдвиг у документов с малым весом: с весами проходит, без весов был бы провал "
          f"({cell['citl_weighted']:.3f} / {cell['citl_unweighted']:.3f})")
    cell = ss.select([cand("bilstm", biased(heavy), y)], docs, b=B_TEST)["guards"]["bilstm"]["G2_citl"]["cells"]["gold|mass"]
    check(not cell["ok"] and abs(cell["citl_weighted"]) > ss.CITL_TOL,
          f"отр. контроль: сдвиг у документов с большим весом → G2 падает ({cell['citl_weighted']:.3f})")
    w = docs.loc[target, "w"].to_numpy()
    e = (ss.s_score(biased(heavy)) - y)[target]
    check(abs(cell["citl_weighted"] - (w * e).sum() / w.sum()) < 1e-12, "взвешенный CITL = Σw(S−y)/Σw (посчитано в тесте)")


def t8_fallback() -> None:
    print("\n[T8] Запасной выбор")
    ss = _ss()
    docs, p, logits = world()
    y = docs["y"].to_numpy()
    no_pos = np.column_stack([p[:, 0], p[:, 1] + p[:, 2], np.zeros(len(p))])
    worse = softmax(logits * 0.6)
    a = ss.Candidate("tfidf_lr", worse, p_dec=no_pos, cost_hours=0.1)
    b_ = ss.Candidate("mbert_ft", p, p_dec=no_pos, cost_hours=9.0)
    r = ss.select([a, b_], docs, b=B_TEST)
    check(r["eligible"] == [] and r["selected"] == "mbert_ft" and r["fallback"] is True,
          f"никто не прошёл G1 → наименьший MSE среди прошедших G0, а не самый дешёвый ({r['selected']})")
    const = np.tile([(y == c).mean() for c in (-1, 0, 1)], (len(y), 1))
    r = ss.select([cand("tfidf_lr", const, y), ss.Candidate("e5_lr", const, p_dec=no_pos, cost_hours=1)], docs, b=B_TEST)
    check(r["selected"] is None and r["fallback"] is False and "G0" in r["flag"], "никто не прошёл G0 → выбора нет")


def t5_baseline() -> None:
    print("\n[T5] Константа OOF")
    ss = _ss()
    docs = pd.DataFrame({"y": [1, -1, 0, 1, 1, 0], "fold": [0, 0, 1, 1, 2, 2]})
    want = [np.mean([0, 1, 1, 0]), np.mean([0, 1, 1, 0]), np.mean([1, -1, 1, 0]), np.mean([1, -1, 1, 0]),
            np.mean([1, -1, 0, 1]), np.mean([1, -1, 0, 1])]
    check(np.allclose(ss.prior_baseline(docs), want), "средняя метка других фолдов")


def t6_transformer_vs_lstm() -> None:
    print("\n[T6] Transformer vs LSTM")
    ss = _ss()
    docs, p, logits = world()
    y = docs["y"].to_numpy()
    lstm = softmax(logits * 0.5)
    r = ss.select([cand("mbert_ft", p, y, 9.0), cand("bilstm", lstm, y, 3.0)], docs, b=B_TEST)
    tv = r.get("transformer_vs_lstm", {}).get("mbert_ft-bilstm")
    check(tv is not None and tv["mse_s_diff_ci"][1] < 0, f"CI разности MSE(S) трансформер − BiLSTM < 0 {tv}")
    r2 = ss.select([cand("mbert_ft", p, y, 9.0)], docs, b=B_TEST)
    check(r2.get("transformer_vs_lstm") == {}, "без BiLSTM — сравнения нет")
    const = np.tile([(y == c).mean() for c in (-1, 0, 1)], (len(y), 1))
    r3 = ss.select([cand("mbert_ft", const, y, 9.0), cand("bilstm", const, y, 3.0)], docs, b=B_TEST)
    check(r3["selected"] is None and "mbert_ft-bilstm" in r3.get("transformer_vs_lstm", {}),
          "никто не допущен — сравнение для ИПР всё равно в отчёте")


def d1_refusals() -> None:
    print("\n[D1] Отказы")
    ss = _ss()
    docs, p, _ = world(60)
    y = docs["y"].to_numpy()
    check(raises(ss.select, [], docs) is not None, "нет кандидатов → отказ")
    check(raises(ss.select, [cand("e5_lr", p, y), cand("e5_lr", p, y)], docs) is not None, "повтор имён → отказ")
    check(raises(ss.select, [ss.Candidate("e5_lr", p * 2, p, 1)], docs) is not None, "не распределения → отказ")
    check(raises(ss.select, [cand("e5_lr", p[:-1], y[:-1])], docs) is not None, "строк ≠ документов → отказ")
    bad = docs.assign(y=docs["y"].replace(1, 2))
    check(raises(ss.select, [cand("e5_lr", p, y)], bad) is not None, "метка вне {−1, 0, 1} → отказ")
    check(raises(ss.select, [cand("e5_lr", p, y)], docs.drop(columns="stratum")) is not None, "нет колонки → отказ")
    check(raises(ss.select, [cand("e5_lr", p, y)], docs.drop(columns="frame")) is not None, "нет рамки → отказ")
    bad_w = docs.assign(w=docs["w"].where(docs["frame"] != "gold", np.nan))
    check(raises(ss.select, [cand("e5_lr", p, y)], bad_w) is not None, "нет веса дизайна в рамке G2 → отказ")
    check(raises(ss.s_score, np.zeros((3, 2))) is not None, "S: не три столбца → отказ")


def main() -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    FAILURES.clear()
    print("=" * 78)
    print("Правило отбора модели тональности")
    print("=" * 78)
    try:
        _ss()
    except ImportError as exc:
        check(False, f"sentiment_select импортируется ({exc})")
    else:
        t1_metrics()
        t2_clear_winner()
        t3_tie()
        t4_guards()
        t5_baseline()
        t6_transformer_vs_lstm()
        t7_weighted_g2()
        t8_fallback()
        d1_refusals()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_sentiment_select() -> None:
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
