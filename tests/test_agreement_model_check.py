# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agreement_v13 as ag  # noqa: E402

FAILURES: list[str] = []
B = 40


def check(condition: bool, label: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def raises(fn, *a, **k) -> str | None:
    try:
        fn(*a, **k)
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def _frame(n: int = 120, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    o = rng.choice([-1, 0, 1], size=n, p=[0.3, 0.5, 0.2])
    c = np.where(rng.random(n) < 0.8, o, rng.choice([-1, 0, 1], size=n))
    return pd.DataFrame({"o_rel": rng.choice(["economic", "off_topic"], size=n, p=[0.7, 0.3]),
                         "c_rel": rng.choice(["economic", "off_topic"], size=n, p=[0.7, 0.3]),
                         "o_sent": o.astype(int), "c_sent": c.astype(int),
                         "layer": rng.choice(list(ag.LAYERS), size=n),
                         "stratum": rng.choice(["a", "b", "c"], size=n), "weight": rng.uniform(1, 50, size=n)})


def _both(f: pd.DataFrame) -> np.ndarray:
    return ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()


def a1_reproduces(t) -> None:
    f = _frame()
    got = t.compare(f, np.zeros(len(f)), f["c_sent"].to_numpy(), B=B)["owner"]
    rep = ag.kappa_report(f, B, ag.BOOT_SEED)["statistics"]
    wt, wb = ag.weighted_table(f)["sentiment"], ag.stratified_bootstrap(f, B, ag.WEIGHTED_BOOT_SEED)["sentiment"]
    check(got["kappa"]["estimate"] == rep["sentiment"]["estimate"] and got["kappa"]["ci"] == rep["sentiment"]["ci"],
          "A1 κ и CI модели = kappa_report при метках второго разметчика")
    check(got["kappa_linear"]["estimate"] == rep["sentiment_linear"]["estimate"]
          and got["kappa_linear"]["ci"] == rep["sentiment_linear"]["ci"], "A1 линейная κ и CI — тот же путь")
    check(got["kappa_design"]["estimate"] == wt["estimate"] and got["kappa_design"]["ci"] == [wb["lo"], wb["hi"]],
          "A1 κ с весами дизайна и CI — тот же путь")
    check(got["n"] == int(_both(f).sum()), f"A1 n = «оба экономика» ({got['n']})")


def a2_perfect(t) -> None:
    f = _frame()
    y = f["o_sent"].to_numpy()
    s = y * 0.5
    got = t.compare(f, s, y, B=B)["owner"]
    check(got["kappa"]["estimate"] == 1.0 and got["macro_f1"]["estimate"] == 1.0, "A2 модель = владелец: κ = 1, F1 = 1")
    m = _both(f)
    check(abs(got["mse_s"]["estimate"] - float(np.mean((s[m] - y[m]) ** 2))) < 1e-15, "A2 MSE совпадает с ручным")


def a3_subset(t) -> None:
    f = _frame()
    y, m = f["o_sent"].to_numpy(), _both(f)
    s = np.zeros(len(f))
    base = t.compare(f, s, y, B=B)["owner"]
    s2, y2 = s.copy(), y.copy()
    s2[~m], y2[~m] = 0.9, (y2[~m] + 2) % 3 - 1
    out = t.compare(f, s2, y2, B=B)["owner"]
    check(out["mse_s"]["estimate"] == base["mse_s"]["estimate"]
          and out["macro_f1"]["estimate"] == base["macro_f1"]["estimate"]
          and out["kappa"]["estimate"] == base["kappa"]["estimate"], "A3 документы вне «оба экономика» не влияют")
    s3 = s.copy()
    s3[np.flatnonzero(m)[0]] = 0.9
    check(t.compare(f, s3, y, B=B)["owner"]["mse_s"]["estimate"] != base["mse_s"]["estimate"],
          "A3 отрицательный контроль: документ внутри влияет")


def a4_target(t) -> None:
    f = _frame()
    got = t.compare(f, np.zeros(len(f)), f["c_sent"].to_numpy(), B=B)
    check(got["coder2"]["kappa"]["estimate"] == 1.0, "A4 метки второго разметчика против него: κ = 1")
    check(got["owner"]["kappa"]["estimate"] != 1.0, "A4 отрицательный контроль: против владельца не 1")


def _recorded(f: pd.DataFrame) -> dict:
    rep = ag.kappa_report(f, B, ag.BOOT_SEED)
    wt = ag.weighted_table(f)
    wb = ag.stratified_bootstrap(f, B, ag.WEIGHTED_BOOT_SEED)
    wt["sentiment"]["ci"] = [wb["sentiment"]["lo"], wb["sentiment"]["hi"]]
    return {"primary": rep, "secondary_weighted": {"statistics": wt}}


def a5_control(t) -> None:
    f = _frame()
    rec = _recorded(f)
    check(t.human_control(f, rec, B=B)["max_abs_diff"] < 1e-12, "A5 контроль проходит при тех же значениях")
    bad = _recorded(f)
    bad["primary"]["statistics"]["sentiment"]["estimate"] += 1e-6
    check(raises(t.human_control, f, bad, B=B) is not None, "A5 расхождение оценки → отказ")
    bad = _recorded(f)
    bad["secondary_weighted"]["statistics"]["sentiment"]["ci"][0] += 1e-6
    check(raises(t.human_control, f, bad, B=B) is not None, "A5 расхождение CI взвешенной каппы → отказ")


def a6_hard_label(t) -> None:
    q = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.2, 0.5, 0.3]])
    p = np.array([[0.3, 0.6, 0.1], [0.1, 0.2, 0.7], [0.2, 0.5, 0.3]])
    check(t.hard_label(q).tolist() == [-1, 1, 0], "A6 столбцы −1, 0, +1")
    check(t.hard_label(p).tolist() == [0, 1, 0], "A6 argmax p может отличаться от argmax q")


def a7_join(t) -> None:
    ids = ["a", "b", "c"]
    p = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1]])
    file = pd.DataFrame({"doc_id": ["c", "a", "b", "x"], "p_neg": [0.1, 0.2, 0.6, 0.3], "p_neu": [0.8, 0.3, 0.3, 0.3],
                         "p_pos": [0.1, 0.5, 0.1, 0.4], "S": [0.0, 0.3, -0.5, 0.1]})
    s, diff = t.scores_for(file, ids, p)
    check(s.tolist() == [0.3, -0.5, 0.0] and diff == 0.0, "A7 S по doc_id при другом порядке файла")
    check(raises(t.scores_for, file, ["a", "z"], p[:2]) is not None, "A7 нет документа → отказ")
    far = p.copy()
    far[0, 0] += t.P_TOL * 2
    check(raises(t.scores_for, file, ids, far) is not None, "A7 расхождение p с файлом больше допуска → отказ")


def a8_aggregates(t) -> None:
    f = _frame()
    t.assert_aggregates({"a": {"n": 3, "x": [1.0, 2.0]}, "note": "text"}, ["doc-77"])
    check(True, "A8 агрегаты проходят")
    check(raises(t.assert_aggregates, {"a": {"b": "doc-77"}}, ["doc-77"]) is not None, "A8 doc_id в значении → отказ")
    check(raises(t.assert_aggregates, {"doc-77": 1}, ["doc-77"]) is not None, "A8 doc_id в ключе → отказ")
    check(raises(t.assert_aggregates, {"a": list(range(len(f)))}, []) is not None, "A8 длинный список → отказ")


def a9_order(t) -> None:
    f = _frame()
    calls: list[str] = []

    def score(*a):
        calls.append("score")
        raise AssertionError("модель не должна грузиться")
    bad = _recorded(f)
    bad["primary"]["statistics"]["sentiment"]["estimate"] += 1e-3
    check(raises(t.check_and_score, f, bad, score, problems=[], B=B) is not None and not calls,
          "A9 контроль провален → модель не загружена")
    check(raises(t.check_and_score, f, _recorded(f), score, problems=["код не закоммичен"], B=B) is not None and not calls,
          "A9 происхождение провалено → модель не загружена")


def a10_references(t) -> None:
    f = _frame()
    m = _both(f)
    y_o, y_c = f["o_sent"].to_numpy(), f["c_sent"].to_numpy()
    check(abs(t.human_mse(f) - float(np.mean((y_o[m] - y_c[m]) ** 2))) < 1e-15, "A10 MSE двух разметчиков по «оба экономика»")
    pred = np.roll(y_c, 1)
    got = t.mse_references(f, np.zeros(len(f)), {"q": pred})
    check(abs(got["q"]["coder2"] - float(np.mean((pred[m] - y_c[m]) ** 2))) < 1e-15, "A10 дискретная метка против второго")
    check(abs(got["q"]["owner"] - float(np.mean((pred[m] - y_o[m]) ** 2))) < 1e-15, "A10 дискретная метка против владельца")


def a11_paired(t) -> None:
    f = _frame()
    y_c, y_o = f["c_sent"].to_numpy(), f["o_sent"].to_numpy()
    same = t.paired_differences(f, np.zeros(len(f)), {"q": y_o}, B=B)["q"]
    check(same["kappa_vs_coder2"]["estimate"] == 0.0 and same["kappa_vs_coder2"]["ci"] == [0.0, 0.0],
          "A11 модель = владелец: разность κ ровно 0 на каждой выборке (те же документы)")
    check(same["mse_hard_vs_coder2"]["ci"] == [0.0, 0.0], "A11 модель = владелец: разность MSE меток ровно 0")
    far = t.paired_differences(f, np.zeros(len(f)), {"q": -y_c}, B=B)["q"]
    check(far["kappa_vs_coder2"]["ci"][1] < 0, "A11 отрицательный контроль: метки наоборот — κ заметно ниже")
    s = y_c * 1.0
    on_s = t.paired_differences(f, s, {"q": y_c}, B=B)["q"]
    m = _both(f)
    want = -float(np.mean((y_o[m] - y_c[m]) ** 2))
    check(abs(on_s["mse_s_vs_coder2"]["estimate"] - want) < 1e-15, "A11 разность по S считается от S, а не от метки")
    # независимая (непарная) разность шире парной при сильно связанных членах
    near = y_o.copy()
    near[np.flatnonzero(m)[:3]] = y_c[np.flatnonzero(m)[:3]]
    paired = t.paired_differences(f, np.zeros(len(f)), {"q": near}, B=B)["q"]["kappa_vs_coder2"]["ci"]
    check(paired[1] - paired[0] < 0.25, f"A11 парность: узкий CI при почти той же метке ({paired[1] - paired[0]:.3f})")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("Независимая проверка модели на документах проверки согласия")
    print("=" * 78)
    _ = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="agreement_model_"))
    try:
        import agreement_model_check as t
    except ImportError as exc:
        check(False, f"agreement_model_check импортируется ({exc})")
    else:
        for fn in (a1_reproduces, a2_perfect, a3_subset, a4_target, a5_control, a6_hard_label, a7_join, a8_aggregates,
                   a9_order, a10_references, a11_paired):
            fn(t)
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_agreement_model_check(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
