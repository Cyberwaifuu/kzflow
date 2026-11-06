# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agreement_v13 as ag  # noqa: E402
import wave2_kappa as wk  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "agreement_item16.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("item16_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def alpha_by_matrix(a, b, cats) -> float:
    idx = {c: i for i, c in enumerate(cats)}
    o = np.zeros((len(cats), len(cats)))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
        o[idx[y], idx[x]] += 1
    n_c = o.sum(axis=1)
    N = n_c.sum()
    do = sum(o[i, j] for i in range(len(cats)) for j in range(len(cats)) if i != j)
    de = sum(n_c[i] * n_c[j] for i in range(len(cats)) for j in range(len(cats)) if i != j) / (N - 1)
    return 1 - do / de


def frame(n: int = 120, seed: int = 4) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    o_rel = r.choice(["economic", "off_topic"], n, p=[0.6, 0.4])
    c_rel = np.where(r.random(n) < 0.85, o_rel, np.where(o_rel == "economic", "off_topic", "economic"))
    o_sent = r.choice([-1, 0, 1], n, p=[0.25, 0.55, 0.2])
    c_sent = np.where(r.random(n) < 0.75, o_sent, r.choice([-1, 0, 1], n))
    return pd.DataFrame({"o_rel": o_rel, "c_rel": c_rel, "o_sent": o_sent, "c_sent": c_sent, "layer": "mass", "stratum": "x", "weight": 1.0})


def k1_alpha(a) -> None:
    r = np.random.default_rng(1)
    ok = True
    for _ in range(5):
        x = list(r.choice([-1, 0, 1], 60))
        y = [v if r.random() < 0.7 else int(r.choice([-1, 0, 1])) for v in x]
        ok = ok and abs(a.kripp_alpha_nominal(x, y, wk.SENT_CATS) - alpha_by_matrix(x, y, wk.SENT_CATS)) < 1e-12
    check(ok, "α = матрица совпадений (пять случайных наборов)")
    check(a.kripp_alpha_nominal([1, 0, -1, 0], [1, 0, -1, 0], wk.SENT_CATS) == 1.0 and a.kripp_alpha_nominal([], [], wk.SENT_CATS) is None,
          "полное согласие — 1; пусто — None")


def k2_stats(a) -> None:
    f = frame()
    s = a.sentiment_stats(f)
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    so, sc_ = list(f["o_sent"][both].astype(int)), list(f["c_sent"][both].astype(int))
    check(s["kappa"] == wk.cohen_kappa(so, sc_, wk.SENT_CATS) and s["ac1"] == wk.gwet_ac1(so, sc_, wk.SENT_CATS) and s["n"] == int(both.sum()),
          "κ и AC1 — функции wave2_kappa на «оба — экономика»; n")
    check(s["alpha"] == a.kripp_alpha_nominal(so, sc_, wk.SENT_CATS), "α на том же подмножестве")


def k3_bootstrap(a) -> None:
    f = frame()
    got = a.bootstrap(f, B=200, seed=ag.BOOT_SEED)
    ref = ag.bootstrap(f, B=200, seed=ag.BOOT_SEED)["sentiment"]
    check(got["kappa"]["lo"] == ref["lo"] and got["kappa"]["hi"] == ref["hi"] and got["kappa"]["undefined"] == ref["undefined"],
          "те же ресэмплы: интервал κ тональности = agreement_v13.bootstrap точно")
    check(a.BOOT_B == ag.BOOT_B == 2000 and a.BOOT_SEED == ag.BOOT_SEED == 20261025, "B = 2000, сид 20261025")
    check(got["alpha"]["defined"] + got["alpha"]["undefined"] == 200 and got["alpha"]["lo"] < got["alpha"]["hi"], "интервал α: перцентили по определённым ресэмплам")


def alpha_ordinal_by_matrix(a, b, cats) -> float:
    idx = {c: i for i, c in enumerate(cats)}
    q = len(cats)
    o = np.zeros((q, q))
    for x, y in zip(a, b):
        o[idx[x], idx[y]] += 1
        o[idx[y], idx[x]] += 1
    n_c = o.sum(axis=1)
    N = n_c.sum()

    def d2(i, j):
        lo, hi = min(i, j), max(i, j)
        return (n_c[lo:hi + 1].sum() - (n_c[i] + n_c[j]) / 2) ** 2
    do = sum(o[i, j] * d2(i, j) for i in range(q) for j in range(q))
    de = sum(n_c[i] * n_c[j] * d2(i, j) for i in range(q) for j in range(q)) / (N - 1)
    return 1 - do / de


def k4_ordinal(a) -> None:
    r = np.random.default_rng(8)
    ok = True
    for _ in range(5):
        x = list(r.choice([-1, 0, 1], 80))
        y = [v if r.random() < 0.7 else int(r.choice([-1, 0, 1])) for v in x]
        ok = ok and abs(a.kripp_alpha_ordinal(x, y, wk.SENT_CATS) - alpha_ordinal_by_matrix(x, y, wk.SENT_CATS)) < 1e-12
    check(ok, "порядковая α = матрица совпадений с порядковой метрикой")
    x, y = [0, 1, 1, 0, 1, 0, 0], [0, 1, 0, 0, 1, 1, 0]
    check(abs(a.kripp_alpha_ordinal(x, y, (0, 1)) - a.kripp_alpha_nominal(x, y, (0, 1))) < 1e-12 and a.kripp_alpha_ordinal([1, 0], [1, 0], wk.SENT_CATS) == 1.0,
          "две категории: порядковая = номинальной; полное согласие — 1")
    f = frame()
    got = a.bootstrap(f, B=100, seed=ag.BOOT_SEED)
    check("alpha_ordinal" in got and got["kappa"] == a.bootstrap(f, B=100, seed=ag.BOOT_SEED)["kappa"] and "alpha_ordinal" in a.sentiment_stats(f),
          "порядковая α на тех же ресэмплах")


GROUPS = (("K1 α", k1_alpha), ("K2 статистики", k2_stats), ("K3 бутстрэп", k3_bootstrap), ("K4 порядковая α", k4_ordinal))
MUTANTS = [("без поправки N − 1", "1.0 - (N - 1) * 2 * D / denom", "1.0 - N * 2 * D / denom", k1_alpha),
           ("подмножество не пересчитывается", "g = f.iloc[rng.integers(0, n, size=n)]", "g = f", k3_bootstrap),
           ("AC1 взвешенный как κ", "wk.gwet_ac1(so, sc_, wk.SENT_CATS)", "wk.cohen_kappa(so, sc_, wk.SENT_CATS)", k2_stats),
           ("сид другой", "BOOT_SEED = ag.BOOT_SEED", "BOOT_SEED = ag.BOOT_SEED + 1", k3_bootstrap),
           ("порядковая без половины крайних", "(cum[hi + 1] - cum[lo] - (n_c[i] + n_c[j]) / 2) ** 2", "(cum[hi + 1] - cum[lo]) ** 2", k4_ordinal)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/agreement_item16.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Пункт аудита 16")
    for name, g in GROUPS:
        print(f"\n[{name}]")
        g(a)
    print("\n[N мутанты]")
    for name, anchor, repl, g in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз")
            continue
        m = load(src.replace(anchor, repl))
        SINK = []
        try:
            g(m)
            caught = not all(SINK)
        except Exception:  # noqa: BLE001
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_agreement_item16() -> None:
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
