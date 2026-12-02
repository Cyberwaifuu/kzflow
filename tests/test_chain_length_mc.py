# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import _chain_mc as cm  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_chain_length_mc.py"
DESIGN = PROJECT_ROOT / "docs" / "SENTIMENT_MODEL_DESIGN_2026-10-11.md"
# Переписаны вручную: git 95f6f91 (коммит прогона сетки цепочки) и §11 «Chain grid: results».
GOLD_SHA = "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86"
RECALL_SHA = "ae5415578e1cc7ca3ce3d117f0c8de3614af07cdddb447c7e273e4858598de62"
CHAIN_SHA = "86e44caf6707c670896bea1f406f257a2d526ee7ae1be4212467c2aeee7dbc3b"
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_module(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(MODULE)
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def synth_inputs(n_per: int = 4, seed: int = 1) -> dict:
    """274 дня x 3 слоя x n_per документов; p, keyword_pass случайные; μ, σ - порядка настоящих."""
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(274), 3 * n_per).astype(np.int64)
    layer = np.tile(np.repeat(np.arange(3), n_per), 274).astype(np.int64)
    return {"day": day, "layer": layer, "p": rng.uniform(0.05, 0.95, len(day)), "keyword_pass": rng.random(len(day)) < 0.3,
            "mu": np.array([0.44, -0.07, -0.61]), "sigma": np.sqrt(np.array([0.29, 0.11, 0.34])), "info": {"documents": len(day)}}


def raises(fn, *a) -> bool:
    try:
        fn(*a)
    except Exception:  # noqa: BLE001
        return True
    return False


def g_extend(m, chk) -> None:
    inp = synth_inputs()
    keep = {k: inp[k].copy() for k in m.PER_DOC}
    same = m.extend_inputs(inp, 274)
    chk(all(np.array_equal(same[k], inp[k]) for k in m.PER_DOC), "T = 274: входы без изменений")
    for T in (335, 365):
        e = m.extend_inputs(inp, T)
        n0, extra = len(inp["day"]), T - 274
        src = (inp["day"] >= 1) & (inp["day"] <= extra)
        lens = {len(e[k]) for k in m.PER_DOC}
        chk(lens == {n0 + int(src.sum())}, f"T = {T}: добавлены документы дней 1…{extra}, все массивы одной длины")
        chk(set(np.unique(e["day"]).tolist()) == set(range(T)), f"T = {T}: дни 0…{T - 1} без пропусков")
        nd, sd = e["day"][n0:], inp["day"][src]
        chk(len(nd) == len(sd) and np.array_equal(nd % 7, sd % 7) and np.array_equal(nd - sd, np.full(len(sd), 273)),
            f"T = {T}: сдвиг 273 дня, день недели тот же")
        same_mix = all(np.array_equal(e[k][n0:], inp[k][src]) for k in ("layer", "p", "keyword_pass"))
        chk(same_mix, f"T = {T}: слой, p и keyword_pass добавленных документов = исходным")
    chk(all(np.array_equal(inp[k], keep[k]) for k in m.PER_DOC), "исходные массивы не тронуты")
    chk(all(raises(m.extend_inputs, inp, T) for T in (273, 548, 300.5)), "T < 274, T > 547, нецелое T — отказ")


def g_cells(m, chk) -> None:
    cs = m.cells()
    keys = [c["key"] for c in cs]
    chk(len(cs) == 36 and len(set(keys)) == 36 and m.TS == (274, 335, 365), "36 ячеек, ключи различны, T ∈ {274, 335, 365}")
    chk(all(sum(c["T"] == T for c in cs) == 12 for T in m.TS), "по 12 ячеек на T")
    ok = all((c["A1"], c["B2"], c["G"], c["F"]) == cm.CONFIGS[c["config"]] and c["config"] in ("P", "N1", "N2")
             and c["calibration"] == "calibrated" and c["q_factor_rejected"] == 1.0 and c["boot"] is False
             and c["shape"] in cm.SHAPES for c in cs)
    chk(ok, "параметры = таблице _chain_mc (P, N1, N2), калибровка, без бутстрэпа, формы L1 L5 U G")
    chk(m.SEED0 == cm.SEED0 == 9000 and m.REPS == 1000 and m.SMOKE_REPS == 5, "сиды 9000…, R = 1000, smoke 5")


def g_reproduce(m, chk) -> None:
    inp = synth_inputs()
    base = {c["key"]: c for c in cm.cells()}
    same = True
    for cfg, shape in (("P", "L1"), ("N2", "U")):
        cell = next(c for c in m.cells() if c["config"] == cfg and c["shape"] == shape and c["T"] == 274)
        for s in (9000, 9001):
            a = m.replicate(m.extend_inputs(inp, 274), cell, s)
            b = cm.replicate(inp, base[f"{cfg}_{shape}_calibrated"], s)
            same &= all(a[v][k] == b[v][k] for v in cm.SERIES for k in t.CHAIN_RATES)
    chk(same, "T = 274: решения всех CHAIN_RATES обоих рядов = _chain_mc.replicate (P L1, N2 U; 2 сида)")
    cell = next(c for c in m.cells() if c["config"] == "P" and c["shape"] == "L1" and c["T"] == 335)
    c274 = next(c for c in m.cells() if c["config"] == "P" and c["shape"] == "L1" and c["T"] == 274)
    try:
        r335 = m.replicate(m.extend_inputs(inp, 335), cell, 9000)
        r274 = m.replicate(inp, c274, 9000)
        ok = r335["deconv"]["n_rows"] == r274["deconv"]["n_rows"] + 61
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"    {type(exc).__name__}: {exc}")
    chk(ok, "T = 335: строк регрессии на 61 больше, чем при T = 274")


def fake_results(m, shift: float = 0.0) -> dict:
    res = {}
    for i, c in enumerate(m.cells()):
        rates = {k: round(0.01 * (i % 7) + 0.001 * j, 3) for j, k in enumerate(t.CHAIN_RATES)}
        res[c["key"]] = {**{k: v for k, v in c.items() if k != "key"}, "series": {"deconv": dict(rates), "plain": dict(rates)}}
    return res


def as_chain(res: dict) -> dict:
    return {f"{c['config']}_{c['shape']}_calibrated": {"series": c["series"]} for c in res.values() if c["T"] == 274}


def g_compare(m, chk) -> None:
    res = fake_results(m)
    ref = as_chain(res)
    chk(m.compare_with_chain(res, ref) == [], "совпадение с chain.json — расхождений нет")
    import copy
    r2 = copy.deepcopy(res)
    r2["P_U_T274"]["series"]["deconv"]["chain"] += 0.001
    bad = m.compare_with_chain(r2, ref)
    chk(len(bad) == 1 and bad[0]["cell"] == "P_U_T274" and bad[0]["series"] == "deconv" and bad[0]["what"] == "chain",
        "другая доля deconv — названы ячейка, ряд и показатель")
    r3 = copy.deepcopy(res)
    r3["N1_G_T274"]["series"]["plain"]["P1"] += 0.001
    bad = m.compare_with_chain(r3, ref)
    chk(len(bad) == 1 and bad[0]["series"] == "plain" and bad[0]["what"] == "P1", "другая доля plain — названа")
    ref2 = {k: v for k, v in ref.items() if k != "N2_L5_calibrated"}
    chk(any(b.get("cell") == "N2_L5_T274" for b in m.compare_with_chain(res, ref2)), "нет ячейки в chain.json — названа")
    r4 = {k: v for k, v in res.items() if k != "P_L1_T274"}
    chk(len(m.compare_with_chain(r4, ref)) == 1, "не хватает ячейки T = 274 — названо")
    r5 = copy.deepcopy(res)
    r5["P_L1_T335"]["series"]["deconv"]["chain"] = 0.999
    chk(m.compare_with_chain(r5, ref) == [], "ячейки T ≠ 274 не сверяются")


def g_table(m, chk) -> None:
    res = fake_results(m)
    res["N2_U_T365"]["series"]["deconv"]["chain"] = 0.071
    res["N1_L5_T335"]["series"]["deconv"]["P1"] = 0.068
    res["P_G_T274"]["series"]["deconv"]["P2"] = 0.444
    tab = m.power_table(res)
    chk(sorted(tab) == ["274", "335", "365"], "таблица по T: 274, 335, 365")
    chk(tab["274"]["power_P"]["P2"]["G"] == 0.444 and set(tab["335"]["power_P"]) == {"chain", "P1", "P2"},
        "мощность цепочки, P1, P2 в P по формам")
    ms = tab["365"]["max_size"]["chain_N1_N2"]
    chk(ms["rate"] == 0.071 and ms["cell"] == "N2_U_T365", "наибольший размер цепочки в N1, N2 — с ячейкой")
    chk(tab["335"]["max_size"]["P1_N1"] == {"rate": 0.068, "cell": "N1_L5_T335"} and set(tab["274"]["max_size"]) ==
        {"chain_N1_N2", "P1_N1", "P2_N2"}, "наибольший размер P1 в N1, P2 в N2")


def g_pinned(m, chk) -> None:
    chk(m.PINNED["gold"][1] == GOLD_SHA and m.PINNED["recall"][1] == RECALL_SHA and m.CHAIN_SHA == CHAIN_SHA,
        "литералы: золото c25bb1e5…, выборка отказов ae541557…, chain.json 86e44caf…")
    chk(m.PIN_COMMIT.startswith("95f6f91"), "метки — из git на 95f6f91 (коммит прогона сетки)")
    with m.pinned_labels() as files:
        got = {s: hashlib.sha256(p.read_bytes()).hexdigest() for s, p in files.items()}
    chk(got == {"gold": GOLD_SHA, "recall": RECALL_SHA}, "файлы из git: SHA-256 = записанным")
    saved = m.PINNED
    m.PINNED = {**saved, "gold": (saved["gold"][0], "0" * 64)}
    try:
        refused = raises(lambda: m.pinned_labels().__enter__())
    finally:
        m.PINNED = saved
    chk(refused, "другой ожидаемый хеш — отказ")
    design = DESIGN.read_text(encoding="utf-8")
    chk(f"SHA-256 `{CHAIN_SHA}`" in design, "SHA-256 chain.json записан в §11")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("сдвиг 274", "SHIFT = 273", "SHIFT = 274", g_extend),
    ("keyword_pass не продлён", 'PER_DOC = ("day", "layer", "p", "keyword_pass")', 'PER_DOC = ("day", "layer", "p")', g_extend),
    ("replicate берёт T = 274", '    T = cell["T"]\n', "    T = cm.T\n", g_reproduce),
    ("сверка только deconv", "for v in cm.SERIES:  # сверка", 'for v in ("deconv",):  # сверка', g_compare),
]


def main() -> None:
    print("chain_length_mc: мощность цепочки по длине ряда")
    m = load_module(MODULE.read_text(encoding="utf-8"), "chain_length_under_test")
    for title, g in (("C1 продление окна", g_extend), ("C2 ячейки", g_cells), ("C3 воспроизведение", g_reproduce),
                     ("C4 сверка с chain.json", g_compare), ("C5 таблица по T", g_table), ("C6 закреплённые метки", g_pinned)):
        print(f"\n[{title}]")
        g(m, check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "chain_length_mutant")
        got: list[bool] = []
        try:
            group(mm, lambda ok, label: got.append(bool(ok)))
            caught = not all(got)
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        check(caught, f"мутант «{name}» пойман")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_chain_length_mc() -> None:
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
