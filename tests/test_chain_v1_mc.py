# -*- coding: utf-8 -*-
from __future__ import annotations

import copy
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

MODULE = PROJECT_ROOT / "tests" / "_chain_v1_mc.py"
DECISIONS = PROJECT_ROOT / "docs" / "WAVE2_DECISIONS_2026-10-05.md"
# Переписаны вручную: 6649ac8 (α), запись E c2c1bfe (границы 95 % ДИ наклона), запись 2026-10-23 (SHA-256 файла v1).
ALPHA = {"government": -0.0691, "blogger": -0.2978, "mass": 0.3297}
BETA_LO = {"government": 0.847, "blogger": 0.874, "mass": 0.967}
BETA_HI = {"government": 1.578, "blogger": 1.266, "mass": 1.320}
V1_SHA = "447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb"
SCENARIOS = ("a_shift", "b_lo", "b_hi", "c_alpha", "d_alpha")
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
    return {"day": day, "layer": layer, "p": rng.uniform(0.02, 0.98, len(day)), "keyword_pass": rng.random(len(day)) < 0.3,
            "mu": np.array([0.44, -0.07, -0.61]), "sigma": np.sqrt(np.array([0.29, 0.11, 0.34])), "info": {"documents": len(day)}}


def raises(fn, *a) -> bool:
    try:
        fn(*a)
    except Exception:  # noqa: BLE001
        return True
    return False


def per_doc(inp: dict, d: dict) -> np.ndarray:
    return np.array([d[t.LAYER_ORDER[i]] for i in inp["layer"]])


def g_cells(m, chk) -> None:
    rec = m.recorded_cells()
    chk(rec == cm.cells() and len(rec) == 76, "записанные ячейки = _chain_mc.cells() (76, без изменений)")
    add = m.added_cells()
    keys = [c["key"] for c in add]
    chk(len(add) == 80 and len(set(keys)) == 80, "добавленных ячеек 80, ключи различны")
    grid = {(c["config"], c["shape"], c["scenario"]) for c in add}
    want = {(cfg, s, sc) for cfg in ("N0", "N2", "N2f", "N2f6") for s in cm.SHAPES for sc in SCENARIOS}
    chk(grid == want, "N0, N2, N2f, N2f6 × L1, L5, U, G × a_shift, b_lo, b_hi, c_alpha, d_alpha")
    ok = all((c["A1"], c["B2"], c["G"], c["F"]) == cm.CONFIGS[c["config"]] and c["B2"] == 0 and c["boot"] is False
             for c in add)
    chk(ok, "параметры = таблице _chain_mc, путь 2 = 0, без бутстрэпа")
    chk(m.SEED0 == cm.SEED0 == 9000 and m.REPS == cm.REPS == 1000 and m.SMOKE_REPS == 5, "сиды 9000…, R = 1000, smoke 5")


def g_scenarios(m, chk) -> None:
    inp = synth_inputs()
    p = inp["p"]
    ea = np.exp(per_doc(inp, ALPHA))
    p_alpha = p * ea / (1 - p + p * ea)
    for sc, lo_hi in (("b_lo", BETA_LO), ("b_hi", BETA_HI)):
        b = per_doc(inp, lo_hi)
        pe, q = m.scenario_pq(inp, sc)
        chk(np.array_equal(pe, p) and np.allclose(q, p ** b / (p ** b + (1 - p) ** b), rtol=0, atol=1e-12),
            f"{sc}: оценщик — сырой p, истина p^β/(p^β + (1 − p)^β) по β слоя")
    pe, q = m.scenario_pq(inp, "a_shift")
    chk(np.array_equal(pe, p) and np.allclose(q, p_alpha, rtol=0, atol=1e-12),
        "a_shift: оценщик — сырой p, истина p·e^α/(1 − p + p·e^α) по α слоя")
    pe, q = m.scenario_pq(inp, "c_alpha")
    chk(np.allclose(pe, p_alpha, rtol=0, atol=1e-12) and np.array_equal(q, p), "c_alpha: оценщик p′, истина p")
    pe, q = m.scenario_pq(inp, "d_alpha")
    chk(np.allclose(pe, p_alpha, rtol=0, atol=1e-12) and np.array_equal(q, pe), "d_alpha: оценщик и истина p′")
    per_layer = all(not np.allclose(m.scenario_pq(inp, "a_shift")[1][inp["layer"] == i], p[inp["layer"] == i])
                    for i in range(3))
    chk(per_layer, "сдвиг есть в каждом слое")
    chk(raises(m.scenario_pq, inp, "e_other"), "неизвестный сценарий — отказ")


def same_rates(a: dict, b: dict, keys=("C7_P1", "C7_P2", "theta"), tol: float = 0.0) -> bool:
    """Решения CHAIN_RATES и n_rows - точно; C7 и theta - с допуском tol (σ(logit p) ≠ p в последнем бите)."""
    return all(a[v][k] == b[v][k] for v in cm.SERIES for k in (*t.CHAIN_RATES, "n_rows")) and \
        all(abs(a[v][k] - b[v][k]) <= tol for v in cm.SERIES for k in keys)


def g_reproduce(m, chk) -> None:
    inp = synth_inputs()
    base = {c["key"]: c for c in cm.cells()}
    same = True
    for key in ("N2_L1_calibrated", "N0_U_v0_pattern"):
        cell = base[key]
        q = np.where(inp["keyword_pass"], inp["p"], cell["q_factor_rejected"] * inp["p"])
        for s in (9000, 9001):
            a, b = m.replicate_pq(inp, cell, s, inp["p"], q), cm.replicate(inp, cell, s)
            same &= same_rates(a, b) and (not cell["boot"] or a["deconv"]["boot_lo"] == b["deconv"]["boot_lo"])
    chk(same, "replicate_pq с p и q записанной ячейки = _chain_mc.replicate (N2 L1 с CBB, N0 U v0; 2 сида)")
    seen = {}
    real = t.doc_series_mood

    def spy(day, layer, p, q, *a, **k):
        seen["p"], seen["q"] = p.copy(), q.copy()
        return real(day, layer, p, q, *a, **k)

    t.doc_series_mood = spy
    ok = True
    try:
        for c in (c for c in m.added_cells() if c["config"] == "N0" and c["shape"] == "L1"):
            m.replicate(inp, c, 9000)
            pe, q = m.scenario_pq(inp, c["scenario"])
            ok &= np.array_equal(seen["p"], pe) and np.array_equal(seen["q"], q)
    finally:
        t.doc_series_mood = real
    chk(ok, "в doc_series_mood уходят оценщик и истина своего сценария")
    saved = m.ALPHA, m.BETA
    m.ALPHA = {k: 0.0 for k in saved[0]}
    m.BETA = {b: {k: 1.0 for k in saved[0]} for b in saved[1]}
    try:
        ref = cm.replicate(inp, {**base["N2f_G_calibrated"], "boot": False}, 9000)
        neutral = all(same_rates(m.replicate(inp, c, 9000), ref, tol=1e-9) for c in m.added_cells()
                      if c["config"] == "N2f" and c["shape"] == "G")
    except Exception as exc:  # noqa: BLE001
        neutral = False
        print(f"    {type(exc).__name__}: {exc}")
    finally:
        m.ALPHA, m.BETA = saved
    chk(neutral, "α = 0, β = 1: все пять сценариев = калиброванной ячейке _chain_mc (N2f G; решения точно, C7 ± 1e-9)")


def g_attach(m, chk) -> None:
    base = synth_inputs()
    n = len(base["p"])
    ids = np.array([f"d{i:05d}" for i in range(n)])
    rng = np.random.default_rng(3)
    perm = rng.permutation(n)
    pv1 = rng.uniform(0.01, 0.99, n)
    keep = base["p"].copy()
    out = m.attach_p(base, ids, ids[perm], pv1[perm])
    chk(np.array_equal(out["p"], pv1) and np.array_equal(base["p"], keep),
        "p v1 по doc_id в порядке строк v0; исходные входы не тронуты")
    chk(all(np.array_equal(out[k], base[k]) for k in ("day", "layer", "keyword_pass", "mu", "sigma")),
        "день, слой, keyword_pass, μ, σ — без изменений")
    other = ids.copy()
    other[0] = "zzz"
    dup = ids.copy()
    dup[1] = dup[0]
    bad_p = [pv1.copy() for _ in range(3)]
    bad_p[0][5], bad_p[1][5], bad_p[2][5] = np.nan, 0.0, 1.0
    chk(raises(m.attach_p, base, ids, other, pv1) and raises(m.attach_p, base, ids, dup, pv1)
        and raises(m.attach_p, base, ids[:-1], ids[:-1], pv1[:-1]),
        "другие doc_id, дубликаты, длина ≠ числу документов — отказ")
    chk(all(raises(m.attach_p, base, ids, ids, b) for b in bad_p), "пустой p, p = 0, p = 1 — отказ")


def fake_added(m, rate: float = 0.04) -> dict:
    return {c["key"]: {**{k: v for k, v in c.items() if k != "key"},
                       "series": {"deconv": {k: rate for k in t.CHAIN_RATES}, "plain": {k: 0.2 for k in t.CHAIN_RATES}}}
            for c in m.added_cells()}


def g_sizes(m, chk) -> None:
    res = fake_added(m)
    res["N2f6_U_b_hi"]["series"]["deconv"]["P2"] = 0.075
    res["N0_G_a_shift"]["series"]["deconv"]["P2"] = 0.0751
    res["N2_L5_a_shift"]["series"]["deconv"]["chain"] = 0.06
    sz = m.scenario_sizes(res)
    chk(sorted(sz) == sorted(SCENARIOS) and all(sz[s]["cells"] == 16 for s in sz), "пять сценариев по 16 ячеек")
    chk(sz["b_hi"]["holds_size"] and sz["b_hi"]["P2_max"] == {"rate": 0.075, "cell": "N2f6_U_b_hi"},
        "P2 = 0.075 — размер держится, максимум с ячейкой")
    chk(not sz["a_shift"]["holds_size"] and sz["a_shift"]["P2_max"]["cell"] == "N0_G_a_shift"
        and sz["a_shift"]["P2_failures"] == [{"rate": 0.0751, "cell": "N0_G_a_shift"}], "P2 = 0.0751 — не держится, названо")
    chk(sz["a_shift"]["chain_max"]["rate"] == 0.06 and set(sz["c_alpha"]) >= {"P1_N0_max", "chain_max"},
        "рядом — максимум цепочки и P1 в N0")
    cells = {f"{cfg}_X": {"config": cfg, "series": {"deconv": {"P2": r}}}
             for cfg, r in (("N0", 0.01), ("N2", 0.03), ("N2f", 0.02), ("N2f6", 0.044), ("N1", 0.9), ("P", 0.8))}
    chk(m.p2_null_max(cells) == {"rate": 0.044, "cell": "N2f6_X"}, "максимум P2 — только N0, N2, N2f, N2f6")


def g_guard(m, chk) -> None:
    keys = ("N2_L1_calibrated", "N2_L1_v0_pattern")
    rates = {v: {k: 0.01 * i for i, k in enumerate(t.CHAIN_RATES)} for v in cm.SERIES}
    got = {k: {"series": copy.deepcopy(rates)} for k in keys}
    ref = {k: {"series": copy.deepcopy(rates)} for k in keys}
    chk(m.guard_mismatches(got, ref) == [], "доли = chain.json — расхождений нет")
    got2 = copy.deepcopy(got)
    got2["N2_L1_v0_pattern"]["series"]["plain"]["P2"] += 0.001
    bad = m.guard_mismatches(got2, ref)
    chk(bad == [{"cell": "N2_L1_v0_pattern", "series": "plain", "what": "P2"}], "другая доля — названы ячейка, ряд, показатель")
    ref2 = {k: v for k, v in ref.items() if k != "N2_L1_calibrated"}
    chk(any(b.get("cell") == "N2_L1_calibrated" for b in m.guard_mismatches(got, ref2)), "нет ячейки в chain.json — названа")
    chk(tuple(m.GUARD_CELLS) == keys, "страж: N2 L1 обеих калибровок")


def g_literals(m, chk) -> None:
    chk(m.ALPHA == ALPHA and m.BETA == {"lo": BETA_LO, "hi": BETA_HI} and m.V1_SHA == V1_SHA,
        "α = 6649ac8, β = границы записи E, SHA-256 файла v1")
    doc = DECISIONS.read_text(encoding="utf-8")
    chk("government −0.0691, blogger −0.2978, mass +0.3297" in doc and "β = 0.847 / 0.874 / 0.967" in doc
        and "β = 1.578 / 1.266 / 1.320" in doc and V1_SHA in doc, "значения и хеш записаны в WAVE2_DECISIONS")
    chk(m.V1_SCORED.name == "all_documents_v5_scored_v1.parquet" and m.V1_KEY == b"relevance_v1",
        "файл v1 и ключ метаданных relevance_v1")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("a: оценщик и истина местами", '"a_shift": ("raw", "shift")', '"a_shift": ("shift", "raw")', g_scenarios),
    ("α не по слою документа", "alpha = layer_values(inp, ALPHA)", "alpha = layer_values(inp, ALPHA)[::-1]", g_scenarios),
    ("N2f6 не входит", 'ADDED_CONFIGS = ("N0", "N2", "N2f", "N2f6")', 'ADDED_CONFIGS = ("N0", "N2", "N2f")', g_cells),
    ("бутстрэп в добавленных", '"boot": False, "A1"', '"boot": True, "A1"', g_cells),
    ("размер: < вместо ≤", "> SIZE_MAX + 1e-12", ">= SIZE_MAX", g_sizes),
    ("p v1 без doc_id", "p = pd.Series(v1_p, index=v1_ids).reindex(v0_ids).to_numpy(float)",
     "p = np.asarray(v1_p, dtype=float)", g_attach),
    ("оценщик и истина местами в doc_series_mood", 'inp["layer"], p_est, q, signal', 'inp["layer"], q, p_est, signal',
     g_reproduce),
]


def main() -> None:
    print("chain_v1_mc: сетка цепочки на p v1 и ячейки калибровки")
    for title, g in (("V1 ячейки", g_cells), ("V2 сценарии", g_scenarios), ("V3 воспроизведение", g_reproduce),
                     ("V4 p v1 по doc_id", g_attach), ("V5 размеры", g_sizes), ("V6 страж", g_guard),
                     ("V7 литералы", g_literals)):
        print(f"\n[{title}]")
        g(load_module(MODULE.read_text(encoding="utf-8"), "chain_v1_under_test"), check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "chain_v1_mutant")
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


def test_chain_v1_mc() -> None:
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
