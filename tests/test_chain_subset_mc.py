# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _chain_mc as cm  # noqa: E402
import sentiment_series as sr  # noqa: E402

MODULE = PROJECT_ROOT / "tests" / "_chain_subset_mc.py"
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_module(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(MODULE)
    sys.modules[name] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except Exception:  # noqa: BLE001
        return True
    return False


def synth_inp(per: int = 3, seed: int = 11, drop: tuple[tuple[int, int], ...] = (),
              single: tuple[tuple[int, int], ...] = ()) -> dict:
    """
    Входы сетки: каждый слой каждый день окна, per документов; drop - (слой, день) без документов, single - с одним,
    p = 0.35 (a - b = 0 ровно; без правила GAP_MIN replicate падает на 1 из 20 сидов 9000-9019).
    """
    rng = np.random.default_rng(seed)
    day = np.repeat(np.arange(cm.T), 3 * per)
    layer = np.tile(np.repeat(np.arange(3), per), cm.T)
    keep, one = np.ones(len(day), bool), np.zeros(len(day), bool)
    for lay, d in drop:
        keep &= ~((layer == lay) & (day == d))
    for lay, d in single:
        idx = np.flatnonzero((layer == lay) & (day == d))
        keep[idx[1:]], one[idx[0]] = False, True
    n = int(keep.sum())
    p = rng.uniform(0.05, 0.95, n)
    p[one[keep]] = 0.35
    return {"day": day[keep], "layer": layer[keep], "p": p, "keyword_pass": rng.random(n) < 0.3,
            "mu": np.array([0.44, -0.07, -0.61]), "sigma": np.sqrt(np.array([0.291, 0.110, 0.336])), "info": {"n": n}}


def same(a, b) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def g_cells(m, chk) -> None:
    cs = m.cells()
    ref = {c["key"]: c for c in cm.cells() if c["B2"] == 0 and c["config"] in ("N0", "N2", "N2f", "N2f6")}
    chk(len(cs) == 32 and {c["key"] for c in cs} == set(ref), f"32 записанные нулевые ячейки пути 2 ({len(cs)})")
    chk(all(not c["boot"] for c in cs), "без CBB (решения от него не зависят)")
    chk(all({k: v for k, v in c.items() if k != "boot"} == {k: v for k, v in ref[c["key"]].items() if k != "boot"} for c in cs),
        "параметры ячеек = записанной сетке (A1, B2, G, F, калибровка, множитель q)")


def g_replicate(m, chk) -> None:
    inp = synth_inp()
    cells = {c["key"]: c for c in m.cells()}
    ok = True
    for key in ("N2_L1_calibrated", "N2f6_G_v0_pattern"):
        for s in (9000, 9001, 9002):
            ok &= same(m.replicate(inp, cells[key], s), cm.replicate(inp, cells[key], s))
    chk(ok, "без пустых дней replicate = _chain_mc.replicate побитово (3 сида, обе калибровки)")


def g_empty(m, chk) -> None:
    cell = {c["key"]: c for c in m.cells()}["N2_L1_calibrated"]
    gov_mid = synth_inp(drop=((0, 10), (0, 11)))
    chk(raises(cm.replicate, gov_mid, cell, 9000), "без переноса пустой день gov — chain_tests отказывает")
    try:
        r = m.replicate(gov_mid, cell, 9000)
        ok = r["deconv"]["n_rows"] == 267
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"    {type(exc).__name__}: {exc}")
    chk(ok, "пустые дни gov в середине — S_gov перенесён, тест считается (267 строк)")
    chk(not raises(m.check_testable, gov_mid), "пустой день gov в середине — подмножество проверяемо")
    for what, drop in (("пустой день blogger", ((1, 50),)), ("пустой день mass", ((2, 50),)), ("пустой первый день gov", ((0, 0),))):
        chk(raises(m.check_testable, synth_inp(drop=drop)), f"{what} — отказ до прогона")
    ds = {"deconv": np.arange(3.0 * cm.T).reshape(3, cm.T), "ab_gap": np.full((3, cm.T), 0.2)}
    ds["ab_gap"][0, 10], ds["ab_gap"][1, 20], ds["ab_gap"][2, 30], ds["deconv"][2, 30] = 0.0, -3.3e-16, np.nan, np.nan
    try:
        got = m.deconv_defined(ds)
        rest = np.ones((3, cm.T), bool)
        rest[0, 10] = rest[1, 20] = rest[2, 30] = False
        ok = (np.isnan(got[0, 10]) and np.isnan(got[1, 20]) and np.isnan(got[2, 30])
              and np.array_equal(got[rest], ds["deconv"][rest]) and m.carry_gov(got)[0, 10] == got[0, 9])
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"    {type(exc).__name__}: {exc}")
    chk(ok, "a − b ≤ GAP_MIN (0 и −3.3e-16) → период пуст, как в deconvolution_series; S_gov перенесён; остальное без изменений")
    one_gov = synth_inp(single=((0, 10),))
    try:
        ok = all(m.replicate(one_gov, cell, s)["deconv"]["n_rows"] == 267 for s in range(9000, 9020))
    except Exception as exc:  # noqa: BLE001
        ok = False
        print(f"    {type(exc).__name__}: {exc}")
    chk(ok, "один документ в дне gov в середине — 20 сидов считаются (267 строк)")
    chk(not raises(m.check_testable, one_gov), "один документ в дне gov в середине — подмножество проверяемо")
    for what, single in (("один документ в дне blogger", ((1, 50),)), ("один документ в дне mass", ((2, 50),)),
                         ("один документ в первый день gov", ((0, 0),))):
        chk(raises(m.check_testable, synth_inp(single=single)), f"{what} — отказ до прогона")


def g_inputs(m, chk) -> None:
    inp = synth_inp()
    mask = inp["layer"] != 1
    mask[::7] = True
    sub = m.subset_inputs(inp, mask)
    chk(all(np.array_equal(sub[k], inp[k][mask]) for k in ("day", "layer", "p", "keyword_pass")),
        "документные массивы подмножества — по маске")
    chk(sub["mu"] is inp["mu"] and sub["sigma"] is inp["sigma"], "μ и σ — полного набора (метки на 95f6f91)")
    chk(raises(m.subset_inputs, inp, mask[:-1]), "маска другой длины — отказ")


def v5_small() -> tuple[pd.DataFrame, pd.DataFrame]:
    v5 = pd.DataFrame({
        "doc_id": ["g1", "g2", "g3", "b1", "c1", "c2", "c3"],
        "actor_type": ["government", "government", "government", "blogger", "mass", "mass", "mass"],
        "language": ["ru", "kz", "parallel", "mixed", "ru", "kz", "ru"],
        "channel_or_portal": ["@aqorda_resmi", "@tv24kz_rus", "@KZgovernment", "@blog_a", "@blog_a", "@aqorda_resmi", "@blog_a"],
        "source": ["telegram_post"] * 4 + ["telegram_comment"] * 3,
        "text": ["благотворительный марафон", "бюджет", "налоги", "блог", "к1", "к2", "к3"]})
    flags = pd.DataFrame({"doc_id": ["c1", "c2", "c3"], "coordinated": [False, True, False]})
    return v5, flags


def g_masks(m, chk) -> None:
    v5, flags = v5_small()
    ids = np.array(["c3", "g2", "b1", "g1", "c1", "g3", "c2"])
    hosts = {"@blog_a": "blogger", "@aqorda_resmi": "government"}
    got = m.grid_masks(v5, flags, ids, hosts=hosts)
    d = m.grid_docs(v5, flags).set_index("doc_id").loc[ids].reset_index()
    want = sr.subset_masks(d, hosts=hosts)
    chk(set(got) == set(want) and all(np.array_equal(got[k], want[k]) for k in want),
        "маски = sentiment_series.subset_masks на документах в порядке сетки")
    pos = {k: i for i, k in enumerate(ids)}
    chk(not got["gov_three_bodies"][pos["g2"]] and not got["no_charity"][pos["g1"]] and not got["no_coordinated"][pos["c2"]]
        and got["host:blogger"][pos["c3"]] and not got["host:blogger"][pos["c2"]],
        "выравнивание по doc_id: госТВ вне трёх органов, марафон — благотворительность, флаг, хост")
    chk(raises(m.grid_masks, v5, flags, np.array(["g1", "zz"]), hosts=hosts), "doc_id не из v5 — отказ")


def g_sizes(m, chk) -> None:
    keys = [c["key"] for c in m.cells()]
    res = {k: {"config": k.split("_")[0], "series": {"deconv": {"P2": 0.05, "chain": 0.03}}} for k in keys}
    res[keys[0]]["series"]["deconv"]["P2"] = 0.075
    s = m.sizes(res)
    chk(s["holds_size"] and s["P2_max"]["rate"] == 0.075 and s["cells"] == 32, "P2 = 0.075 ровно — держит (≤, допуск 1e-12)")
    res[keys[5]]["series"]["deconv"]["P2"] = 0.076
    res[keys[5]]["series"]["deconv"]["chain"] = 0.08
    s = m.sizes(res)
    chk(not s["holds_size"] and s["P2_failures"] == [{"rate": 0.076, "cell": keys[5]}]
        and s["chain_max"] == {"rate": 0.08, "cell": keys[5]}, "P2 = 0.076 в одной ячейке — не держит; отказ и максимум цепочки")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("без переноса S_gov", "    out[g] = pd.Series(out[g]).ffill().to_numpy()\n", "", g_empty),
    ("CBB в ячейках", '{**c, "boot": False}', '{**c, "boot": True}', g_cells),
    ("маска без выравнивания по doc_id", "    d = d.set_index(\"doc_id\").loc[ids].reset_index()\n", "", g_masks),
    ("порог без допуска", "> SIZE_MAX + 1e-12", ">= SIZE_MAX", g_sizes),
    ("пустой день mass допускается", 'LAYERS_NO_CARRY = ("blogger", "mass")', 'LAYERS_NO_CARRY = ("blogger",)', g_empty),
    ("значение при a − b ≤ GAP_MIN", 'np.where(ds["ab_gap"] > sr.GAP_MIN, ds["deconv"], np.nan)', 'ds["deconv"]', g_empty),
    ("неопределённый день не проверяется", "undefined = (n > 0) & ~(gap[i] > sr.GAP_MIN)", "undefined = n < 0", g_empty),
]


def main() -> None:
    print("сетка подмножеств: 32 нулевые ячейки пути 2 на p каждого подмножества")
    if not MODULE.exists():
        check(False, f"{MODULE.name} существует")
    else:
        for title, g in (("U1 ячейки", g_cells), ("U2 replicate = записанной сетке", g_replicate),
                         ("U3 пустые дни", g_empty), ("U4 входы подмножества", g_inputs), ("U5 маски", g_masks),
                         ("U6 размер", g_sizes)):
            print(f"\n[{title}]")
            g(load_module(MODULE.read_text(encoding="utf-8"), "chain_subset_under_test"), check)
        print("\n[N мутанты модуля]")
        src = MODULE.read_text(encoding="utf-8")
        for name, anchor, repl, group in MUTANTS:
            if src.count(anchor) != 1:
                check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
                continue
            mm = load_module(src.replace(anchor, repl), "chain_subset_mutant")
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


def test_chain_subset_mc() -> None:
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
