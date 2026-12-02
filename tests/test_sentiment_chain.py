# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import test_sentiment_estimate as t  # noqa: E402
import parquet_io as pio  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "sentiment_chain.py"
REF_FILE = PROJECT_ROOT / "tests" / "test_sentiment_estimate.py"
CHAIN_COMMIT = "95f6f91"
REF_FUNCS = ("chain_tests", "lagged", "cov_ols", "maxt_cv", "_gmax", "holm2", "pw_block_length", "cbb_index")
Z_SEED = 20261029      # записано в WAVE2_DECISIONS до первого прогона на реальных рядах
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


def function_source(text: str, name: str) -> str:
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"def {name}("))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(("def ", "class ", "# ===="))), len(lines))
    return "\n".join(lines[start:end]).rstrip()


def chain_series(cell: tuple, shape: str, seed: int, n: int = 12000) -> dict:
    """Ряды deconv и plain сетки цепочки: документы с фиксированным сидом, DGP и настроение - вызовами сетки."""
    rng = np.random.default_rng(20261029)
    day, layer = rng.integers(0, 274, n), rng.integers(0, 3, n)
    p, kp = rng.uniform(0.01, 0.99, n), rng.random(n) < 0.4
    a1, b2, g, f = cell
    w = t.lag_shape(shape)
    tr = t.dgp_chain(seed, 274, a1 * w, f * t.lag_shape("G"), g * w, b2 * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(274, 0.8, np.random.default_rng([seed, 5]))
    q = np.where(kp, p, 0.133 / 0.197 * p)
    ds = t.doc_series_mood(day, layer, p, q, signal, np.array([0.44, -0.07, -0.61]), np.sqrt([0.29, 0.11, 0.34]), mood,
                           np.random.default_rng([seed, 2]), 1.0)
    return {v: t.as_series(ds[v]) for v in ("deconv", "plain")}


def same(a: dict, b: dict) -> list[str]:
    """Ключи, где выходы различаются (побитово; bool - как есть)."""
    bad = sorted(set(a) ^ set(b))
    for k in set(a) & set(b):
        x, y = a[k], b[k]
        if isinstance(x, float) and np.isnan(x) and isinstance(y, float) and np.isnan(y):
            continue
        if type(x) is not type(y) or x != y:
            bad.append(k)
    return bad


def g_reference(m, chk) -> None:
    text = REF_FILE.read_text(encoding="utf-8")
    blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"{CHAIN_COMMIT}:tests/test_sentiment_estimate.py"],
                          capture_output=True, check=True).stdout.decode("utf-8")
    diff = [n for n in REF_FUNCS if function_source(text, n) != function_source(blob, n)]
    chk(not diff, f"эталон = версиям {CHAIN_COMMIT}: {', '.join(REF_FUNCS)} (расходятся: {diff})")
    chk((t.LAG_RANGE, t.ALPHA, t.SERIES_ORDER) == (m.LAG_RANGE, m.ALPHA, m.SERIES_ORDER) == (7, 0.05, ("S_mass", "S_gov", "S_blog")),
        "K = 7, α = 0.05, порядок рядов S_mass, S_gov, S_blog — как в сетке")


CELLS = {"N2_L1": ((0.35, 0, 0.25, 0), "L1", 9000, True), "P_L5": ((0.35, 0.20, 0.25, 0), "L5", 9001, True),
         "M_U": ((0.35, 0.20, 0, 0), "U", 9002, False), "N1f_G": ((0, 0.20, 0.25, 0.30), "G", 9003, False)}


def g_reproduce(m, chk) -> None:
    bad = {}
    for name, (cell, shape, seed, boot) in CELLS.items():
        ser = chain_series(cell, shape, seed)
        Z = np.random.default_rng(seed).standard_normal((5000, 7))
        for v in ("deconv", "plain"):
            B = 199 if (boot and v == "deconv") else 0
            ref = t.chain_tests(ser[v], Z, B=B, boot_rng=np.random.default_rng([seed, 4]))
            got = m.chain_tests(ser[v], Z, B=B, boot_rng=np.random.default_rng([seed, 4]))
            d = same(got, ref)
            if d:
                bad[f"{name}/{v}"] = d
    chk(not bad, f"chain_tests = эталону побитово: 4 ячейки × deconv, plain, CBB в двух (расхождения: {bad})")


def g_helpers(m, chk) -> None:
    rng = np.random.default_rng(7)
    ser = {c: rng.standard_normal(274) for c in t.SERIES_ORDER}
    X, names = m.lagged(ser, 7)
    Xr, nr = t.lagged(ser, 7)
    chk(np.array_equal(X, Xr) and names == nr, "lagged = эталону")
    u = rng.standard_normal(len(X))
    chk(np.array_equal(m.cov_ols(X, u, "HC3"), t.cov_ols(X, u, "HC3")) and raises(m.cov_ols, X, u, "HAC"),
        "HC3 = эталону; другие ковариации в производстве не нужны — отказ")
    V = m.cov_ols(X, u, "HC3")[1:8, 1:8]
    Z = rng.standard_normal((5000, 7))
    chk(m.maxt_cv(V, Z) == t.maxt_cv(V, Z), "maxt_cv = эталону")
    b = rng.standard_normal(X.shape[1]) * 0.1
    Vf = m.cov_ols(X, u, "HC3")
    chk(m._gmax(b, Vf, list(range(8, 15)), Z, 0.05) == t._gmax(b, Vf, list(range(8, 15)), Z, 0.05), "_gmax = эталону")
    cases = [(0.01, 0.04), (0.04, 0.01), (0.03, 0.03), (0.02, 0.06), (0.5, 0.5), (0.025, 0.05)]
    chk(all(m.holm2(*c) == t.holm2(*c) for c in cases) and raises(m.holm2, np.nan, 0.1), "holm2 = эталону, пустое p — отказ")
    x = np.cumsum(rng.standard_normal(274)) * 0.1
    chk(m.pw_block_length(x) == t.pw_block_length(x), "pw_block_length = эталону")
    chk(np.array_equal(m.cbb_index(267, 5, np.random.default_rng(3)), t.cbb_index(267, 5, np.random.default_rng(3))),
        "cbb_index = эталону")


def series_frame(seed: int = 9000) -> pd.DataFrame:
    ser = chain_series(CELLS["N2_L1"][0], "L1", seed)["deconv"]
    idx = pd.period_range("2025-12-01", periods=274, freq="D")
    return pd.DataFrame({"S_gov": ser["S_gov"], "S_blog": ser["S_blog"], "S_mass": ser["S_mass"]}, index=idx)


def g_run_chain(m, chk) -> None:
    chk(m.Z_SEED == Z_SEED and m.N_Z == 5000 and m.B_BOOT == 199, f"сиды и размеры: Z_SEED {Z_SEED}, N_Z 5000, B 199")
    fr = series_frame()
    got = m.run_chain(fr, boot=True, dummies=False)
    ser = {c: fr[c].to_numpy(float) for c in ("S_gov", "S_blog", "S_mass")}
    Z = np.random.default_rng(Z_SEED).standard_normal((5000, 7))
    ref = t.chain_tests(ser, Z, B=199, boot_rng=np.random.default_rng([Z_SEED, 4]))
    chk(not same({k: got[k] for k in ref}, ref), "run_chain = chain_tests эталона с Z из Z_SEED и CBB из [Z_SEED, 4]")
    chk(not same({k: v for k, v in m.run_chain(fr[["S_mass", "S_blog", "S_gov"]], boot=True, dummies=False).items() if k in ref}, ref),
        "порядок колонок рамки не важен")
    no_boot = m.run_chain(fr, boot=False)
    chk("boot_lo" not in no_boot and no_boot["chain"] == got["chain"], "без CBB — те же решения, интервала нет")
    bad = fr.copy()
    bad.iloc[10, 0] = np.nan
    chk(raises(m.run_chain, bad, boot=False) and raises(m.run_chain, fr.drop(columns="S_blog"), boot=False)
        and raises(m.run_chain, fr.iloc[:20], boot=False), "пустое значение, нет колонки, ряд короче регрессоров — отказ")


def g_command(m, chk) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        fr = series_frame()
        for name, frame in (("deconvolution", fr), ("main", series_frame(9010))):
            pio.to_parquet(frame.assign(period=frame.index.astype(str)).reset_index(drop=True), d / f"{name}.parquet")
        out = d / "chain_test.json"
        s = m.run(d, out)
        saved = json.loads(out.read_text(encoding="utf-8"))
        dec = saved["deconvolution"]
        ok = (dec["chain"] == m.run_chain(fr, boot=True)["chain"] and "boot_lo" in dec and "boot_lo" not in saved["main"]
              and saved["seeds"] == {"z": Z_SEED, "boot": [Z_SEED, 4]} and saved["periods"] == ["2025-12-01", "2026-08-31"]
              and dec["n_rows"] == 267 and set(saved["inputs"]) == {"deconvolution", "main"}
              and all(len(v["sha256"]) == 64 for v in saved["inputs"].values()) and s["decision_series"] == "deconvolution")
        chk(ok, "сводка: решения по deconvolution (с CBB), main — для отчёта, сиды, период, 267 строк, SHA-256 входов")
        (d / "main.parquet").unlink()
        chk(raises(m.run, d, d / "x.json"), "нет файла ряда — отказ")
        pio.to_parquet(series_frame().iloc[:200].assign(period=lambda f: f.index.astype(str)).reset_index(drop=True), d / "main.parquet")
        chk(raises(m.run, d, d / "y.json"), "не 274 периода — отказ")


BANK: dict = {}


def fam(p1, p2, d) -> dict:
    return {"p_chain": max(p1, p2), "D_p": d, "P1_p": p1, "P2_p": p2}


def g_outcomes(m, chk) -> None:
    want = {"nothing": (0.5, 0.5, 0.5), "only_P1": (0.001, 0.5, 0.5), "only_P2": (0.5, 0.001, 0.5), "chain": (0.001, 0.002, 0.5),
            "only_D": (0.5, 0.5, 0.001), "only_P1_and_D": (0.001, 0.5, 0.002), "only_P2_and_D": (0.5, 0.001, 0.002), "chain_and_D": (0.001, 0.002, 0.003)}
    chk(all(m.family_decisions(fam(*v))["item7_outcome"] == k for k, v in want.items()), "все восемь исходов")
    chk(set(m.ITEM7_STATEMENT) == set(want), "у каждого исхода формулировка")
    with_d = [k for k in want if k == "only_D" or k.endswith("_and_D")]
    chk(all(m.D_SENTENCE in m.ITEM7_STATEMENT[k] and "over and above blogger sentiment" in m.ITEM7_STATEMENT[k] and "directly" not in m.ITEM7_STATEMENT[k] for k in with_d), "с D: общая фраза, без «directly»")
    chk(all(m.D_SENTENCE not in m.ITEM7_STATEMENT[k] for k in want if k not in with_d), "без D — без неё")
    chk(m.ITEM7_STATEMENT["nothing"] == "The chain was not detected. This is not evidence of absence.", "«Nothing» дословно")
    chk(m.ITEM7_STATEMENT["chain"] == "Evidence consistent with the two-step path at the pre-registered level; this is temporal precedence, not proof of causation.", "«Chain» дословно")
    r = np.random.default_rng(4)
    bad = 0
    for p1, p2, d in r.uniform(0, 0.03, (5000, 3)):
        f = m.family_decisions(fam(p1, p2, d))
        bad += f["holm4_direct"] and not f["item7_outcome"].endswith(("D",))
    chk(bad == 0, "ни один случай с отвергнутым D не идёт без D")


def _small():
    fr = series_frame().iloc[:120]
    ser = {c: fr[c].to_numpy(float) for c in ("S_mass", "S_gov", "S_blog")}
    return ser, np.random.default_rng(6).standard_normal((2000, 7))


def g_details(m, chk) -> None:
    import _chain_amend_mc as am
    import _chain_dummies_mc as cd
    ser, Z = _small()
    E = cd.primary_exog(120)
    got = m.path_details(ser, E)
    g = am.inference(ser, Z, am.bank(113, draws=200), exog=E)
    h = g["HC3"]
    chk(repr((got["C7_P1"], got["C7_P2"])) == repr((g["C7_P1"], g["C7_P2"])), "C7 = сетке побитно")
    chk(repr((got["se_C7_P1"], got["se_C7_P2"])) == repr((h["se_C7_P1"], h["se_C7_P2"])), "SE C7 = сетке побитно")
    chk(got["tost_P1"] == h["tost_P1"] and got["tost_P2"] == h["tost_P2"], "TOST = сетке")
    chk(got["hw90_P1"] == h["hw90_P1"] and got["hw90_P2"] == h["hw90_P2"], "половина 90 % CI = сетке")
    chk(m.SESOI == am.SESOI["P1"] == am.SESOI["P2"] == 0.20, "SESOI 0.20 на обоих путях")
    chk(got["tost_P1"] == bool(abs(got["C7_P1"]) + got["hw90_P1"] < 0.20), "TOST: 90 % CI внутри ±0.20")
    res = m.chain_tests(ser, Z, exog=E)
    chk(abs(got["C7_P1"] - res["C7_P1"]) < 1e-12 and abs(got["C7_P2"] - res["C7_P2"]) < 1e-12, "C7 = chain_tests")
    chk(got["sign_C7_P1"] == int(np.sign(got["C7_P1"])) and got["sign_C7_P2"] == int(np.sign(got["C7_P2"])), "знак C7")
    chk(got["indirect_sign"] == got["sign_C7_P1"] * got["sign_C7_P2"] and got["opposite_signs"] == (got["indirect_sign"] < 0), "косвенный эффект и отметка противоположных знаков")
    s2 = {**ser}
    T = 120
    rng = np.random.default_rng(9)
    s2 = {c: rng.normal(size=T) for c in ser}
    s2["S_blog"] = rng.normal(size=T) * 0.3
    s2["S_blog"][3:] -= 2.0 * s2["S_gov"][:-3]
    d2 = m.path_details(s2, E)
    chk(d2["max_lag_P1"] == 3 and d2["sign_max_lag_P1"] == -1 and d2["sign_C7_P1"] == -1, "заложен лаг 3 со знаком минус: найден")
    s3 = {c: rng.normal(size=T) * 0.2 for c in ser}
    s3["S_gov"] = rng.normal(size=T)
    s3["S_blog"][1:] += 3.0 * s3["S_gov"][:-1]
    s3["S_blog"][2:] -= 1.2 * s3["S_gov"][:-2]
    s3["S_blog"][3:] -= 1.2 * s3["S_gov"][:-3]
    s3["S_blog"][4:] -= 1.2 * s3["S_gov"][:-4]
    s3["S_mass"][1:] += 3.0 * s3["S_blog"][:-1]
    d3 = m.path_details(s3, E)
    chk(d3["max_lag_P1"] == 1 and d3["sign_max_lag_P1"] == 1 and d3["sign_C7_P1"] == -1 and d3["sign_conflict_P1"], "знак на лаге максимума ≠ знаку C7: отмечено")
    chk(d3["indirect_sign"] == d3["sign_C7_P1"] * d3["sign_C7_P2"] and d3["sign_max_lag_P1"] * d3["sign_max_lag_P2"] != d3["indirect_sign"], "косвенный эффект — по C7, не по лагу")
    ok = m.path_details(ser, E)
    chk(ok["tost_reading"] == m.TOST_READING and "observed S scale" in m.TOST_READING and "false-pass" in m.TOST_READING, "чтение TOST: шкала наблюдаемого S и ложный проход рядом")


def g_placebo(m, chk) -> None:
    import _chain_dummies_mc as cd
    import _placebo_mc as pm
    ser, Z = _small()
    E = cd.primary_exog(120)
    got = m.lead_tests(ser, Z, E)
    ref = pm.lead_tests(ser, Z, E)
    chk(repr(sorted(got.items())) == repr(sorted(ref.items())), "опережения = функции калибровки побитно")
    fr = series_frame()
    run = m.run_chain(fr, boot=False)
    chk({"lead_P1", "lead_P2", "lead_D", "lead_P1_p", "downgraded", "reverse"} <= set(run), "run_chain отдаёт плацебо и понижение")
    base = {"holm4_P1": True, "holm4_P2": True, "holm4_chain": True, "holm4_direct": True, "lead_P1": False, "lead_P2": False, "lead_D": False}
    chk(m.downgraded(base) == [], "нулевое плацебо: ничего не понижает и не повышает")
    chk(m.downgraded({**base, "lead_P1": True}) == ["P1", "chain"], "опережение положительного пути понижает путь и цепочку")
    chk(m.downgraded({**base, "lead_D": True}) == ["D"], "опережение D понижает утверждение D, цепочку нет")
    chk(m.downgraded({**base, "holm4_P1": False, "holm4_chain": False, "lead_P1": True}) == [], "опережение на отрицательном пути ничего не понижает")
    chk(m.DOWNGRADE == "association not separable from common shocks", "формулировка понижения дословно")
    rev = m.reverse_directions(ser, Z, E)
    chk(set(rev) == {"blog_to_gov", "mass_to_blog"} and all({"maxt", "p"} <= set(v) for v in rev.values()) and all("reject" not in v for v in rev.values()), "обратные направления: только описательно, без решения")


def g_disagree(m, chk) -> None:
    prim = {"item7_outcome": "chain", "C7_P1": 0.3, "C7_P2": 0.2}
    good = {"defined": True, "series": "deconvolution", "item7_outcome": "chain", "C7_P1": 0.1, "C7_P2": 0.4}
    vs = {f"deconvolution:{k}": good for k in ("ru_only", "no_coordinated", "no_charity", "host:blogger", "host:news")}
    chk(m.SIZE_CONTROLLED == ("deconvolution:ru_only", "deconvolution:no_coordinated", "deconvolution:no_charity", "deconvolution:host:blogger", "deconvolution:host:news",
                              "deconvolution:floor", "deconvolution:equal_weights", "deconvolution:channel_fe"), "записанные восемь вариантов")
    vs = {k: good for k in m.SIZE_CONTROLLED}
    r = m.variants_disagree(prim, vs)
    chk(not r["fragile"] and r["disagreeing"] == [] and r["checked"] == 8, "все согласны")
    r = m.variants_disagree(prim, {**vs, "deconvolution:ru_only": {**good, "item7_outcome": "only_P1"}})
    chk(r["fragile"] and r["disagreeing"] == [{"variant": "deconvolution:ru_only", "why": ["item 7 outcome only_P1"]}], "другой исход: хрупко, вариант назван")
    r = m.variants_disagree(prim, {**vs, "deconvolution:host:news": {**good, "C7_P2": -0.1}})
    chk(r["fragile"] and r["disagreeing"][0]["why"] == ["sign of C7_P2"], "другой знак C7: хрупко")
    other = {**vs, "hard_threshold": {**good, "item7_outcome": "nothing"}, "deconvolution:gov_three_bodies": {**good, "item7_outcome": "nothing"}}
    chk(not m.variants_disagree(prim, other)["fragile"], "hard_threshold и вариант без контроля размера не считаются")
    r = m.variants_disagree(prim, {**vs, "deconvolution:no_charity": {"defined": False, "reason": "x"}})
    chk(not r["fragile"] and r["undefined"] == ["deconvolution:no_charity"] and r["checked"] == 7, "неопределённый вариант назван, не считается")
    r = m.variants_disagree(prim, {})
    chk(not r["fragile"] and r["missing"] == list(m.SIZE_CONTROLLED), "нет варианта — назван")


def g_signs(m, chk) -> None:
    base = {"sign_C7_P1": 1, "sign_C7_P2": -1, "sign_max_lag_P1": 1, "sign_max_lag_P2": -1, "max_lag_P1": 2, "max_lag_P2": 1,
            "sign_conflict_P1": False, "sign_conflict_P2": False, "indirect_sign": -1, "opposite_signs": True}
    st = m.sign_statement("chain", base)
    chk(st == m.OPPOSITE_SIGNS.format(first="positive", second="negative", indirect="negative"), "противоположные знаки: утверждённая фраза")
    chk("Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps" in m.OPPOSITE_SIGNS, "фраза дословно")
    chk(m.sign_statement("chain_and_D", base) == st, "и при D")
    same = {**base, "sign_C7_P2": 1, "sign_max_lag_P2": 1, "indirect_sign": 1, "opposite_signs": False}
    chk(m.sign_statement("chain", same) is None, "знаки совпадают: ничего не добавляется")
    conf = {**base, "sign_max_lag_P1": -1, "sign_conflict_P1": True}
    t = m.sign_statement("chain", conf)
    chk(t is not None and "indirect" not in t.lower().replace("no sign of the indirect association is stated", "") and "first step: C7 positive, at lag 2 negative" in t and "second step: C7 negative, at lag 1 negative" in t,
        "знак на лаге ≠ знаку C7: оба знака каждого пути, косвенный не назван")
    chk(m.sign_statement("chain", {**same, "sign_max_lag_P2": -1, "sign_conflict_P2": True}) is not None, "конфликт на втором пути — тоже")
    chk(m.sign_statement("only_P1", base) is None, "не цепочка — знаки только в полях")


def g_offtopic(m, chk) -> None:
    fr = series_frame()
    off = series_frame(9020)
    got = m.offtopic_test(off, {"holm4_P1": True, "holm4_P2": False})
    ref = m.run_chain(off, boot=False)
    chk(got["defined"] and got["P1"] == ref["P1"] and got["P2"] == ref["P2"] and got["P1_p"] == ref["P1_p"] and got["P2_p"] == ref["P2_p"], "тот же тест путей: max |t|, лаги 1–7, дамми, тот же уровень")
    f = lambda **k: m.offtopic_adds({"holm4_P1": True, "holm4_P2": True, **k}, {"P1": True, "P2": False, **{x: v for x, v in k.items() if x in ("P1", "P2")}})  # noqa: E731
    chk(m.offtopic_adds({"holm4_P1": True, "holm4_P2": True}, {"P1": True, "P2": False}) == ["P1"], "отвержение на пути с положительным основным: добавка")
    chk(m.offtopic_adds({"holm4_P1": False, "holm4_P2": True}, {"P1": True, "P2": False}) == [], "на отрицательном пути — ничего")
    chk(m.offtopic_adds({"holm4_P1": True, "holm4_P2": True}, {"P1": False, "P2": False}) == [], "нулевой off-topic ничего не меняет")
    chk(m.OFFTOPIC_APPLIED == ("P1",) and m.offtopic_adds({"holm4_P1": True, "holm4_P2": True}, {"P1": False, "P2": True}) == [],
        "P2: правило (a) не выполнено (54b8554) — отвержение off-topic на P2 не понижает")
    both = {"defined": True, "P1": True, "P2": True, "P1_p": 0.01, "P2_p": 0.02}
    fam = {"holm4_P1": True, "holm4_P2": True, "holm4_chain": True}
    rr = m.offtopic_result(both, fam)
    chk(rr["adds"] == ["P1"] and rr["downgraded"] == ["P1", "chain"] and rr["descriptive"]["P2"] == {"rejected": True, "p": 0.02, "applied": False},
        "P1 и цепочка понижены; P2 — описательно, с p")
    chk(m.offtopic_result({**both, "P1": False}, fam)["downgraded"] == [] and m.offtopic_result(both, {**fam, "holm4_chain": False, "holm4_P2": False})["downgraded"] == ["P1"],
        "без отвержения P1 — ничего; без обнаруженной цепочки — только P1")
    chk(not m.offtopic_test(None, {})["defined"], "нет ряда off-topic — не определён, причина")
    hole = off.copy()
    hole.iloc[5, hole.columns.get_loc("S_mass")] = np.nan
    r = m.offtopic_test(hole, {"holm4_P1": True, "holm4_P2": True})
    chk(not r["defined"] and "пустыми" in r["reason"], "пустой день S_mass в ряду off-topic — не определён, причина, без падения")
    chk(m.OFFTOPIC_STATUS.startswith("applied on P1") and "54b8554" in m.OFFTOPIC_STATUS, "статус: правило по калибровке (54b8554)")
    chk(got["status"] == m.OFFTOPIC_STATUS and set(got) >= {"adds", "downgraded", "descriptive"}, "результат теста несёт решение по правилу")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name, frame in (("deconvolution", fr), ("main", series_frame(9010)), ("off_topic", off)):
            pio.to_parquet(frame.assign(period=frame.index.astype(str)).reset_index(drop=True), d / f"{name}.parquet")
        s = m.run(d, d / "c.json")
        chk(s["offtopic"]["defined"] and s["offtopic"]["P1_p"] == got["P1_p"], "сводка: off-topic с файла ряда")
        want = sorted(set(s["deconvolution"]["downgraded"]) | set(s["offtopic"]["downgraded"]))
        chk(s["downgraded_placebo_or_offtopic"] == want, "сводка: понижено плацебо или off-topic (P1) — объединение")
        real = m.offtopic_test
        m.offtopic_test = lambda frame, fam: {**real(frame, fam), "downgraded": ["P1", "chain"]}
        try:
            s2 = m.run(d, d / "c2.json")
        finally:
            m.offtopic_test = real
        chk({"P1", "chain"} <= set(s2["downgraded_placebo_or_offtopic"]) and set(s2["deconvolution"]["downgraded"]) <= set(s2["downgraded_placebo_or_offtopic"]),
            "сводка: понижение off-topic входит в объединение (подменённый тест)")


def g_bg(m, chk) -> None:
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey
    import _chain_dummies_mc as cd
    ser, _ = _small()
    E = cd.primary_exog(120)
    got = m.breusch_godfrey(ser, E)
    X, _ = m.lagged(ser, 7)
    X = np.column_stack([X, E[7:]])
    for path, y in (("P1", ser["S_blog"][7:]), ("P2", ser["S_mass"][7:])):
        fit = sm.OLS(y, X).fit()
        ref = [acorr_breusch_godfrey(fit, nlags=k)[:2] for k in range(1, 8)]
        chk([r["order"] for r in got[path]] == list(range(1, 8)) and all(abs(r["lm"] - a) < 1e-9 and abs(r["p"] - b) < 1e-9 for r, (a, b) in zip(got[path], ref)), f"{path}: LM и p порядков 1–7 = statsmodels")
    rng = np.random.default_rng(12)
    T = 240
    e = np.zeros(T)
    for i in range(1, T):
        e[i] = 0.8 * e[i - 1] + rng.normal()
    ar = {"S_gov": rng.normal(size=T), "S_mass": rng.normal(size=T), "S_blog": np.zeros(T)}
    ar["S_blog"] = e + np.r_[np.zeros(30), np.cumsum(rng.normal(size=T - 30)) * 0]
    bg = m.breusch_godfrey(ar, None)
    chk(bg["P1"][0]["p"] > 0 and bg["note"] == m.BG_NOTE and "no switching rule" in m.BG_NOTE, "описательно, без правила переключения")
    white = m.breusch_godfrey({c: rng.normal(size=T) for c in ar}, None)
    chk(white["P1"][0]["p"] > 0.01, "белый шум: порядок 1 не отвергается")


def g_family(m, chk) -> None:
    ps = {"chain": 0.01, "D": 0.02, "P1": 0.005, "P2": 0.01}
    chk(all(m.holm(ps).values()), "все четыре: .005 ≤ α/4, .01 ≤ α/3, .01 ≤ α/2, .02 ≤ α")
    chk(m.holm({"chain": 0.03, "D": 0.001, "P1": 0.03, "P2": 0.01}) == {"chain": False, "D": True, "P1": False, "P2": True},
        "шаг вниз: .001 ≤ α/4, .01 ≤ α/3, .03 > α/2 — стоп, дальше не отвергается, хотя .03 ≤ α")
    chk(not any(m.holm({"chain": 0.04, "D": 0.04, "P1": 0.04, "P2": 0.02}).values()), "первое не прошло — не отвергнуто ничего, хотя .04 ≤ α")
    chk(not any(m.holm({"chain": 0.02, "D": 0.5, "P1": 0.02, "P2": 0.02}).values())
        and m.holm2(0.02, 0.5) == (True, False), "контроль: .02 проходит holm2 (α/2), но не семью из четырёх (α/4)")
    chk(m.holm({"chain": 0.0125, "D": 0.9, "P1": 0.0125, "P2": 0.0125}) == {"chain": True, "D": False, "P1": True, "P2": True},
        "граница: p = α/4 отвергается, как ≤ в holm2")
    order = m.holm({"P2": 0.03, "D": 0.03, "chain": 0.03, "P1": 0.03}) == m.holm({"chain": 0.03, "P1": 0.03, "P2": 0.03, "D": 0.03})
    chk(order, "равные p: порядок ключей не важен")
    chk(m.FAMILY == ("chain", "D", "P1", "P2"), "семья: цепочка, D, P1, P2")
    chk(raises(m.holm, {"a": np.nan}) and raises(m.holm, {"a": 1.2}) and raises(m.holm, {}), "пустое p, p вне [0, 1], пустая семья — отказ")
    res = {"p_chain": 0.01, "D_p": 0.5, "P1_p": 0.001}
    chk(raises(m.family_decisions, res), "нет p одного члена — отказ")
    rng = np.random.default_rng(20261101)
    small = rng.uniform(0, 0.08, (60000, 3))
    grid = np.array([0.0, 0.0125, 0.05 / 3, 0.025, 0.05, 0.06])
    edge = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    lenient, implied, n_strict = 0, 0, 0
    for p1, p2, d in np.vstack([small, rng.uniform(0, 1, (20000, 3)), edge]):
        pc = max(p1, p2)
        f = m.family_decisions({"p_chain": pc, "D_p": d, "P1_p": p1, "P2_p": p2})
        h_chain, h_d = m.holm2(pc, d)
        lenient += (f["holm4_chain"] and not h_chain) + (f["holm4_direct"] and not h_d)
        n_strict += (h_chain and not f["holm4_chain"])
        implied += f["holm4_chain"] != (f["holm4_P1"] and f["holm4_P2"])
    chk(lenient == 0, "семья из четырёх никогда не мягче holm2 на тех же p (цепочка и D)")
    chk(n_strict > 0, f"и строже хотя бы иногда, иначе сравнение пусто ({n_strict})")
    chk(implied == 0, "цепочка отвергнута ⇔ отвергнуты оба пути, на тех же p")
    cases = {"chain": (0.001, 0.002, 0.5), "only_P1": (0.001, 0.5, 0.5), "only_P2": (0.5, 0.001, 0.5), "nothing": (0.02, 0.02, 0.5)}
    chk(all(m.family_decisions({"p_chain": max(a, b), "D_p": d, "P1_p": a, "P2_p": b})["item7_outcome"] == o for o, (a, b, d) in cases.items()),
        "исходы п. 7: chain, only_P1, only_P2, nothing; пути по .02 без семьи отвергались бы, в семье — nothing")


def g_family_run(m, chk) -> None:
    fr = series_frame()
    keys = {"holm4_chain", "holm4_direct", "holm4_P1", "holm4_P2", "item7_outcome"}
    got = m.run_chain(fr, boot=False)
    chk(keys <= set(got), "run_chain отдаёт четыре решения и исход п. 7")
    want = m.family_decisions(got)
    chk(all(got[k] == want[k] for k in keys), "они посчитаны из p этого же прогона")
    chk(got["holm_chain"] in (True, False) and got["holm_direct"] in (True, False), "решения holm2 остаются: сравнение с сеткой")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name, frame in (("deconvolution", fr), ("main", series_frame(9010))):
            pio.to_parquet(frame.assign(period=frame.index.astype(str)).reset_index(drop=True), d / f"{name}.parquet")
        s = m.run(d, d / "c.json")
        chk(all(keys <= set(r) for r in (s["deconvolution"], s["main"], s["without_dummies"]["deconvolution"])), "сводка: семья в ряду решений, в отчёте и в варианте без дамми")
        chk("Holm over {chain, D, P1, P2}" in s["decision_rule"] and "do not decide" in s["decision_rule"], "сводка называет правило: holm2 не решает")


def g_scale(m, chk) -> None:
    fr = series_frame()
    ser = {c: fr[c].to_numpy(float) for c in m.SERIES_ORDER}
    Z = np.random.default_rng(Z_SEED).standard_normal((5000, 7))
    E = m.calendar_exog(fr.index)
    base = m.chain_tests(ser, Z, exog=E)
    worst = 0.0
    for c, f in (("S_gov", 1 / 0.172), ("S_blog", 1 / 0.177), ("S_mass", 1.957)):
        got = m.chain_tests({**ser, c: ser[c] * f}, Z, exog=E)
        worst = max(worst, *(abs(got[f"{k}_maxt"] / base[f"{k}_maxt"] - 1) for k in ("P1", "P2", "D")))
        chk(all(got[f"{k}_p"] == base[f"{k}_p"] for k in ("P1", "P2", "D")), f"{c} × {f:.3f}: p путей те же")
    chk(worst < 1e-10, f"t путей не меняются (наибольшее относительное отличие {worst:.1e})")
    scaled = m.chain_tests({**ser, "S_blog": ser["S_blog"] * 2}, Z, exog=E)
    chk(abs(scaled["C7_P1"] / base["C7_P1"] - 2) < 1e-10 and abs(scaled["C7_P2"] / base["C7_P2"] - 0.5) < 1e-10, "контроль: C7 зависит от масштаба (×2 и ×½)")
    noisy = m.chain_tests({**ser, "S_blog": ser["S_blog"] + np.random.default_rng(1).normal(0, ser["S_blog"].std(), len(fr))}, Z, exog=E)
    chk(abs(noisy["P2_maxt"] / base["P2_maxt"] - 1) > 1e-3, "контроль: шум в ряду t меняет")


def g_calendar(m, chk) -> None:
    import _chain_amend_mc as am
    days = pd.period_range("2025-12-01", periods=274, freq="D").astype(str).tolist()
    chk(np.array_equal(m.calendar_exog(days), am.weekday_dummies(274)), "окно 2025-12-01…2026-08-31: дамми = weekday_dummies сетки")
    sep = pd.period_range("2026-09-01", periods=122, freq="D").astype(str).tolist()
    e = m.calendar_exog(sep)
    chk(e.shape == (122, 6) and e[0].tolist() == [0, 1, 0, 0, 0, 0] and e[5].sum() == 0 and not np.array_equal(e, am.weekday_dummies(122)),
        "дамми по дате: 2026-09-01 — вторник, воскресенье — база, позиция в окне не важна")
    pool = pd.period_range("2025-12-01", periods=396, freq="D").astype(str).tolist()
    e = m.calendar_exog(pool)
    chk(e.shape == (396, 7) and np.array_equal(e[:, :6], am.weekday_dummies(396)) and np.array_equal(e[:, 6:], am.step_dummy(396)),
        "объединённое окно T = 396: дамми и ступень с 2026-09-01 = сетке")
    fr = series_frame()
    ser = {c: fr[c].to_numpy(float) for c in ("S_gov", "S_blog", "S_mass")}
    Z = np.random.default_rng(Z_SEED).standard_normal((5000, 7))
    exog = am.weekday_dummies(274)
    got = m.chain_tests(ser, Z, exog=exog)
    bk = BANK.setdefault(267, am.bank(267))
    ref = am.inference(ser, Z, bk, exog=exog)
    h = ref["HC3"]
    keys = ((got["P1_p"], h["P1_p"]), (got["P2_p"], h["P2_p"]), (got["D_p"], h["D_p"]), (got["C7_P1"], ref["C7_P1"]), (got["C7_P2"], ref["C7_P2"]))
    chk(ref["n_regressors"] == 28 and got["n_rows"] == 267 and all(abs(a - b) < 1e-12 for a, b in keys)
        and (got["P1"], got["P2"], got["D"], got["chain"]) == (h["P1"], h["P2"], h["D"], h["chain"]),
        f"с дамми: P1, P2, D, C7 = inference сетки, 28 регрессоров, 267 строк {keys[:2]}")
    Xn, nn = m.lagged(ser, 7, ("S_gov", "S_blog"))
    Xn = np.column_stack([Xn, exog[7:]])
    y1 = ser["S_blog"][7:]
    bn = np.linalg.lstsq(Xn, y1, rcond=None)[0]
    ref_nc = m._gmax(bn, m.cov_ols(Xn, y1 - Xn @ bn, "HC3"), [nn.index(f"S_gov_L{j}") for j in range(1, 8)], Z, 0.05)[1]
    chk(abs(got["P1nc_p"] - ref_nc) < 1e-12, "P1nc: те же дамми в уравнении без лагов S_mass")
    stepx = (np.arange(274) >= 150).astype(float)[:, None]  # сдвиг на K = 7 дамми дня недели не меняет, ступень - меняет
    g2, r2 = m.chain_tests(ser, Z, exog=stepx), am.inference(ser, Z, bk, exog=stepx)
    chk(abs(g2["C7_P1"] - r2["C7_P1"]) < 1e-12 and abs(g2["P2_p"] - r2["HC3"]["P2_p"]) < 1e-12, "непериодический столбец: строки exog с t = K, как в сетке")
    plain = m.chain_tests(ser, Z)
    chk(got["C7_P1"] != plain["C7_P1"], "дамми меняют оценку (контроль)")
    chk(raises(m.chain_tests, ser, Z, exog=exog[:100]) and raises(m.chain_tests, ser, Z, exog=np.full_like(exog, np.nan)),
        "exog другой длины или с NaN — отказ")
    rc = m.run_chain(fr, boot=False)
    want = m.chain_tests(ser, Z, exog=exog)
    chk(rc["n_regressors"] == 28 and not same({k: rc[k] for k in want}, want), "run_chain по умолчанию: основной тест с дамми по дате рамки")
    chk(m.run_chain(fr, boot=False, dummies=False)["n_regressors"] == 22, "dummies=False: 22 регрессора")
    bare = fr.reset_index(drop=True)
    chk(raises(m.run_chain, bare, boot=False) and not raises(m.run_chain, bare, boot=False, dummies=False), "дат нет — отказ, дамми неоткуда взять")
    col = bare.assign(period=fr.index.astype(str))
    chk(m.run_chain(col, boot=False)["C7_P1"] == rc["C7_P1"], "даты из колонки period = даты из индекса")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for name, frame in (("deconvolution", fr), ("main", series_frame(9010))):
            pio.to_parquet(frame.assign(period=frame.index.astype(str)).reset_index(drop=True), d / f"{name}.parquet")
        s = m.run(d, d / "chain_test.json")
        chk(s["deconvolution"]["n_regressors"] == 28 and s["main"]["n_regressors"] == 28
            and s["without_dummies"]["deconvolution"]["n_regressors"] == 22 and "boot_lo" in s["without_dummies"]["deconvolution"]
            and s["sanity"]["regressors"] == 28, "сводка: основной с дамми, без дамми — вариант, 28 в проверке")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("IUT заменён на «любой путь»", 'out["chain"] = out["P1"] and out["P2"]', 'out["chain"] = out["P1"] or out["P2"]', g_reproduce),
    ("HC3 без поправки на рычаг", "Ut = (Y - X @ Bc) / (1 - h)[:, None]", "Ut = (Y - X @ Bc)", g_reproduce),
    ("Holm без поправки", "if p_lo <= alpha / 2:", "if p_lo <= alpha:", g_helpers),
    ("длина блока по одному ряду", "for c in SERIES_ORDER))))", 'for c in ("S_mass",)))))', g_reproduce),
    ("другой сид Z", "Z_SEED = 20261029", "Z_SEED = 20261030", g_run_chain),
    ("решение по main", 'DECISION = "deconvolution"', 'DECISION = "main"', g_command),
    ("дамми по позиции в окне", "wd = days.dayofweek", "wd = np.arange(len(days)) % 7", g_calendar),
    ("база — понедельник", "for i in range(6)]", "for i in range(1, 7)]", g_calendar),
    ("ступень со следующего дня", "after = days >= step", "after = days > step", g_calendar),
    ("основной тест без дамми", "boot: bool, dummies: bool = True", "boot: bool, dummies: bool = False", g_calendar),
    ("дамми в строках, а не с t = K", 'X = np.column_stack([X, E[K:]])\n    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])\n    if not (', 'X = np.column_stack([X, E[:n]])\n    Y = np.column_stack([np.asarray(series["S_blog"][K:], dtype=float), np.asarray(series["S_mass"][K:], dtype=float)])\n    if not (', g_calendar),
    ("P1nc без дамми", "    Xn = np.column_stack([Xn, E[K:]])\n", "", g_calendar),
    ("семья из трёх", "alpha / (m - i)", "alpha / max(m - 1 - i, 1)", g_family),
    ("Holm без шага вниз: нет остановки", "            break\n", "            continue\n", g_family),
    ("без поправки: каждый против α", "if p > alpha / (m - i):", "if p > alpha:", g_family),
    ("P2 вне семьи", ', "P2": res["P2_p"]}', '}', g_family),
    ("цепочка по меньшему p", '{"chain": res["p_chain"]', '{"chain": min(res["P1_p"], res["P2_p"])', g_family),
    ("исход по решению без семьи", 'else "only_P1" if rej["P1"]', 'else "only_P1" if res["P1_p"] <= alpha', g_family),
    ("run_chain без семьи", "**family_decisions(res), ", "", g_family_run),
    ("сводка без правила", '"decision_rule": DECISION_RULE, ', '', g_family_run),
    ("с D исход nothing", 'return "only_D" if rej["D"] else "nothing"', 'return "nothing"', g_outcomes),
    ("D не добавляется к пути", 'name + "_and_D" if rej["D"] else name', 'name', g_outcomes),
    ("TOST при 95 %", "TOST_Z = float(stats.norm.ppf(0.95))", "TOST_Z = float(stats.norm.ppf(0.975))", g_details),
    ("SESOI 0.35", "SESOI = 0.20", "SESOI = 0.35", g_details),
    ("SE C7 без рычага", "Ut = U / (1 - h)[:, None]", "Ut = U", g_details),
    ("косвенный по лагу, а не по C7", 'indirect = out["sign_C7_P1"] * out["sign_C7_P2"]', 'indirect = out["sign_max_lag_P1"] * out["sign_max_lag_P2"]', g_details),
    ("опережение на один раньше", "np.asarray(series[lead])[K + j:T - K + j]", "np.asarray(series[lead])[K + j - 1:T - K + j - 1]", g_placebo),
    ("плацебо D вне прогона", '("D", "S_mass", "S_gov"))', ')', g_placebo),
    ("понижение цепочки только от P2", 'if res["holm4_chain"] and (res["lead_P1"] or res["lead_P2"]):', 'if res["holm4_chain"] and res["lead_P2"]:', g_placebo),
    ("понижение на отрицательном пути", 'if res["holm4_" + path] and res["lead_" + path]:', 'if res["lead_" + path]:', g_placebo),
    ("вариант без контроля размера считается", "for name in SIZE_CONTROLLED:", "for name in variants:", g_disagree),
    ("знак C7 не считается", 'if np.sign(rec[w]) != np.sign(primary[w]):', 'if False:', g_disagree),
    ("конфликт знаков не проверяется", 'if det["sign_conflict_P1"] or det["sign_conflict_P2"]:', 'if False:', g_signs),
    ("противоположные без проверки цепочки", 'if outcome not in ("chain", "chain_and_D"):', 'if False:', g_signs),
    ("off-topic без дамми", "res = chain_tests(series, Z, exog=calendar_exog(frame_periods(frame)))", "res = chain_tests(series, Z)", g_offtopic),
    ("off-topic добавка на отрицательном пути", 'if fam["holm4_" + path] and off[path]]', 'if off[path]]', g_offtopic),
    ("off-topic понижает и P2", 'OFFTOPIC_APPLIED = ("P1",)', 'OFFTOPIC_APPLIED = ("P1", "P2")', g_offtopic),
    ("off-topic без понижения цепочки", '(["chain"] if adds and fam.get("holm4_chain") else [])', '[]', g_offtopic),
    ("сводка без off-topic в понижениях", 'set(res[DECISION]["downgraded"]) | set(summary["offtopic"].get("downgraded", []))', 'set(res[DECISION]["downgraded"])', g_offtopic),
    ("BG одного порядка", "for k in range(1, LAG_RANGE + 1)", "for k in range(1, 2)", g_bg),
    ("остаток без HC3-масштаба: ошибка не масштабируется", "Vb, Vm, Cbm = sandwich(0, 0), sandwich(1, 1), sandwich(0, 1)", "Vb, Vm, Cbm = sandwich(0, 0) + 1e-5 * np.eye(k), sandwich(1, 1) + 1e-5 * np.eye(k), sandwich(0, 1)", g_scale),
]


def main() -> None:
    print("sentiment_chain: тест цепочки в производстве = функция сетки")
    for title, g in (("K1 эталон", g_reference), ("K2 воспроизведение", g_reproduce), ("K3 помощники", g_helpers),
                     ("K4 run_chain", g_run_chain), ("K5 команда", g_command), ("K6 дамми и ступень", g_calendar),
                     ("K7 семья Holm", g_family), ("K8 семья в прогоне", g_family_run), ("K9 масштаб", g_scale),
                     ("K10 исходы", g_outcomes), ("K11 TOST и знаки", g_details), ("K12 плацебо", g_placebo), ("K13 варианты", g_disagree),
                     ("K14 знаки в формулировке", g_signs), ("K15 off-topic", g_offtopic), ("K16 Бройш–Годфри", g_bg)):
        print(f"\n[{title}]")
        g(load_module(MODULE.read_text(encoding="utf-8"), "sentiment_chain_under_test"), check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "sentiment_chain_mutant")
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
def test_sentiment_chain() -> None:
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
