# -*- coding: utf-8 -*-
from __future__ import annotations

import itertools
import json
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

import parquet_io as pio  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_estimate as se  # noqa: E402
import test_sentiment_chain as tsc  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "exploratory_leadlag.py"
EVENT_LIST = PROJECT_ROOT / "docs" / "EVENT_LIST_2026-11-02.json"
FAILURES: list[str] = []
SINK: list[bool] | None = None
EXPECTED = {"gov_to_blog": ("S_blog", "S_gov"), "gov_to_mass": ("S_mass", "S_gov"), "blog_to_mass": ("S_mass", "S_blog"),
            "blog_to_gov": ("S_gov", "S_blog"), "mass_to_blog": ("S_blog", "S_mass"), "mass_to_gov": ("S_gov", "S_mass")}


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def raises(fn, *a, exc=(SystemExit, ValueError), **kw) -> bool:
    try:
        fn(*a, **kw)
    except exc:
        return True
    return False


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("exploratory_leadlag_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _inputs(seed: int = 9000):
    fr = tsc.series_frame(seed)
    series = {c: fr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, sc.LAG_RANGE))
    return series, Z, sc.calendar_exog(sc.frame_periods(fr)), fr.index


def _ref_direction(series, y, x, Z, E, K=7, K_test=7):
    X, names = sc.lagged(series, K)
    X = np.column_stack([X, E[K:]])
    yv = series[y][K:]
    b = np.linalg.lstsq(X, yv, rcond=None)[0]
    _, p, tm = sc._gmax(b, sc.cov_ols(X, yv - X @ b, "HC3"), [names.index(f"{x}_L{j}") for j in range(1, K_test + 1)], Z, 0.05)
    return float(tm), float(p)


def x1_directions(a) -> None:
    series, Z, E, _ = _inputs()
    check([(n, y, x) for n, y, x in a.DIRECTIONS] == [(n, *EXPECTED[n]) for n in EXPECTED], "шесть направлений: уравнение и блок по таблице записи")
    ok = all(a.direction_test(series, *EXPECTED[n], Z, E) == _ref_direction(series, *EXPECTED[n], Z, E) for n in EXPECTED)
    check(ok, "каждое направление = регрессия Y на лагах трёх рядов и дамми, max |t| по лагам X")
    rv = sc.reverse_directions(series, Z, E)
    check(all(a.direction_test(series, *EXPECTED[n], Z, E) == (rv[n]["maxt"], rv[n]["p"]) for n in ("blog_to_gov", "mass_to_blog")),
          "blog→gov и mass→blog = reverse_directions основного точно")
    ct = sc.chain_tests(series, Z, exog=E)
    tm, p = a.direction_test(series, "S_blog", "S_gov", Z, E)
    check(abs(tm - ct["P1_maxt"]) < 1e-8, "gov→blog совпадает с P1 до округления (другой путь МНК)")


def x2_placebo(a) -> None:
    series, Z, E, _ = _inputs()
    lt = sc.lead_tests(series, Z, E)
    ok = all(a.placebo_test(series, *EXPECTED[n], Z, E) == (lt[f"lead_{k}_maxt"], lt[f"lead_{k}_p"])
             for n, k in (("gov_to_blog", "P1"), ("blog_to_mass", "P2"), ("gov_to_mass", "D")))
    check(ok, "плацебо P1, P2, D = lead_tests точно")
    X, y, names = sc.lead_design(series, "S_gov", "S_mass", E, 7)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    _, p, tm = sc._gmax(b, sc.cov_ols(X, y - X @ b, "HC3"), [names.index(f"lead_S_mass_{j}") for j in range(1, 8)], Z, 0.05)
    check(a.placebo_test(series, "S_gov", "S_mass", Z, E) == (float(tm), float(p)), "плацебо mass→gov: опережения S_mass в уравнении S_gov")


def x3_holm(a) -> None:
    h = a.holm_adjusted({"a": 0.01, "b": 0.04, "c": 0.03})
    check(all(abs(h[k] - v) < 1e-12 for k, v in {"a": 0.03, "c": 0.06, "b": 0.06}.items()), "Holm: 0.01·3, 0.03·2, max(0.04·1, 0.06)")
    h = a.holm_adjusted({"a": 0.5, "b": 0.6})
    check(h == {"a": 1.0, "b": 1.0}, "Holm: не больше 1, накопленный максимум")
    h = a.holm_adjusted({k: v for k, v in zip("abcdef", (0.001, 0.002, 0.2, 0.3, 0.004, 0.9))})
    check(abs(h["a"] - 0.006) < 1e-12 and abs(h["b"] - 0.01) < 1e-12 and abs(h["e"] - 0.016) < 1e-12 and abs(h["f"] - 0.9) < 1e-12,
          "Holm над шестью: 0.006, 0.010, 0.016 … 0.9")


def x4_labels(a) -> None:
    names = [n for n, _, _ in a.DIRECTIONS]
    p = dict(zip(names, (0.001, 0.001, 0.03, 0.2, 0.5, 0.6)))
    pp = dict(zip(names, (0.2, 0.01, 0.01, 0.01, 0.5, 0.04)))
    rows = {r["direction"]: r for r in a.block_table({n: (3.0, p[n]) for n in names}, {n: (2.0, pp[n]) for n in names})}
    check(rows["gov_to_blog"]["label"] == a.CANDIDATE and rows["gov_to_blog"]["common_shock"] is None, "Holm p < .05, плацебо нет — кандидат")
    check(rows["gov_to_mass"]["label"] == a.NO_PATTERN and rows["gov_to_mass"]["common_shock"] == sc.DOWNGRADE,
          "плацебо отвергает — нет паттерна, формулировка общего шока")
    check(rows["blog_to_mass"]["holm_p"] >= 0.05 and rows["blog_to_mass"]["common_shock"] == sc.DOWNGRADE,
          "общий шок по нескорректированному p (.03), не по Holm")
    check(rows["blog_to_gov"]["common_shock"] is None and rows["blog_to_gov"]["label"] == a.NO_PATTERN, "p ≥ .05 — без формулировки")
    check(all(set(r) >= {"p", "holm_p", "placebo_p", "placebo_holm_p", "label"} for r in rows.values()) and len(rows) == 6,
          "все шесть строк с p, Holm p, p и Holm p плацебо")


def _stored(series, Z, E):
    ct, lt, rv = sc.chain_tests(series, Z, exog=E), sc.lead_tests(series, Z, E), sc.reverse_directions(series, Z, E)
    return {**ct, **lt, "reverse": rv}


def x5_e1(a) -> None:
    series, Z, E, _ = _inputs()
    st = _stored(series, Z, E)
    r = a.e1_block(series, Z, E, st)
    src = r["source"]
    check(src["mass_to_gov"] == {"main": "computed", "placebo": "computed"}
          and all(src[n]["placebo"] == "computed" and src[n]["main"] == "stored" for n in ("blog_to_gov", "mass_to_blog"))
          and all(src[n] == {"main": "stored", "placebo": "stored"} for n in ("gov_to_blog", "gov_to_mass", "blog_to_mass")),
          "источники: пять основных и три плацебо сохранены, mass→gov и три плацебо посчитаны")
    rows = {x["direction"]: x for x in r["rows"]}
    check(rows["gov_to_blog"]["p"] == st["P1_p"] and rows["gov_to_mass"]["placebo_p"] == st["lead_D_p"], "сохранённые значения в таблице")
    for key, val in (("P1_p", st["P1_p"] + 1e-4), ("lead_D_maxt", st["lead_D_maxt"] + 1e-9)):
        bad = {**st, key: val}
        check(raises(a.e1_block, series, Z, E, bad), f"{key} не воспроизводится — стоп")
    bad = json.loads(json.dumps(st))
    bad["reverse"]["mass_to_blog"]["p"] += 1e-4
    check(raises(a.e1_block, series, Z, E, bad), "обратное направление не воспроизводится — стоп")


def x6_parent(a) -> None:
    comments = pd.DataFrame({"channel": ["@n", "@n", "@b", "@n", "@x", "@n"], "cid": [1, 2, 3, 4, 5, 6]})
    rc = pd.DataFrame({"channel": ["@n", "@n", "@n", "@b", "@n", "@n", "@n", "@n"], "id": [1, 1, 2, 3, 4, 6, 6, 99],
                       "parent_post_id": [10, 10, 11, 30, None, 12, 13, 10]})
    rp = pd.DataFrame({"channel": ["@n", "@b", "@n"], "id": [10, 30, 11], "actor_type": ["news_source", "blogger", "government"]})
    got = list(a.parent_layers(comments, rc, rp))
    check(got == ["news_source", "government", "blogger", "no_parent_id", "not_in_raw", "parent_conflict"],
          "категории: родитель-новость, government, blogger, нет id, нет в сырых, конфликт дублей")
    rc2 = pd.DataFrame({"channel": ["@n"], "id": [1], "parent_post_id": [77]})
    check(list(a.parent_layers(comments.iloc[:1], rc2, rp)) == ["parent_not_found"], "родитель не найден")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        pio.to_parquet(pd.DataFrame({"id": [1, 2, 500], "parent_post_id": [10, 11, 12], "channel": ["@n"] * 3, "text": ["a", "b", "c"]}), d / "n_comments.parquet")
        pio.to_parquet(pd.DataFrame({"id": [10, 11, 12], "channel": ["@n"] * 3, "actor_type": ["news_source"] * 3}), d / "n_news_posts.parquet")
        pio.to_parquet(pd.DataFrame({"id": [7], "channel": ["@g"], "actor_type": ["government"]}), d / "g_posts.parquet")
        rc3, rp3 = a.load_raw(d, {("@n", 1), ("@n", 2)})
        check(sorted(rc3["id"]) == [1, 2] and sorted(rp3["id"]) == [10, 11] and "text" not in rc3.columns,
              "сырые строки: только ключи v5 и их родители, без текста (id 500 и пост 12 не используются)")


def _docs():
    return pd.DataFrame({
        "doc_id": [f"d{i}" for i in range(9)],
        "actor_type": ["government", "government", "government", "blogger", "blogger", "mass", "mass", "mass", "mass"],
        "channel_or_portal": ["@g1", "@g2", "@g1", "@b1", "@b1", "@ForbesKaz", "@b1", "@n1", "@n1"],
        "local_day": ["2025-12-01", "2026-01-10", "2026-08-31", "2025-12-02", "2026-08-30", "2026-05-01", "2026-05-01", "2026-05-01", "2026-05-02"],
        "p_on_topic": [0.5, 0.7, 0.2, 0.4, 0.1, 0.9, 0.3, 0.6, 0.8], "S": [0.0] * 9,
        "source": ["telegram_post"] * 5 + ["telegram_comment"] * 4})


PARENT = np.array([None] * 5 + ["news_source", "blogger", "news_source", "no_parent_id"], dtype=object)


def x7_panel(a) -> None:
    docs = _docs()
    spans = a.channel_spans(docs)
    keep, rem = a.v_mask(docs, PARENT, spans)
    check(list(keep) == [True, False, True, True, True, False, False, True, True], "панель: п. 6, канал с флагом, комментарий под постом blogger")
    check(rem["removed_fixed_panel"] == 1 and rem["removed_mid_window_channels"] == 1 and rem["removed_other_layer_parent"] == 1
          and rem["kept"] == 6 and rem["mid_window_channels"] == {"government": ["@g2"], "blogger": []}, "счётчики удалённого")
    v = a.v_series(docs[keep])
    idx = {str(d): i for i, d in enumerate(v.index)}
    vm, vg = v["S_mass"].to_numpy(), v["S_gov"].to_numpy()
    check(abs(vm[idx["2026-05-01"]] - np.log1p(0.6)) < 1e-15 and abs(vm[idx["2026-05-02"]] - np.log1p(0.8)) < 1e-15, "V = ln(1 + Σp)")
    check(vm[idx["2026-05-03"]] == 0.0 and vg[idx["2026-01-10"]] == 0.0 and v["S_gov_empty_days"].sum() == 272 and len(v) == 274,
          "сутки без документов: V = 0, без переноса; 274 суток")
    comp = a.composition(docs, PARENT)
    check(comp["mass"]["comments_by_parent"] == {"blogger": 1, "news_source": 2, "no_parent_id": 1}
          and comp["mass"]["comments_under_other_layer"] == 1 and not comp["mass"]["parent_link_for_all_comments"]
          and comp["government"]["comments"] == 0 and comp["government"]["posts"] == 3 and comp["blogger"]["comments_under_other_layer"] == 0,
          "состав слоёв: посты, комментарии по слою родителя, связь не у всех")


def x8_spans(a) -> None:
    def flag(first, last):
        d = pd.DataFrame({"actor_type": ["blogger", "blogger"], "channel_or_portal": ["@c", "@c"], "local_day": [first, last]})
        return a.channel_spans(d, layers=("blogger",))["blogger"]["@c"]["mid_window"]
    check(not flag("2025-12-07", "2026-08-24") and flag("2025-12-08", "2026-08-31") and flag("2025-12-01", "2026-08-23"),
          "вход после 2025-12-07 или уход до 2026-08-24 — флаг; на границах — нет")


def x9_window(a) -> None:
    docs = _docs()
    check(not raises(a.window_guard, docs), "документы окна проходят")
    late = docs.copy()
    late.loc[0, "local_day"] = "2026-09-01"
    early = docs.copy()
    early.loc[0, "local_day"] = "2025-11-30"
    check(raises(a.window_guard, late) and raises(a.window_guard, early), "документ 2026-09-01 или 2025-11-30 — стоп")
    main = a.sum_p(docs)
    check(not raises(a.check_sum_p, docs, main), "Σp = main — проходит")
    bad = main.copy()
    bad.iloc[0, bad.columns.get_loc("S_gov_sum_w")] += 1e-12
    check(raises(a.check_sum_p, docs, bad), "Σp ≠ main — стоп")


def x10_ty(a) -> None:
    series, Z, E, _ = _inputs()
    m7 = {n: a.direction_test(series, y, x, Z, E) for n, y, x in a.DIRECTIONS}
    r = a.ty_block(series, Z, E, m7)
    ref = {n: _ref_direction(series, *EXPECTED[n], Z, E, K=8, K_test=7) for n in EXPECTED}
    check(r["lags"] == 8 and r["tested_lags"] == 7 and all((x["maxt"], x["p"]) == ref[x["direction"]] for x in r["rows"]),
          "8 лагов трёх рядов, тест лагов 1–7")
    h = a.holm_adjusted({n: v[1] for n, v in ref.items()})
    check(all(x["holm_p"] == h[x["direction"]] for x in r["rows"]) and r["label"].startswith("not size-controlled"), "Holm над шестью, метка размера")
    bad = {**m7, "mass_to_gov": (m7["mass_to_gov"][0], m7["mass_to_gov"][1] + 1e-4)}
    check(raises(a.ty_block, series, Z, E, bad), "7 лагов не воспроизводят E2 — стоп")


def x11_stationarity(a) -> None:
    rng = np.random.default_rng(5)
    idx = pd.period_range("2025-12-01", periods=274, freq="D")
    fr = pd.DataFrame({"S_gov": rng.standard_normal(274), "S_blog": np.cumsum(rng.standard_normal(274)), "S_mass": rng.standard_normal(274)}, index=idx)
    r = a.stationarity_v(fr)
    ok = all(r["series"][c] == se.stationarity(pd.Series(fr[c].to_numpy(), index=idx)) for c in sc.SERIES_ORDER)
    check(ok, "ADF/KPSS — функция sentiment_estimate.stationarity")
    check(r["reaction_triggered"] == any(v["verdict"] != "stationary" for v in r["series"].values()), "реакция: любой вердикт, кроме stationary")


def x12_events(a) -> None:
    ev = a.events(json.loads(EVENT_LIST.read_text(encoding="utf-8")))
    check(ev["base_rate"] == ["2026-01-23", "2026-03-06", "2026-04-24", "2026-06-05", "2026-07-24"], "ставка: 5 объявлений в окне")
    check(len(ev["inflation"]) == 9 and ev["inflation"][0] == "2025-12-01" and ev["inflation"][-1] == "2026-08-03", "инфляция: 9 выпусков")
    check(ev["holidays"] == ["2025-12-16", "2026-01-01", "2026-01-07", "2026-03-08", "2026-03-21", "2026-05-01", "2026-05-07", "2026-05-09",
                             "2026-05-27", "2026-07-06"], "праздники: 10 событий, подряд идущие даты — одно")
    ov = a.overlaps(ev)
    flat = sorted((d, p) for p, ds in ev.items() for d in ds)
    brute = [(x[0], y[0]) for x, y in itertools.combinations(flat, 2) if abs((pd.Period(y[0], "D") - pd.Period(x[0], "D")).n) <= 14]
    check([(o["first"], o["second"]) for o in ov] == brute and ("2026-01-01", "2026-01-05") in brute, "перекрытия ±7: все пары не дальше 14 суток")


def x13_e3(a) -> None:
    days = pd.period_range("2025-12-01", periods=274, freq="D")
    vals = np.asarray(days.dayofweek, dtype=float) * 10 + 1.0
    valid = np.ones(274, dtype=bool)
    valid[3] = False
    adj = a.weekday_adjust(vals, valid, days)
    check(np.nanmax(np.abs(adj)) < 1e-12 and np.isnan(adj[3]), "поправка на день недели: отклонение от среднего того же дня, без недопустимых суток")
    cells = a.event_means(vals, valid, days, ["2025-12-01", "2025-12-10"])
    n = {c["k"]: c["n"] for c in cells}
    check(len(cells) == 15 and n[-7] == 1 and n[0] == 2 and n[-6] == 0 and n[7] == 2, "k = −7…+7; край окна и недопустимые сутки уменьшают n")
    v = pd.DataFrame({c: vals for c in sc.SERIES_ORDER}, index=days)
    sv = {c: valid.copy() for c in sc.SERIES_ORDER}
    r = a.e3(v, v, sv, {"base_rate": ["2026-01-23"], "inflation": ["2026-02-02"], "holidays": ["2026-03-08"]})
    check(set(r["raw"]) == {"V_gov", "V_blog", "V_mass", "S_gov", "S_blog", "S_mass"} and set(r["raw"]["V_gov"]) == set(a.PANELS)
          and abs(r["window_mean"]["S_gov"] - vals[valid].mean()) < 1e-12 and abs(r["window_mean"]["V_gov"] - vals.mean()) < 1e-12,
          "шесть рядов × три панели; среднее окна по допустимым суткам")


GROUPS = (("X1 направления", x1_directions), ("X2 плацебо", x2_placebo), ("X3 Holm", x3_holm), ("X4 метки", x4_labels),
          ("X5 E1", x5_e1), ("X6 родитель", x6_parent), ("X7 панель V", x7_panel), ("X8 вход и уход", x8_spans),
          ("X9 окно и Σp", x9_window), ("X10 Тода–Ямамото", x10_ty), ("X11 ADF/KPSS", x11_stationarity),
          ("X12 события", x12_events), ("X13 E3", x13_e3))
MUTANTS = [("перепутано направление", '("mass_to_gov", "S_gov", "S_mass")', '("mass_to_gov", "S_mass", "S_gov")', x1_directions),
           ("плацебо по лагам", 'names.index(f"lead_{x}_{j}")', 'names.index(f"{x}_L{j}")', x2_placebo),
           ("Holm без шага", "ps[k] * (m - i)", "ps[k] * m", x3_holm),
           ("кандидат без плацебо", "CANDIDATE if hm[name] < ALPHA and pp >= ALPHA", "CANDIDATE if hm[name] < ALPHA", x4_labels),
           ("общий шок по Holm", "if p < ALPHA and pp < ALPHA", "if hm[name] < ALPHA and pp < ALPHA", x4_labels),
           ("расхождение не останавливает", 'if bad:\n        raise SystemExit(f"E1', 'if False:\n        raise SystemExit(f"E1', x5_e1),
           ("маска без исключения родителя", "keep = panel & ~chan & ~other", "keep = panel & ~chan", x7_panel),
           ("родитель-новость тоже другой слой", 'OTHER_PARENT = ("government", "blogger")', 'OTHER_PARENT = ("government", "blogger", "news_source")', x7_panel),
           ("перенос на V", 'out[n] = np.log1p(fr[f"{n}_sum_w"].to_numpy(dtype=float))',
            'out[n] = np.log1p(fr[f"{n}_sum_w"].replace(0.0, np.nan).ffill().fillna(0.0).to_numpy(dtype=float))', x7_panel),
           ("граница входа", 'r["min"] > ENTRY_LAST_START', 'r["min"] >= ENTRY_LAST_START', x8_spans),
           ("окно репликации пропущено", 'docs["local_day"].max() > ss.END', 'docs["local_day"].max() > "2026-09-30"', x9_window),
           ("Тода–Ямамото по 8 лагам", "K=K_TY, K_test=K)", "K=K_TY, K_test=K_TY)", x10_ty),
           ("праздники не склеены", "!= 1]", "!= 0]", x12_events),
           ("перекрытие ±3.5", "OVERLAP_DAYS = 2 * EVENT_K", "OVERLAP_DAYS = EVENT_K", x12_events),
           ("общее среднее вместо дня недели", "means = {w: np.nanmean(v[wd == w]) for w in range(7)}", "means = {w: np.nanmean(v) for w in range(7)}", x13_e3)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/exploratory_leadlag.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Разведочный блок E1–E3")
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


def test_exploratory_leadlag() -> None:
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
