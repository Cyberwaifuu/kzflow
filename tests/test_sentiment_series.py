# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import importlib.util
import inspect
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
for _p in (_SCRIPTS, str(PROJECT_ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import parquet_io as pio  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
QUIET = False
SR_OVERRIDE = None          # модуль-мутант для группы N1
CHAIN_COMMIT = "95f6f91"    # прогон сетки цепочки (chain.json)
FINAL = {"stage": "final", "calibration": "per_region_platt", "usage": "weights for daily series"}
DAYS = ["2025-12-01", "2025-12-02", "2025-12-03", "2025-12-05", "2025-12-08"]


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _sr():
    if SR_OVERRIDE is not None:
        return SR_OVERRIDE
    import sentiment_series as sr
    return sr


def synth(n: int = 240, seed: int = 7) -> pd.DataFrame:
    """Документы трёх слоёв в днях DAYS; у government пропущен день 2025-12-03 и первый день."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        layer = ["government", "blogger", "mass"][i % 3]
        day = DAYS[rng.integers(0, len(DAYS))]
        if layer == "government" and day in ("2025-12-01", "2025-12-03"):
            day = "2025-12-02"
        chan = {"government": ["@aqorda_resmi", "@tv24kz_rus"][i % 2], "blogger": "@blog_a",
                "mass": ["@blog_a", "@media_b"][i % 2]}[layer]
        rows.append({"doc_id": f"d{i}", "actor_type": layer, "local_day": day, "language": ["ru", "kz", "parallel", "mixed", "ru"][i % 5],
                     "channel_or_portal": chan, "p_on_topic": float(rng.uniform(0, 1)),
                     "S": float(rng.uniform(-1, 1)), "coordinated": bool(layer == "mass" and i % 5 == 0),
                     "charity": bool(layer == "government" and i % 7 == 0)})
    return pd.DataFrame(rows)


def expected(docs: pd.DataFrame, layer: str, day: str, *, threshold=None) -> float:
    num = den = 0.0
    for _, r in docs.iterrows():
        if r["actor_type"] == layer and r["local_day"] == day:
            w = r["p_on_topic"] if threshold is None else float(r["p_on_topic"] >= threshold)
            num += w * r["S"]
            den += w
    return num / den if den > 0 else float("nan")


def same(a: float, b: float) -> bool:
    return (np.isnan(a) and np.isnan(b)) or abs(a - b) < 1e-12


def at(frame: pd.DataFrame, col: str, day: str):
    return frame.loc[pd.Period(day, "D"), col]


def r1_provenance() -> None:
    print("\n[R1] Происхождение p_on_topic")
    sr = _sr()
    check(sr.V0_CALIBRATION == "v0_single_map_platt", "флаг v0 = записанному скорингом v0")
    for meta, label in (({"calibration": "v0_single_map_platt", "stage": "final"}, "калибровка v0"),
                        ({"usage": "ranking only (wave 2)", "stage": "final"}, "ranking only"),
                        ({}, "без метаданных"), ({"calibration": "x"}, "стадия не final")):
        check(raises(sr.relevance_provenance, meta) is not None, f"{label} → отказ")
    check(raises(sr.relevance_provenance, FINAL) is None, "финальный классификатор → принято")
    d = case_dir("r1")
    t = pa.table({"doc_id": ["a"], "p_on_topic": pa.array([0.5], pa.float32())})
    pio.write_table(t.replace_schema_metadata({b"relevance_v0": json.dumps({"calibration": "other"}).encode()}), d / "v0.parquet")
    pio.write_table(t.replace_schema_metadata({b"relevance_final": json.dumps(FINAL).encode()}), d / "final.parquet")
    check(raises(sr.relevance_provenance, sr.relevance_meta(d / "v0.parquet")) is not None,
          "файл с ключом relevance_v0 → отказ, даже без флага калибровки")
    check(raises(sr.relevance_provenance, sr.relevance_meta(d / "final.parquet")) is None, "файл финальных оценок → принято")
    import relevance_score as rs
    md = {"stage": rs.STAGE, "calibration": rs.CALIBRATION_FLAG, "usage": rs.USAGE}
    pio.write_table(t.replace_schema_metadata({rs.METADATA_KEY: json.dumps(md).encode()}), d / "v1.parquet")
    check(rs.METADATA_KEY in sr.META_KEYS and raises(sr.relevance_provenance, sr.relevance_meta(d / "v1.parquet")) is None,
          "файл скоринга v1 (ключ, stage, калибровка и использование из relevance_score) → принято")
    pio.write_table(t.replace_schema_metadata({rs.METADATA_KEY: json.dumps({**md, "stage": None}).encode()}), d / "v1x.parquet")
    check(raises(sr.relevance_provenance, sr.relevance_meta(d / "v1x.parquet")) is not None,
          "отр. контроль: ключ v1 без stage final → отказ")
    check(raises(sr.build_all, synth(), {"calibration": "v0_single_map_platt"}, threshold=0.3) is not None,
          "build_all с метаданными v0 → отказ")


def r2_weighted_mean() -> None:
    print("\n[R2] Взвешенное среднее за сутки")
    sr = _sr()
    docs = synth()
    f = sr.layer_series(docs, docs["p_on_topic"].to_numpy())
    ok = all(same(at(f, sr.SERIES_NAMES[lay], day), expected(docs, lay, day)) for lay in sr.LAYERS for day in DAYS)
    check(ok, "Σ p·S / Σ p по каждому слою и дню")
    n_ok = all(at(f, "S_mass_n_docs", day) == ((docs["actor_type"] == "mass") & (docs["local_day"] == day)).sum() for day in DAYS)
    check(n_ok and len(f) == 274, f"счётчики документов; полный календарь окна ({len(f)} суток)")
    check(np.isnan(at(f, "S_mass", "2025-12-04")) and at(f, "S_mass_n_docs", "2025-12-04") == 0, "пустые сутки — пусто")


def r3_carry() -> None:
    print("\n[R3] Перенос S_gov")
    sr = _sr()
    docs = synth()
    f = sr.series(docs)
    check(np.isnan(at(f, "S_gov", "2025-12-01")) and not at(f, "S_gov_carried", "2025-12-01"),
          "начальный пустой день — пусто, назад не заполняется")
    g2 = expected(docs, "government", "2025-12-02")
    check(same(at(f, "S_gov", "2025-12-03"), g2) and at(f, "S_gov_carried", "2025-12-03"),
          "пустой 2025-12-03 ← значение 2025-12-02, флаг carried")
    check(same(at(f, "S_gov", "2025-12-05"), expected(docs, "government", "2025-12-05"))
          and not at(f, "S_gov_carried", "2025-12-05"), "непустой день — своё значение, без флага")
    check(np.isnan(at(f, "S_mass", "2025-12-04")) and np.isnan(at(f, "S_blog", "2025-12-04")),
          "S_blog и S_mass не переносятся")


def r4_threshold() -> None:
    print("\n[R4] Жёсткий порог")
    sr = _sr()
    docs = synth()
    f = sr.series(docs, threshold=0.6)
    ok = all(same(at(f, "S_blog", day), expected(docs, "blogger", day, threshold=0.6)) for day in DAYS)
    check(ok, "вес 1 при p ≥ 0.6, иначе 0")


def r5_variants() -> None:
    print("\n[R5] Варианты робастности")
    sr = _sr()
    docs = synth()
    built = sr.build_all(docs, FINAL, threshold=0.6, news={"@media_b", "@unused_news"})
    sub = {"ru_only": docs[docs["language"].isin(["ru", "parallel"])],
           "gov_three_bodies": docs[(docs["actor_type"] != "government") | (docs["channel_or_portal"] == "@aqorda_resmi")],
           "no_coordinated": docs[~docs["coordinated"]],
           "no_charity": docs[~docs["charity"]],
           "host:news": docs[(docs["actor_type"] != "mass") | (docs["channel_or_portal"] == "@media_b")],
           "host:blogger": docs[(docs["actor_type"] != "mass") | (docs["channel_or_portal"] == "@blog_a")]}
    for name, d in sub.items():
        ok = all(same(at(built[name], sr.SERIES_NAMES[lay], day), expected(d, lay, day))
                 for lay in sr.LAYERS for day in DAYS if not (lay == "government" and day in ("2025-12-03",)))
        check(ok, f"{name} = ряд на подмножестве теста")
        dec = built.get(f"deconvolution:{name}")
        want = sr.carry_forward(sr.deconvolution_series(d))
        check(dec is not None and all(np.array_equal(dec[c].to_numpy(), want[c].to_numpy(), equal_nan=True)
                                      for c in want.columns),
              f"deconvolution:{name} = деконволюция на том же подмножестве, S_gov перенесён")
    check(set(built) == {"main", "hard_threshold", "ru_only", "weekly", "gov_three_bodies", "no_coordinated", "no_charity",
                         "host:blogger", "host:news", "deconvolution", "off_topic"} | {f"deconvolution:{k}" for k in sub}
          | {"deconvolution:floor", "deconvolution:equal_weights", "deconvolution:channel_fe"},
          f"все варианты построены {sorted(built)}")
    check(sr.CHARITY_MARKERS.pattern == "благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust"
          and bool(sr.CHARITY_MARKERS.flags & re.IGNORECASE), "маркеры благотворительности и CSR = §11 п. 2, без учёта регистра")
    t = pd.DataFrame({"actor_type": ["government", "government", "blogger", "government", "government"],
                      "text": ["Благотворительный марафон", "отчёт Samruk-Kazyna Trust", "благотворительность", None,
                               "бюджет"]})
    check(sr.charity_posts(t).tolist() == [True, True, False, False, False],
          "charity_posts: маркер в тексте, только слой government; пустой текст — нет")
    check(sr.host_map_from_posts(docs, {"@media_b"}) == {"@blog_a": "blogger", "@media_b": "news"},
          "хост → слой его постов; новостной канал без постов → news")
    check(sr.host_map_from_posts(docs, set()) == {"@blog_a": "blogger"}
          and raises(sr.build_all, docs, FINAL, threshold=0.6, news=set()) is not None,
          "хост без постов и не новостной → не в карте, build_all отказывает")
    check(raises(sr.host_map_from_posts, docs, {"@media_b", "@blog_a"}) is not None,
          "новостной канал с постами в корпусе → отказ")
    news = sr.news_channels()
    check({"@zakonkz", "@tengri_live", "@qumash_kz", "@LSnews", "@zakonkz_kaz"} <= news and "@KZgovernment" not in news,
          f"новостные каналы читаются из sources.json ({len(news)})")


def r6_weekly() -> None:
    print("\n[R6] Недели Астаны")
    sr = _sr()
    docs = synth()
    f = sr.series(docs, freq="W-SUN")
    first = f.index[0]
    check(first.start_time.strftime("%Y-%m-%d") == "2025-12-01" and first.start_time.dayofweek == 0,
          "первая неделя начинается в понедельник 2025-12-01")
    wk = docs[docs["local_day"].isin(["2025-12-01", "2025-12-02", "2025-12-03", "2025-12-05"])]
    m = wk[wk["actor_type"] == "mass"]
    want = (m["p_on_topic"] * m["S"]).sum() / m["p_on_topic"].sum()
    check(same(f.loc[first, "S_mass"], want), "неделя = Σ p·S / Σ p за её дни")


def r7_refusals() -> None:
    print("\n[R7] Отказы")
    sr = _sr()
    docs = synth()

    def bad(mutate, label, **kw):
        d = docs.copy()
        d = mutate(d)
        check(raises(sr.build_all, d, FINAL, threshold=kw.get("threshold", 0.5),
                     host_map=kw.get("host_map", {"@blog_a": "b", "@media_b": "m"})) is not None, f"{label} → отказ")

    bad(lambda d: d.drop(columns="S"), "нет колонки S")
    bad(lambda d: pd.concat([d, d.iloc[:1]]), "дубль doc_id")
    bad(lambda d: d.assign(p_on_topic=d["p_on_topic"].where(d.index != 0, 1.5)), "p вне [0, 1]")
    bad(lambda d: d.assign(S=d["S"].where(d.index != 0, np.nan)), "S пусто")
    bad(lambda d: d.assign(actor_type=d["actor_type"].where(d.index != 0, "media")), "неизвестный слой")
    bad(lambda d: d.assign(local_day=d["local_day"].where(d.index != 0, "вчера")), "local_day не дата")
    bad(lambda d: d.assign(local_day=d["local_day"].where(d.index != 0, "2026-09-01")), "документ вне окна")
    bad(lambda d: d.assign(coordinated=d["coordinated"] | (d["actor_type"] == "government")), "флаг у поста")
    bad(lambda d: d.drop(columns="coordinated"), "нет колонки флага")
    bad(lambda d: d.drop(columns="charity"), "нет колонки charity")
    bad(lambda d: d.assign(charity=d["charity"] | (d["actor_type"] == "blogger")), "charity не у government")
    bad(lambda d: d, "хост без группы", host_map={"@blog_a": "b"})
    bad(lambda d: d, "порог вне [0, 1]", threshold=1.5)


def r8_sanity() -> None:
    print("\n[R8] Сводка")
    sr = _sr()
    docs = synth()
    built = sr.build_all(docs, FINAL, threshold=0.6, host_map={"@blog_a": "b", "@media_b": "m"})
    s = sr.sanity(docs, built)
    v = s["variants"]["main"]
    check(s["rows_in"] == len(docs) and v["periods"] == 274 and v["S_gov_carried"] == 274 - len(DAYS) + 1
          and v["S_gov_missing_after_carry"] == 1, f"строки, периоды, перенесено и пусто после переноса {v}")


def _function_source(text: str, name: str) -> str:
    """Текст функции верхнего уровня: от «def name(» до следующего «def »/«class » с нулевым отступом."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(f"def {name}("))
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(("def ", "class "))), len(lines))
    return "\n".join(lines[start:end]).rstrip()


def chain_dataset(n: int = 12000, seed: int = 9000):
    """Документы и ряды сетки цепочки (ячейка N2, форма L1, образец v0) с фиксированным сидом; S - теми же вызовами."""
    import test_sentiment_estimate as t
    sr = _sr()
    T = len(sr.period_index("D"))
    rng = np.random.default_rng(20261029)
    day, layer = rng.integers(0, T, n), rng.integers(0, 3, n)
    p, kp = rng.uniform(0.01, 0.99, n), rng.random(n) < 0.4
    w = t.lag_shape("L1")
    tr = t.dgp_chain(seed, T, 0.35 * w, 0.0 * t.lag_shape("G"), 0.25 * w, 0.0 * w)
    signal = np.vstack([tr["S_gov"], tr["S_blog"], tr["S_mass"]])
    mood, _ = t.mood_series(T, 0.8, np.random.default_rng([seed, 5]))
    q = np.where(kp, p, (0.133 / 0.197) * p)
    mu, sigma = np.array([0.442, -0.073, -0.612]), np.sqrt([0.291, 0.110, 0.336])
    ds = t.doc_series_mood(day, layer, p, q, signal, mu, sigma, mood, np.random.default_rng([seed, 2]), 1.0)
    r = np.random.default_rng([seed, 2])
    on = r.random(n) < q
    S = np.where(on, mu[layer] + signal[layer, day], mood[day]) + np.sqrt(1.0) * sigma[layer] * r.standard_normal(n)
    days = (pd.Timestamp(sr.START) + pd.to_timedelta(day, unit="D")).strftime("%Y-%m-%d")
    docs = pd.DataFrame({"doc_id": [f"c{i}" for i in range(n)], "actor_type": np.array(t.LAYER_ORDER)[layer],
                         "local_day": days, "p_on_topic": p, "S": S})
    return docs, ds, t


def r9_deconvolution() -> None:
    print(f"\n[R9] Деконволюция = оценщик сетки цепочки ({CHAIN_COMMIT})")
    sr = _sr()
    import test_sentiment_estimate as t
    blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"{CHAIN_COMMIT}:tests/test_sentiment_estimate.py"],
                          capture_output=True, check=True).stdout.decode("utf-8")
    check(inspect.getsource(t.doc_series_mood).rstrip() == _function_source(blob, "doc_series_mood"),
          f"эталон doc_series_mood = версии {CHAIN_COMMIT} (исходник из git)")
    docs, ds, t = chain_dataset()
    plain = sr.layer_series(docs, docs["p_on_topic"].to_numpy())
    try:
        f = sr.deconvolution_series(docs)
    except Exception as exc:  # noqa: BLE001 - до кода функции нет: группа проваливается
        check(False, f"deconvolution_series вызывается ({type(exc).__name__}: {exc})")
        return
    for i, lay in enumerate(t.LAYER_ORDER):
        name = sr.SERIES_NAMES[lay]
        check(np.allclose(plain[name].to_numpy(), ds["plain"][i], rtol=0, atol=1e-12, equal_nan=True),
              f"{name}: S восстановлен — ряд plain = сетке (|Δ| ≤ 1e-12)")
        check(np.array_equal(f[name].to_numpy(), ds["deconv"][i], equal_nan=True),
              f"{name}: деконволюция = сетке точно (побитово)")
        check(np.array_equal(f[f"{name}_a_minus_b"].to_numpy(), ds["ab_gap"][i], equal_nan=True),
              f"{name}: a − b = сетке точно")
        check(np.isfinite(ds["deconv"][i]).all() and not f[f"{name}_degenerate"].any(),
              f"{name}: в данных теста нет пустых и вырожденных периодов (сравнение не по NaN)")
    built = sr.build_all(docs.assign(language="ru", channel_or_portal="@x", coordinated=False, charity=False).assign(
        S=lambda d: d["S"].clip(-1, 1)), FINAL, threshold=0.5, host_map={"@x": "b"})
    clipped = docs.assign(S=docs["S"].clip(-1, 1))
    check("deconvolution" in built and np.array_equal(built["deconvolution"]["S_mass"].to_numpy(),
                                                      sr.deconvolution_series(clipped)["S_mass"].to_numpy(), equal_nan=True),
          "build_all строит вариант deconvolution на всех документах")


ALPHA = {"government": -0.0691, "blogger": -0.2978, "mass": 0.3297}


def _v1_source(d: Path, n: int = 300, seed: int = 3) -> Path:
    import relevance_score as rs
    rng = np.random.default_rng(seed)
    t = pa.table({"doc_id": [f"v{i}" for i in range(n)], "actor_type": [("government", "blogger", "mass")[i % 3] for i in range(n)],
                  "p_on_topic": pa.array(rng.uniform(0.001, 0.999, n).astype(np.float32), pa.float32())})
    md = {"stage": rs.STAGE, "calibration": rs.CALIBRATION_FLAG, "usage": rs.USAGE, "threshold_p_on_topic": 0.1861023650264916}
    path = d / "v1.parquet"
    pio.write_table(t.replace_schema_metadata({rs.METADATA_KEY: json.dumps(md).encode()}), path)
    return path


def r10_alpha_key() -> None:
    print("\n[R10] Ключ α: relevance_v1_alpha")
    sr = _sr()
    key = getattr(sr, "ALPHA_KEY", None)
    check(key == b"relevance_v1_alpha" and key in getattr(sr, "META_KEYS", ()), f"ключ α в META_KEYS ({key})")
    if not hasattr(sr, "write_alpha_scores"):
        check(False, "write_alpha_scores есть")
        return
    d = case_dir("r10")
    src = _v1_source(d)
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    out = d / "alpha.parquet"
    err = raises(sr.write_alpha_scores, src, out, ALPHA)
    check(err is None and out.is_file(), f"оценки α записаны ({err})")
    if err is not None:
        return
    keys = {k for k in (pio.read_schema(out).metadata or {}) if k != b"pandas"}
    check(keys == {b"relevance_v1_alpha"}, f"в файле α только ключ α ({keys})")
    check(hashlib.sha256(src.read_bytes()).hexdigest() == before, "исходный файл v1 не изменён")
    meta = sr.relevance_meta(out)
    check(raises(sr.relevance_provenance, meta) is None and meta.get("alpha") == ALPHA, "происхождение α принято, α записаны")
    s = pio.read_table(src).to_pandas().set_index("doc_id")
    a = pio.read_table(out).to_pandas().set_index("doc_id")
    want = {i: 1 / (1 + math.exp(-(math.log(float(r.p_on_topic) / (1 - float(r.p_on_topic))) + ALPHA[r.actor_type])))
            for i, r in s.iterrows()}
    check(list(a.index) == list(s.index) and max(abs(a.at[i, "p_on_topic"] - v) for i, v in want.items()) < 1e-12,
          "p′ = σ(logit p + α_слоя) для каждой строки (цикл в тесте)")
    t0 = 0.1861023650264916
    want_t = {lay: 1 / (1 + math.exp(-(math.log(t0 / (1 - t0)) + al))) for lay, al in ALPHA.items()}
    got_t = meta.get("threshold_p_on_topic_by_layer", {})
    check(set(got_t) == set(ALPHA) and all(abs(got_t[k] - v) < 1e-12 for k, v in want_t.items()),
          f"пороги по слоям = σ(logit t + α) ({got_t})")
    same_set = all((a.at[i, "p_on_topic"] >= got_t[s.at[i, "actor_type"]]) == (float(s.at[i, "p_on_topic"]) >= t0) for i in s.index)
    check(same_set, "жёсткий порог: те же документы под α и без него")
    mixed = d / "mixed.parquet"
    tab = pio.read_table(src)
    pio.write_table(tab.replace_schema_metadata({**tab.schema.metadata, b"relevance_v1_alpha": json.dumps(meta).encode()}), mixed)
    check(raises(sr.relevance_meta, mixed) is not None, "смесь ключей v1 и α в одном файле → отказ")
    for what, args in (("запись поверх источника", (src, src, ALPHA)), ("файл уже есть", (src, out, ALPHA)),
                       ("α не для всех слоёв", (src, d / "x1.parquet", {"mass": 0.3})),
                       ("источник со смесью ключей", (mixed, d / "x2.parquet", ALPHA)),
                       ("источник — файл α", (out, d / "x3.parquet", ALPHA))):
        check(raises(sr.write_alpha_scores, *args) is not None, f"{what} → отказ")
    check(hashlib.sha256(src.read_bytes()).hexdigest() == before, "исходный файл v1 не изменён после отказов")
    docs = synth()
    adocs = docs.assign(p_on_topic=[1 / (1 + math.exp(-(math.log(p / (1 - p)) + ALPHA[lay]))) for p, lay in
                                    zip(docs["p_on_topic"].clip(1e-6, 1 - 1e-6), docs["actor_type"])])
    raw = sr.build_all(docs.assign(p_on_topic=docs["p_on_topic"].clip(1e-6, 1 - 1e-6)), FINAL, threshold=t0,
                       news={"@media_b"})
    built = sr.build_all(adocs, meta, threshold=got_t, news={"@media_b"})
    check(built["hard_threshold"].equals(raw["hard_threshold"]), "build_all: α с порогами по слоям → тот же ряд жёсткого порога")
    check(raises(sr.build_all, adocs, meta, threshold=t0, news={"@media_b"}) is not None, "build_all: α и один порог → отказ")
    check(raises(sr.build_all, docs, FINAL, threshold=got_t, news={"@media_b"}) is not None,
          "build_all: не-α и пороги по слоям → отказ")


MUTANTS = [("знаменатель b = Σp", "    b = (sp - sp2) / s1", "    b = (sp - sp2) / sp", r9_deconvolution),
           ("веса R_{1−p} = p", "    r_1 = np.bincount(key, (1 - p) * s, size) / s1",
            "    r_1 = np.bincount(key, p * s, size) / sp", r9_deconvolution),
           ("смесь ключей не отклоняется", "    if len(found) > 1:", "    if False:", r10_alpha_key),
           ("α пишется под ключом v1", "{ALPHA_KEY: json.dumps(meta).encode()}", "{b\"relevance_v1\": json.dumps(meta).encode()}",
            r10_alpha_key),
           ("деконволюция подмножества на всех документах",
            'out[f"{DECONV_PREFIX}{name}"] = carry_forward(deconvolution_series(docs[keep]))',
            'out[f"{DECONV_PREFIX}{name}"] = carry_forward(deconvolution_series(docs))', r5_variants),
           ("no_charity без исключения", '"no_charity": ~docs[charity_col].fillna(False).astype(bool)}',
            '"no_charity": docs[charity_col].fillna(True).astype(bool) | True}', r5_variants),
           ("маркеры с учётом регистра", "                                         re.IGNORECASE)", "                                         )",
            r5_variants),
           ("charity у любого слоя", 'return ((docs["actor_type"] == "government") & hit).to_numpy()', "return hit.to_numpy()",
            r5_variants),
           ("вырожденность по общему минимуму", 'ref = float(full[f"{s}_a_minus_b"][full[f"{s}_n_docs"] > 0].min())',
            'ref = float(min(full[f"{x}_a_minus_b"][full[f"{x}_n_docs"] > 0].min() for x in SERIES_NAMES.values()))',
            lambda: r11_subset_diagnostics()),
           ("пустой день не вырожден", "bool(empty > 0 or mn is None or mn < ref - GAP_TOL)", "bool(mn is None or mn < ref - GAP_TOL)",
            lambda: r11_subset_diagnostics()),
           ("значение при a − b ≤ GAP_MIN", 'out[name] = np.where(gap[sl] > GAP_MIN, r["deconv"][sl], np.nan)',
            'out[name] = r["deconv"][sl]', lambda: d1_degenerate()),
           ("вариант порога переносит только S_gov", "return carry_forward(out, layers=LAYERS)", "return carry_forward(out)",
            lambda: d2_floor_variant()),
           ("порог и первый день", "    below.iloc[0] = False\n", "", lambda: d2_floor_variant()),
           ("off-topic по p, а не < P_OFF", "keep = docs[\"p_on_topic\"].to_numpy(dtype=float) < P_OFF", "keep = docs[\"p_on_topic\"].to_numpy(dtype=float) <= P_OFF", lambda: r12_offtopic()),
           ("off-topic взвешен p", "layer_series(docs[keep], np.ones(int(keep.sum())))", "layer_series(docs[keep], docs[\"p_on_topic\"].to_numpy(dtype=float)[keep])", lambda: r12_offtopic()),
           ("off-topic без переноса", "return carry_forward(layer_series(docs[keep]", "return (layer_series(docs[keep]", lambda: r12_offtopic()),
           ("порог включительно", "below = out[f\"{name}_a_minus_b\"] < floor", "below = out[f\"{name}_a_minus_b\"] <= floor",
            lambda: d2_floor_variant()),
           ("веса без канала", 'groupby(["actor_type", "local_day", "channel_or_portal"], sort=False)', 'groupby(["actor_type", "local_day"], sort=False)', lambda: r13_channel_variants()),
           ("внутри канала без среднего слоя", "return s - chan_mean[ix] + lay_mean", "return s - chan_mean[ix]", lambda: r13_channel_variants()),
           ("s1 без весов", "s1 = np.bincount(key, w * (1 - p), size)", "s1 = np.bincount(key, 1 - p, size)", lambda: r13_channel_variants()),
           ("взвешенный знаменатель b = Σwp", "a, b = sp2 / sp, (sp - sp2) / s1", "a, b = sp2 / sp, sp / s1", lambda: r13_channel_variants()),
           ("взвешенный ряд без GAP_MIN", "out[name] = np.where(ok, vals, np.nan)", "out[name] = vals", lambda: r13_channel_variants()),
           ("equal weights без весов", "carry_forward(deconvolution_series_weighted(docs, channel_weights(docs)))", "carry_forward(deconvolution_series(docs))", lambda: r13_channel_variants()),
           ("channel FE на исходном S", "deconvolution_series(docs.assign(S=within_channel_S(docs)))", "deconvolution_series(docs)", lambda: r13_channel_variants()),
           ("floor без порога", "floor_variant(deconvolution_series(docs))", "carry_forward(deconvolution_series(docs))", lambda: r13_channel_variants())]


def n1_mutants() -> None:
    global FAILURES, QUIET, SR_OVERRIDE
    print("\n[N1] Мутанты")
    src = (PROJECT_ROOT / "scripts" / "sentiment_series.py").read_text(encoding="utf-8")
    for i, (name, anchor, repl, group) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        path = Path(tempfile.mkdtemp(prefix="sseries_mut_")) / f"sseries_mut{i}.py"
        path.write_text(src.replace(anchor, repl), encoding="utf-8")
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            spec.loader.exec_module(mod)
            SR_OVERRIDE = mod
            group()
            caught = bool(FAILURES)
        except Exception:  # noqa: BLE001 - упавший мутант тоже пойман
            caught = True
        finally:
            FAILURES, QUIET, SR_OVERRIDE = saved, False, None
        check(caught, f"мутант «{name}» пойман")


def r11_subset_diagnostics() -> None:
    print("\n[R11] Подмножества: вырожденность деконволюции")
    sr = _sr()
    rows = []
    for day in pd.date_range("2025-12-01", "2026-08-31", freq="D").strftime("%Y-%m-%d"):
        for lay in sr.LAYERS:
            ps = (0.6, 0.4, 0.6, 0.4) if (lay == "mass" and day == "2025-12-05") else (0.9, 0.1, 0.6, 0.4)
            rows += [{"doc_id": f"{lay}{day}{k}", "actor_type": lay, "local_day": day, "p_on_topic": p, "S": 0.0}
                     for k, p in enumerate(ps)]
    full = pd.DataFrame(rows)
    gov_day = (full["actor_type"] == "government") & (full["local_day"] == "2025-12-07")
    subsets = {"same": full, "gov_lower": full[~(gov_day & full["p_on_topic"].isin([0.9, 0.1]))],
               "mass_empty": full[~((full["actor_type"] == "mass") & (full["local_day"] == "2025-12-09"))],
               "gov_empty": full[~gov_day]}
    built = {"deconvolution": sr.carry_forward(sr.deconvolution_series(full)),
             **{f"deconvolution:{k}": sr.carry_forward(sr.deconvolution_series(v)) for k, v in subsets.items()}}
    try:
        dg = sr.deconvolution_diagnostics(built)
    except Exception as exc:  # noqa: BLE001
        check(False, f"deconvolution_diagnostics вызывается ({type(exc).__name__}: {exc})")
        return
    f = dg["deconvolution"]
    check(abs(f["layers"]["government"]["min_a_minus_b"] - 0.34) < 1e-12 and abs(f["layers"]["mass"]["min_a_minus_b"] - 0.04) < 1e-12
          and not f["degenerate"] and f["testable"], "полный набор: min a − b по слоям (gov 0.34, mass 0.04), не вырожден")
    check(set(dg) == set(built) and not dg["deconvolution:same"]["degenerate"] and dg["deconvolution:same"]["testable"],
          "каждый ряд деконволюции в диагностике; то же множество — не вырожден, тест определён")
    g = dg["deconvolution:gov_lower"]
    check(g["degenerate"] and g["layers"]["government"]["degenerate"] and not g["layers"]["mass"]["degenerate"]
          and g["layers"]["government"]["full_min_a_minus_b"] == f["layers"]["government"]["min_a_minus_b"],
          "a − b ниже минимума полного набора в том же слое (gov 0.04 < 0.34; общий минимум 0.04) — вырожден")
    m = dg["deconvolution:mass_empty"]
    check(m["degenerate"] and m["layers"]["mass"]["empty_days"] == 1 and not m["testable"],
          "пустой день mass — вырожден, тест не определён (S_mass не переносится)")
    e = dg["deconvolution:gov_empty"]
    check(e["degenerate"] and e["layers"]["government"]["empty_days"] == 1 and e["testable"],
          "пустой день gov — вырожден, тест определён (S_gov перенесён)")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденные входы")
    sr = _sr()
    empty = synth().iloc[:0]
    f = sr.series(empty)
    check(len(f) == 274 and f[["S_gov", "S_blog", "S_mass"]].isna().all().all(), "пустой вход → полный календарь, всё пусто")
    one = synth().iloc[:1]
    f = sr.series(one)
    day = one["local_day"].iloc[0]
    check(same(at(f, "S_gov", day), one["S"].iloc[0]), "один документ → его S в его день")
    if hasattr(sr, "deconvolution_series"):
        e = sr.deconvolution_series(empty)
        check(len(e) == 274 and e[["S_gov", "S_blog", "S_mass"]].isna().all().all() and not e["S_gov_degenerate"].any(),
              "деконволюция: пустой вход → полный календарь, всё пусто, вырожденных нет")
        g = sr.deconvolution_series(one)
        check(bool(at(g, "S_gov_degenerate", day)) and abs(at(g, "S_gov_a_minus_b", day)) < 1e-9,
              "деконволюция: один документ → a − b ≈ 0, период помечен вырожденным")
        # p 0.35 / s 0.81: a - b = 0 ровно, без правила -inf; p 0.77: a - b = -3.3e-16, без правила конечное 0.75
        und = pd.DataFrame({"doc_id": [f"u{i}" for i in range(7)], "actor_type": ["government"] * 4 + ["mass"] * 3,
                            "local_day": ["2025-12-01"] * 3 + ["2025-12-02"] + ["2025-12-01"] * 2 + ["2025-12-02"],
                            "p_on_topic": [0.9, 0.2, 0.6, 0.35, 0.8, 0.3, 0.77], "S": [0.4, -0.2, 0.1, 0.81, 0.3, -0.5, 0.81]})
        u = sr.deconvolution_series(und)
        check(np.isnan(at(u, "S_gov", "2025-12-02")) and np.isnan(at(u, "S_mass", "2025-12-02"))
              and bool(at(u, "S_gov_degenerate", "2025-12-02")) and bool(at(u, "S_mass_degenerate", "2025-12-02")),
              f"деконволюция: a − b ≤ GAP_MIN (0 и −3.3e-16) → период пуст, помечен вырожденным "
              f"({at(u, 'S_gov', '2025-12-02')}, {at(u, 'S_mass', '2025-12-02')})")
        c = sr.carry_forward(u)
        check(same(at(c, "S_gov", "2025-12-02"), at(u, "S_gov", "2025-12-01")) and bool(at(c, "S_gov_carried", "2025-12-02"))
              and np.isnan(at(c, "S_mass", "2025-12-02")),
              "перенос: S_gov неопределённого дня ← предыдущий день (флаг carried); S_mass не переносится")
    else:
        check(False, "deconvolution_series есть (вырожденные входы)")


def d2_floor_variant() -> None:
    print("\n[D2] Вариант порога a − b: все слои, как в сетке")
    sr = _sr()
    import _chain_amend_mc as am
    days = [str(d.date()) for d in pd.date_range("2025-12-01", periods=12)]
    low = {"government": {4}, "blogger": {5, 6}, "mass": {0, 8}}
    rng = np.random.default_rng(20261101)
    rows = []
    for lay in sr.LAYERS:
        for i, day in enumerate(days):
            for p in ((0.5, 0.4, 0.45) if i in low[lay] else (0.9, 0.1, 0.8)):
                rows.append({"actor_type": lay, "local_day": day, "p_on_topic": p, "S": float(rng.uniform(-1, 1))})
    raw = sr.deconvolution_series(pd.DataFrame(rows), start=days[0], end=days[-1])
    names = [sr.SERIES_NAMES[k] for k in sr.LAYERS]
    if not hasattr(sr, "floor_variant"):
        check(False, "floor_variant есть")
        return
    got = sr.floor_variant(raw)
    arr = np.vstack([raw[n].to_numpy() for n in names])
    gaps = np.vstack([raw[f"{n}_a_minus_b"].to_numpy() for n in names])
    check(sr.GAP_FLOOR == am.GAP_FLOOR == 0.15, "порог варианта = порогу сетки, 0.15")
    check(all(set(np.nonzero(g < 0.15)[0]) == low[k] for k, g in zip(sr.LAYERS, gaps)), "ниже порога ровно заданные слой-дни всех слоёв")
    want = am.apply_floor(arr, gaps < am.GAP_FLOOR)
    check(all(np.array_equal(got[n].to_numpy(), want[i]) for i, n in enumerate(names)),
          "значения всех трёх слоёв бит в бит равны apply_floor сетки")
    check(len(got) == len(raw) == 12 and not got[names].isna().any().any(), "строки те же, пустых значений нет")
    check(same(at(got, "S_blog", days[6]), at(raw, "S_blog", days[4])) and same(at(got, "S_mass", days[8]), at(raw, "S_mass", days[7])),
          "blogger (два дня подряд) и mass: предыдущее значение слоя")
    check(bool(at(got, "S_blog_below_floor", days[5])) and bool(at(got, "S_blog_carried", days[6]))
          and bool(at(got, "S_mass_carried", days[8])) and bool(at(got, "S_gov_carried", days[4])),
          "флаги below_floor и carried у слоёв с переносом")
    check(same(at(got, "S_mass", days[0]), at(raw, "S_mass", days[0])) and not bool(at(got, "S_mass_below_floor", days[0])),
          "первый день ниже порога остаётся, как в сетке: переносить нечего")
    check(all(np.array_equal(raw[n].to_numpy(), arr[i]) for i, n in enumerate(names)), "вход не изменён")
    prim = sr.carry_forward(raw)
    check(all(np.array_equal(prim[n].to_numpy(), raw[n].to_numpy()) for n in names), "основной ряд: порог не применяется")
    edge = float(gaps[1, 5])
    check(same(at(sr.floor_variant(raw, floor=edge), "S_blog", days[5]), at(raw, "S_blog", days[5])),
          "a − b, равное порогу, не ниже порога (строгое <, как в сетке)")


def r12_offtopic() -> None:
    print("\n[R12] Ряд off-topic")
    sr = _sr()
    docs = synth(600, seed=11)
    check(sr.P_OFF == 0.05, "P_OFF = 0.05, как в сетке (test_sentiment_estimate.P_OFF)")
    off = sr.off_topic_series(docs)
    ok = True
    for lay, name in sr.SERIES_NAMES.items():
        for day in DAYS:
            g = docs[(docs["actor_type"] == lay) & (docs["local_day"] == day) & (docs["p_on_topic"] < sr.P_OFF)]
            want = float(g["S"].mean()) if len(g) else float("nan")
            got = at(off, name, day)
            if lay == "government" and not len(g):
                continue
            ok = ok and same(got, want) and at(off, f"{name}_n_docs", day) == len(g)
    check(ok, "значение = простому среднему S документов с p < P_OFF (цикл в тесте), счётчик")
    edge = docs.assign(p_on_topic=0.05)
    check(sr.off_topic_series(edge)["S_mass"].isna().all(), "p = P_OFF не входит: строго меньше")
    gov = docs[(docs["actor_type"] == "government") & (docs["p_on_topic"] < sr.P_OFF)]
    days_with = set(gov["local_day"])
    gap = [d for d in DAYS if d not in days_with and d > min(days_with)] if days_with else []
    if gap:
        prev = max(d for d in days_with if d < gap[0])
        check(same(at(off, "S_gov", gap[0]), float(gov[gov["local_day"] == prev]["S"].mean())) and bool(at(off, "S_gov_carried", gap[0])), "пустой день S_gov ← последний непустой, флаг")
    else:
        check(True, "пустой день S_gov: в данных нет, перенос проверен в R3")
    built = sr.build_all(docs, FINAL, threshold=0.6, news={"@media_b", "@unused_news"})
    check("off_topic" in built and built["off_topic"].equals(off), "build_all строит off_topic тем же вызовом")
    check(not built["main"].equals(off), "основной ряд не затронут")


def r13_channel_variants() -> None:
    """floor, equal weights, channel FE (запись 2026-11-05): как сетка бит в бит; build_all строит их одной вставкой."""
    print("\n[R13] Варианты floor, equal weights, channel FE")
    sr = _sr()
    import _chain_amend_mc as am
    import test_sentiment_estimate as te
    missing = [f for f in ("channel_weights", "within_channel_S", "deconvolution_weighted", "deconvolution_series_weighted") if not hasattr(sr, f)]
    if missing:
        check(False, f"функции варианта есть: нет {missing}")
        return
    check(tuple(sr.LAYERS) == tuple(te.LAYER_ORDER), "порядок слоёв = сетке")
    rng = np.random.default_rng(20261105)
    n, T = 900, 10
    days = [str(d.date()) for d in pd.date_range("2025-12-01", periods=T)]
    lay, day = rng.integers(0, 3, n), rng.integers(0, T, n)
    chans = np.array(["@a", "@b", "@c", "@d"])
    docs = pd.DataFrame({"actor_type": np.array(sr.LAYERS)[lay], "local_day": np.array(days)[day],
                         "channel_or_portal": chans[rng.integers(0, 4, n)], "p_on_topic": rng.uniform(0.01, 0.99, n), "S": rng.uniform(-1, 1, n)})
    key, size = (lay * T + day).astype(np.int64), 3 * T
    inp = {"layer": lay, "day": day, "channel": pd.factorize(docs["channel_or_portal"])[0]}
    w = sr.channel_weights(docs)
    check(np.array_equal(w, am.channel_weights(inp, key, size)), "веса каналов бит в бит = channel_weights сетки")
    hand = docs.assign(w=w).groupby(["actor_type", "local_day", "channel_or_portal"])["w"]
    check(bool((hand.sum().round(12) == 1).all()) and bool((hand.nunique() == 1).all()), "в слой-дне канал весит 1, документы канала поровну")
    s_in = sr.within_channel_S(docs)
    check(np.array_equal(s_in, am.within_channel({**inp, "layer": lay}, docs["S"].to_numpy())), "S внутри канала бит в бит = within_channel сетки")
    ok = True
    for (a_, c_), g in docs.assign(s_in=s_in).groupby(["actor_type", "channel_or_portal"]):
        lm = docs.loc[docs["actor_type"] == a_, "S"].mean()
        ok = ok and np.allclose(g["s_in"], g["S"] - g["S"].mean() + lm, atol=1e-12)
    check(ok, "S − среднее слоя × канала за окно + среднее слоя (цикл в тесте)")
    p, S = docs["p_on_topic"].to_numpy(), docs["S"].to_numpy()
    r = sr.deconvolution_weighted(key, p, S, w, size)
    check(np.array_equal(r["deconv"], am.deconv(key, p, S, size, w), equal_nan=True), "взвешенная деконволюция бит в бит = deconv сетки с w")
    one = sr.deconvolution_series_weighted(docs, np.ones(n), start=days[0], end=days[-1])
    base = sr.deconvolution_series(docs, start=days[0], end=days[-1])
    check(one.equals(base), "единичные веса: ряд = deconvolution_series во всех колонках")
    und = pd.DataFrame({"actor_type": ["government"] * 4 + ["mass"] * 3, "channel_or_portal": ["@a"] * 7,
                        "local_day": ["2025-12-01"] * 3 + ["2025-12-02"] + ["2025-12-01"] * 2 + ["2025-12-02"],
                        "p_on_topic": [0.9, 0.2, 0.6, 0.35, 0.8, 0.3, 0.77], "S": [0.4, -0.2, 0.1, 0.81, 0.3, -0.5, 0.81]})
    uw = sr.deconvolution_series_weighted(und, np.ones(7))
    check(uw.equals(sr.deconvolution_series(und)) and np.isnan(at(uw, "S_mass", "2025-12-02")) and bool(at(uw, "S_gov_degenerate", "2025-12-02")),
          "a − b ≤ GAP_MIN (входы D1): взвешенный ряд пуст и вырожден, как deconvolution_series")
    ws = sr.deconvolution_series_weighted(docs, w, start=days[0], end=days[-1])
    want = am.deconv(key, p, S, size, w).reshape(3, T)
    check(all(np.array_equal(ws[sr.SERIES_NAMES[k]].to_numpy(), want[i]) for i, k in enumerate(sr.LAYERS)), "ряд equal weights по слоям = сетке")
    check(not ws["S_mass"].equals(base["S_mass"]), "веса каналов меняют ряд (контроль)")
    sd = synth(600, seed=13)
    built = sr.build_all(sd, FINAL, threshold=0.6, news={"@media_b", "@unused_news"})
    check(built["deconvolution:floor"].equals(sr.floor_variant(sr.deconvolution_series(sd))), "build_all: floor = floor_variant(deconvolution_series)")
    check(built["deconvolution:equal_weights"].equals(sr.carry_forward(sr.deconvolution_series_weighted(sd, sr.channel_weights(sd)))),
          "build_all: equal weights = перенос взвешенного ряда с весами каналов")
    check(built["deconvolution:channel_fe"].equals(sr.carry_forward(sr.deconvolution_series(sd.assign(S=sr.within_channel_S(sd))))),
          "build_all: channel FE = перенос деконволюции S внутри канала")
    check(not built["deconvolution:channel_fe"]["S_mass"].equals(built["deconvolution"]["S_mass"])
          and not built["deconvolution:equal_weights"]["S_gov"].equals(built["deconvolution"]["S_gov"]), "варианты отличаются от основного ряда (контроль)")
    dg, sn = sr.deconvolution_diagnostics(built), sr.sanity(sd, built)
    names = ("deconvolution:floor", "deconvolution:equal_weights", "deconvolution:channel_fe")
    check(all(k in dg and k in sn["variants"] for k in names), "диагностика и сводка видят три варианта (run_variants берёт их из сводки)")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="sentiment_series_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Дневные ряды тональности и варианты робастности")
        print("=" * 78)
        try:
            _sr()
        except ImportError as exc:
            check(False, f"sentiment_series импортируется ({exc})")
        else:
            r1_provenance()
            r2_weighted_mean()
            r3_carry()
            r4_threshold()
            r5_variants()
            r6_weekly()
            r7_refusals()
            r8_sanity()
            r9_deconvolution()
            r10_alpha_key()
            r11_subset_diagnostics()
            d1_degenerate()
            d2_floor_variant()
            r12_offtopic()
            r13_channel_variants()
            n1_mutants()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_sentiment_series(tmp_path: Path) -> None:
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
