# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

OUT_DIR: Path | None = None
FAILURES: list[str] = []
FINAL = {"stage": "final", "calibration": "per_region_platt", "usage": "weights for daily series"}
DAYS = ["2025-12-01", "2025-12-02", "2025-12-03", "2025-12-05", "2025-12-08"]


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


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _sr():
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
                     "S": float(rng.uniform(-1, 1)), "coordinated": bool(layer == "mass" and i % 5 == 0)})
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
    pq.write_table(t.replace_schema_metadata({b"relevance_v0": json.dumps({"calibration": "other"}).encode()}), d / "v0.parquet")
    pq.write_table(t.replace_schema_metadata({b"relevance_final": json.dumps(FINAL).encode()}), d / "final.parquet")
    check(raises(sr.relevance_provenance, sr.relevance_meta(d / "v0.parquet")) is not None,
          "файл с ключом relevance_v0 → отказ, даже без флага калибровки")
    check(raises(sr.relevance_provenance, sr.relevance_meta(d / "final.parquet")) is None, "файл финальных оценок → принято")
    import relevance_score as rs
    md = {"stage": rs.STAGE, "calibration": rs.CALIBRATION_FLAG, "usage": rs.USAGE}
    pq.write_table(t.replace_schema_metadata({rs.METADATA_KEY: json.dumps(md).encode()}), d / "v1.parquet")
    check(rs.METADATA_KEY in sr.META_KEYS and raises(sr.relevance_provenance, sr.relevance_meta(d / "v1.parquet")) is None,
          "файл скоринга v1 (ключ, stage, калибровка и использование из relevance_score) → принято")
    pq.write_table(t.replace_schema_metadata({rs.METADATA_KEY: json.dumps({**md, "stage": None}).encode()}), d / "v1x.parquet")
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
           "host:news": docs[(docs["actor_type"] != "mass") | (docs["channel_or_portal"] == "@media_b")],
           "host:blogger": docs[(docs["actor_type"] != "mass") | (docs["channel_or_portal"] == "@blog_a")]}
    for name, d in sub.items():
        ok = all(same(at(built[name], sr.SERIES_NAMES[lay], day), expected(d, lay, day))
                 for lay in sr.LAYERS for day in DAYS if not (lay == "government" and day in ("2025-12-03",)))
        check(ok, f"{name} = ряд на подмножестве теста")
    check(set(built) == {"main", "hard_threshold", "ru_only", "weekly", "gov_three_bodies", "no_coordinated",
                         "host:blogger", "host:news"}, f"все варианты построены {sorted(built)}")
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
            d1_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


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
