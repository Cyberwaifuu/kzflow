# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import contextlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
from loguru import logger  # noqa: E402

import filter_and_annotate as fa  # noqa: E402
import parquet_io as pio  # noqa: E402

CORPUS_V4 = PROJECT_ROOT / "data" / "filtered" / "all_documents_v4.parquet"

# Каталог артефактов текущего прогона: его задаёт только main().
OUT_DIR: Path | None = None
FAILURES: list[str] = []

POST_COLS = ["id", "channel", "date", "text", "actor_type", "views", "forwards", "replies_count"]
COMMENT_COLS = ["id", "parent_post_id", "channel", "date", "text", "actor_type", "user_hash"]

# Новые колонки и их типы Arrow - литералом, из спецификации.
NEW_FIELDS: list[tuple[str, pa.DataType]] = [
    ("n_keywords_self", pa.int64()),
    ("parent_keyword_pass", pa.bool_()),
    ("keyword_pass", pa.bool_()),
]

# Ожидание по синтетическому входу (build_input): source_id -> (keyword_pass,
# parent_keyword_pass, n_keywords_self, kept_reason). None = пусто.
EXPECTED: dict[str, tuple[bool, bool | None, int, str]] = {
    "@gov:1": (True, None, 3, "self"),        # инфляция, курс, тенге
    "@gov:2": (False, None, 0, ""),           # погода; дубль @gov:3 схлопнут
    "@blog:7": (True, None, 2, "self"),       # доллар, бюджет
    "@blog:8": (False, None, 0, ""),
    "@news:201": (True, True, 0, "parent"),   # родитель - «тарифы»
    "@news:202": (False, False, 0, ""),       # родитель - футбол
    "@news:203": (True, False, 1, "self"),    # свой ключ «налоги»
    "@news:204": (False, None, 0, ""),        # сирота
    "@news:205": (True, None, 1, "orphan_self"),  # сирота со своим «доллар»
    "@news:206": (False, None, 0, ""),        # сирота без parent_post_id
    "@gov:301": (True, True, 0, "parent"),
    "@gov:302": (False, False, 0, ""),
    "@gov:303": (True, True, 1, "both"),      # родитель экономический + «инфляция»
}


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def post(pid, channel, date, text, actor="government"):
    return {"id": pid, "channel": channel, "date": date, "text": text,
            "actor_type": actor, "views": 10, "forwards": 1, "replies_count": 0}


def comment(cid, parent, channel, date, text):
    return {"id": cid, "parent_post_id": parent, "channel": channel, "date": date,
            "text": text, "actor_type": "mass", "user_hash": f"h{cid}"}


def write(rows: list[dict], cols: list[str], path: Path) -> None:
    pio.to_parquet(pd.DataFrame(rows, columns=cols), path, index=False)


def build_input(d: Path) -> Path:
    """Сырьё со всеми типами документов. / Барлық құжат түрлері бар шикі деректер."""
    src = d / "raw"
    src.mkdir(parents=True)
    write([
        post(1, "@gov", "2026-03-01T09:00:00+00:00", "Инфляция и курс тенге снова в новостях"),
        post(2, "@gov", "2026-03-02T09:00:00+00:00", "Сегодня хорошая погода в городе"),
        # Тот же текст, тот же канал и местный день -> дубль @gov:2.
        post(3, "@gov", "2026-03-02T12:00:00+00:00", "Сегодня хорошая погода в городе"),
        post(4, "@gov", "2026-03-03T09:00:00+00:00", "Ок"),                  # короче MIN_CHARS
        post(5, "@gov", "2025-11-15T10:00:00+00:00", "Сегодня хорошая погода в ноябре"),  # вне окна
    ], POST_COLS, src / "gov_posts.parquet")
    write([
        post(7, "@blog", "2026-03-04T09:00:00+00:00", "Обзор рынка: доллар и бюджет", actor="blogger"),
        post(8, "@blog", "2026-03-04T10:00:00+00:00", "Новый клип вышел сегодня утром", actor="blogger"),
    ], POST_COLS, src / "blog_posts.parquet")
    write([
        post(100, "@news", "2026-03-05T09:00:00+00:00", "Правительство обсудило тарифы и инфляцию",
             actor="news_source"),
        post(101, "@news", "2026-03-05T10:00:00+00:00", "Футбольный матч прошёл вчера вечером",
             actor="news_source"),
    ], POST_COLS, src / "news_news_posts.parquet")
    write([
        comment(201, 100, "@news", "2026-03-05T11:00:00+00:00", "Согласен полностью, так и есть"),
        comment(202, 101, "@news", "2026-03-05T11:05:00+00:00", "Отличная игра была, молодцы ребята"),
        comment(203, 101, "@news", "2026-03-05T11:10:00+00:00", "Лучше бы про налоги писали"),
        comment(204, 999, "@news", "2026-03-05T11:15:00+00:00", "Ничего не понятно, объясните"),
        comment(205, 999, "@news", "2026-03-05T11:20:00+00:00", "А доллар сколько будет завтра?"),
        comment(206, None, "@news", "2026-03-05T11:25:00+00:00", "Просто комментарий без родителя"),
    ], COMMENT_COLS, src / "news_comments.parquet")
    write([
        comment(301, 1, "@gov", "2026-03-01T10:00:00+00:00", "Спасибо за новость"),
        comment(302, 2, "@gov", "2026-03-02T10:00:00+00:00", "Да, погода отличная сегодня"),
        comment(303, 1, "@gov", "2026-03-01T11:00:00+00:00", "Инфляция опять растёт"),
    ], COMMENT_COLS, src / "gov_comments.parquet")
    return src


def run_build(src: Path, out: Path) -> dict:
    return fa.run(input_dir=src, output=out, argv=["test"])


def as_opt(value) -> bool | None:
    """Значение nullable bool из parquet -> True / False / None."""
    return None if pd.isna(value) else bool(value)


def new_field_types(path: Path) -> dict[str, pa.DataType]:
    schema = pio.read_schema(path)
    return {name: schema.field(name).type for name, _ in NEW_FIELDS if name in schema.names}


def k1_evidence_columns() -> None:
    print("\nK1. Документы без ключей остаются; колонки на каждом типе документа")
    d = case_dir("k1")
    out = d / "out" / "corpus.parquet"
    run_build(build_input(d), out)
    corpus = pio.read_parquet(out).set_index("source_id")

    check(set(corpus.index) == set(EXPECTED),
          f"в корпусе ровно 13 ожидаемых документов окна (получено {sorted(corpus.index)})")
    for sid, (kp, parent, n, _) in EXPECTED.items():
        if sid not in corpus.index:
            check(False, f"{sid}: нет в корпусе")
            continue
        row = corpus.loc[sid]
        got = (as_opt(row.get("keyword_pass")), as_opt(row.get("parent_keyword_pass")),
               None if pd.isna(row.get("n_keywords_self")) else int(row.get("n_keywords_self")))
        check(got == (kp, parent, n),
              f"{sid}: keyword_pass={kp}, parent_keyword_pass={parent}, n_keywords_self={n} "
              f"(получено {got})")
    # Число ключей - по документу: ключ из обоих словарей не удваивается.
    ok = all(
        int(r["n_keywords_self"]) == len(set(r["matched_keywords_ru"]) | set(r["matched_keywords_kz"]))
        for _, r in corpus.iterrows()
    ) if "n_keywords_self" in corpus.columns else False
    check(ok, "n_keywords_self = |ключи ru ∪ ключи kz| в каждой строке")


def k2_nothing_lost() -> None:
    print("\nK2. Между minlen и записью ничего не теряется")
    d = case_dir("k2")
    out = d / "out" / "corpus.parquet"
    report = run_build(build_input(d), out)
    full = pio.read_parquet(fa.derive_output_paths(out)[1])

    # 16 контент-строк: 5 + 2 поста, 6 + 3 комментария (news-посты - справочник).
    check(report["total_raw"] == 16, f"прочитано 16 контент-документов (получено {report['total_raw']})")
    check(report["after_minlen_filter"] == 15, f"minlen прошли 15 (получено {report['after_minlen_filter']})")
    check(report["after_dedup"] == 14 and len(full) == 14,
          f"окно сбора = 15 − 1 дубль = 14 (отчёт {report['after_dedup']}, файл {len(full)})")
    check(report["after_analysis_window"] == 13, f"аналитическое окно — 13 (получено {report['after_analysis_window']})")
    check("@gov:5" in set(full["source_id"]), "документ вне окна без ключей — в файле окна сбора")
    row5 = full[full["source_id"] == "@gov:5"]
    check(len(row5) == 1 and not bool(row5.iloc[0]["keyword_pass"]),
          "и у него keyword_pass = False")
    check("@gov:4" not in set(full["source_id"]), "короткий текст («Ок») не входит — minlen действует")
    check("@gov:3" not in set(full["source_id"]), "дубль поста в тот же день не входит — дедуп действует")
    check(report["dedup_removed"]["by_text_hash_posts_within_channel_and_local_day"] == 1,
          "дубль поста без ключей посчитан в дедупе")


def k3_schema() -> None:
    print("\nK3. Схема Arrow = схема v4 + три колонки после matched_keywords_kz")
    d = case_dir("k3")
    out = d / "out" / "corpus.parquet"
    run_build(build_input(d), out)
    v4 = [(f.name, f.type) for f in pio.read_schema(CORPUS_V4)]
    at = [n for n, _ in v4].index("matched_keywords_kz") + 1
    want = v4[:at] + NEW_FIELDS + v4[at:]
    for label, path in (("корпус", out), ("окно сбора", fa.derive_output_paths(out)[1])):
        got = [(f.name, f.type) for f in pio.read_schema(path)]
        check(got == want, f"{label}: поля и типы = v4 + {[n for n, _ in NEW_FIELDS]}")


def k4_degenerate() -> None:
    print("\nK4. Вырожденный вход")
    want = dict(NEW_FIELDS)

    d = case_dir("k4_posts_only")
    src = d / "raw"
    src.mkdir()
    write([post(1, "@gov", "2026-03-01T09:00:00+00:00", "Инфляция и курс тенге снова в новостях"),
           post(2, "@gov", "2026-03-02T09:00:00+00:00", "Сегодня хорошая погода в городе")],
          POST_COLS, src / "gov_posts.parquet")
    out = d / "out" / "corpus.parquet"
    run_build(src, out)
    corpus = pio.read_parquet(out)
    check(len(corpus) == 2, f"только посты: оба в корпусе (получено {len(corpus)})")
    check(new_field_types(out) == want,
          f"только посты: parent_keyword_pass весь пустой, но тип bool ({new_field_types(out)})")

    d = case_dir("k4_all_rejected")
    src = d / "raw"
    src.mkdir()
    write([post(2, "@gov", "2026-03-02T09:00:00+00:00", "Сегодня хорошая погода в городе")],
          POST_COLS, src / "gov_posts.parquet")
    write([post(101, "@news", "2026-03-05T10:00:00+00:00", "Футбольный матч прошёл вчера вечером",
                actor="news_source")], POST_COLS, src / "news_news_posts.parquet")
    write([comment(202, 101, "@news", "2026-03-05T11:05:00+00:00", "Отличная игра была, молодцы ребята")],
          COMMENT_COLS, src / "news_comments.parquet")
    out = d / "out" / "corpus.parquet"
    run_build(src, out)
    corpus = pio.read_parquet(out)
    check(len(corpus) == 2 and not corpus["keyword_pass"].astype(bool).any()
          if "keyword_pass" in corpus.columns else False,
          f"все без ключей: корпус не пуст, 2 документа, keyword_pass везде False (строк {len(corpus)})")

    d = case_dir("k4_empty")
    src = d / "raw"
    src.mkdir()
    out = d / "out" / "corpus.parquet"
    report = run_build(src, out)
    check(report["after_analysis_window"] == 0 and len(pio.read_parquet(out)) == 0,
          "пустой каталог: прогон проходит, корпус пуст")
    check(new_field_types(out) == want, f"пустой каталог: типы новых колонок заданы ({new_field_types(out)})")

    d = case_dir("k4_one_row")
    src = d / "raw"
    src.mkdir()
    write([comment(204, 999, "@news", "2026-03-05T11:15:00+00:00", "Ничего не понятно, объясните")],
          COMMENT_COLS, src / "news_comments.parquet")
    out = d / "out" / "corpus.parquet"
    run_build(src, out)
    corpus = pio.read_parquet(out)
    check(len(corpus) == 1 and "keyword_pass" in corpus.columns
          and not bool(corpus.iloc[0]["keyword_pass"])
          and as_opt(corpus.iloc[0]["parent_keyword_pass"]) is None,
          "одна строка (сирота без ключей): в корпусе, keyword_pass=False, parent_keyword_pass пуст")


def k5_report() -> None:
    print("\nK5. Отчёт прогона")
    d = case_dir("k5")
    out = d / "out" / "corpus.parquet"
    report = run_build(build_input(d), out)
    gate = report.get("keyword_gate", {})
    check(gate.get("applied") is False, "keyword_gate.applied = False: фильтр не применяется")
    # Литералы из EXPECTED (окно): government 1/1, blogger 1/1, mass 5/4.
    want = {"government": {"true": 1, "false": 1}, "blogger": {"true": 1, "false": 1},
            "mass": {"true": 5, "false": 4}}
    check(gate.get("keyword_pass_by_actor") == want,
          f"keyword_pass по слоям в окне = {want} (получено {gate.get('keyword_pass_by_actor')})")
    # До дедупа: 7 прошли, 8 нет (6 в окне + дубль @gov:3 + @gov:5 вне окна).
    check(gate.get("keyword_pass_prededup") == {"true": 7, "false": 8},
          f"до дедупа 7 / 8 (получено {gate.get('keyword_pass_prededup')})")
    check(gate.get("parent_keyword_pass_comments") == {"true": 3, "false": 3, "null": 3},
          f"parent_keyword_pass у комментариев 3 / 3 / 3 пустых (получено {gate.get('parent_keyword_pass_comments')})")
    check(gate.get("n_keywords_self") == {"0": 8, "1": 3, "2": 1, "3": 1, "4+": 0},
          f"распределение n_keywords_self (получено {gate.get('n_keywords_self')})")
    check(report.get("posts_kept_by_keyword") == 2,
          f"posts_kept_by_keyword — только прошедшие посты: 2 (получено {report.get('posts_kept_by_keyword')})")
    cr = report.get("comment_retention_path", {})
    got = {k: cr.get(k) for k in ("kept_by_parent_only", "kept_by_self_only", "kept_by_both",
                                  "kept_by_orphan_self", "not_passed")}
    check(got == {"kept_by_parent_only": 2, "kept_by_self_only": 1, "kept_by_both": 1,
                  "kept_by_orphan_self": 1, "not_passed": 4},
          f"пути удержания комментариев 2/1/1/1, не прошли 4 (получено {got})")
    check("after_keyword_filter" not in report,
          "в отчёте нет after_keyword_filter: фильтра нет, число жило бы как ложный этап")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            fa._print_summary(report)
        printed = buf.getvalue()
    except Exception as exc:  # noqa: BLE001
        printed = f"ОШИБКА {type(exc).__name__}: {exc}"
    line = next((ln.strip() for ln in printed.splitlines() if "keyword_pass" in ln), "")
    check(bool(line), f"_print_summary печатает keyword_pass ({line or printed[-120:]!r})")


def k6_kept_reason() -> None:
    print("\nK6. kept_reason в raw_metadata: смысл прежний, у непрошедших — пусто")
    d = case_dir("k6")
    out = d / "out" / "corpus.parquet"
    run_build(build_input(d), out)
    corpus = pio.read_parquet(out).set_index("source_id")
    got = {sid: json.loads(corpus.loc[sid, "raw_metadata"]).get("kept_reason")
           for sid in EXPECTED if sid in corpus.index}
    want = {sid: exp[3] for sid, exp in EXPECTED.items()}
    check(got == want, f"kept_reason по всем 13 документам = ожидаемому (расхождения: "
                       f"{ {k: (got.get(k), v) for k, v in want.items() if got.get(k) != v} })")


def main(out_dir: Path | None = None) -> None:
    """Все случаи в out_dir (None - новый временный каталог). Провал - AssertionError."""
    global OUT_DIR
    prev_out = OUT_DIR
    FAILURES.clear()
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="keyword_evidence_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Корпус v5: ключевые слова — признаки, а не фильтр")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)

        k1_evidence_columns()
        k2_nothing_lost()
        k3_schema()
        k4_degenerate()
        k5_report()
        k6_kept_reason()

        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_keyword_evidence(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты в tmp_path. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Скрипт владеет процессом: консоль в utf-8, без стандартного sink'а loguru.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
