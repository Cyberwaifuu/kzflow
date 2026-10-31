# -*- coding: utf-8 -*-
from __future__ import annotations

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
from loguru import logger  # noqa: E402

import config as cfg  # noqa: E402
import filter_and_annotate as fa  # noqa: E402
import parquet_io as pio  # noqa: E402

# Каталог артефактов текущего прогона: его задаёт только main() и возвращает
# прежнее значение в finally. None вне прогона.
OUT_DIR: Path | None = None

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []

POST_COLS = ["id", "channel", "date", "text", "actor_type", "views", "forwards", "replies_count"]
COMMENT_COLS = ["id", "parent_post_id", "channel", "date", "text", "actor_type", "user_hash"]


def _capture(message) -> None:
    CAPTURED.append((message.record["level"].name, message.record["message"]))


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def mark() -> int:
    return len(CAPTURED)


def since(m: int) -> list[tuple[str, str]]:
    return CAPTURED[m:]


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def post(pid, channel, date, text, actor="government", replies=0):
    return {"id": pid, "channel": channel, "date": date, "text": text,
            "actor_type": actor, "views": 10, "forwards": 1, "replies_count": replies}


def comment(cid, parent, channel, date, text):
    return {"id": cid, "parent_post_id": parent, "channel": channel, "date": date,
            "text": text, "actor_type": "mass", "user_hash": f"h{cid}"}


# Синтетический вход
def build_input(d: Path) -> Path:
    """Каталог сырья, покрывающий все проверяемые случаи."""
    src = d / "raw"
    src.mkdir(parents=True, exist_ok=True)

    posts = [
        # Общий для RU и KZ ключ «доллар» - ровно в двух документах (C3).
        post(1, "@alpha", "2026-03-01T09:00:00+00:00", "Курс доллара снова вырос, инфляция давит"),
        post(2, "@alpha", "2026-03-02T09:00:00+00:00", "Доллар и бюджет: что будет с тарифами"),
        # Вечер по UTC -> следующий день в Астане (C5).
        post(3, "@alpha", "2026-03-05T20:30:00+00:00", "Вечерний обзор: инфляция и цены на бензин"),
        # Одинаковый текст в одном канале и одном дне -> один из них дубль (C4).
        post(4, "@alpha", "2026-03-07T08:00:00+00:00", "Цены на газ выросли за месяц"),
        post(5, "@alpha", "2026-03-07T12:00:00+00:00", "Цены на газ выросли за месяц"),
        # 19:00 UTC - это уже 8 марта по Астане: тот же текст, но другой местный
        # день, поэтому дублем он считаться не должен.
        post(11, "@alpha", "2026-03-07T19:30:00+00:00", "Цены на газ выросли за месяц"),
        # Тот же текст в другом канале -> это не дубль (C4).
        post(6, "@beta", "2026-03-07T08:30:00+00:00", "Цены на газ выросли за месяц"),
        # Слишком длинный документ -> обрезка (C7).
        post(7, "@alpha", "2026-03-09T10:00:00+00:00", "Инфляция. " + ("тариф ЖКХ данные. " * 2000)),
        # Непарсимая дата (C8).
        post(8, "@alpha", "не-дата", "Налоги и бюджет региона обсудили"),
        # Вне аналитического окна, но дата валидна (C8: не путать с непарсимой).
        post(9, "@alpha", "2025-11-15T10:00:00+00:00", "Ноябрьский обзор: инфляция и тарифы"),
        # --- Края окна по календарю Астаны (C11) ---
        # 30.11 19:30 UTC = 01.12 00:30 Астаны -> входит (по UTC-членству не входило).
        post(20, "@alpha", "2025-11-30T19:30:00+00:00", "Ночной обзор: инфляция и курс тенге"),
        # 30.11 18:30 UTC = 30.11 23:30 Астаны -> не входит ни по какому основанию.
        post(21, "@alpha", "2025-11-30T18:30:00+00:00", "Вечерний обзор: инфляция и бюджет"),
        # 31.08 20:00 UTC = 01.09 01:00 Астаны -> выходит (по UTC-членству входило).
        post(22, "@alpha", "2026-08-31T20:00:00+00:00", "Поздний обзор: тарифы и цены"),
        # 31.08 18:00 UTC = 31.08 23:00 Астаны -> остаётся в окне.
        post(23, "@alpha", "2026-08-31T18:00:00+00:00", "Дневной обзор: налоги и бюджет"),
        # Без ключевых слов - отсеивается фильтром.
        post(10, "@alpha", "2026-03-10T10:00:00+00:00", "Сегодня хорошая погода в городе"),
    ]
    pio.to_parquet(pd.DataFrame(posts, columns=POST_COLS), src / "alpha_posts.parquet", index=False)
    pio.to_parquet(pd.DataFrame(
        [post(6, "@beta", "2026-03-07T08:30:00+00:00", "Цены на газ выросли за месяц")],
        columns=POST_COLS,
    ), src / "beta_posts.parquet", index=False)

    # Новостной канал - только справочник тем для комментариев.
    pio.to_parquet(pd.DataFrame(
        [post(100, "@qumash", "2026-03-08T10:00:00+00:00",
              "Правительство обсудило тарифы и инфляцию", actor="news_source", replies=2)],
        columns=POST_COLS,
    ), src / "qumash_news_posts.parquet", index=False)

    # Один и тот же текст комментария в двух разных каналах -> оба должны выжить (C4).
    same = "Согласен, цены растут каждый месяц"
    pio.to_parquet(pd.DataFrame(
        [
            comment(201, 100, "@qumash", "2026-03-08T11:00:00+00:00", same),
            comment(202, 100, "@qumash", "2026-03-08T11:05:00+00:00", "Тарифы это грабёж честное слово"),
        ],
        columns=COMMENT_COLS,
    ), src / "qumash_comments.parquet", index=False)
    pio.to_parquet(pd.DataFrame(
        [comment(301, 999, "@beta", "2026-03-08T12:00:00+00:00", same)],
        columns=COMMENT_COLS,
    ), src / "beta_comments.parquet", index=False)
    return src


def run_build(src: Path, out: Path, **kw) -> dict:
    return fa.run(input_dir=src, output=out, argv=["test"], **kw)


# C1 / C2. Записи по умолчанию и отказ от перезаписи
def c1_dry_run_writes_nothing() -> None:
    print("\nC1. --dry-run не пишет ничего (находка 1)")
    d = case_dir("c1")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    corpus, full, report_path = fa.derive_output_paths(out)

    m = mark()
    report = run_build(src, out, dry_run=True)

    check(not corpus.exists(), "корпус не создан")
    check(not full.exists(), "файл полного окна не создан")
    check(not report_path.exists(), "отчёт не создан")
    check(not out.parent.exists() or not any(out.parent.iterdir()),
          "в каталоге вывода не появилось ни одного файла")
    check(report["run_identity"]["dry_run"] is True, "в отчёте отмечено dry_run=True")
    check(report["after_analysis_window"] > 0,
          f"при этом расчёт выполнен полностью ({report['after_analysis_window']} документов)")
    check(any(lvl == "WARNING" and "НИЧЕГО НЕ ЗАПИСАНО" in t for lvl, t in since(m)),
          "в логе явно сказано, что запись не выполнялась")


def c2_default_v3_and_no_overwrite() -> None:
    print("\nC2. Вывод по умолчанию — v3; перезапись только с --force (находка 1)")
    check(fa.DEFAULT_OUT_PARQUET.name == "all_documents_v3.parquet",
          f"путь по умолчанию — {fa.DEFAULT_OUT_PARQUET.name}")
    check(fa.DEFAULT_OUT_PARQUET != fa.FROZEN_V1,
          "путь по умолчанию НЕ равен замороженному all_documents.parquet")
    args = fa.parse_args([])
    check(args.output == fa.DEFAULT_OUT_PARQUET, "argparse без аргументов даёт тот же v3")
    check(args.dry_run is False and args.force is False, "--dry-run/--force по умолчанию выключены")
    check(args.input_dir == fa.RAW_TG_DIR, "--input-dir по умолчанию — data/raw/telegram")

    corpus, full, rep = fa.derive_output_paths(fa.DEFAULT_OUT_PARQUET)
    check(full.name == "all_documents_v3_collection_window.parquet",
          f"файл окна сбора → {full.name}")
    check(rep.name == "all_documents_v3_report.json", f"отчёт → {rep.name}")
    check(fa.FROZEN_V1.name not in (corpus.name, full.name, rep.name),
          "ни один артефакт по умолчанию не носит имя v1")

    d = case_dir("c2")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    first = run_build(src, out)
    corpus, full, rep = fa.derive_output_paths(out)
    check(corpus.exists() and full.exists() and rep.exists(), "первый прогон записал все три файла")
    before = corpus.read_bytes()

    raised = None
    m = mark()
    try:
        run_build(src, out)
    except fa.OutputExistsError as exc:
        raised = str(exc)
    check(raised is not None, "повторный прогон без --force → OutputExistsError")
    check(raised is not None and "ничего не записано" in raised.lower(),
          "сообщение говорит, что ничего не записано")
    check(raised is not None and "--force" in raised, "сообщение называет --force")
    check(corpus.read_bytes() == before, "существующий корпус не тронут")

    second = run_build(src, out, force=True)
    check(second["run_identity"]["run_id"] != first["run_identity"]["run_id"],
          "с --force прогон проходит и получает новый run_id")

    # Отдельно: попытка целиться в замороженный v1 - громкое предупреждение.
    m = mark()
    try:
        fa.check_outputs_free([fa.FROZEN_V1], force=True)
    except fa.OutputExistsError:
        pass
    check(any(lvl == "WARNING" and "ЗАМОРОЖЕННЫЙ КОРПУС v1" in t for lvl, t in since(m)),
          "нацеливание на v1 сопровождается предупреждением")


# C3. Общий ключ считается один раз
def c3_shared_keyword_counted_once() -> None:
    print("\nC3. Общий для RU/KZ ключ — один раз на документ (находка 10)")
    ru, kz = fa.load_keywords()
    shared = sorted(set(ru) & set(kz))
    check(len(shared) >= 10, f"в словарях есть общие ключи: {len(shared)}")
    check("доллар" in shared, "«доллар» есть в обоих словарях")

    d = case_dir("c3")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    report = run_build(src, out)

    corpus = pio.read_parquet(out)
    top = dict(report["top_keywords"])
    docs_with = sum(
        1 for ru_l, kz_l in zip(corpus["matched_keywords_ru"], corpus["matched_keywords_kz"])
        if "доллар" in set(ru_l) | set(kz_l)
    )
    check(docs_with == 2, f"«доллар» встречается ровно в 2 документах корпуса (найдено {docs_with})")
    check(top.get("доллар") == docs_with,
          f"счётчик = {top.get('доллар')}, а не удвоенный {docs_with * 2}")

    for kw, cnt in report["top_keywords"]:
        n_docs = sum(
            1 for ru_l, kz_l in zip(corpus["matched_keywords_ru"], corpus["matched_keywords_kz"])
            if kw in set(ru_l) | set(kz_l)
        )
        if cnt != n_docs:
            check(False, f"ключ «{kw}»: счётчик {cnt} != документов {n_docs}")
            return
    check(True, "по ВСЕМ ключам топа счётчик равен числу документов")


# C4. Дедуп текста только для постов, в пределах канал+день
def c4_dedup_semantics() -> None:
    print("\nC4. Дедупликация: комментарии по тексту не режем (находка 23)")
    d = case_dir("c4")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    report = run_build(src, out)
    corpus = pio.read_parquet(out)

    same = "Согласен, цены растут каждый месяц"
    twins = corpus[corpus["text"] == same]
    check(len(twins) == 2, f"оба одинаковых комментария выжили (найдено {len(twins)})")
    check(set(twins["channel_or_portal"]) == {"@qumash", "@beta"},
          "и они из разных каналов")
    dd = report["dedup_removed"]
    check(dd["comment_text_repeats_kept_on_purpose"] == 1,
          f"повтор текста среди комментариев зафиксирован числом ({dd['comment_text_repeats_kept_on_purpose']})")

    gas = corpus[corpus["text"] == "Цены на газ выросли за месяц"]
    check(len(gas) == 3, f"из четырёх одинаковых постов остались 3 (найдено {len(gas)})")
    check(sorted(gas["channel_or_portal"]) == ["@alpha", "@alpha", "@beta"],
          "схлопнулся дубль внутри @alpha за один местный день")
    check(sorted(gas["local_day"]) == ["2026-03-07", "2026-03-07", "2026-03-08"],
          "повтор в другом местном дне и в другом канале сохранён")
    check(dd["by_text_hash_posts_within_channel_and_local_day"] == 1,
          f"счётчик постовых текст-дублей = 1 (получено {dd['by_text_hash_posts_within_channel_and_local_day']})")
    check("by_text_hash" not in dd, "старый общий ключ by_text_hash из отчёта убран")
    check(isinstance(dd.get("policy"), str) and "комментарии" in dd["policy"].lower(),
          "политика дедупликации записана в отчёт словами")


# C5. День Астаны
def c5_astana_day() -> None:
    print("\nC5. Вечерний UTC-документ попадает в правильный день Астаны (находка 19)")
    from datetime import datetime, timezone
    check(cfg.local_day(datetime(2026, 3, 1, 20, 30, tzinfo=timezone.utc)) == "2026-03-02",
          "20:30 UTC 1 марта → 2 марта по Астане")
    check(cfg.local_day(datetime(2026, 3, 1, 18, 30, tzinfo=timezone.utc)) == "2026-03-01",
          "18:30 UTC 1 марта → всё ещё 1 марта")

    d = case_dir("c5")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    report = run_build(src, out)
    corpus = pio.read_parquet(out)

    evening = corpus[corpus["date"] == "2026-03-05T20:30:00+00:00"]
    check(len(evening) == 1, "вечерний документ в корпусе")
    check(len(evening) == 1 and evening.iloc[0]["local_day"] == "2026-03-06",
          f"его local_day = 2026-03-06 (получено {evening.iloc[0]['local_day'] if len(evening) else '—'})")
    check("2026-03-06" in report["by_day"], "by_day использует местный день")
    check("2026-03-06" not in report["by_day_utc"] and "2026-03-05" in report["by_day_utc"],
          "by_day_utc рядом и показывает старую, UTC-привязку")
    db = report["day_bucketing"]
    check(db["documents_on_different_day_vs_utc"] >= 1,
          f"разница между схемами зафиксирована числом ({db['documents_on_different_day_vs_utc']})")
    check("UTC+5" in db["timezone"], f"часовой пояс назван: {db['timezone']}")
    check(corpus["date"].str.contains("+00:00", regex=False).all(),
          "сами даты по-прежнему хранятся в UTC и не преобразованы")


# C6. Нечитаемый вход роняет прогон
def c6_unreadable_input_fails() -> None:
    print("\nC6. Нечитаемый входной файл роняет прогон (находка 17)")
    d = case_dir("c6")
    src = build_input(d)
    (src / "delta_posts.parquet").write_bytes(b"PAR1 this is not a parquet file at all")
    out = d / "out" / "all_documents_v3.parquet"
    corpus, full, rep = fa.derive_output_paths(out)

    m = mark()
    raised = None
    try:
        run_build(src, out)
    except fa.UnreadableInputError as exc:
        raised = str(exc)

    check(raised is not None, "прогон упал с UnreadableInputError")
    check(raised is not None and "delta_posts.parquet" in raised, "назван конкретный файл")
    check(not corpus.exists() and not full.exists() and not rep.exists(),
          "ни один артефакт не записан")
    errs = [t for lvl, t in since(m) if lvl == "ERROR"]
    check(any("ПРОГОН ОСТАНОВЛЕН" in t for t in errs), "ERROR говорит об остановке прогона")
    check(any("delta_posts.parquet" in t for t in errs), "ERROR называет файл")

    # Тот же вход без битого файла проходит - значит падение вызвано именно им.
    (src / "delta_posts.parquet").unlink()
    ok = run_build(src, out)
    check(ok["after_analysis_window"] > 0, "после удаления битого файла прогон проходит")
    check(ok["unreadable_input_files"] == [], "в отчёте список нечитаемых файлов пуст")


# C7. Обрезка
def c7_truncation() -> None:
    print("\nC7. MAX_CHARS=20000, обрезка видна и истинная длина сохранена (находка 18)")
    check(fa.MAX_CHARS == 20000, f"MAX_CHARS = {fa.MAX_CHARS}")
    check(fa.MAX_CHARS > 7104, "потолок выше наблюдённого максимума 7 104 символа")

    d = case_dir("c7")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    m = mark()
    report = run_build(src, out)
    corpus = pio.read_parquet(out)

    check("char_length_original" in corpus.columns, "в схеме есть char_length_original")
    long_doc = corpus[corpus["char_length_original"] > fa.MAX_CHARS]
    check(len(long_doc) == 1, f"ровно один документ обрезан (найдено {len(long_doc)})")
    if len(long_doc):
        row = long_doc.iloc[0]
        check(row["char_length"] == fa.MAX_CHARS, "char_length = длина сохранённого текста")
        check(row["char_length_original"] > row["char_length"],
              f"char_length_original хранит истинную длину ({row['char_length_original']})")
        check(len(row["text"]) == fa.MAX_CHARS, "текст действительно обрезан до потолка")
    tr = report["truncation"]
    check(tr["documents_truncated"] == 1, f"счётчик обрезок = {tr['documents_truncated']}")
    check(tr["longest_original_chars"] > fa.MAX_CHARS, "записана длина самого длинного документа")
    check(bool(tr["documents"]) and "source_id" in tr["documents"][0],
          "обрезанные документы перечислены поимённо")
    check(any(lvl == "WARNING" and "ОБРЕЗАН по MAX_CHARS" in t for lvl, t in since(m)),
          "каждая обрезка попадает в лог как WARNING")

    # Все остальные документы: истинная длина совпадает с сохранённой.
    rest = corpus[corpus["char_length_original"] <= fa.MAX_CHARS]
    check((rest["char_length"] == rest["char_length_original"]).all(),
          "для необрезанных документов обе длины совпадают")


# C8. Непарсимые даты
def c8_unparseable_dates() -> None:
    print("\nC8. Непарсимая дата считается отдельно от «вне окна» (находка 26)")
    d = case_dir("c8")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    m = mark()
    report = run_build(src, out)
    aw = report["analysis_window"]

    check(aw["dropped_unparseable_date"] == 1,
          f"непарсимых дат: {aw['dropped_unparseable_date']} (ожидалось 1)")
    # Вне окна: ноябрь + два краевых документа из C11 (30.11 23:30 и 01.09 01:00
    # по Астане) - все три с валидной датой, поэтому в другой корзине.
    check(aw["dropped_outside_analysis_window"] == 3,
          f"честно вне окна (ноябрь + два края): {aw['dropped_outside_analysis_window']}")
    check("КАЛЕНДАРНЫЙ ДЕНЬ АСТАНЫ" in aw["filter_basis"],
          "в отчёте записано основание членства — календарный день Астаны")
    check("не префикс строки" not in aw["filter_basis"], "формулировка обновлена")
    check(any(lvl == "WARNING" and "НЕПАРСИМЫХ ДАТ" in t for lvl, t in since(m)),
          "о непарсимых датах сказано в логе")

    corpus = pio.read_parquet(out)
    check(not corpus["date"].isin(["не-дата"]).any(), "документ с битой датой не попал в корпус")
    full = pio.read_parquet(fa.derive_output_paths(out)[1])
    check(full["date"].isin(["не-дата"]).any(), "но он сохранён в файле окна сбора")
    bad = full[full["date"] == "не-дата"]
    check(bool(len(bad)) and pd.isna(bad.iloc[0]["local_day"]),
          "у него нет местного дня (None), а не подставного")


# C9 / C10.
def c9_run_identity_and_rationale() -> None:
    print("\nC9. Идентичность прогона и честная формулировка причины (находки 29, 30)")
    d = case_dir("c9")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    report = run_build(src, out)

    ident = report["run_identity"]
    for key in ("run_id", "generated_at", "argv", "input_dir", "input_fingerprint",
                "input_files", "outputs", "settings"):
        check(key in ident, f"run_identity содержит {key}")
    check(len(ident["input_files"]) == 5,
          f"перечислены все входные файлы ({len(ident['input_files'])})")
    check(all("rows" in f and f["rows"] >= 0 for f in ident["input_files"]),
          "у каждого входного файла записано число строк")
    check(len(ident["input_fingerprint"]) == 12, "отпечаток входа — короткий хэш")

    # Отпечаток обязан меняться при изменении входа и совпадать при повторе.
    files = sorted(src.glob("*.parquet"))
    _, fp_again = fa.input_inventory(files)
    check(fp_again == ident["input_fingerprint"], "тот же вход → тот же отпечаток")
    extra = pd.DataFrame(
        [post(500, "@alpha", "2026-03-11T10:00:00+00:00", "Инфляция и курс тенге")],
        columns=POST_COLS,
    )
    pio.to_parquet(extra, src / "zeta_posts.parquet", index=False)
    _, fp_changed = fa.input_inventory(sorted(src.glob("*.parquet")))
    check(fp_changed != ident["input_fingerprint"], "изменился вход → изменился отпечаток")
    (src / "zeta_posts.parquet").unlink()

    # Корпус тоже привязан к прогону.
    corpus = pio.read_parquet(out)
    check("build_run_id" in corpus.columns, "в корпусе есть колонка build_run_id")
    check(set(corpus["build_run_id"]) == {ident["run_id"]},
          "все строки корпуса помечены run_id этого прогона")

    rationale = report["analysis_window"]["rationale"]
    check("Telegram API плохо отдаёт" not in rationale,
          "опровергнутая формулировка про Telegram API убрана")
    check("500" in rationale and "limit-per-channel" in rationale,
          "названа настоящая причина — лимит 500 постов на канал")
    check("docs/TRUNCATION_CHECK_2026-08-31.md" in rationale,
          "на доказательство усечения дана ссылка")
    # Обновлено 2026-09-08 вместе с расширением окна. Прежде здесь требовалось,
    check("НЕ проверялась" not in rationale and "остаётся открытым" not in rationale,
          "снятая оговорка про непроверенную деградацию веток убрана")
    check("docs/WAVE3_VERIFICATION_2026-09-07.html" in rationale,
          "дана ссылка на проверку волны 3, закрывшей усечение")
    check("УСТРАНИЛА" in rationale or "устранил" in rationale.lower(),
          "сказано, что усечение устранено, а не только описано")
    # Окно, которое отчёт описывает, обязано совпадать с окном, по которому он
    # построен, - иначе rationale противоречит собственным цифрам.
    a_start, a_end = cfg.analysis_local_day_bounds()
    check(a_start in rationale and a_end in rationale,
          f"rationale называет действующее окно {a_start} … {a_end}")
    check(str(cfg.analysis_window_days()) in rationale,
          f"rationale называет длину окна ({cfg.analysis_window_days()} суток)")
    check("≥3" in rationale and "≥7" in rationale,
          "названо пред-регистрированное правило границы (≥3 комментариев, ≥7 дней)")
    check("146" in rationale,
          "назван фактический минимум комментариев в день в дек–янв")
    check("сентябрь" in rationale.lower() and "6 дн" in rationale,
          "объяснено, почему окно кончается 31.08, а не 06.09")


def c10_brand_key_removed() -> None:
    print("\nC10. Бренд-ключ «Halyk Finance» удалён (находка 33)")
    raw = json.loads(fa.KEYWORDS_PATH.read_text(encoding="utf-8"))
    ru, kz = fa.load_keywords()
    check("Halyk Finance" not in ru, "ключа нет в списке русских ключей")
    check(not any("halyk" in w.lower() for w in ru + kz), "и нигде больше в словаре")
    check("removed_keys" in raw, "в файле есть журнал удалений")
    entry = next((r for r in raw.get("removed_keys", []) if r["key"] == "Halyk Finance"), None)
    check(entry is not None, "удаление задокументировано записью")
    check(entry is not None and "2026-09-04" in entry["removed"], "с датой")
    check(entry is not None and "17" in entry["reason"], "и с числом удержанных им документов")
    check("removed_keys" not in raw["russian"] and "removed_keys" not in raw["kazakh"],
          "журнал лежит в корне и не превращается в группу ключей")

    # Прочие спорные ключи не тронуты - это отдельное решение исследователя.
    for kw in ("курс", "цены", "газ"):
        check(kw in ru, f"низкоточный ключ «{kw}» оставлен на месте")
    check("су" in kz, "казахский ключ «су» оставлен на месте")


# C11. Членство в окне - по календарному дню Астаны, ровно 274 полных суток
def c11_local_day_membership() -> None:
    print("\nC11. Окно = 274 полных местных суток, края считаются по Астане")
    check(cfg.analysis_local_day_bounds() == ("2025-12-01", "2026-08-31"),
          f"границы окна как местные дни: {cfg.analysis_local_day_bounds()}")
    check(cfg.analysis_window_days() == 274,
          f"в окне ровно 274 полных суток (получено {cfg.analysis_window_days()})")
    i0, i1 = cfg.analysis_utc_instants()
    check(i0.isoformat() == "2025-11-30T19:00:00+00:00",
          f"начало как UTC-момент: {i0.isoformat()}")
    check(i1.isoformat().startswith("2026-08-31T18:59:59"),
          f"конец как UTC-момент: {i1.isoformat()}")
    check(str(cfg.ANALYSIS_START.date()) == "2025-12-01"
          and str(cfg.ANALYSIS_END.date()) == "2026-08-31",
          "ANALYSIS_START/END.date() = расширенное окно (их читают парсеры Нацбанка)")
    # Окно статьи v1 заморожено и не поехало вслед за аналитическим: на нём
    # держится baseline-контроль целостности v1 в parse_nationalbank_web.
    check(cfg.V1_PAPER_WINDOW_DAYS == ("2026-02-01", "2026-05-25"),
          f"окно статьи v1 заморожено: {cfg.V1_PAPER_WINDOW_DAYS}")
    check(cfg.V1_PAPER_GOV_BASELINE == (58, 56),
          f"эталон S_gov на окне статьи: {cfg.V1_PAPER_GOV_BASELINE}")
    check(cfg.ANALYSIS_START <= cfg.COLLECTION_END
          and cfg.COLLECTION_START <= cfg.ANALYSIS_START
          and cfg.ANALYSIS_END <= cfg.COLLECTION_END,
          "аналитическое окно лежит внутри окна сбора (инвариант находки 6)")

    d = case_dir("c11")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    m = mark()
    report = run_build(src, out)
    corpus = pio.read_parquet(out)
    got = set(corpus["date"])

    check("2025-11-30T19:30:00+00:00" in got,
          "30.11 19:30 UTC (= 01.12 00:30 Астаны) ВОШЁЛ в окно")
    check("2025-11-30T18:30:00+00:00" not in got,
          "30.11 18:30 UTC (= 30.11 23:30 Астаны) остался вне окна")
    check("2026-08-31T20:00:00+00:00" not in got,
          "31.08 20:00 UTC (= 01.09 01:00 Астаны) ВЫШЕЛ из окна")
    check("2026-08-31T18:00:00+00:00" in got,
          "31.08 18:00 UTC (= 31.08 23:00 Астаны) остался в окне")

    aw = report["analysis_window"]
    b = aw["boundary_migration_vs_utc_membership"]
    check(b["entered_at_start"] == 1, f"вошло у начала окна: {b['entered_at_start']}")
    check(b["left_at_end"] == 1, f"вышло у конца окна: {b['left_at_end']}")
    check(b["entered_at_end"] == 0 and b["left_at_start"] == 0,
          "у противоположных краёв движения нет (местный день всегда >= UTC-дня)")
    check(b["net_change"] == 0, f"нетто-изменение: {b['net_change']:+d}")
    check(aw["local_days_in_window"] == 274, "в отчёте записано 274 суток")
    check("КАЛЕНДАРНЫЙ ДЕНЬ АСТАНЫ" in aw["filter_basis"], "основание членства названо")

    # Ни один день корпуса не выходит за границы - лишнего дня за краем больше нет.
    days = sorted(report["by_day"])
    check(bool(days) and all("2025-12-01" <= x <= "2026-08-31" for x in days),
          f"все дни корпуса внутри окна ({days[0]} … {days[-1]})" if days else "нет дней")
    check(report["corpus_window"]["max_local_day"] <= "2026-08-31",
          f"max_local_day = {report['corpus_window']['max_local_day']}")
    check(not [t for lvl, t in since(m) if lvl == "ERROR"],
          "перекрёстная проверка «местный день vs UTC-момент» расхождений не нашла")


# C12. Семейства ключей - счёт по документам, поведение заявлено явно
def c12_keyword_families() -> None:
    print("\nC12. Семейства ключей считаются по документам (требование 2026-09-04)")
    ru, kz = fa.load_keywords()
    fam = fa.build_family_map(ru + kz)

    check(fam.get("налоги") == "налог" and fam.get("налогообложение") == "налог",
          "префиксное семейство схлопывается: налоги/налогообложение → налог")
    check(fam.get("тенге") == "тенге" and fam.get("теңге") == "теңге",
          "тенге и теңге — ДВА разных семейства (разное написание, не префикс)")
    check(fam.get("доллар") == "доллар",
          "доллар пишется одинаково в обоих словарях → одно семейство")

    d = case_dir("c12")
    src = build_input(d)
    out = d / "out" / "all_documents_v3.parquet"
    report = run_build(src, out)
    corpus = pio.read_parquet(out)

    # Счёт по документам: семейство обязано равняться числу документов, где
    # встретился хоть один его ключ, а не сумме счётчиков ключей.
    detail = {row["family"]: row for row in report["top_keyword_families_detail"]}
    worst = None
    for family, row in detail.items():
        members = set(row["member_keys"])
        n_docs = sum(
            1 for ru_l, kz_l in zip(corpus["matched_keywords_ru"], corpus["matched_keywords_kz"])
            if members & (set(ru_l) | set(kz_l))
        )
        if row["documents"] != n_docs:
            worst = (family, row["documents"], n_docs)
            break
    check(worst is None,
          "по всем семействам счёт равен числу документов"
          + ("" if worst is None else f" — расхождение: {worst}"))

    # Точная проверка: прежнее «documents <= сумма ключей»
    # выполнялось и при самой ошибке суммирования (documents == сумма). Теперь в
    docs_keys = [set(r) | set(k) for r, k in zip(corpus["matched_keywords_ru"],
                                                 corpus["matched_keywords_kz"])]
    overlapping = []
    for row in detail.values():
        members = set(row["member_keys"])
        if len(members) < 2:
            continue
        n_docs = sum(1 for ks in docs_keys if members & ks)
        member_sum = sum(sum(1 for ks in docs_keys if k in ks) for k in members)
        if n_docs < member_sum:
            overlapping.append((row, n_docs, member_sum))
    check(bool(overlapping),
          "в наборе есть семейство с двумя ключами в одном документе — сумма отличима от счёта")
    for row, n_docs, member_sum in overlapping:
        check(row["documents"] == n_docs,
              f"семейство «{row['family']}» = {row['documents']} документов: ровно по "
              f"документам ({n_docs}), не сумма ключей ({member_sum})")

    pol = report["keyword_family_policy"]
    check("ПО ДОКУМЕНТАМ" in pol["counting"], "политика счёта записана в отчёт")
    check("тенге/теңге" in pol["not_merged"], "явно сказано, что тенге/теңге не сливаются")
    check("14" in pol["not_merged"], "и что 14 одинаково пишущихся ключей — одно семейство")
    check(all(isinstance(r["member_keys"], list) for r in report["top_keyword_families_detail"]),
          "состав каждого семейства из топа перечислен")

def main(out_dir: Path | None = None) -> None:
    """Все случаи в out_dir (None - новый временный каталог). Состояние процесса"""
    global OUT_DIR
    prev_out = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(_capture, level="DEBUG")
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="corpus_build_fixes_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Регрессия находок 1, 10, 17, 18, 19, 23, 26, 29, 30, 33 (аудит 2026-09-04)")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)

        c1_dry_run_writes_nothing()
        c2_default_v3_and_no_overwrite()
        c3_shared_keyword_counted_once()
        c4_dedup_semantics()
        c5_astana_day()
        c6_unreadable_input_fails()
        c7_truncation()
        c8_unparseable_dates()
        c9_run_identity_and_rationale()
        c10_brand_key_removed()
        c11_local_day_membership()
        c12_keyword_families()

        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        logger.remove(sink)
        OUT_DIR = prev_out


def test_corpus_build_fixes(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты в tmp_path. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Скрипт владеет процессом: консоль в utf-8 (PYTHONIOENCODING не нужен) и без
    # стандартного sink'а loguru - записи лога в консоль не идут, как и прежде.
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
