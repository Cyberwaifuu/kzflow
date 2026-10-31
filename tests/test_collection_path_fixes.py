# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
import json
import shutil
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402
import utils as u  # noqa: E402
import parquet_io as pio  # noqa: E402

# Каталог артефактов: задаёт main() на время прогона / main() прогон уақытына орнатады.
OUT_DIR: Path | None = None

# Синтетическое окно теста / Тесттің синтетикалық терезесі.
WIN_START = datetime(2025, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
WIN_END = datetime(2026, 9, 4, 23, 59, 59, tzinfo=timezone.utc)

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def mark() -> int:
    return len(CAPTURED)


def since(m: int) -> list[tuple[str, str]]:
    return CAPTURED[m:]


def case_dir(name: str) -> Path:
    """Каталог случая всегда пуст: B7/B8 не видят остатков прошлого прогона."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


# Заглушки сообщений ветки
class StubReply:
    """Двойник telethon Message в ветке обсуждения."""

    def __init__(self, msg_id: int, date: datetime, text: str | None = "текст") -> None:
        self.id = msg_id
        self.date = date
        self.message = text
        self.sender = None
        self.sender_id = msg_id


class StubService:
    """Служебное сообщение: не Message, текста нет."""

    def __init__(self, msg_id: int, date: datetime) -> None:
        self.id = msg_id
        self.date = date


class StubClient:
    """Отдаёт заранее заданную ветку, как iter_messages (новые -> старые)."""

    def __init__(self, replies: list) -> None:
        self.replies = sorted(replies, key=lambda m: -m.id)
        self.yielded = 0

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self

        async def _gen():
            served = 0
            for m in outer.replies:
                if offset_id and m.id >= offset_id:
                    continue
                if limit is not None and served >= limit:
                    return
                served += 1
                outer.yielded += 1
                yield m

        return _gen()


# B1. Окно сбора обязано покрывать окно анализа
def b1_window_guard() -> None:
    print("\nB1. Окно сбора vs окно анализа (находка 6)")

    # Ровно те значения, что стояли в config.py до правки (границы волны 2).
    wave2_start = datetime(2026, 5, 20, 0, 0, 0, tzinfo=timezone.utc)
    wave2_end = datetime(2026, 8, 29, 23, 59, 59, tzinfo=timezone.utc)
    a_start = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    a_end = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

    raised = None
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=wave2_start,
            collection_end=wave2_end,
            analysis_start=a_start,
            analysis_end=a_end,
        )
    except pt.WindowConfigError as exc:
        raised = str(exc)

    check(raised is not None, "границы волны 2 → WindowConfigError (сбор не запускается)")
    msg = raised or ""
    for name, value in (
        ("COLLECTION_START", "2026-05-20"),
        ("COLLECTION_END", "2026-08-29"),
        ("ANALYSIS_START", "2026-02-01"),
        ("ANALYSIS_END", "2026-05-25"),
    ):
        check(name in msg and value in msg, f"сообщение называет {name} = {value}")
    check("НЕ ПОКРЫВАЕТ" in msg, "сказано прямо: окно сбора не покрывает окно анализа")

    # Хвост окна не покрыт - вторая половина инварианта.
    tail = None
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=WIN_START,
            collection_end=datetime(2026, 4, 1, tzinfo=timezone.utc),
            analysis_start=a_start,
            analysis_end=a_end,
        )
    except pt.WindowConfigError as exc:
        tail = str(exc)
    check(tail is not None, "ANALYSIS_END позже COLLECTION_END → тоже отказ")

    # Правильное окно проходит молча.
    ok = True
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=WIN_START,
            collection_end=WIN_END,
            analysis_start=a_start,
            analysis_end=a_end,
        )
    except pt.WindowConfigError:
        ok = False
    check(ok, "корректное окно проверку проходит")

    # Живой config.py.
    live = True
    try:
        pt.check_collection_window_covers_analysis()
    except pt.WindowConfigError:
        live = False
    check(
        live,
        f"живой config.py проходит ({cfg.COLLECTION_START:%Y-%m-%d} … "
        f"{cfg.COLLECTION_END:%Y-%m-%d} покрывает {cfg.ANALYSIS_START:%Y-%m-%d} … "
        f"{cfg.ANALYSIS_END:%Y-%m-%d})",
    )

    # Равенство констант не означает покрытия (правка 2026-09-07)
    # Членство в окне считается по календарным суткам астаны, поэтому первые
    # сутки окна анализа начинаются в 19:00Z предыдущего дня. Проверка обязана
    print("\nB1b. Равенство констант не равно покрытию: местные сутки начинаются в 19:00Z")
    same = datetime(2025, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    a_end_new = datetime(2026, 8, 31, 23, 59, 59, tzinfo=timezone.utc)
    c_end_new = datetime(2026, 9, 6, 23, 59, 59, tzinfo=timezone.utc)

    eq = None
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=same,
            collection_end=c_end_new,
            analysis_start=same,
            analysis_end=a_end_new,
        )
    except pt.WindowConfigError as exc:
        eq = str(exc)
    check(eq is not None,
          "COLLECTION_START == ANALYSIS_START, но местные сутки начинаются раньше → ОТКАЗ")
    msg_eq = eq or ""
    check("5:00:00" in msg_eq, "назван точный размер дыры — 5:00:00")
    check("2025-11-30 19:00:00" in msg_eq,
          "названо эффективное начало окна: 2025-11-30 19:00:00Z")
    check("по Астане" in msg_eq, "сказано, что граница — местные сутки Астаны")

    # Сутки запаса слева - этого достаточно.
    ok_margin = True
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=datetime(2025, 11, 30, 0, 0, 0, tzinfo=timezone.utc),
            collection_end=c_end_new,
            analysis_start=same,
            analysis_end=a_end_new,
        )
    except pt.WindowConfigError:
        ok_margin = False
    check(ok_margin, "сутки запаса слева → проверка проходит")

    # Ровно пять часов запаса - тоже достаточно (границей служит сам момент).
    ok_exact = True
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=datetime(2025, 11, 30, 19, 0, 0, tzinfo=timezone.utc),
            collection_end=c_end_new,
            analysis_start=same,
            analysis_end=a_end_new,
        )
    except pt.WindowConfigError:
        ok_exact = False
    check(ok_exact, "COLLECTION_START ровно на эффективной границе → проходит")

    # Правый край меряется так же: конец последних местных суток окна.
    tail_eff = None
    try:
        pt.check_collection_window_covers_analysis(
            collection_start=datetime(2025, 11, 30, 0, 0, 0, tzinfo=timezone.utc),
            collection_end=datetime(2026, 8, 31, 12, 0, 0, tzinfo=timezone.utc),
            analysis_start=same,
            analysis_end=a_end_new,
        )
    except pt.WindowConfigError as exc:
        tail_eff = str(exc)
    check(tail_eff is not None,
          "COLLECTION_END раньше конца последних местных суток → ОТКАЗ")
    check("2026-08-31 18:59:59" in (tail_eff or ""),
          "назван эффективный конец окна: 2026-08-31 18:59:59Z")

    # Проверка и фильтр корпуса обязаны пользоваться одной арифметикой перевода.
    check(cfg.local_day_utc_bounds(cfg.ANALYSIS_START, cfg.ANALYSIS_END)
          == cfg.analysis_utc_instants(),
          "guard и filter_and_annotate переводят местные сутки одним кодом")
    # И живой конфиг обязан иметь запас, а не равенство.
    _i0, _i1 = cfg.analysis_utc_instants()
    check(cfg.COLLECTION_START <= _i0,
          f"живой COLLECTION_START ({cfg.COLLECTION_START:%Y-%m-%d %H:%M}) покрывает "
          f"эффективное начало окна ({_i0:%Y-%m-%d %H:%M})")
    check(_i1 <= cfg.COLLECTION_END,
          f"живой COLLECTION_END покрывает эффективный конец окна ({_i1:%Y-%m-%d %H:%M})")

    m = mark()
    pt.log_window_config()
    logged = " ".join(text for _, text in since(m))
    check(
        all(
            k in logged
            for k in ("COLLECTION_START", "COLLECTION_END", "ANALYSIS_START", "ANALYSIS_END")
        ),
        "log_window_config печатает все четыре константы",
    )
    check("эффективно" in logged and "2025-11-30 19:00:00" in logged,
          "log_window_config печатает и ЭФФЕКТИВНЫЕ границы окна анализа")


# B2. Бюджет комментариев тратится только на удержанные
async def b2_comment_budget() -> None:
    print("\nB2. Бюджет ветки комментариев (находка 7)")

    # Подмена только на время B2; mock возвращает оригиналы на любом выходе.
    with mock.patch.multiple(
        pt,
        Message=StubReply,
        in_window=lambda dt, start=WIN_START, end=WIN_END: start <= dt <= end,
    ):
        base = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

        # Ветка: 16 «мусорных» сообщений новее, чем 4 полезных.
        # Старый код (бюджет за каждое пройденное) с limit=3 вернул бы 0.
        replies: list = []
        mid = 2000
        for k in range(4):                                   # медиа без текста
            mid -= 1
            replies.append(StubReply(mid, base - timedelta(minutes=k), text=None))
        for k in range(4):                                   # служебные (не Message)
            mid -= 1
            replies.append(StubService(mid, base - timedelta(minutes=10 + k)))
        for k in range(4):                                   # вне окна сбора
            mid -= 1
            replies.append(StubReply(mid, WIN_START - timedelta(days=5 + k)))
        already = set()
        for k in range(4):                                   # уже собраны ранее
            mid -= 1
            replies.append(StubReply(mid, base - timedelta(minutes=20 + k)))
            already.add(mid)
        useful_ids = []
        for k in range(4):                                   # полезные, самые старые
            mid -= 1
            replies.append(StubReply(mid, base - timedelta(minutes=30 + k)))
            useful_ids.append(mid)

        client = StubClient(replies)
        report = pt.new_walk_report("@qumash_kz", "mass", post_limit=10, comment_limit=3)
        comments, cap_hit = await pt.fetch_post_comments(
            client, "@qumash_kz", 15836,
            limit=3, salt="salt", skip_ids=already, report=report,
        )
        check(len(comments) == 3, f"удержано 3 комментария, а не 0 (получено {len(comments)})")
        check(
            [c["id"] for c in comments] == useful_ids[:3],
            "удержаны именно полезные ответы — мусор бюджет не съел",
        )
        check(cap_hit is True, "cap_hit=True: бюджет исчерпан именно полезными")
        check(
            report["comment_messages_walked"] == 19,
            f"пройдено 19 сообщений (в отчёте {report['comment_messages_walked']})",
        )
        check(report["comments_collected"] == 3, "удержано 3 — в отчёте")
        check(report["comments_skipped_no_text"] == 4, "медиа без текста: 4")
        check(report["comments_skipped_out_of_window"] == 4, "вне окна: 4")
        check(report["comments_skipped_existing"] == 4, "уже собранных: 4")

        # Ветка из одного мусора: старый код упёрся бы в лимит и объявил усечение.
        junk = [StubReply(3000 - k, base, text=None) for k in range(50)]
        client2 = StubClient(junk)
        m = mark()
        comments2, cap_hit2 = await pt.fetch_post_comments(
            client2, "@qumash_kz", 15837, limit=3, salt="salt", skip_ids=set(),
        )
        check(
            comments2 == [] and cap_hit2 is False,
            "ветка из одного медиа: ложного усечения нет",
        )
        check(
            not [text for lvl, text in since(m) if lvl == "WARNING"],
            "и ни одного ложного WARNING об усечении",
        )
        check(
            cfg.MAX_COMMENTS_PER_POST == 1000,
            f"MAX_COMMENTS_PER_POST = 1000 (заметно выше 508); сейчас {cfg.MAX_COMMENTS_PER_POST}",
        )


# B3. Ветки выбираются с диска
def b3_thread_repair_selection() -> None:
    print("\nB3. Выбор веток на добор с диска (находка 8)")
    d = case_dir("b3")
    posts_path = d / "qumash_kz_news_posts.parquet"
    comments_path = d / "qumash_kz_comments.parquet"

    # 15836 - реальный обрезанный тред: 508 ответов, сохранено 196.
    pio.to_parquet(pd.DataFrame([
        {"id": 15836, "channel": "@qumash_kz", "date": "2026-08-12", "text": "a",
         "actor_type": "news_source", "views": 1, "forwards": 0, "replies_count": 508},
        {"id": 15402, "channel": "@qumash_kz", "date": "2026-06-24", "text": "b",
         "actor_type": "news_source", "views": 1, "forwards": 0, "replies_count": 5},
        {"id": 15000, "channel": "@qumash_kz", "date": "2026-06-01", "text": "c",
         "actor_type": "news_source", "views": 1, "forwards": 0, "replies_count": 0},
    ]), posts_path, index=False)

    rows = [{"id": 900000 + i, "parent_post_id": 15836, "channel": "@qumash_kz",
             "date": "2026-08-12", "text": "t", "actor_type": "mass", "user_hash": "h"}
            for i in range(196)]
    rows += [{"id": 800000 + i, "parent_post_id": 15402, "channel": "@qumash_kz",
              "date": "2026-06-24", "text": "t", "actor_type": "mass", "user_hash": "h"}
             for i in range(5)]
    pio.to_parquet(pd.DataFrame(rows), comments_path, index=False)

    # Повторный прогон: новых постов нет (все в skip_ids).
    targets, n_new, n_repair = pt.select_posts_for_comments(
        [], posts_path, comments_path, comment_limit=cfg.MAX_COMMENTS_PER_POST
    )
    ids = [t["id"] for t in targets]
    check(n_new == 0, "новых постов в этом прогоне нет")
    check(15836 in ids, "обрезанная ветка 15836 (196 из 508) ВЫБРАНА на добор")
    check(n_repair == 1, f"на добор выбрана ровно одна ветка (выбрано {n_repair})")
    check(15402 not in ids, "добранная ветка (5 из 5) не выбрана")
    check(15000 not in ids, "пост без обсуждений не выбран")
    check(bool(targets) and targets[0].get("reason") == "repair", "причина помечена как repair")
    check(bool(targets) and targets[0].get("stored") == 196, "видно, сколько уже сохранено")

    # Прогон со свежими постами: они добавляются к добору.
    fresh = [{"id": 16000, "replies_count": 12}, {"id": 16001, "replies_count": 0}]
    targets2, n_new2, n_repair2 = pt.select_posts_for_comments(
        fresh, posts_path, comments_path, comment_limit=cfg.MAX_COMMENTS_PER_POST
    )
    ids2 = [t["id"] for t in targets2]
    check(n_new2 == 1 and 16000 in ids2, "новый пост с обсуждением попал в цели")
    check(16001 not in ids2, "новый пост без обсуждений — нет")
    check(n_repair2 == 1 and 15836 in ids2, "добор при этом никуда не делся")

    # Старый потолок 200 больше не «закрывает» ветку.
    _, _, n_repair_old_cap = pt.select_posts_for_comments(
        [], posts_path, comments_path, comment_limit=200
    )
    check(n_repair_old_cap == 1, "даже при потолке 200 ветка 196/508 недобрана")


# B4. Строки с пустым id
def b4_null_ids() -> None:
    print("\nB4. Строки с пустым id не схлопываются молча (находка 4)")
    d = case_dir("b4")
    path = d / "nulls.parquet"
    cols = ["id", "text", "date"]
    pio.to_parquet(pd.DataFrame([
        {"id": 1, "text": "keep", "date": "2026-03-01"},
        {"id": None, "text": "lost_A", "date": "2026-03-01"},
        {"id": None, "text": "lost_B", "date": "2026-03-01"},
        {"id": None, "text": "lost_C", "date": "2026-03-01"},
    ]), path, index=False)

    m = mark()
    df = u.save_records([{"id": 5, "text": "new", "date": "2026-03-02"}], path, cols)
    texts = sorted(df["text"].tolist())
    check(texts == ["keep", "new"], f"пустые id отброшены явно, а не схлопнуты (осталось {texts})")
    warn = [text for lvl, text in since(m) if lvl == "WARNING" and "ПУСТЫМ id" in text]
    check(bool(warn), "есть WARNING про пустой id")
    check(bool(warn) and "3 строк" in warn[0], "WARNING называет количество: 3")
    check(len(pio.read_parquet(path)) == 2, "на диске тоже 2 строки — сверка сошлась")


# B5. Пустой прогон не удаляет колонки с диска
def b5_empty_run_keeps_columns() -> None:
    print("\nB5. Пустой save_records сохраняет колонки и типы с диска (находка 5)")
    d = case_dir("b5")
    path = d / "comments.parquet"
    pio.to_parquet(pd.DataFrame([
        {"id": 1, "channel": "@a", "date": "2026-03-01", "text": "t1",
         "actor_type": "mass", "user_hash": "h1", "parent_post_id": 7},
        {"id": 2, "channel": "@a", "date": "2026-03-01", "text": "t2",
         "actor_type": "mass", "user_hash": "h2", "parent_post_id": 8},
    ]), path, index=False)
    before = pio.read_schema(path)

    # Схема вызывающего уже, чем файл (как после правки cfg.*_COLUMNS),
    # и прогон не собрал ни одной записи.
    narrow = ["id", "channel", "date", "text", "actor_type"]
    m = mark()
    u.save_records([], path, narrow)
    after = pio.read_schema(path)

    for col in ("user_hash", "parent_post_id"):
        check(col in after.names, f"колонка {col} пережила пустой прогон")
    check(len(pio.read_parquet(path)) == 2, "обе строки на месте")
    check(before.names == after.names, "порядок колонок не изменился")
    check(
        [str(t) for t in before.types] == [str(t) for t in after.types],
        "типы колонок не изменились (id не уехал в object)",
    )
    warn = [text for lvl, text in since(m) if lvl == "WARNING" and "вне текущей схемы" in text]
    check(bool(warn), "о колонках вне схемы сказано вслух")

    # Непустой прогон с узкой схемой - колонки тоже на месте.
    u.save_records(
        [{"id": 3, "channel": "@a", "date": "2026-03-02", "text": "t3", "actor_type": "mass"}],
        path,
        narrow,
    )
    back = pio.read_parquet(path)
    check(
        "user_hash" in back.columns and len(back) == 3,
        "и при непустом прогоне: 3 строки, колонки целы",
    )
    check(
        back.loc[back["id"] == 1, "user_hash"].iloc[0] == "h1",
        "прежние значения не затёрты",
    )


# B6. Неизвестный handle
def b6_unknown_handle() -> None:
    print("\nB6. Неизвестный --channel отвергается (находка 20)")
    sources = {
        "actor_categories": {
            "government": {"telegram_channels": [{"handle": "@KZgovernment"}]},
            "bloggers": {"telegram_channels": [{"handle": "@tengenomika"}]},
            "mass": {cfg.MASS_NEWS_SECTION: [{"handle": "@qumash_kz"}]},
        }
    }

    raised = None
    try:
        pt.build_channel_list(sources, "both", "@qumash_typo", include_news=False)
    except pt.UnknownChannelError as exc:
        raised = str(exc)
    check(raised is not None, "неизвестный handle без --actor-type → UnknownChannelError")
    msg = raised or ""
    check("@qumash_typo" in msg, "сообщение называет handle")
    check("--actor-type" in msg, "сообщение показывает, как это чинится")
    check("@KZgovernment" in msg and "@qumash_kz" in msg, "перечислены известные handle")

    # С явным actor_type - работает, и это не government по умолчанию.
    got = pt.build_channel_list(
        sources, "both", "@qumash_typo", include_news=False, actor_type_override="mass"
    )
    check(
        got == [({"handle": "@qumash_typo"}, "mass")],
        "с --actor-type mass канал берётся как mass, а не government",
    )

    # Известный mass-канал без --include-news тоже больше не уезжает в government.
    raised2 = None
    try:
        pt.build_channel_list(sources, "both", "@qumash_kz", include_news=False)
    except pt.UnknownChannelError as exc:
        raised2 = str(exc)
    check(
        raised2 is not None and "--include-news" in raised2,
        "mass-канал без --include-news: отказ + подсказка про --include-news",
    )

    # Обычный путь не сломан.
    normal = pt.build_channel_list(sources, "both", "@KZgovernment", include_news=False)
    check(
        normal == [({"handle": "@KZgovernment"}, "government")],
        "известный handle работает как раньше",
    )


# B7. Сводка не перезаписывается
def b7_summary_never_overwrites() -> None:
    print("\nB7. Сводка об усечении не затирает чужую (находка 21)")
    d = case_dir("b7")
    full = pt.new_walk_report("@a", "mass", post_limit=20000, comment_limit=1000)
    full["stop_reason"] = "reached_start"
    partial = pt.new_walk_report("@b", "government", post_limit=20000, comment_limit=1000)
    partial["stop_reason"] = "limit_exhausted"
    partial["truncated"] = True

    path = d / "truncation_summary_2026-09-04.json"
    p1 = pt.summarize_truncation([full, partial], out_path=path)
    m = mark()
    p2 = pt.summarize_truncation([full], out_path=path)

    check(p1 == path, "первая сводка легла по запрошенному пути")
    check(
        p2 is not None and p2 != p1,
        f"вторая сводка ушла в другой файл ({p2.name if p2 else 'нет'})",
    )
    first = json.loads(p1.read_text(encoding="utf-8"))
    check(first["channels_total"] == 2, "первая сводка НЕ затёрта (в ней по-прежнему 2 канала)")
    check(
        any(lvl == "WARNING" and "НЕ перезаписываю" in text for lvl, text in since(m)),
        "о попытке перезаписи сказано вслух",
    )
    check(bool(first.get("run_id")), "в сводке есть run_id прогона")
    check(pt.new_run_id() != pt.new_run_id(), "два run_id подряд различаются")


# B8. Верификация сливается
def b8_verification_merge() -> None:
    print("\nB8. channel_verification.json сливается, а не затирается (находка 12)")
    d = case_dir("b8")
    path = d / "channel_verification.json"
    existing = {
        "@KZgovernment": {"handle": "@KZgovernment", "exists": True,
                          "title": "Правительство", "subscribers": 111111},
        "@tengenomika": {"handle": "@tengenomika", "exists": True,
                         "title": "TENGENOMIKA", "subscribers": 22222},
    }
    u.atomic_write_json(existing, path)

    fresh = {"@KZgovernment": {"handle": "@KZgovernment", "exists": True,
                               "title": "Правительство", "subscribers": 123456}}
    merged = pt.merge_verification(
        pt.load_verification(path), fresh, verified_at="2026-09-04T02:00:00"
    )
    u.atomic_write_json(merged, path)
    back = json.loads(path.read_text(encoding="utf-8"))

    check(
        len(back) == 2,
        f"прогон по одному каналу не ужал файл до одной записи (записей {len(back)})",
    )
    check(
        back["@tengenomika"]["subscribers"] == 22222,
        "число подписчиков непроверявшегося канала сохранено",
    )
    check(back["@KZgovernment"]["subscribers"] == 123456, "проверенный канал обновлён")
    check(
        back["@KZgovernment"].get("verified_at") == "2026-09-04T02:00:00",
        "у обновлённой записи есть verified_at",
    )
    check(
        "verified_at" not in back["@tengenomika"],
        "у нетронутой записи чужой отметки не появилось",
    )

    # Битый файл не переписывается поверх, а уезжает в карантин.
    broken = d / "broken_verification.json"
    broken.write_text("{не json", encoding="utf-8")
    raw = broken.read_bytes()
    m = mark()
    loaded = pt.load_verification(broken)
    aside = list(d.glob("broken_verification.json.corrupt_*"))
    check(loaded == {}, "нечитаемый файл читается как пустой словарь")
    check(
        len(aside) == 1 and aside[0].read_bytes() == raw,
        "битые байты сохранены в карантине, а не потеряны",
    )
    check(any(lvl == "ERROR" for lvl, _ in since(m)), "об этом ERROR")


def main(out_dir: Path | None = None) -> None:
    """Прогнать B1-B8 с артефактами в out_dir (None -> новый временный каталог)."""
    global OUT_DIR
    previous_out_dir = OUT_DIR
    try:
        OUT_DIR = (
            Path(out_dir) if out_dir is not None
            else Path(tempfile.mkdtemp(prefix="collection_path_fixes_"))
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        CAPTURED.clear()
        FAILURES.clear()
        sink = logger.add(
            lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
            level="DEBUG",
        )
        try:
            print("=" * 78)
            print("Регрессия находок 4, 5, 6, 7, 8, 12, 20, 21 (аудит 2026-09-04)")
            print(f"Артефакты: {OUT_DIR}")
            print("=" * 78)

            b1_window_guard()
            asyncio.run(b2_comment_budget())
            b3_thread_repair_selection()
            b4_null_ids()
            b5_empty_run_keeps_columns()
            b6_unknown_handle()
            b7_summary_never_overwrites()
            b8_verification_merge()

            print("\n" + "=" * 78)
            if FAILURES:
                for f in FAILURES:
                    print(f"  x {f}")
                raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
            print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
            print("=" * 78)
        finally:
            logger.remove(sink)
    finally:
        OUT_DIR = previous_out_dir


def test_collection_path_fixes(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты - в tmp_path. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Windows-консоль по умолчанию cp1251 -> кириллица и стрелки падают на print.
    # Windows консолі әдепкіде cp1251 -> UTF-8-ке мәжбүрлеп ауыстырамыз.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()  # ни файла, ни консоли - только перехват в память
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
