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

from loguru import logger  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402

# Артефакты - во временный каталог: ни data/, ни logs/ тест не трогает.
OUT_DIR: Path | None = None

# Синтетическое окно сбора (совпадает с волной 1)
# В cfg попадает только внутри main() (mock.patch), не при импорте.
WINDOW_START = datetime(2025, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)


# Заглушка сообщения
class StubReplies:
    def __init__(self, n: int) -> None:
        self.replies = n


class StubMessage:
    """Минимальный двойник telethon.tl.types.Message."""

    def __init__(self, msg_id: int, date: datetime, text: str | None, replies: int = 0) -> None:
        self.id = msg_id
        self.date = date
        self.message = text
        self.replies = StubReplies(replies) if replies else None
        self.views = 1
        self.forwards = 0
        self.sender = None
        self.sender_id = 1000 + msg_id


class StubService:
    """Служебное сообщение (не Message) - должно пройти обход, но не собраться."""

    def __init__(self, msg_id: int, date: datetime) -> None:
        self.id = msg_id
        self.date = date


class StubClient:
    """Отдаёт заранее заданный список сообщений, как iter_messages (новые -> старые)."""

    def __init__(self, messages: list, raise_on_comments: Exception | None = None) -> None:
        self.messages = sorted(messages, key=lambda m: -m.id)
        self.yielded = 0
        self.raise_on_comments = raise_on_comments

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self

        async def _gen():
            if reply_to is not None and outer.raise_on_comments is not None:
                raise outer.raise_on_comments
            served = 0
            for m in outer.messages:
                if offset_id and m.id >= offset_id:
                    continue
                if offset_date is not None and m.date > offset_date:
                    continue
                if limit is not None and served >= limit:
                    return
                served += 1
                outer.yielded += 1
                yield m

        return _gen()


# Генератор истории канала
def make_history(
    *,
    newest: datetime,
    oldest: datetime,
    per_day: int = 1,
    media_every: int = 0,
    service_every: int = 0,
) -> list:
    """История канала: per_day сообщений в день от newest назад до oldest."""
    msgs: list = []
    day = newest
    mid = 100000
    while day >= oldest:
        for k in range(per_day):
            mid -= 1
            stamp = day.replace(hour=12, minute=0, second=0) - timedelta(minutes=k)
            if service_every and mid % service_every == 0:
                msgs.append(StubService(mid, stamp))
            elif media_every and mid % media_every == 0:
                msgs.append(StubMessage(mid, stamp, None))          # медиа без текста
            else:
                msgs.append(StubMessage(mid, stamp, f"пост {mid}", replies=0))
        day -= timedelta(days=1)
    return msgs


# Захват логов
# Sink с _capture добавляет main() и снимает по id в finally; чужие не трогаем.
CAPTURED: list[tuple[str, str]] = []


def _capture(message) -> None:
    CAPTURED.append((message.record["level"].name, message.record["message"]))


def captured_since(mark: int) -> list[tuple[str, str]]:
    return CAPTURED[mark:]


def show(mark: int, only: tuple[str, ...] = ("SUCCESS", "WARNING", "INFO", "ERROR")) -> None:
    for level, message in captured_since(mark):
        if level in only:
            print(f"    [{level:<7}] {message}")


FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    status = "PASS" if condition else "FAIL"
    if not condition:
        FAILURES.append(label)
    print(f"  [{status}] {label}")


def case_dir(name: str) -> Path:
    """Каталог кейса внутри OUT_DIR - всегда пустой. / Кейс каталогы - әрдайым бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


async def main(out_dir: Path | None = None) -> None:
    """Прогнать T1-T8 в out_dir (None -> новый mkdtemp)."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(_capture, level="DEBUG")
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="truncation_sim_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        # Оба читаются parse_telegram в момент вызова: окно - в fetch_channel_posts,
        # _log_walk_outcome и utils.in_window для комментариев;
        with (
            mock.patch.multiple(cfg, COLLECTION_START=WINDOW_START, COLLECTION_END=WINDOW_END),
            mock.patch.object(pt, "Message", StubMessage),
        ):
            await _run_cases()
    finally:
        logger.remove(sink)
        OUT_DIR = prev_out_dir


async def _run_cases() -> None:
    print("=" * 78)
    print("ОФФЛАЙН-СИМУЛЯЦИЯ F1–F4  (окно "
          f"{WINDOW_START:%Y-%m-%d} … {WINDOW_END:%Y-%m-%d}, сети нет)")
    print("=" * 78)

    reports_for_summary: list[dict] = []

    # T1. F1: бюджет исчерпан -> WARNING + truncated=True
    print("\nT1. Лимит исчерпан (limit=50, канал ведёт до 2025-11-01)")
    client = StubClient(make_history(newest=WINDOW_END, oldest=datetime(2025, 11, 1, tzinfo=timezone.utc)))
    rep_t1 = pt.new_walk_report("@busy_channel", "mass", post_limit=50, comment_limit=200)
    mark = len(CAPTURED)
    posts = await pt.fetch_channel_posts(
        client, "@busy_channel", "mass", limit=50, skip_ids=set(), report=rep_t1
    )
    show(mark)
    check(len(posts) == 50, "собрано ровно 50 постов (бюджет)")
    check(rep_t1["stop_reason"] == "limit_exhausted", "stop_reason == limit_exhausted")
    check(rep_t1["truncated"] is True, "truncated == True")
    check(rep_t1["days_not_covered"] > 100, f"не покрыто {rep_t1['days_not_covered']} дн. (> 100)")
    warn_t1 = [m for lvl, m in captured_since(mark) if lvl == "WARNING" and "ИСЧЕРПАН ЛИМИТ" in m]
    check(bool(warn_t1), "WARNING с текстом 'ИСЧЕРПАН ЛИМИТ'")
    check(bool(warn_t1) and "50" in warn_t1[0], "в WARNING назван лимит 50")
    check(bool(warn_t1) and f"{WINDOW_START:%Y-%m-%d}" in warn_t1[0], "в WARNING названа граница окна")
    check(bool(warn_t1) and "Данные УСЕЧЕНЫ" in warn_t1[0], "в WARNING сказано, что данные усечены")
    reports_for_summary.append(rep_t1)

    # T2. F2: skip_ids не тратят бюджет
    print("\nT2. Повторный прогон: 50 уже собранных id, тот же limit=50")
    already = {p["id"] for p in posts}
    client2 = StubClient(make_history(newest=WINDOW_END, oldest=datetime(2025, 11, 1, tzinfo=timezone.utc)))
    rep_t2 = pt.new_walk_report("@busy_channel", "mass", post_limit=50, comment_limit=200)
    mark = len(CAPTURED)
    posts2 = await pt.fetch_channel_posts(
        client2, "@busy_channel", "mass", limit=50, skip_ids=already, report=rep_t2
    )
    show(mark)
    check(len(posts2) == 50, f"собрано {len(posts2)} НОВЫХ постов (до фикса было бы 0)")
    check(rep_t2["skipped_existing"] == 50, "пропущено уже собранных: 50")
    check(not (already & {p['id'] for p in posts2}), "ни один уже собранный id не повторился")
    check(
        rep_t2["oldest_date_reached"] < rep_t1["oldest_date_reached"],
        f"обход ушёл глубже: {rep_t2['oldest_date_reached']:%Y-%m-%d} < {rep_t1['oldest_date_reached']:%Y-%m-%d}",
    )
    check(
        any("пропущено уже собранных: 50" in m for _, m in captured_since(mark)),
        "в логе есть 'пропущено уже собранных: 50'",
    )

    # T2b. Медиа без текста и служебные сообщения тоже не тратят бюджет
    print("\nT2b. Медиа без текста / служебные сообщения не тратят бюджет (limit=20)")
    client2b = StubClient(make_history(
        newest=WINDOW_END, oldest=datetime(2025, 11, 1, tzinfo=timezone.utc),
        per_day=2, media_every=3, service_every=7,
    ))
    rep_t2b = pt.new_walk_report("@media_channel", "mass", post_limit=20, comment_limit=200)
    mark = len(CAPTURED)
    posts2b = await pt.fetch_channel_posts(
        client2b, "@media_channel", "mass", limit=20, skip_ids=set(), report=rep_t2b
    )
    show(mark, only=("INFO",))
    check(len(posts2b) == 20, "собрано ровно 20 текстовых постов")
    check(rep_t2b["skipped_no_text"] > 0, f"медиа без текста пропущено: {rep_t2b['skipped_no_text']}")
    check(
        rep_t2b["messages_walked"] > 20,
        f"пройдено {rep_t2b['messages_walked']} сообщений > 20 собранных (бюджет не съеден мусором)",
    )

    # T3. F1: дошли до начала окна -> SUCCESS, усечения нет
    print("\nT3. Лимита хватило (limit=1000) → дошли до начала окна")
    client3 = StubClient(make_history(newest=WINDOW_END, oldest=datetime(2025, 11, 1, tzinfo=timezone.utc)))
    rep_t3 = pt.new_walk_report("@quiet_channel", "blogger", post_limit=1000, comment_limit=200)
    mark = len(CAPTURED)
    await pt.fetch_channel_posts(
        client3, "@quiet_channel", "blogger", limit=1000, skip_ids=set(), report=rep_t3
    )
    show(mark)
    check(rep_t3["stop_reason"] == "reached_start", "stop_reason == reached_start")
    check(rep_t3["truncated"] is False, "truncated == False")
    check(rep_t3["days_not_covered"] == 0, "не покрыто 0 дн.")
    check(
        any(lvl == "SUCCESS" and "пройдено до начала окна" in m for lvl, m in captured_since(mark)),
        "SUCCESS 'пройдено до начала окна'",
    )
    reports_for_summary.append(rep_t3)

    # T4. F1: история канала кончилась раньше окна -> WARNING с причиной
    print("\nT4. История канала кончилась на 2026-04-01 (limit=1000)")
    client4 = StubClient(make_history(newest=WINDOW_END, oldest=datetime(2026, 4, 1, tzinfo=timezone.utc)))
    rep_t4 = pt.new_walk_report("@young_channel", "government", post_limit=1000, comment_limit=200)
    mark = len(CAPTURED)
    await pt.fetch_channel_posts(
        client4, "@young_channel", "government", limit=1000, skip_ids=set(), report=rep_t4
    )
    show(mark)
    check(rep_t4["stop_reason"] == "channel_exhausted", "stop_reason == channel_exhausted")
    check(rep_t4["truncated"] is False, "truncated == False (это не наш лимит)")
    check(
        any(lvl == "WARNING" and "сообщения канала кончились" in m for lvl, m in captured_since(mark)),
        "WARNING с причиной 'сообщения канала кончились'",
    )
    reports_for_summary.append(rep_t4)

    # T5. F1: лимит комментариев -> WARNING
    print("\nT5. Ветка комментариев упирается в лимит (MAX_COMMENTS_PER_POST=5)")
    replies = make_history(newest=WINDOW_END + timedelta(days=10), oldest=WINDOW_END - timedelta(days=20))
    client5 = StubClient(replies)
    mark = len(CAPTURED)
    comments, cap_hit = await pt.fetch_post_comments(
        client5, "@busy_channel", 424242, limit=5, salt="salt", skip_ids=set()
    )
    show(mark)
    check(cap_hit is True, "cap_hit == True")
    check(len(comments) == 5, "собрано 5 комментариев (лимит)")
    dates5 = [datetime.fromisoformat(c["date"]) for c in comments]
    check(bool(dates5) and all(WINDOW_START <= d <= WINDOW_END for d in dates5),
          f"все 5 — внутри подменённого окна (позднейший: {max(dates5).date() if dates5 else None})")
    check(
        any(lvl == "WARNING" and "ЛИМИТ КОММЕНТАРИЕВ 5" in m for lvl, m in captured_since(mark)),
        "WARNING 'УПЁРЛИСЬ В ЛИМИТ КОММЕНТАРИЕВ 5'",
    )

    print("\nT5b. Комментариев меньше лимита → тишина, cap_hit=False")
    # 60 ответов после конца подменённого окна (внутри настоящего) + 3 в окне.
    client5b = StubClient(make_history(newest=WINDOW_END + timedelta(days=60), oldest=WINDOW_END - timedelta(days=2)))
    mark = len(CAPTURED)
    comments_b, cap_hit_b = await pt.fetch_post_comments(
        client5b, "@busy_channel", 424243, limit=50, salt="salt", skip_ids=set()
    )
    check(cap_hit_b is False, f"cap_hit == False (собрано {len(comments_b)} < 50)")
    check(len(comments_b) == 3, f"собраны ровно 3 ответа из окна (собрано {len(comments_b)})")
    check(
        not [m for lvl, m in captured_since(mark) if lvl == "WARNING"],
        "ни одного лишнего WARNING",
    )

    # T6. F4: ошибка в цикле комментариев -> WARNING (а не DEBUG)
    print("\nT6. Ошибка внутри сбора комментариев (был DEBUG → стал WARNING)")
    client6 = StubClient([], raise_on_comments=RuntimeError("discussion group is gone"))
    mark = len(CAPTURED)
    comments6, cap_hit6 = await pt.fetch_post_comments(
        client6, "@zakonkz", 777, limit=200, salt="salt", skip_ids=set()
    )
    show(mark)
    warn_t6 = [m for lvl, m in captured_since(mark) if lvl == "WARNING"]
    check(bool(warn_t6), "уровень WARNING (не DEBUG)")
    check(bool(warn_t6) and "@zakonkz#777" in warn_t6[0], "названы канал и id поста")
    check(bool(warn_t6) and "RuntimeError" in warn_t6[0], "назван тип исключения")
    check(comments6 == [] and cap_hit6 is False, "поток управления прежний: пустой список, break")

    # T7. F3: сводка прогона + JSON
    print("\nT7. Сводка прогона (F3) — 3 канала: усечён / полный / короткая история")
    rep_t1["posts_with_comment_cap_hit"] = 3
    rep_t1["comments_truncated"] = True
    rep_err = pt.new_walk_report("@broken_channel", "mass", post_limit=50, comment_limit=200)
    rep_err["error"] = "ChannelPrivateError: channel is private"
    rep_err["stop_reason"] = "error: ChannelPrivateError"
    reports_for_summary.append(rep_err)

    summary_path = case_dir("t7") / "summary.json"
    mark = len(CAPTURED)
    written = pt.summarize_truncation(reports_for_summary, out_path=summary_path)
    show(mark)
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    check(written == summary_path, "JSON записан по указанному пути")
    check(payload["any_truncation"] is True, "any_truncation == True")
    check(payload["channels_truncated_by_post_limit"] == 1, "усечённых по лимиту постов: 1")
    check(payload["channels_with_comment_cap_hit"] == 1, "с упором в лимит комментариев: 1")
    check(payload["channels_failed"] == 1, "каналов с ошибкой: 1")
    by_handle = {c["handle"]: c for c in payload["channels"]}
    check(set(by_handle) == {"@busy_channel", "@quiet_channel", "@young_channel", "@broken_channel"},
          "в JSON есть все 4 канала")
    busy = by_handle["@busy_channel"]
    check(
        all(k in busy for k in ("post_limit", "posts_collected", "oldest_date_reached",
                                "days_not_covered", "truncated")),
        "по каналу есть: лимит, собрано, докуда дошли, сколько дней не покрыто, truncated",
    )
    check(busy["truncated"] is True and by_handle["@quiet_channel"]["truncated"] is False,
          "флаг truncated расставлен верно")
    print("\n  --- @busy_channel в JSON ---")
    for key in ("post_limit", "posts_collected", "messages_walked", "skipped_existing",
                "oldest_date_reached", "days_not_covered", "stop_reason", "truncated",
                "posts_with_comment_cap_hit"):
        print(f"    {key:<28} {busy[key]}")

    # T8. F3: усечения нет -> говорим об этом явно
    print("\nT8. Прогон без усечения — сводка должна сказать это явно")
    clean_path = case_dir("t8") / "clean.json"   # короткое имя - см. T7
    mark = len(CAPTURED)
    pt.summarize_truncation([rep_t3], out_path=clean_path)
    show(mark)
    check(
        any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in captured_since(mark)),
        "SUCCESS 'УСЕЧЕНИЯ НЕТ'",
    )
    check(json.loads(clean_path.read_text(encoding="utf-8"))["any_truncation"] is False,
          "any_truncation == False")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  ✗ {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_truncation_reporting(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты - в tmp_path. / pytest үшін кіру нүктесі."""
    asyncio.run(main(tmp_path))


if __name__ == "__main__":
    # Windows-консоль по умолчанию cp1251 -> кириллица и стрелки падают на print.
    # Windows консолі әдепкіде cp1251 -> UTF-8-ке мәжбүрлеп ауыстырамыз.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    # Процесс принадлежит скрипту: консоль без потока loguru, как и раньше
    # (нужное печатает show()). Под pytest глобальный remove() не делаем.
    logger.remove()
    try:
        asyncio.run(main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None))
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
