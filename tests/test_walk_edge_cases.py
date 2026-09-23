# -*- coding: utf-8 -*-
from __future__ import annotations

import asyncio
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
from telethon.errors import FloodWaitError  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402

# Каталог артефактов назначает main() на время прогона и затем возвращает прежний.
# Артефакттар каталогын main() прогон уақытына тағайындайды.
OUT_DIR: Path | None = None

# Синтетическое окно; в cfg попадает только внутри main() (mock.patch).
WINDOW_START = datetime(2025, 12, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)


class StubMessage:
    def __init__(self, msg_id, date, text="текст"):
        self.id = msg_id
        self.date = date
        self.message = text
        self.replies = None
        self.views = 1
        self.forwards = 0
        self.sender = None
        self.sender_id = msg_id


class StubService:
    def __init__(self, msg_id, date):
        self.id = msg_id
        self.date = date


class StubNoDate:
    id = 999999
    date = None


# Sink с _capture добавляет main() и снимает по id в finally; чужие не трогаем.
CAPTURED = []


def _capture(message) -> None:
    CAPTURED.append((message.record["level"].name, message.record["message"]))


FAILURES = []


def check(cond, label):
    if not cond:
        FAILURES.append(label)
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    """Каталог кейса внутри OUT_DIR - всегда пустой. / Кейс каталогы - әрдайым бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def daily(newest, oldest, start_id=100000):
    out, day, mid = [], newest, start_id
    while day >= oldest:
        mid -= 1
        out.append(StubMessage(mid, day.replace(hour=12, minute=0, second=0)))
        day -= timedelta(days=1)
    return out


class StubClient:
    def __init__(self, messages, flood_after=None, error_after=None):
        self.messages = sorted(messages, key=lambda m: -m.id)
        self.flood_after = flood_after   # бросить FloodWait после N выданных сообщений
        self.error_after = error_after   # бросить RuntimeError после N выданных
        self.served_total = 0
        self.floods_raised = 0
        self.api_calls = 0

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self
        outer.api_calls += 1

        async def _gen():
            served_here = 0
            for m in outer.messages:
                if offset_id and m.id >= offset_id:
                    continue
                if offset_date is not None and getattr(m, "date", None) is not None and m.date > offset_date:
                    continue
                if limit is not None and served_here >= limit:
                    return
                if outer.flood_after is not None and outer.served_total == outer.flood_after:
                    outer.flood_after = None
                    outer.floods_raised += 1
                    raise FloodWaitError(request=None)
                if outer.error_after is not None and outer.served_total == outer.error_after:
                    outer.error_after = None
                    raise RuntimeError("ChannelPrivateError-подобный сбой")
                served_here += 1
                outer.served_total += 1
                yield m

        return _gen()


async def main(out_dir: Path | None = None) -> None:
    """Прогнать E1-E7 в out_dir (None -> новый mkdtemp)."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(_capture, level="DEBUG")
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="walk_edge_cases_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        # fetch_channel_posts читает окно и Message в момент вызова, так что патча
        # на время main() достаточно. E1 без него дал бы 177 вместо 176 (живое окно).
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
    print("КРАЕВЫЕ СЛУЧАИ ОБХОДА (сети нет)")
    print("=" * 78)

    history = daily(WINDOW_END, datetime(2025, 11, 1, tzinfo=timezone.utc))

    # E1
    print("\nE1. Все сообщения уже собраны (skip_ids = все), limit=50")
    all_ids = {m.id for m in history}
    rep = pt.new_walk_report("@all_dupes", "mass", post_limit=50, comment_limit=200)
    posts = await pt.fetch_channel_posts(
        StubClient(history), "@all_dupes", "mass", limit=50, skip_ids=all_ids, report=rep
    )
    check(posts == [], "новых постов 0")
    check(rep["stop_reason"] == "reached_start", "дошли до начала окна (не зациклились)")
    check(rep["truncated"] is False, "усечения нет — бюджет не потрачен на дубликаты")
    check(rep["skipped_existing"] == 176, f"пропущено уже собранных: {rep['skipped_existing']}")
    print(f"      (старое поведение: обход останавливался на 50-м сообщении и не доходил до окна)")

    # E2
    print("\nE2. FloodWaitError после 30 сообщений, limit=50")
    client = StubClient(daily(WINDOW_END, datetime(2025, 11, 1, tzinfo=timezone.utc)), flood_after=30)
    rep2 = pt.new_walk_report("@floody", "mass", post_limit=50, comment_limit=200)
    posts2 = await pt.fetch_channel_posts(
        client, "@floody", "mass", limit=50, skip_ids=set(), report=rep2
    )
    ids = [p["id"] for p in posts2]
    check(client.floods_raised == 1, "FloodWait действительно случился")
    check(len(posts2) == 50, f"собрано {len(posts2)} постов — бюджет не потерян")
    check(len(set(ids)) == len(ids), "дублей нет")
    check(ids == sorted(ids, reverse=True), "порядок новые → старые сохранён")
    check(rep2["stop_reason"] == "limit_exhausted", "стоп-причина определена верно после резюме")
    check(client.api_calls >= 2, f"обход возобновлён новым запросом (api_calls={client.api_calls})")

    # E3
    print("\nE3. limit=0")
    rep3 = pt.new_walk_report("@zero", "mass", post_limit=0, comment_limit=200)
    posts3 = await pt.fetch_channel_posts(
        StubClient(history), "@zero", "mass", limit=0, skip_ids=set(), report=rep3
    )
    check(posts3 == [], "постов 0")
    check(rep3["stop_reason"] == "limit_exhausted", "стоп-причина limit_exhausted (а не 'unknown')")
    check(rep3["truncated"] is True, "помечено как усечение — лимит и правда не дал собрать ничего")

    # E4
    print("\nE4. Пустой канал")
    rep4 = pt.new_walk_report("@empty", "government", post_limit=100, comment_limit=200)
    mark = len(CAPTURED)
    posts4 = await pt.fetch_channel_posts(
        StubClient([]), "@empty", "government", limit=100, skip_ids=set(), report=rep4
    )
    check(posts4 == [], "постов 0")
    check(rep4["stop_reason"] == "channel_exhausted", "стоп-причина channel_exhausted")
    check(rep4["oldest_date_reached"] is None and rep4["days_not_covered"] is None,
          "дата не выдумана (None), дней не выдумано (None)")
    warns = [m for lvl, m in CAPTURED[mark:] if lvl == "WARNING"]
    check(bool(warns) and "канал пуст" in warns[0], "WARNING называет причину (канал пуст)")
    print(f"      {warns[0] if warns else '—'}")

    # E5
    print("\nE5. Сообщение ровно на COLLECTION_START (граница включительно)")
    edge = [StubMessage(500, WINDOW_START), StubMessage(501, WINDOW_START + timedelta(days=1))]
    rep5 = pt.new_walk_report("@edge", "mass", post_limit=100, comment_limit=200)
    posts5 = await pt.fetch_channel_posts(
        StubClient(edge), "@edge", "mass", limit=100, skip_ids=set(), report=rep5
    )
    check(len(posts5) == 2, f"сообщение на самой границе собрано ({len(posts5)}/2)")
    check(rep5["stop_reason"] == "channel_exhausted", "граница не считается 'старее окна'")

    # E6
    print("\nE6. Служебные сообщения и msg.date is None")
    mixed = [StubService(400, WINDOW_END - timedelta(days=1)), StubNoDate(),
             StubMessage(398, WINDOW_END - timedelta(days=2))]
    rep6 = pt.new_walk_report("@service", "mass", post_limit=100, comment_limit=200)
    posts6 = await pt.fetch_channel_posts(
        StubClient(mixed), "@service", "mass", limit=100, skip_ids=set(), report=rep6
    )
    check(len(posts6) == 1, "собран только настоящий пост")
    check(rep6["messages_walked"] == 3, "пройдены все 3 сообщения (включая служебные)")
    check(rep6["oldest_date_reached"] is not None, "msg.date=None не сломал вычисление границы")

    # E7
    print("\nE7. Ошибка API посреди обхода → канал падает, но попадает в сводку")
    reports = []

    class Sem:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    mark = len(CAPTURED)
    # process_channel строит пути от cfg.TELEGRAM_OUT_DIR в момент вызова: без
    # подмены E7 читал бы живой data/raw/telegram, а дойди обход до конца - писал бы.
    with mock.patch.object(cfg, "TELEGRAM_OUT_DIR", case_dir("e7")):
        res = await pt.process_channel(
            StubClient(daily(WINDOW_END, datetime(2025, 11, 1, tzinfo=timezone.utc)), error_after=10),
            {"handle": "@breaks"}, "mass",
            post_limit=50, comment_limit=200, semaphore=Sem(), reports=reports,
        )
    check(res is None, "канал корректно упал (вернул None), остальные не затронуты")
    check(len(reports) == 1, "карточка канала всё равно попала в reports")
    check(reports[0]["error"] and "RuntimeError" in reports[0]["error"], f"причина записана: {reports[0]['error']}")
    check(reports[0]["stop_reason"].startswith("error:"), f"stop_reason = {reports[0]['stop_reason']}")
    warns = [m for lvl, m in CAPTURED[mark:] if lvl == "WARNING"]
    check(any("обход прерван" in m for m in warns), "WARNING называет причину обрыва")
    for m in warns:
        print(f"      {m}")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  ✗ {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ КРАЕВЫЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_walk_edge_cases(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты - в tmp_path. / pytest үшін кіру нүктесі."""
    asyncio.run(main(tmp_path))


if __name__ == "__main__":
    # Windows-консоль по умолчанию cp1251 -> кириллица и казахские буквы падают на print.
    # Windows консолі әдепкіде cp1251 -> UTF-8-ке мәжбүрлеп ауыстырамыз.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    # Процесс принадлежит скрипту: консоль без потока loguru, как и раньше.
    # Под pytest глобальный remove() не делаем.
    logger.remove()
    try:
        asyncio.run(main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None))
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
