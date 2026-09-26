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
from telethon.errors import MsgIdInvalidError  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402

# Синтетическое окно; в cfg попадает только внутри main() (mock.patch).
WINDOW_START = datetime(2025, 12, 1, tzinfo=timezone.utc)
WINDOW_END = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

# Каталог артефактов назначает main() на время прогона и затем возвращает прежний.
# Артефакттар каталогын main() прогон уақытына тағайындайды.
OUT_DIR: Path | None = None

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


def _capture(message) -> None:
    CAPTURED.append((message.record["level"].name, message.record["message"]))


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    """Каталог кейса внутри OUT_DIR - всегда пустой. / Кейс каталогы - әрдайым бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def show(mark: int) -> None:
    for level, message in CAPTURED[mark:]:
        if level in ("SUCCESS", "WARNING"):
            print(f"    [{level:<7}] {message}")


def mk(handle: str, reason: str, oldest=None, gap=None, posts: int = 10) -> dict:
    """Карточка обхода с заданным исходом. / Берілген нәтижесі бар аралау картасы."""
    report = pt.new_walk_report(handle, "mass", post_limit=20000, comment_limit=200)
    report["stop_reason"] = reason
    report["posts_collected"] = posts
    report["oldest_date_reached"] = oldest
    report["days_not_covered"] = gap
    return report


class _Replies:
    def __init__(self, n: int) -> None:
        self.replies = n


class ThreadMessage:
    """Двойник telethon Message для обхода с ветками комментариев."""

    def __init__(self, msg_id: int, date: datetime, replies: int = 0) -> None:
        self.id = msg_id
        self.date = date
        self.message = "инфляция и тарифы"
        self.replies = _Replies(replies) if replies else None
        self.views = 1
        self.forwards = 0
        self.sender = None
        self.sender_id = msg_id


class ClosedThreadClient:
    """
    Канал с ветками комментариев; ветка closed_post закрыта - Telegram отвечает
    MsgIdInvalidError (так было у @tv24kz_kaz / @tv24kz_rus в реальном прогоне).
    """

    def __init__(self, posts, threads: dict, closed_post: int) -> None:
        self.posts = sorted(posts, key=lambda m: -m.id)
        self.threads = threads
        self.closed_post = closed_post
        self.closed_calls = 0

    def is_connected(self) -> bool:
        return True

    async def connect(self) -> None:
        return None

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self

        async def _gen():
            if reply_to == outer.closed_post:
                outer.closed_calls += 1
                raise MsgIdInvalidError(request=None)
            source = outer.posts if reply_to is None else sorted(
                outer.threads.get(reply_to, []), key=lambda m: -m.id)
            for m in source:
                if offset_id and m.id >= offset_id:
                    continue
                if offset_date is not None and m.date > offset_date:
                    continue
                yield m

        return _gen()


def main(out_dir: Path | None = None) -> None:
    """Прогнать R1-R4 в out_dir (None -> новый mkdtemp)."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    CAPTURED.clear()
    FAILURES.clear()
    sink = logger.add(_capture, level="DEBUG")
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="allclear_regr_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        # Ни одна проверка от окна не зависит (оно лишь в тексте логов и в window_*
        # JSON), но держим его, чтобы вывод совпадал с прежним.
        with mock.patch.multiple(cfg, COLLECTION_START=WINDOW_START, COLLECTION_END=WINDOW_END):
            _run_cases()
    finally:
        logger.remove(sink)
        OUT_DIR = prev_out_dir


def _run_cases() -> None:
    print("=" * 78)
    print("РЕГРЕССИЯ: ложный «all-clear» в сводке прогона")
    print("=" * 78)

    # R1
    print("\nR1. reached_start + channel_exhausted (73 дн. не покрыто)")
    r1_path = case_dir("r1") / "r1.json"
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [
            mk("@full", "reached_start", datetime(2025, 11, 30, tzinfo=timezone.utc), 0, 200),
            mk("@young", "channel_exhausted", datetime(2026, 2, 12, tzinfo=timezone.utc), 73, 40),
        ],
        out_path=r1_path,
    )
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ ложного «УСЕЧЕНИЯ НЕТ»",
    )
    check(
        any(lvl == "WARNING" and "ПОЛНОТА НЕ ПОДТВЕРЖДЕНА" in m for lvl, m in CAPTURED[mark:]),
        "есть WARNING «ПОЛНОТА НЕ ПОДТВЕРЖДЕНА»",
    )
    payload = json.loads(r1_path.read_text(encoding="utf-8"))
    check(payload["all_channels_reached_window_start"] is False,
          "JSON: all_channels_reached_window_start=False")
    check(payload["channels_not_reaching_window_start"] == 1,
          "JSON: не дошли до начала окна — 1")
    check(payload["any_truncation"] is False,
          "JSON: any_truncation=False (лимит и правда ни при чём)")

    # R2
    print("\nR2. Карточка осталась в not_started (обход прерван извне)")
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [mk("@full", "reached_start", None, 0), mk("@killed", "not_started")],
        out_path=case_dir("r2") / "r2.json",
    )
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ ложного all-clear",
    )
    check(any("ОБХОД НЕ ЗАВЕРШЁН" in m for _, m in CAPTURED[mark:]),
          "названо «ОБХОД НЕ ЗАВЕРШЁН»")

    # R3
    print("\nR3. Все каналы дошли до начала окна — all-clear должен остаться")
    r3_path = case_dir("r3") / "r3.json"
    mark = len(CAPTURED)
    pt.summarize_truncation(
        [mk("@a", "reached_start"), mk("@b", "reached_start")],
        out_path=r3_path,
    )
    show(mark)
    check(
        any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "«УСЕЧЕНИЯ НЕТ» на месте",
    )
    check(
        json.loads(r3_path.read_text(encoding="utf-8"))["all_channels_reached_window_start"] is True,
        "JSON: all_channels_reached_window_start=True",
    )

    # R4
    print("\nR4. Все дошли до начала окна, но ветка комментариев упёрлась в лимит")
    capped = mk("@chatty", "reached_start")
    capped["comments_truncated"] = True
    capped["posts_with_comment_cap_hit"] = 7
    r4_path = case_dir("r4") / "r4.json"
    mark = len(CAPTURED)
    pt.summarize_truncation([capped], out_path=r4_path)
    show(mark)
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ all-clear при обрезанных ветках",
    )
    check(
        json.loads(r4_path.read_text(encoding="utf-8"))["any_truncation"] is True,
        "JSON: any_truncation=True",
    )

    # R5
    # Обход дошёл до начала окна, но save_records упал.
    print()
    print("R5. Дошли до начала окна, но сохранение упало")
    lost = mk("@lost", "reached_start")
    lost["error"] = "RuntimeError: СВЕРКА СТРОК НЕ СОШЛАСЬ"
    r5_path = case_dir("r5") / "r5.json"
    mark = len(CAPTURED)
    pt.summarize_truncation([mk("@ok", "reached_start"), lost], out_path=r5_path)
    show(mark)
    r5 = json.loads(r5_path.read_text(encoding="utf-8"))
    check(
        not any(lvl == "SUCCESS" and "УСЕЧЕНИЯ НЕТ" in m for lvl, m in CAPTURED[mark:]),
        "НЕТ «УСЕЧЕНИЯ НЕТ», когда данные канала не сохранены",
    )
    check(
        any(lvl == "WARNING" and "КАНАЛЫ С ОШИБКОЙ" in m for lvl, m in CAPTURED[mark:])
        and any(lvl == "WARNING" and "@lost" in m for lvl, m in CAPTURED[mark:]),
        "WARNING «КАНАЛЫ С ОШИБКОЙ» называет @lost",
    )
    check(r5["all_channels_reached_window_start"] is False,
          "JSON: all_channels_reached_window_start=False")
    check(r5["resume_needed_handles"] == ["@lost"],
          f"JSON: повторить нужно ровно @lost ({r5['resume_needed_handles']})")
    check(r5["channels_failed"] == 1 and r5["channels_reached_window_start"] == 2,
          "JSON: 1 канал с ошибкой; обход дошёл до начала окна у обоих")

    # R5b: ошибка одной ветки комментариев (закрытое обсуждение) - не ошибка канала.
    print()
    print("R5b. Дошли до начала окна; одна ветка — MsgIdInvalidError: канал покрыт")
    d5b = case_dir("r5b")
    day = lambda n: WINDOW_START + timedelta(days=n, hours=12)
    posts = [ThreadMessage(1000 + n, day(n), replies=(2 if n == 3 else 1 if n == 2 else 0))
             for n in range(-3, 5)]
    threads = {1003: [ThreadMessage(5001, day(3) + timedelta(hours=1)),
                      ThreadMessage(5002, day(3) + timedelta(hours=2))]}
    client = ClosedThreadClient(posts, threads, closed_post=1002)
    reports: list[dict] = []
    mark = len(CAPTURED)
    with mock.patch.object(cfg, "TELEGRAM_OUT_DIR", d5b), mock.patch.object(pt, "Message", ThreadMessage):
        res = asyncio.run(pt.process_channel(
            client, {"handle": "@tv24kz_kaz"}, "mass", post_limit=500, comment_limit=200,
            semaphore=asyncio.Semaphore(1), reports=reports, state=pt.RunState(),
        ))
    rep = reports[-1] if reports else {}
    check(client.closed_calls >= 1, f"закрытая ветка действительно запрошена ({client.closed_calls} раз)")
    check(res is not None and res.get("n_comments") == 2,
          f"канал сохранён, 2 комментария открытой ветки на диске ({res and res.get('n_comments')})")
    check(any(lvl == "WARNING" and "MsgIdInvalidError" in m for lvl, m in CAPTURED[mark:]),
          "ошибка ветки видна в WARNING")
    check(rep.get("stop_reason") == "reached_start" and rep.get("error") is None,
          f"карточка: reached_start, error=None ({rep.get('stop_reason')}, {rep.get('error')})")
    check(bool(rep) and pt.window_covered(rep), "window_covered: окно покрыто")
    r5b_path = d5b / "r5b.json"
    pt.summarize_truncation(reports, out_path=r5b_path)
    r5b = json.loads(r5b_path.read_text(encoding="utf-8"))
    check(r5b["resume_needed_handles"] == [] and r5b["channels_window_not_covered"] == 0,
          f"JSON: канала нет в resume_needed_handles ({r5b['resume_needed_handles']})")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  ✗ {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("РЕГРЕССИЯ ЗАКРЫТА — ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_summary_all_clear(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты - в tmp_path. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    # Windows-консоль по умолчанию cp1251 -> кириллица и казахские буквы падают на print.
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
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
