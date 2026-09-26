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
from telethon.errors import FloodWaitError  # noqa: E402

import config as cfg  # noqa: E402
import parse_telegram as pt  # noqa: E402

# Каталог артефактов: задаёт main() на время прогона / main() прогон уақытына орнатады.
OUT_DIR: Path | None = None

WIN_START = datetime(2025, 12, 1, tzinfo=timezone.utc)
WIN_END = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

CAPTURED: list[tuple[str, str]] = []
FAILURES: list[str] = []


class StubMessage:
    """Двойник telethon Message."""

    def __init__(self, msg_id: int, date: datetime, text: str | None = "инфляция и тарифы"):
        self.id = msg_id
        self.date = date
        self.message = text
        self.replies = None
        self.views = 1
        self.forwards = 0
        self.sender = None
        self.sender_id = msg_id


class StubClient:
    """
    Клиент, который умеет терять связь: до `drop_after` выданных сообщений
    работает, затем «отключается» и поднимает ConnectionError.
    """

    def __init__(
        self,
        messages: list,
        *,
        drop_after: int | None = None,
        reconnect_ok: bool = True,
        max_drops: int = 1,
        hang: bool = False,
        flood_after: int | None = None,
    ) -> None:
        self.messages = sorted(messages, key=lambda m: -m.id)
        self.drop_after = drop_after
        self.reconnect_ok = reconnect_ok
        self.max_drops = max_drops
        self.hang = hang
        self.flood_after = flood_after
        self.drops = 0
        self.floods = 0
        self.connect_calls = 0
        self.connected = True
        self.served_total = 0
        self.served_ids: list[int] = []
        # Вызывается в момент обрыва, до исключения: так R3(б) объявляет аварию
        # «другого канала», пока этот идёт посреди обхода.
        self.on_drop = None

    def is_connected(self) -> bool:
        return self.connected

    async def connect(self) -> None:
        self.connect_calls += 1
        if self.reconnect_ok:
            self.connected = True

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self

        async def _gen():
            if outer.hang:
                await asyncio.sleep(3600)          # «мёртвый» клиент: молчит вечно
            if not outer.connected:
                raise ConnectionError("Cannot send requests while disconnected")
            for m in outer.messages:
                if offset_id and m.id >= offset_id:
                    continue
                if (
                    offset_date is not None
                    and getattr(m, "date", None) is not None
                    and m.date > offset_date
                ):
                    continue
                if (
                    outer.flood_after is not None
                    and outer.served_total == outer.flood_after
                ):
                    outer.flood_after = None
                    outer.floods += 1
                    raise FloodWaitError(request=None)
                if (
                    outer.drop_after is not None
                    and outer.served_total == outer.drop_after
                    and outer.drops < outer.max_drops
                ):
                    outer.drops += 1
                    outer.connected = False
                    if outer.on_drop is not None:
                        outer.on_drop()
                    raise ConnectionError("Connection to Telegram failed 5 time(s)")
                outer.served_total += 1
                outer.served_ids.append(m.id)
                yield m

        return _gen()

class RetryBudgetBlown(Exception):
    """Стоп-кран стаба: код повторяет запрос дольше любого разумного бюджета."""


class LyingClient(StubClient):
    """
    Клиент считает себя подключённым, но каждый запрос падает ошибкой связи
Клиент өзін қосылған санайды, бірақ әр сұрау құлайды.
    """

    def __init__(self, messages, *, progress_between: bool = False, hard_stop: int = 50) -> None:
        super().__init__(messages)
        self.progress_between = progress_between
        self.hard_stop = hard_stop
        self.iter_calls = 0

    def iter_messages(self, handle, *, limit=None, offset_date=None, offset_id=0, reply_to=None):
        outer = self
        outer.iter_calls += 1
        if outer.iter_calls > outer.hard_stop:
            raise RetryBudgetBlown(f"{outer.iter_calls} запросов подряд")

        async def _gen():
            if outer.progress_between:
                fresh = [m for m in outer.messages
                         if not (offset_id and m.id >= offset_id)
                         and not (offset_date is not None and m.date > offset_date)]
                if not fresh:
                    return                       # история кончилась - обычный конец
                outer.served_total += 1
                outer.served_ids.append(fresh[0].id)
                yield fresh[0]
            raise ConnectionError("Connection to Telegram failed 5 time(s)")

        return _gen()


def check(cond: bool, label: str) -> None:
    if not cond:
        FAILURES.append(label)
    print(f"  [{'PASS' if cond else 'FAIL'}] {label}")


def mark() -> int:
    return len(CAPTURED)


def since(m: int) -> list[tuple[str, str]]:
    return CAPTURED[m:]


def case_dir(name: str) -> Path:
    """Каталог случая всегда пуст: остатки прошлого прогона не влияют на проверки."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def daily(newest: datetime, oldest: datetime, start_id: int = 100000) -> list[StubMessage]:
    out, day, mid = [], newest, start_id
    while day >= oldest:
        mid -= 1
        out.append(StubMessage(mid, day.replace(hour=12, minute=0, second=0)))
        day -= timedelta(days=1)
    return out


# R1. Обрыв посреди канала -> восстановление -> продолжение без дублей и потерь
async def r1_reconnect_and_resume() -> None:
    print("\nR1. Обрыв посреди обхода: связь восстановлена, обход продолжен с того же места")
    history = daily(WIN_END, datetime(2025, 11, 20, tzinfo=timezone.utc))
    client = StubClient(history, drop_after=40, reconnect_ok=True)
    rep = pt.new_walk_report("@dropper", "blogger", post_limit=500, comment_limit=1000)
    state = pt.RunState()
    m = mark()

    posts = await pt.fetch_channel_posts(
        client, "@dropper", "blogger", limit=500, skip_ids=set(), report=rep, state=state
    )

    ids = [p["id"] for p in posts]
    check(client.drops == 1, f"обрыв действительно произошёл (drops={client.drops})")
    check(client.connect_calls == 1,
          f"переподключение удалось с первой попытки (connect_calls={client.connect_calls})")
    check(not state.aborted, "прогон НЕ объявлен аварийным — связь восстановлена")
    check(len(ids) == len(set(ids)), f"дублей нет ({len(ids)} постов, {len(set(ids))} уникальных)")

    # Эталон: тот же обход без обрыва обязан дать ровно тот же результат.
    clean = StubClient(history)
    rep2 = pt.new_walk_report("@clean", "blogger", post_limit=500, comment_limit=1000)
    expected = await pt.fetch_channel_posts(
        clean, "@clean", "blogger", limit=500, skip_ids=set(), report=rep2, state=pt.RunState()
    )
    check([p["id"] for p in expected] == ids,
          f"результат с обрывом идентичен результату без обрыва ({len(ids)} постов)")
    check(rep["stop_reason"] == "reached_start",
          f"stop_reason={rep['stop_reason']} (обрыв не превратился в ошибку канала)")
    check(rep["posts_collected"] == len(ids), "бюджет потрачен ровно на собранные посты")
    check(rep["error"] is None, "ошибка каналу НЕ приписана")
    logs = " ".join(t for _, t in since(m))
    check("связь восстановлена" in logs, "восстановление названо в логе")


# R2. Обрыв без восстановления -> ограниченные попытки -> авария прогона
async def r2_bounded_reconnect_then_abort() -> None:
    print("\nR2. Восстановить не удалось: попытки ограничены, прогон объявлен аварийным")
    history = daily(WIN_END, datetime(2025, 11, 20, tzinfo=timezone.utc))
    client = StubClient(history, drop_after=10, reconnect_ok=False, max_drops=99)
    rep = pt.new_walk_report("@deadline", "blogger", post_limit=500, comment_limit=1000)
    state = pt.RunState()
    m = mark()

    raised = None
    try:
        await pt.fetch_channel_posts(
            client, "@deadline", "blogger",
            limit=500, skip_ids=set(), report=rep, state=state,
        )
    except pt.RunAbortedError as exc:
        raised = exc

    check(raised is not None, "поднят RunAbortedError, а не тихий выход")
    check(client.connect_calls == cfg.RECONNECT_MAX_ATTEMPTS,
          f"попыток переподключения ровно {cfg.RECONNECT_MAX_ATTEMPTS} "
          f"(было {client.connect_calls}) — не бесконечно")
    check(state.aborted, "объявлена авария ПРОГОНА, а не только ошибка канала")
    check(state.abort_kind == "connection", f"вид аварии: {state.abort_kind}")
    check(state.abort_handle == "@deadline",
          f"назван канал-первопричина: {state.abort_handle}")
    check("не восстановлена" in (state.abort_reason or ""),
          f"причина сформулирована: {state.abort_reason}")
    logs = [t for lvl, t in since(m) if lvl == "ERROR"]
    check(any("лимит исчерпан" in t for t in logs), "исчерпание лимита попыток названо в ERROR")
    check(state.never_attempted_reason() == "never_attempted_client_disconnected",
          "для не начатых каналов будет причина never_attempted_client_disconnected")


# R3. Каскад различается: первопричина / жертва / не начинался
async def r3_cascade_is_classified() -> None:
    print("\nR3. Три исхода каскада различаются (раньше все были channels_failed)")
    d = case_dir("r3")
    # process_channel читает и пишет в cfg.TELEGRAM_OUT_DIR - только каталог случая.
    with mock.patch.object(cfg, "TELEGRAM_OUT_DIR", d):
        history = daily(WIN_END, datetime(2025, 11, 20, tzinfo=timezone.utc))
        reports: list[dict] = []
        state = pt.RunState()
        sem = asyncio.Semaphore(1)

        # (а) Канал-первопричина: связь была, потерялась и не вернулась.
        origin_client = StubClient(history, drop_after=5, reconnect_ok=False, max_drops=99)
        m = mark()
        res = await pt.process_channel(
            origin_client, {"handle": "@origin"}, "blogger",
            post_limit=500, comment_limit=1000, semaphore=sem, reports=reports, state=state,
        )
        origin = reports[-1]
        check(res is None, "канал-первопричина не вернул результат")
        check(origin["stop_reason"] == "error: ConnectionError",
              f"первопричина помечена как ОШИБКА КАНАЛА: {origin['stop_reason']}")
        check(origin["error"] is not None, "у первопричины заполнено поле error")
        check(any("СВЯЗЬ ПОТЕРЯНА ЗДЕСЬ" in t for lvl, t in since(m) if lvl == "ERROR"),
              "лог прямо называет канал, на котором связь оборвалась")

        # (б) Канал, шедший параллельно: был посреди обхода, когда первопричина
        # объявила аварию, и на следующем обрыве уже не восстанавливается.
        state_b = pt.RunState()
        victim_client = StubClient(history, drop_after=5, reconnect_ok=False, max_drops=99)
        victim_client.on_drop = lambda: state_b.request_abort(
            kind="connection", reason="связь потеряна на @origin",
            where="@origin", handle="@origin",
        )
        m = mark()
        await pt.process_channel(
            victim_client, {"handle": "@victim"}, "blogger",
            post_limit=500, comment_limit=1000, semaphore=sem, reports=reports, state=state_b,
        )
        victim = reports[-1]
        check(victim["stop_reason"] == "aborted_connection_lost",
              f"жертва посреди обхода: aborted_connection_lost ({victim['stop_reason']})")
        check(victim["messages_walked"] == 5,
              f"обход шёл, когда прогон упал: пройдено {victim['messages_walked']} сообщений")
        check(any("канал НЕ виноват" in t for lvl, t in since(m) if lvl == "ERROR"),
              "лог говорит, что обход оборван аварией прогона, а не ошибкой канала")
        check(victim["error"] is None, "жертве каскада ошибка НЕ приписана")
        check(victim_client.connect_calls == 0,
              f"жертва НЕ тратила свои {cfg.RECONNECT_MAX_ATTEMPTS} попыток на мёртвый клиент "
              f"(connect_calls={victim_client.connect_calls})")

        # (в) Канал, который вовсе не начинался.
        late_client = StubClient(history)
        await pt.process_channel(
            late_client, {"handle": "@never"}, "blogger",
            post_limit=500, comment_limit=1000, semaphore=sem, reports=reports, state=state,
        )
        never = reports[-1]
        check(never["stop_reason"] == "never_attempted_client_disconnected",
              f"не начатый канал: {never['stop_reason']}")
        check(never["error"] is None, "не начатому каналу ошибка НЕ приписана")
        check(late_client.served_total == 0, "не начатый канал не сделал ни одного запроса")
        check(never["posts_collected"] == 0 and never["messages_walked"] == 0,
              "у не начатого канала нулевые счётчики — состояние на диске не тронуто")


# R4. Сторожевой таймер снимает зависший обход
async def r4_watchdog_fires_on_stall() -> None:
    print("\nR4. Сторожевой таймер: зависший обход снимается, прогон не живёт вечно")
    d = case_dir("r4")
    # Подмена живёт, пока задача не снята: gather ждёт её внутри блока.
    with mock.patch.object(cfg, "TELEGRAM_OUT_DIR", d):
        hung = StubClient([], hang=True)
        reports: list[dict] = []
        state = pt.RunState(stall_timeout=0.25)
        sem = asyncio.Semaphore(1)
        m = mark()

        task = asyncio.ensure_future(
            pt.process_channel(
                hung, {"handle": "@hung"}, "blogger",
                post_limit=500, comment_limit=1000, semaphore=sem, reports=reports, state=state,
            )
        )
        watchdog = asyncio.ensure_future(
            pt.stall_watchdog(state, [task], timeout=0.25, interval=0.05)
        )
        results = await asyncio.gather(task, return_exceptions=True)
        state.finish()
        watchdog.cancel()

        check(isinstance(results[0], asyncio.CancelledError),
              f"зависшая задача СНЯТА ({type(results[0]).__name__})")
        check(state.aborted and state.abort_kind == "stall",
              f"объявлена авария по зависанию: aborted={state.aborted} kind={state.abort_kind}")
        check(reports and reports[-1]["stop_reason"] == "aborted_stalled",
              f"канал помечен aborted_stalled: {reports[-1]['stop_reason'] if reports else '—'}")
        check(reports and reports[-1]["error"] is None,
              "зависание НЕ приписано каналу как его ошибка")
        logs = [t for lvl, t in since(m) if lvl == "ERROR"]
        check(any("СТОРОЖЕВОЙ ТАЙМЕР" in t for t in logs), "сторож объявил себя в логе")
        check(any("нет продвижения" in (state.abort_reason or "") for _ in [0]),
              f"причина названа: {state.abort_reason}")


# R5. Законные паузы не считаются зависанием
async def r5_legitimate_pauses_do_not_trip_watchdog() -> None:
    print("\nR5. FloodWait и переподключение — законные паузы, сторож их не считает")
    state = pt.RunState(stall_timeout=0.2)
    state.mark_progress()
    state.defer(5.0)                      # как при FloodWait на 5 секунд
    await asyncio.sleep(0.3)              # дольше порога, но пауза объявлена
    check(state.seconds_idle() < 0.2,
          f"объявленная пауза не считается простоем (idle={state.seconds_idle():.3f} с)")

    task_holder: list = []
    watchdog = asyncio.ensure_future(
        pt.stall_watchdog(state, task_holder, timeout=0.2, interval=0.05)
    )
    await asyncio.sleep(0.3)
    state.finish()
    watchdog.cancel()
    check(not state.aborted, "сторож НЕ сработал во время законной паузы")

    # А без объявления паузы - срабатывает.
    state2 = pt.RunState(stall_timeout=0.2)
    state2.mark_progress()
    watchdog2 = asyncio.ensure_future(
        pt.stall_watchdog(state2, [], timeout=0.2, interval=0.05)
    )
    await asyncio.sleep(0.45)
    state2.finish()
    watchdog2.cancel()
    check(state2.aborted, "без объявленной паузы сторож срабатывает — порог реально работает")

    # FloodWait в реальном обходе объявляет паузу сам. История доходит до начала
    # окна, иначе обход закончится channel_exhausted и проверка ниже потеряет смысл.
    history = daily(WIN_END, datetime(2025, 11, 20, tzinfo=timezone.utc))
    client = StubClient(history, flood_after=3)
    rep = pt.new_walk_report("@flood", "blogger", post_limit=500, comment_limit=1000)
    state3 = pt.RunState()
    await pt.fetch_channel_posts(
        client, "@flood", "blogger", limit=500, skip_ids=set(), report=rep, state=state3
    )
    check(client.floods == 1, "FloodWait действительно был брошен")
    check(rep["stop_reason"] == "reached_start" and not state3.aborted,
          f"FloodWait обработан по-прежнему: {rep['stop_reason']}, аварии нет")
    check(rep["error"] is None, "FloodWait не превратился в ошибку канала")
    check(rep["posts_collected"] > 0,
          f"после FloodWait обход продолжился и собрал посты ({rep['posts_collected']})")


# R7. «Не знаю, на связи ли я» - это не «связи нет»
async def r7_unknown_is_not_disconnected() -> None:
    print("\nR7. Клиент без is_connected() не считается отключённым (иначе выдуманный обрыв)")
    d = case_dir("r7")
    # @silent доходит до save_records - parquet ложатся только в каталог случая.
    with mock.patch.object(cfg, "TELEGRAM_OUT_DIR", d):
        history = daily(WIN_END, datetime(2025, 11, 20, tzinfo=timezone.utc))

        class SilentClient(StubClient):
            """Клиент, который вообще не умеет отвечать на is_connected."""
            is_connected = None   # атрибута фактически нет

            def __getattribute__(self, name):
                if name == "is_connected":
                    raise AttributeError(name)
                return super().__getattribute__(name)

        check(pt._probe_connected(SilentClient(history)) is None,
              "у клиента без метода ответ «не знаю» (None), а не False")

        class RaisingProbe(StubClient):
            def is_connected(self):
                raise RuntimeError("зонд сломан")

        check(pt._probe_connected(RaisingProbe(history)) is None,
              "сломанный зонд тоже даёт «не знаю», а не False")

        # Такой клиент обязан спокойно отработать канал целиком.
        reports: list[dict] = []
        state = pt.RunState()
        res = await pt.process_channel(
            SilentClient(history), {"handle": "@silent"}, "blogger",
            post_limit=500, comment_limit=1000,
            semaphore=asyncio.Semaphore(1), reports=reports, state=state,
        )
        check(res is not None, "канал без is_connected() собрался нормально")
        check(reports[-1]["stop_reason"] == "reached_start",
              f"stop_reason={reports[-1]['stop_reason']} — выдуманного обрыва нет")
        check(not state.aborted, "прогон НЕ объявлен аварийным на пустом месте")

        # А прикладная ошибка канала по-прежнему остаётся ошибкой канала.
        class Breaking(StubClient):
            def iter_messages(self, *a, **kw):
                async def g():
                    raise RuntimeError("ChannelPrivateError-подобный сбой")
                    yield  # pragma: no cover
                return g()

        reports2: list[dict] = []
        state2 = pt.RunState()
        await pt.process_channel(
            Breaking(history), {"handle": "@breaks"}, "blogger",
            post_limit=500, comment_limit=1000,
            semaphore=asyncio.Semaphore(1), reports=reports2, state=state2,
        )
        check(reports2[-1]["stop_reason"] == "error: RuntimeError",
              f"прикладная ошибка осталась ошибкой канала: {reports2[-1]['stop_reason']}")
        check(reports2[-1]["error"] is not None, "у неё заполнено поле error")
        check(not state2.aborted, "прикладная ошибка НЕ прерывает весь прогон")


# R6. Сводка различает три исхода и говорит, что нужно повторить
def r6_summary_distinguishes_outcomes() -> None:
    print("\nR6. Сводка: «дошёл», «упал», «оборван», «не начинался» — разные строки")
    d = case_dir("r6")

    def rep(handle: str, reason: str, error: str | None = None) -> dict:
        r = pt.new_walk_report(handle, "mass", post_limit=20000, comment_limit=1000)
        r["stop_reason"] = reason
        r["error"] = error
        r["days_not_covered"] = 0 if reason == "reached_start" else None
        return r

    reports = [
        rep("@ok1", "reached_start"),
        rep("@ok2", "reached_start"),
        rep("@broke", "error: ConnectionError", "ConnectionError: связь потеряна"),
        rep("@caught", "aborted_connection_lost"),
        rep("@never1", "never_attempted_client_disconnected"),
        rep("@never2", "never_attempted_client_disconnected"),
    ]
    m = mark()
    out = pt.summarize_truncation(reports, out_path=d / "summary.json", run_id="R6")
    payload = json.loads(Path(out).read_text(encoding="utf-8"))
    logs = " ".join(t for _, t in since(m))

    check(payload["channels_failed"] == 1,
          f"упал ровно ОДИН канал (было бы 4 по-старому): {payload['channels_failed']}")
    check(payload["channels_never_attempted"] == 2,
          f"не начинались: {payload['channels_never_attempted']}")
    check(payload["channels_aborted_mid_walk"] == 1,
          f"оборван аварией прогона: {payload['channels_aborted_mid_walk']}")
    check(payload["channels_reached_window_start"] == 2,
          f"дошли до начала окна: {payload['channels_reached_window_start']}")
    check(payload["run_aborted"] is True, "прогон помечен как аварийно прерванный")
    check(payload["all_channels_reached_window_start"] is False,
          "ложного all-clear нет")
    check(sorted(payload["resume_needed_handles"]) ==
          ["@broke", "@caught", "@never1", "@never2"],
          f"перечислено, что должен покрыть повтор: {payload['resume_needed_handles']}")
    check("НЕ НАЧАТЫ ВОВСЕ" in logs, "не начатые каналы названы отдельной строкой")
    check("ОБХОД ОБОРВАН АВАРИЕЙ ПРОГОНА" in logs, "жертва каскада названа отдельной строкой")
    check("ЧТО ДОЛЖЕН ПОКРЫТЬ ПОВТОРНЫЙ ПРОГОН" in logs, "напечатан план повторного прогона")
    check("@never1" in logs and "@never2" in logs, "имена не начатых каналов в логе")

    # Чистый прогон по-прежнему даёт all-clear.
    m2 = mark()
    clean = [rep("@a", "reached_start"), rep("@b", "reached_start")]
    out2 = pt.summarize_truncation(clean, out_path=d / "clean.json", run_id="R6clean")
    p2 = json.loads(Path(out2).read_text(encoding="utf-8"))
    logs2 = " ".join(t for _, t in since(m2))
    check(p2["run_aborted"] is False and p2["all_channels_reached_window_start"] is True,
          "полный прогон по-прежнему отчитывается как полный")
    check("УСЕЧЕНИЯ НЕТ" in logs2, "«УСЕЧЕНИЯ НЕТ» на чистом прогоне сохранилось")
    check("ЧТО ДОЛЖЕН ПОКРЫТЬ" not in logs2, "план повтора на чистом прогоне не печатается")


# R8. Клиент «подключён», но каждый запрос - ошибка связи: повтор ограничен
async def r8_connected_client_errors_are_bounded() -> None:
    print()
    print("R8. Клиент считает себя подключённым, запросы падают: повтор ограничен и виден")
    budget = cfg.RECONNECT_MAX_ATTEMPTS
    history = daily(WIN_START + timedelta(days=10), WIN_START - timedelta(days=3))

    for walk in ("посты", "комменты"):
        client = LyingClient(history)
        rep = pt.new_walk_report("@liar", "blogger", post_limit=500, comment_limit=100)
        state = pt.RunState()
        m = mark()
        outcome = None
        try:
            if walk == "посты":
                await pt.fetch_channel_posts(client, "@liar", "blogger", limit=500,
                                             skip_ids=set(), report=rep, state=state)
            else:
                await pt.fetch_post_comments(client, "@liar", 1, limit=100, salt="s",
                                             skip_ids=set(), report=rep, state=state)
        except Exception as exc:  # noqa: BLE001 - исход проверяется ниже
            outcome = exc
        check(isinstance(outcome, pt.RunAbortedError),
              f"{walk}: поднят RunAbortedError ({type(outcome).__name__})")
        check(client.iter_calls == budget + 1,
              f"{walk}: запросов {budget + 1} = 1 + {budget} повторов (было {client.iter_calls})")
        check(state.aborted and state.abort_kind == "connection",
              f"{walk}: объявлена авария прогона вида connection ({state.abort_kind})")
        retries = [t for lvl, t in since(m) if lvl == "WARNING" and "подряд без новых сообщений" in t]
        check(len(retries) == budget, f"{walk}: каждый повтор виден в WARNING ({len(retries)} из {budget})")

    # Контроль: ошибка после каждого полученного сообщения - прогресс есть, обход
    # обязан дойти до конца, счётчик сбрасывается на каждом сообщении.
    client = LyingClient(history, progress_between=True)
    rep = pt.new_walk_report("@flaky", "blogger", post_limit=500, comment_limit=100)
    state = pt.RunState()
    outcome = None
    try:
        await pt.fetch_channel_posts(client, "@flaky", "blogger", limit=500,
                                     skip_ids=set(), report=rep, state=state)
    except Exception as exc:  # noqa: BLE001
        outcome = exc
    check(outcome is None and not state.aborted,
          f"контроль: обход с прогрессом не оборван ({type(outcome).__name__ if outcome else None})")
    check(rep["stop_reason"] == "reached_start" and client.served_total > budget + 1,
          f"контроль: дошли до начала окна через {client.served_total} ошибок подряд-с-прогрессом")


async def main(out_dir: Path | None = None) -> None:
    """Прогнать R1-R7 с артефактами в out_dir (None -> новый временный каталог)."""
    global OUT_DIR
    previous_out_dir = OUT_DIR
    try:
        OUT_DIR = (
            Path(out_dir) if out_dir is not None
            else Path(tempfile.mkdtemp(prefix="connection_resilience_"))
        )
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        CAPTURED.clear()
        FAILURES.clear()
        sink = logger.add(
            lambda m: CAPTURED.append((m.record["level"].name, m.record["message"])),
            level="DEBUG",
        )
        try:
            with (
                mock.patch.multiple(
                    cfg,
                    COLLECTION_START=WIN_START,
                    COLLECTION_END=WIN_END,
                    # Ускоряем паузы: проверяем логику ограничения, а не реальные секунды.
                    # Кідірістерді жылдамдатамыз: логиканы тексереміз, нақты секундтарды емес.
                    RECONNECT_BACKOFF_BASE_SECONDS=0.001,
                    RECONNECT_MAX_TOTAL_SECONDS=30.0,
                    RECONNECT_MAX_ATTEMPTS=5,
                    # Запасной каталог на весь прогон: случай, забывший свой патч,
                    # не дотянется до настоящего data/raw/telegram. R3/R4/R7 кладут
                    TELEGRAM_OUT_DIR=OUT_DIR / "telegram",
                ),
                mock.patch.object(pt, "Message", StubMessage),
            ):
                print("=" * 78)
                print("НАХОДКА 38: УСТОЙЧИВОСТЬ К РАЗРЫВУ СВЯЗИ И ЗАВИСАНИЮ (сети нет)")
                print("=" * 78)
                await r1_reconnect_and_resume()
                await r2_bounded_reconnect_then_abort()
                await r3_cascade_is_classified()
                await r4_watchdog_fires_on_stall()
                await r5_legitimate_pauses_do_not_trip_watchdog()
                await r7_unknown_is_not_disconnected()
                await r8_connected_client_errors_are_bounded()
                r6_summary_distinguishes_outcomes()

            print("\n" + "=" * 78)
            if FAILURES:
                for f in FAILURES:
                    print(f"  ✗ {f}")
                print("=" * 78)
                raise AssertionError(f"ПРОВАЛЕНО ПРОВЕРОК: {len(FAILURES)}")
            print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
            print("=" * 78)
        finally:
            logger.remove(sink)
    finally:
        OUT_DIR = previous_out_dir


def test_connection_resilience(tmp_path: Path) -> None:
    """Точка входа для pytest: артефакты - в tmp_path. / pytest үшін кіру нүктесі."""
    asyncio.run(main(tmp_path))


if __name__ == "__main__":
    # Windows-консоль по умолчанию cp1251 -> кириллица падает на print.
    # Windows консолі әдепкіде cp1251 -> UTF-8-ке мәжбүрлеп ауыстырамыз.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    # Процесс принадлежит скрипту: консоль тихая, логи - только в перехват main().
    logger.remove()
    try:
        asyncio.run(main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None))
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
