from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
from loguru import logger  # noqa: E402
from telethon import TelegramClient  # noqa: E402
from telethon.errors import FloodWaitError  # noqa: E402
from telethon.tl.functions.channels import GetFullChannelRequest  # noqa: E402
from telethon.tl.types import Message  # noqa: E402
from tqdm.asyncio import tqdm  # noqa: E402

import config as cfg  # noqa: E402
from utils import (  # noqa: E402
    atomic_write_json,
    hash_user,
    in_window,
    load_existing_ids,
    load_sources,
    quarantine_unreadable,
    sanitize_handle,
    save_records,
    setup_logging,
)
import parquet_io as pio  # noqa: E402


# Стартовые проверки конфигурации
class RunAbortedError(RuntimeError):
    """Прогон прерван целиком: соединение потеряно безвозвратно или сработал сторож."""


class WindowConfigError(RuntimeError):
    """Окно сбора не покрывает окно анализа. / Жинау терезесі талдауды қамтымайды."""


class UnknownChannelError(RuntimeError):
    """--channel указывает на handle, которого нет в sources.json."""


def log_window_config() -> None:
    """Напечатать оба окна на старте любого прогона, включая --dry-run."""
    logger.info(
        f"Окно СБОРА / Жинау терезесі:  COLLECTION_START={cfg.COLLECTION_START:%Y-%m-%d %H:%M:%S %Z} "
        f"… COLLECTION_END={cfg.COLLECTION_END:%Y-%m-%d %H:%M:%S %Z}"
    )
    logger.info(
        f"Окно АНАЛИЗА / Талдау терезесі: ANALYSIS_START={cfg.ANALYSIS_START:%Y-%m-%d %H:%M:%S %Z} "
        f"… ANALYSIS_END={cfg.ANALYSIS_END:%Y-%m-%d %H:%M:%S %Z}"
    )
    # Эффективные границы окна анализа как UTC-моменты. Печатаются отдельно,
    _i0, _i1 = cfg.analysis_utc_instants()
    logger.info(
        f"  эффективно (местные сутки {cfg.LOCAL_TZ_NAME}): {_i0:%Y-%m-%d %H:%M:%S %Z} "
        f"… {_i1:%Y-%m-%d %H:%M:%S %Z} — именно этот отрезок обязан быть СОБРАН"
    )


def check_collection_window_covers_analysis(
    *,
    collection_start: datetime | None = None,
    collection_end: datetime | None = None,
    analysis_start: datetime | None = None,
    analysis_end: datetime | None = None,
) -> None:
    """Отказаться работать, если окно сбора не покрывает окно анализа."""
    c_start = cfg.COLLECTION_START if collection_start is None else collection_start
    c_end = cfg.COLLECTION_END if collection_end is None else collection_end
    a_start = cfg.ANALYSIS_START if analysis_start is None else analysis_start
    a_end = cfg.ANALYSIS_END if analysis_end is None else analysis_end

    # Эффективные границы: начало первых и конец последних местных суток окна.
    a_start_eff, a_end_eff = cfg.local_day_utc_bounds(a_start, a_end)

    problems: list[str] = []
    if c_start > a_start_eff:
        gap = a_start_eff - c_start  # отрицательная величина = размер дыры
        problems.append(
            f"COLLECTION_START ({c_start:%Y-%m-%d %H:%M:%S}) ПОЗЖЕ начала первых "
            f"местных суток окна анализа ({a_start_eff:%Y-%m-%d %H:%M:%S}Z = "
            f"{a_start:%Y-%m-%d} 00:00 по Астане): "
            f"первые {-gap} местного дня {a_start:%Y-%m-%d} собраны НЕ БУДУТ"
        )
    if a_end_eff > c_end:
        gap = a_end_eff - c_end
        problems.append(
            f"Конец последних местных суток окна анализа ({a_end_eff:%Y-%m-%d %H:%M:%S}Z = "
            f"{a_end:%Y-%m-%d} 23:59 по Астане) ПОЗЖЕ COLLECTION_END "
            f"({c_end:%Y-%m-%d %H:%M:%S}): "
            f"последние {gap} местного дня {a_end:%Y-%m-%d} собраны НЕ БУДУТ"
        )
    if not problems:
        logger.info(
            "Проверка окон пройдена: окно сбора полностью покрывает окно анализа. / "
            "Терезе тексерісі өтті: жинау терезесі талдау терезесін толық қамтиды."
        )
        return

    lines = [
        "ОКНО СБОРА НЕ ПОКРЫВАЕТ ОКНО АНАЛИЗА — сбор НЕ ЗАПУЩЕН.",
        f"    COLLECTION_START = {c_start:%Y-%m-%d %H:%M:%S %Z}",
        f"    COLLECTION_END   = {c_end:%Y-%m-%d %H:%M:%S %Z}",
        f"    ANALYSIS_START   = {a_start:%Y-%m-%d %H:%M:%S %Z}",
        f"    ANALYSIS_END     = {a_end:%Y-%m-%d %H:%M:%S %Z}",
        f"    эффективно (местные сутки {cfg.LOCAL_TZ_NAME}, UTC+5):",
        f"    начало окна      = {a_start_eff:%Y-%m-%d %H:%M:%S %Z}",
        f"    конец окна       = {a_end_eff:%Y-%m-%d %H:%M:%S %Z}",
    ]
    lines += [f"    • {p}" for p in problems]
    lines += [
        "    Требуется COLLECTION_START <= НАЧАЛА первых местных суток окна анализа",
        "    и КОНЕЦ последних местных суток <= COLLECTION_END. Сравниваются",
        "    ЭФФЕКТИВНЫЕ моменты: местные сутки начинаются в 19:00Z предыдущего дня,",
        "    поэтому равенства ANALYSIS_START == COLLECTION_START НЕДОСТАТОЧНО.",
        "    Прогон с такими границами молча НЕ соберёт нужный период — и при этом",
        "    отрапортует «усечения нет», потому что полнота меряется относительно",
        "    COLLECTION_START. Исправьте окно в scripts/config.py.",
        "    / ЖИНАУ ТЕРЕЗЕСІ ТАЛДАУ ТЕРЕЗЕСІН ҚАМТЫМАЙДЫ — жинау БАСТАЛМАДЫ.",
        "    scripts/config.py ішіндегі терезені түзетіңіз.",
    ]
    raise WindowConfigError("\n".join(lines))


# Устойчивость к разрыву связи и зависанию
# Байланыс үзілуі мен қатып қалуға төзімділік
# Маркеры текста для ошибок, которые Telethon поднимает не как ConnectionError.
# ConnectionError-мен көтерілмейтін қателердің мәтін маркерлері.
_CONNECTION_ERROR_MARKERS: tuple[str, ...] = (
    "cannot send requests while disconnected",
    "connection to telegram failed",
    "connection reset",
    "connection closed",
    "not connected",
    "disconnected",
)

# Исходы, при которых канал не начинался: их нельзя считать «упавшими».
# Арна басталмаған нәтижелер: оларды «құлаған» деп санауға болмайды.
NEVER_ATTEMPTED_REASONS: tuple[str, ...] = (
    "never_attempted_client_disconnected",
    "never_attempted_run_aborted",
)
# Исходы, при которых канал шёл, но был оборван аварией прогона, а не своей.
# Арна жүріп жатқан, бірақ прогон аварияси үзген нәтижелер.
ABORTED_REASONS: tuple[str, ...] = (
    "aborted_connection_lost",
    "aborted_stalled",
)


def is_connection_error(exc: BaseException) -> bool:
    """Отличить обрыв связи от прикладной ошибки канала."""
    if isinstance(exc, (ConnectionError, asyncio.TimeoutError)):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(marker in text for marker in _CONNECTION_ERROR_MARKERS)


class RunState:
    """Общее состояние прогона: прогресс, аварийный останов и его причина."""

    def __init__(self, *, stall_timeout: float | None = None, inert: bool = False) -> None:
        self.stall_timeout = (
            cfg.STALL_TIMEOUT_SECONDS if stall_timeout is None else stall_timeout
        )
        self.inert = inert                 # заглушка для прямых вызовов в тестах
        self._last_progress = time.monotonic()
        self._deferred_until = self._last_progress
        self.aborted = False
        self.abort_kind: str | None = None   # "connection" | "stall"
        self.abort_reason: str | None = None
        self.abort_where: str | None = None  # точное место (канал / канал#пост)
        self.abort_handle: str | None = None  # Канал-первопричина, для сводки
        self.finished = False

    @classmethod
    def inert_state(cls) -> "RunState":
        """Состояние-заглушка: ничего не прерывает (прямые вызовы в тестах)."""
        return cls(inert=True)

    def mark_progress(self) -> None:
        """Зафиксировать продвижение: сообщение пройдено или канал завершён."""
        now = time.monotonic()
        self._last_progress = now
        if self._deferred_until < now:
            self._deferred_until = now

    def defer(self, seconds: float) -> None:
        """Объявить законную паузу (FloodWait, reconnect) на `seconds` секунд."""
        target = time.monotonic() + max(0.0, seconds)
        if target > self._deferred_until:
            self._deferred_until = target

    def seconds_idle(self) -> float:
        """Сколько секунд прогон не продвигается (с учётом законных пауз)."""
        return time.monotonic() - max(self._last_progress, self._deferred_until)

    def request_abort(
        self,
        *,
        kind: str,
        reason: str,
        where: str | None = None,
        handle: str | None = None,
    ) -> None:
        """Объявить аварию прогона. Первая причина побеждает - она первопричина."""
        if self.inert or self.aborted:
            return
        self.aborted = True
        self.abort_kind = kind
        self.abort_reason = reason
        self.abort_where = where
        self.abort_handle = handle

    def never_attempted_reason(self) -> str:
        """stop_reason для канала, который из-за аварии так и не начался."""
        if self.abort_kind == "connection":
            return "never_attempted_client_disconnected"
        return "never_attempted_run_aborted"

    def finish(self) -> None:
        self.finished = True


def _probe_connected(client: Any) -> bool | None:
    """Спросить клиента, на связи ли он: True / False / None («не знаю»)."""
    probe = getattr(client, "is_connected", None)
    if probe is None:
        return None
    try:
        return bool(probe())
    except Exception:  # noqa: BLE001 - не смогли спросить = не знаем
        return None


async def ensure_connected(
    client: Any,
    state: RunState,
    *,
    where: str,
    handle: str | None = None,
) -> bool:
    """Убедиться, что клиент на связи; при обрыве - ограниченное восстановление."""
    if state.aborted:
        return False
    # Действуем только на определённое «нет». Если клиент не умеет отвечать на
    if _probe_connected(client) is not False:
        return True

    logger.warning(
        f"{where}: связь с Telegram потеряна — пробую восстановить "
        f"(до {cfg.RECONNECT_MAX_ATTEMPTS} попыток, суммарно ≤ "
        f"{cfg.RECONNECT_MAX_TOTAL_SECONDS:.0f} с). / Байланыс жоғалды — қалпына келтіремін."
    )
    started = time.monotonic()
    for attempt in range(1, cfg.RECONNECT_MAX_ATTEMPTS + 1):
        elapsed = time.monotonic() - started
        if elapsed >= cfg.RECONNECT_MAX_TOTAL_SECONDS:
            logger.error(
                f"{where}: суммарный лимит переподключения "
                f"{cfg.RECONNECT_MAX_TOTAL_SECONDS:.0f} с исчерпан на попытке {attempt}. / "
                f"Қайта қосылудың жалпы шегі таусылды."
            )
            break
        try:
            state.defer(cfg.RECONNECT_MAX_TOTAL_SECONDS - elapsed)
            await client.connect()
            # После connect() «не знаю» трактуем как успех - см. _probe_connected.
            # connect() кейін «білмеймін» дегенді сәттілік деп есептейміз.
            if _probe_connected(client) is not False:
                logger.success(
                    f"{where}: связь восстановлена с попытки {attempt} — продолжаю с того же "
                    f"места. / Байланыс {attempt}-әрекеттен қалпына келді."
                )
                state.mark_progress()
                return True
            raise ConnectionError("connect() вернулся, но клиент не подключён")
        except Exception as exc:  # noqa: BLE001 - любая неудача = попытка не удалась
            pause = cfg.RECONNECT_BACKOFF_BASE_SECONDS * (2 ** (attempt - 1))
            left = cfg.RECONNECT_MAX_TOTAL_SECONDS - (time.monotonic() - started)
            if attempt >= cfg.RECONNECT_MAX_ATTEMPTS or pause >= left:
                logger.error(
                    f"{where}: попытка {attempt}/{cfg.RECONNECT_MAX_ATTEMPTS} не удалась "
                    f"({type(exc).__name__}: {exc}); лимит исчерпан. / "
                    f"{attempt}-әрекет сәтсіз, шек таусылды."
                )
                break
            logger.warning(
                f"{where}: попытка {attempt}/{cfg.RECONNECT_MAX_ATTEMPTS} не удалась "
                f"({type(exc).__name__}: {exc}); пауза {pause:.0f} с. / "
                f"{attempt}-әрекет сәтсіз, {pause:.0f} с кідіріс."
            )
            state.defer(pause)
            await asyncio.sleep(pause)

    state.request_abort(
        kind="connection",
        reason=(
            f"связь с Telegram потеряна на {where} и не восстановлена за "
            f"{cfg.RECONNECT_MAX_ATTEMPTS} попыток"
        ),
        where=where,
        handle=handle or where,
    )
    return False


async def recover_after_connection_error(
    client: TelegramClient,
    state: RunState,
    exc: BaseException,
    *,
    consecutive: int,
    where: str,
    handle: str,
) -> bool:
    """
    Ошибка связи посреди обхода: True - можно повторить с того же offset_id,
    False - прогон объявлен аварийным (вызывающий поднимает RunAbortedError).
    """
    if consecutive > cfg.RECONNECT_MAX_ATTEMPTS:
        logger.error(
            f"{where}: {consecutive} ошибок связи подряд ({consecutive - 1} повторов) без "
            f"единого полученного "
            f"сообщения ({type(exc).__name__}: {exc}); лимит исчерпан. / "
            f"Жаңа хабарламасыз қатарынан байланыс қателері — шек таусылды."
        )
        state.request_abort(
            kind="connection",
            reason=(
                f"связь с Telegram не работает на {where}: {consecutive} ошибок "
                f"подряд без единого полученного сообщения, не восстановлена"
            ),
            where=where,
            handle=handle,
        )
        return False
    if not await ensure_connected(client, state, where=where, handle=handle):
        return False
    pause = cfg.RECONNECT_BACKOFF_BASE_SECONDS * (2 ** (consecutive - 1))
    logger.warning(
        f"{where}: ошибка связи {consecutive}/{cfg.RECONNECT_MAX_ATTEMPTS} подряд без новых "
        f"сообщений ({type(exc).__name__}: {exc}); повтор с того же места через {pause:.0f} с. / "
        f"Байланыс қатесі — {pause:.0f} с кейін сол жерден қайталаймын."
    )
    state.defer(pause)   # законная пауза: сторож её не считает зависанием
    await asyncio.sleep(pause)
    return True


def mark_never_attempted(report: dict[str, Any], state: RunState) -> None:
    """Пометить канал, который из-за аварии прогона так и не начался."""
    report["stop_reason"] = state.never_attempted_reason()
    report["error"] = None
    report["truncated"] = False
    report["days_not_covered"] = None


def new_run_id() -> str:
    """Идентификатор прогона: метка времени + случайный хвост."""
    return f"{datetime.now():%Y-%m-%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


def _non_clobbering_path(path: Path) -> Path:
    """Вернуть путь, по которому ещё ничего нет; при коллизии - с суффиксом."""
    if not path.exists():
        return path
    alt = path.with_name(f"{path.stem}_{uuid.uuid4().hex[:6]}{path.suffix}")
    logger.warning(
        f"{path.name} уже существует — НЕ перезаписываю; пишу в {alt.name}. / "
        f"{path.name} бұрыннан бар — үстінен жазбаймын, {alt.name} жазамын."
    )
    return alt


# Выбор каналов
def build_channel_list(
    sources: dict[str, Any],
    which: str,
    only: str | None,
    *,
    include_news: bool = False,
    actor_type_override: str | None = None,
) -> list[tuple[dict[str, Any], str]]:
    """Собрать список (конфиг канала, actor_type) по флагам CLI."""
    categories: list[str] = []
    if which in ("gov", "both"):
        categories.append("government")
    if which in ("blogger", "both"):
        categories.append("bloggers")

    chosen: list[tuple[dict[str, Any], str]] = []
    for category in categories:
        actor_type = cfg.CATEGORY_TO_ACTOR[category]
        for channel_cfg in sources["actor_categories"][category]["telegram_channels"]:
            chosen.append((channel_cfg, actor_type))

    if include_news:
        mass_section = sources.get("actor_categories", {}).get("mass", {})
        news_channels = mass_section.get(cfg.MASS_NEWS_SECTION, [])
        if not news_channels:
            logger.warning(
                f"Секция actor_categories.mass.{cfg.MASS_NEWS_SECTION} пуста или "
                f"отсутствует — новостные каналы не добавлены. / "
                f"Бөлім бос немесе жоқ — жаңалық арналары қосылмады."
            )
        for channel_cfg in news_channels:
            chosen.append((channel_cfg, cfg.MASS_NEWS_ACTOR))

    if only:
        only_norm = only.strip().lower().lstrip("@")
        filtered = [
            (c, a) for (c, a) in chosen if c["handle"].lower().lstrip("@") == only_norm
        ]
        if not filtered:
            # Раньше здесь стоял молчаливый
            # cfg.CATEGORY_TO_ACTOR["government"]. Опечатка в handle - или
            everything = build_channel_list(sources, "both", None, include_news=True)
            known = sorted(c["handle"] for c, _ in everything)
            elsewhere = [
                (c["handle"], a) for c, a in everything
                if c["handle"].lower().lstrip("@") == only_norm
            ]
            if not actor_type_override:
                raise UnknownChannelError(
                    "\n".join([
                        (
                            f"{only}: handle ЕСТЬ в data/sources.json как "
                            f"actor_type={elsewhere[0][1]}, но НЕ ВХОДИТ в выбранные "
                            f"категории (--channels {which}, --include-news "
                            f"{bool(include_news)}) — сбор НЕ ЗАПУЩЕН."
                            if elsewhere else
                            f"{only}: такого handle НЕТ в data/sources.json — сбор НЕ ЗАПУЩЕН."
                        ),
                        "    Раньше такой канал молча собирался как actor_type=\"government\"",
                        "    и подмешивался в сигнал госактора (аудит 2026-09-04, находка 20).",
                        "    Если handle верный — укажите actor_type явно:",
                        f"        --channel {only} --actor-type <government|blogger|mass>",
                        (
                            f"    Добавьте --include-news, чтобы взять его штатно "
                            f"(actor_type={elsewhere[0][1]}), либо задайте --actor-type явно."
                            if elsewhere else
                            "    Если это новостной mass-канал из sources.json — добавьте --include-news."
                        ),
                        f"    Известные handle ({len(known)}): {', '.join(known)}",
                        (
                            f"    / {only} handle sources.json ішінде бар, бірақ таңдалған "
                            f"санаттарға кірмейді — жинау басталмады."
                            if elsewhere else
                            f"    / {only} handle sources.json ішінде ЖОҚ — жинау басталмады."
                        ),
                        "    --actor-type арқылы actor_type-ты анық көрсетіңіз.",
                    ])
                )
            logger.warning(
                f"{only} нет в sources.json — беру как одиночный канал с ЯВНО "
                f"заданным actor_type={actor_type_override}. / sources.json-да жоқ: "
                f"actor_type={actor_type_override} анық берілді."
            )
            filtered = [({"handle": only}, actor_type_override)]
        elif actor_type_override and actor_type_override != filtered[0][1]:
            logger.warning(
                f"{only} есть в sources.json с actor_type={filtered[0][1]}, но передан "
                f"--actor-type {actor_type_override} — использую значение из sources.json. "
                f"/ sources.json мәні қолданылады."
            )
        return filtered

    return chosen


# Верификация каналов / Арналарды тексеру
async def verify_channels(client: TelegramClient, handles: list[str]) -> dict[str, dict[str, Any]]:
    """Проверить существование и доступность каждого handle перед сбором."""
    results: dict[str, dict[str, Any]] = {}

    for handle in handles:
        try:
            entity = await client.get_entity(handle)
            title = getattr(entity, "title", None) or getattr(entity, "username", None)

            # Число подписчиков доступно только через GetFullChannel.
            # Жазылушылар саны тек GetFullChannel арқылы қолжетімді.
            subscribers: int | None = getattr(entity, "participants_count", None)
            try:
                full = await client(GetFullChannelRequest(channel=entity))
                subscribers = getattr(full.full_chat, "participants_count", subscribers)
            except Exception:
                pass  # не критично - оставляем то, что есть / маңызды емес

            results[handle] = {
                "handle": handle,
                "exists": True,
                "title": title,
                "subscribers": subscribers,
            }
            logger.info(f"✓ {handle}: «{title}», подписчиков/жазылушылар: {subscribers}")

        except FloodWaitError as exc:
            # Сервер просит подождать - ждём и пробуем этот handle ещё раз.
            # Сервер күтуді сұрайды - күтіп, осы handle-ды қайта тексереміз.
            logger.warning(f"FloodWait {exc.seconds}s на верификации {handle}; ждём / күтеміз…")
            await asyncio.sleep(exc.seconds + 1)
            try:
                entity = await client.get_entity(handle)
                results[handle] = {
                    "handle": handle,
                    "exists": True,
                    "title": getattr(entity, "title", None),
                    "subscribers": getattr(entity, "participants_count", None),
                }
                logger.info(f"✓ {handle}: подтверждён после ожидания / күтуден кейін расталды")
            except Exception as exc2:
                results[handle] = {"handle": handle, "exists": False, "title": None, "subscribers": None}
                logger.warning(f"✗ {handle}: не найден после ожидания ({type(exc2).__name__}).")

        except Exception as exc:
            # UsernameNotOccupied, ChannelPrivate, и т. п. - помечаем null, идём дальше.
            # UsernameNotOccupied, ChannelPrivate т.б. - null деп белгілеп, әрі қарай.
            results[handle] = {"handle": handle, "exists": False, "title": None, "subscribers": None}
            logger.warning(f"✗ {handle}: недоступен/жоқ ({type(exc).__name__}: {exc}).")

    return results


def load_verification(path: Path) -> dict[str, dict[str, Any]]:
    """Прочитать прежний channel_verification.json (или пустой словарь)."""
    if not path.exists():
        return {}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        quarantine_unreadable(path, f"{type(exc).__name__}: {exc}")
        return {}
    if not isinstance(data, dict):
        quarantine_unreadable(path, f"ожидался объект, получен {type(data).__name__}")
        return {}
    return data


def merge_verification(
    existing: dict[str, dict[str, Any]],
    fresh: dict[str, dict[str, Any]],
    *,
    verified_at: str,
) -> dict[str, dict[str, Any]]:
    """Слить прежние записи верификации с записями этого прогона, по handle."""
    merged: dict[str, dict[str, Any]] = {h: dict(e) for h, e in existing.items()}
    for handle, entry in fresh.items():
        stamped = dict(entry)
        stamped["verified_at"] = verified_at
        merged[handle] = stamped
    return merged


# Преобразование сообщений в записи
def _post_to_record(msg: Message, channel: str, actor_type: str) -> dict[str, Any]:
    """Один пост -> словарь по схеме POST_COLUMNS."""
    replies_count = msg.replies.replies if msg.replies else 0
    return {
        "id": msg.id,
        "channel": channel,
        "date": msg.date.isoformat(),        # ISO 8601 с timezone / timezone-мен
        "text": msg.message,
        "actor_type": actor_type,
        "views": getattr(msg, "views", None),
        "forwards": getattr(msg, "forwards", None),
        "replies_count": replies_count,
    }


def _comment_to_record(reply: Message, post_id: int, channel: str, salt: str) -> dict[str, Any]:
    """Один комментарий -> словарь по схеме COMMENT_COLUMNS (с хэшем автора)."""
    sender = reply.sender  # property: вернёт кэш или None, без запроса / кэш не None
    username = getattr(sender, "username", None)
    return {
        "id": reply.id,
        "parent_post_id": post_id,
        "channel": channel,
        "date": reply.date.isoformat(),
        "text": reply.message,
        "actor_type": "mass",
        "user_hash": hash_user(username, reply.sender_id, salt),
    }


# Отчёт об обходе канала
def new_walk_report(
    handle: str,
    actor_type: str,
    *,
    post_limit: int,
    comment_limit: int,
) -> dict[str, Any]:
    """Пустая карточка обхода канала - заполняется по ходу сбора."""
    return {
        "handle": handle,
        "actor_type": actor_type,
        "post_limit": post_limit,
        "comment_limit": comment_limit,
        "window_start": cfg.COLLECTION_START,
        "window_end": cfg.COLLECTION_END,
        "posts_collected": 0,
        "messages_walked": 0,           # всего сообщений пройдено / барлығы аралады
        "skipped_existing": 0,          # уже собраны ранее / бұрын жиналған
        "skipped_no_text": 0,           # медиа без текста / мәтінсіз медиа
        "oldest_date_reached": None,    # докуда дошёл обход / аралау қайда жетті
        "oldest_post_collected": None,  # дата самого старого собранного поста
        "days_not_covered": None,       # разрыв до COLLECTION_START в днях
        "stop_reason": "not_started",
        "truncated": False,
        "posts_with_comment_cap_hit": 0,
        "comments_truncated": False,
        # --- Ветки комментариев / Пікір тармақтары ---
        "posts_selected_for_new_comments": 0,   # новые посты этого прогона
        "posts_selected_for_comment_repair": 0, # добор ранее усечённых веток
        "comment_messages_walked": 0,           # всего сообщений в ветках пройдено
        "comments_collected": 0,                # из них удержано / олардан сақталды
        "comments_skipped_existing": 0,         # уже собраны ранее / бұрын жиналған
        "comments_skipped_no_text": 0,          # медиа без текста / мәтінсіз медиа
        "comments_skipped_out_of_window": 0,    # вне окна сбора / терезеден тыс
        "error": None,
    }


def _log_walk_outcome(report: dict[str, Any]) -> None:
    """Громко сообщить, чем закончился обход канала, и досчитать разрыв в днях."""
    handle = report["handle"]
    oldest = report["oldest_date_reached"]
    start_str = f"{cfg.COLLECTION_START:%Y-%m-%d}"
    oldest_str = f"{oldest:%Y-%m-%d}" if oldest is not None else "—"
    gap = None if oldest is None else max(0, (oldest - cfg.COLLECTION_START).days)
    report["days_not_covered"] = gap
    n_posts = report["posts_collected"]
    reason = report["stop_reason"]

    if reason == "reached_start":
        report["truncated"] = False
        logger.success(
            f"{handle}: пройдено до начала окна ({n_posts} постов) / "
            f"терезе басына дейін толық араланды ({n_posts} пост)"
        )
        return

    if reason == "limit_exhausted":
        report["truncated"] = True
        if gap:
            logger.warning(
                f"{handle}: ИСЧЕРПАН ЛИМИТ {report['post_limit']} — дошли только до {oldest_str}, "
                f"не покрыто {gap} дн. до {start_str}. Данные УСЕЧЕНЫ. / "
                f"ЛИМИТ ТАУСЫЛДЫ {report['post_limit']}: тек {oldest_str} дейін жеттік, "
                f"{start_str} дейін {gap} күн қамтылмады. Деректер ҚИЫЛҒАН."
            )
        else:
            logger.warning(
                f"{handle}: ИСЧЕРПАН ЛИМИТ {report['post_limit']} ровно на границе окна ({start_str}) — "
                f"бюджет израсходован полностью, полнота НЕ доказана; поднимите --limit-per-channel. / "
                f"ЛИМИТ {report['post_limit']} дәл терезе шекарасында ТАУСЫЛДЫ — "
                f"--limit-per-channel мәнін көтеріңіз."
            )
        return

    if reason == "channel_exhausted":
        # Не наш бюджет, а конец истории канала: собрано всё, что есть, но окно
        # покрыто не целиком - это тоже должно быть видно, а не молча.
        report["truncated"] = False
        if oldest is None:
            logger.warning(
                f"{handle}: НИ ОДНОГО сообщения не получено (канал пуст, недоступен или "
                f"handle не тот); собрано 0 постов. / Бірде-бір хабарлама алынбады — "
                f"арна бос, қолжетімсіз немесе handle қате."
            )
        else:
            logger.warning(
                f"{handle}: сообщения канала кончились на {oldest_str}, не дойдя до {start_str} "
                f"(не покрыто {gap} дн.); собрано {n_posts} постов. "
                f"Причина: история канала короче окна. / "
                f"Арна хабарламалары {oldest_str} күні бітті — арна тарихы терезеден қысқа."
            )
        return

    report["truncated"] = False
    detail = f" ({report['error']})" if report.get("error") else ""
    reached = (
        f"дошли до {oldest_str} (не покрыто {gap} дн. до {start_str})"
        if oldest is not None
        else "ни одного сообщения пройти не успели"
    )
    logger.warning(
        f"{handle}: обход прерван, причина: {reason}{detail}; собрано {n_posts} постов, "
        f"{reached}. / Аралау үзілді ({reason}): {n_posts} пост жиналды."
    )


# Сбор постов / Посттарды жинау
async def fetch_channel_posts(
    client: TelegramClient,
    handle: str,
    actor_type: str,
    *,
    limit: int,
    skip_ids: set[int],
    report: dict[str, Any],
    state: RunState | None = None,
) -> list[dict[str, Any]]:
    """Скачать посты канала в окне дат, новые -> старые, с обработкой FloodWaitError."""
    state = state or RunState.inert_state()
    posts: list[dict[str, Any]] = []
    offset_id = 0          # 0 = с самого свежего / ең жаңасынан
    remaining = limit      # бюджет = число собранных постов / жиналған пост саны
    reached_start = False  # дошли до начала окна / терезе басына жеттік
    exhausted = False      # у канала кончились сообщения / арнада хабарлама бітті
    oldest_seen: datetime | None = None

    with tqdm(total=limit, desc=f"📥 {handle} posts", unit="post", leave=False) as pbar:
        conn_errors = 0        # ошибки связи подряд без полученного сообщения
        while remaining > 0 and not reached_start:
            try:
                # offset_date=END -> API сразу отдаёт сообщения не новее конца окна.
                async for msg in client.iter_messages(
                    handle,
                    limit=None,
                    offset_date=cfg.COLLECTION_END,
                    offset_id=offset_id,
                ):
                    offset_id = msg.id          # запоминаем для резюме после FloodWait
                    conn_errors = 0             # прогресс есть - счётчик ошибок связи с нуля
                    report["messages_walked"] += 1
                    state.mark_progress()       # сторожевой таймер: прогон жив

                    # Докуда дошёл обход - фиксируем по любому сообщению, включая
                    # служебные: это фактическая граница пройденного.
                    msg_date = getattr(msg, "date", None)
                    if msg_date is not None and (oldest_seen is None or msg_date < oldest_seen):
                        oldest_seen = msg_date

                    if not isinstance(msg, Message):
                        continue
                    if msg.date < cfg.COLLECTION_START:
                        reached_start = True    # старее окна - дальше можно не идти
                        break
                    if msg.date > cfg.COLLECTION_END:
                        continue                # подстраховка по верхней границе
                    if msg.id in skip_ids:
                        report["skipped_existing"] += 1
                        continue                # уже скачано ранее - бюджет не тратим
                    if not (msg.message or "").strip():
                        report["skipped_no_text"] += 1
                        continue                # медиа без текста пропускаем / мәтінсіз медиа

                    posts.append(_post_to_record(msg, handle, actor_type))
                    remaining -= 1              # бюджет тратим только на собранное
                    pbar.update(1)
                    if remaining <= 0:
                        break                   # лимит исчерпан / лимит таусылды
                else:
                    # async-for исчерпался сам -> у канала больше нет сообщений.
                    # async-for өзі таусылды -> арнада хабарлама қалмады.
                    exhausted = True
                    break
                # сюда попадаем при break по reached_start или по исчерпании лимита
            except FloodWaitError as exc:
                wait = exc.seconds + 1
                logger.warning(f"FloodWait {wait}s на {handle} (посты); ждём / күтеміз…")
                state.defer(wait)   # Законная пауза: сторож её не считает зависанием
                await asyncio.sleep(wait)
                continue  # повтор с тем же offset_id -> без потерь и дублей
            except Exception as exc:
                if not is_connection_error(exc):
                    raise
                conn_errors += 1
                if not await recover_after_connection_error(
                    client, state, exc, consecutive=conn_errors,
                    where=f"{handle} (посты)", handle=handle,
                ):
                    raise RunAbortedError(
                        f"{handle}: связь потеряна на обходе постов и не восстановлена "
                        f"({type(exc).__name__}: {exc})"
                    ) from exc
                continue  # повтор с тем же offset_id -> без потерь и дублей

    report["posts_collected"] = len(posts)
    report["oldest_date_reached"] = oldest_seen
    report["oldest_post_collected"] = min(
        (datetime.fromisoformat(p["date"]) for p in posts), default=None
    )
    if reached_start:
        report["stop_reason"] = "reached_start"
    elif remaining <= 0:
        report["stop_reason"] = "limit_exhausted"
    elif exhausted:
        report["stop_reason"] = "channel_exhausted"
    else:
        report["stop_reason"] = "unknown"
    _log_walk_outcome(report)

    logger.info(
        f"{handle}: собрано {len(posts)} постов в окне / окне ішінде {len(posts)} пост "
        f"(пройдено сообщений: {report['messages_walked']}, "
        f"пропущено уже собранных: {report['skipped_existing']}, "
        f"без текста: {report['skipped_no_text']})"
    )
    return posts


# Сбор комментариев
async def fetch_post_comments(
    client: TelegramClient,
    handle: str,
    post_id: int,
    *,
    limit: int,
    salt: str,
    skip_ids: set[int],
    report: dict[str, Any] | None = None,
    state: RunState | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Скачать до `limit` комментариев под постом (mass-уровень) с фильтром по окну."""
    state = state or RunState.inert_state()
    comments: list[dict[str, Any]] = []
    offset_id = 0
    remaining = limit
    walked = 0
    skipped_existing = 0
    skipped_no_text = 0
    skipped_out_of_window = 0

    conn_errors = 0    # ошибки связи подряд без полученного сообщения
    while remaining > 0:
        try:
            # limit=None: бюджет считаем сами (см. docstring) - иначе пропущенные
            async for reply in client.iter_messages(
                handle,
                reply_to=post_id,    # <- комментарии именно к этому посту
                limit=None,
                offset_id=offset_id,
            ):
                offset_id = reply.id
                conn_errors = 0     # прогресс есть - счётчик ошибок связи с нуля
                walked += 1
                state.mark_progress()   # сторожевой таймер: прогон жив

                if not isinstance(reply, Message):
                    continue
                if not (reply.message or "").strip():
                    skipped_no_text += 1
                    continue
                if not in_window(reply.date):
                    skipped_out_of_window += 1
                    continue
                if reply.id in skip_ids:
                    skipped_existing += 1
                    continue
                comments.append(_comment_to_record(reply, post_id, handle, salt))
                remaining -= 1       # бюджет тратим только на удержанное
                if remaining <= 0:
                    break            # лимит исчерпан / лимит таусылды
            else:
                break  # все комментарии прочитаны / барлық пікір оқылды
        except FloodWaitError as exc:
            wait = exc.seconds + 1
            logger.warning(f"FloodWait {wait}s на {handle}#{post_id} (комменты); ждём / күтеміз…")
            state.defer(wait)   # Законная пауза: сторож её не считает зависанием
            await asyncio.sleep(wait)
            continue
        except Exception as exc:
            # Обрыв связи обрабатываем отдельно и до общего случая.
            if is_connection_error(exc):
                conn_errors += 1
                if not await recover_after_connection_error(
                    client, state, exc, consecutive=conn_errors,
                    where=f"{handle}#{post_id} (комменты)", handle=handle,
                ):
                    raise RunAbortedError(
                        f"{handle}#{post_id}: связь потеряна на обходе ветки и не "
                        f"восстановлена ({type(exc).__name__}: {exc})"
                    ) from exc
                continue  # тот же offset_id -> без потерь и дублей
            logger.warning(
                f"{handle}#{post_id}: сбор комментариев прерван "
                f"({type(exc).__name__}: {exc}); собрано {len(comments)} — ветка может быть неполной. / "
                f"Пікірлерді жинау үзілді ({type(exc).__name__}): {len(comments)} жиналды, "
                f"тармақ толық болмауы мүмкін."
            )
            break

    if report is not None:
        report["comment_messages_walked"] += walked
        report["comments_collected"] += len(comments)
        report["comments_skipped_existing"] += skipped_existing
        report["comments_skipped_no_text"] += skipped_no_text
        report["comments_skipped_out_of_window"] += skipped_out_of_window

    logger.debug(
        f"{handle}#{post_id}: удержано {len(comments)} комментариев "
        f"(пройдено сообщений: {walked}, пропущено уже собранных: {skipped_existing}, "
        f"без текста: {skipped_no_text}, вне окна: {skipped_out_of_window})"
    )

    # Бюджет израсходован до нуля -> ветка почти наверняка обрезана лимитом.
    # Бюджет нөлге дейін жұмсалды -> тармақ шекпен қиылған болуы мүмкін.
    cap_hit = remaining <= 0
    if cap_hit:
        logger.warning(
            f"{handle}#{post_id}: УПЁРЛИСЬ В ЛИМИТ КОММЕНТАРИЕВ {limit} "
            f"(в окно попало {len(comments)}) — ветка обсуждения УСЕЧЕНА; "
            f"поднимите MAX_COMMENTS_PER_POST в config.py. / "
            f"ПІКІР ШЕГІ {limit} ТАУСЫЛДЫ — талқылау тармағы ҚИЫЛҒАН."
        )
    return comments, cap_hit


# Выбор веток для сбора комментариев
def load_comment_counts(comments_path: Path) -> dict[int, int]:
    """Сколько комментариев уже лежит на диске под каждым постом."""
    if not comments_path.exists():
        return {}
    try:
        df = pio.read_parquet(comments_path, columns=["parent_post_id"])
    except Exception as exc:
        logger.error(
            f"НЕ ПРОЧИТАН {comments_path.name}: {exc}. Считаю, что комментариев на "
            f"диске НЕТ — все ветки канала будут пройдены заново. / ОҚЫЛМАДЫ: "
            f"дискіде пікір жоқ деп саналады, барлық тармақ қайта аралады."
        )
        return {}
    counts = df["parent_post_id"].dropna().astype("int64").value_counts()
    return {int(pid): int(n) for pid, n in counts.items()}


def select_posts_for_comments(
    new_posts: list[dict[str, Any]],
    posts_path: Path,
    comments_path: Path,
    *,
    comment_limit: int,
) -> tuple[list[dict[str, Any]], int, int]:
    """Какие посты требуют сбора комментариев: новые этого прогона + недобранные с диска."""
    counts = load_comment_counts(comments_path)

    targets: list[dict[str, Any]] = []
    seen: set[int] = set()

    # 1) Посты, собранные в этом прогоне: их ветки ещё не трогали вообще.
    # 1) Осы прогонда жиналған посттар: олардың тармақтары мүлде қаралмаған.
    for post in new_posts:
        replies = int(post.get("replies_count") or 0)
        if replies <= 0:
            continue
        pid = int(post["id"])
        seen.add(pid)
        targets.append({"id": pid, "replies_count": replies, "reason": "new"})
    n_new = len(targets)

    # 2) Посты с диска, чьи ветки недобраны (в т.ч. обрезанные старым лимитом).
    # 2) Дискідегі толмаған тармақтар (ескі шекпен қиылғандарды қоса).
    n_repair = 0
    if posts_path.exists():
        try:
            disk = pio.read_parquet(posts_path, columns=["id", "replies_count"])
        except Exception as exc:
            logger.error(
                f"НЕ ПРОЧИТАН {posts_path.name}: {exc}. Ранее собранные ветки в этом "
                f"прогоне НЕ будут добраны. / ОҚЫЛМАДЫ: бұрынғы тармақтар "
                f"толықтырылмайды."
            )
            disk = None
        if disk is not None:
            repairs: list[dict[str, Any]] = []
            for pid, replies in zip(disk["id"], disk["replies_count"]):
                if pd.isna(pid):
                    continue
                pid = int(pid)
                replies = 0 if pd.isna(replies) else int(replies)
                if replies <= 0 or pid in seen:
                    continue
                stored = counts.get(pid, 0)
                if stored < replies and stored < comment_limit:
                    repairs.append({
                        "id": pid,
                        "replies_count": replies,
                        "reason": "repair",
                        "stored": stored,
                    })
            # Новые -> старые, как и обход канала / Жаңадан -> ескіге қарай.
            repairs.sort(key=lambda r: -r["id"])
            targets.extend(repairs)
            n_repair = len(repairs)

    return targets, n_new, n_repair


# Обработка одного канала
async def process_channel(
    client: TelegramClient,
    channel_cfg: dict[str, Any],
    actor_type: str,
    *,
    post_limit: int,
    comment_limit: int,
    semaphore: asyncio.Semaphore,
    reports: list[dict[str, Any]],
    state: RunState | None = None,
) -> dict[str, Any] | None:
    """Полный цикл по каналу: посты -> комментарии -> запись двух Parquet-файлов."""
    state = state or RunState.inert_state()
    handle = channel_cfg["handle"]
    safe = sanitize_handle(handle)
    report = new_walk_report(
        handle, actor_type, post_limit=post_limit, comment_limit=comment_limit
    )
    reports.append(report)

    # Прогон уже прерван другим каналом - этот даже не начинаем.
    # Прогон басқа арнамен үзілген - бұл арнаны бастамаймыз.
    if state.aborted:
        mark_never_attempted(report, state)
        return None

    # Для mass-каналов (новостные агентства) посты - лишь «родители» комментов:
    is_news_source = actor_type == cfg.MASS_NEWS_ACTOR
    post_actor_type = cfg.NEWS_POST_ACTOR if is_news_source else actor_type
    posts_filename = f"{safe}_news_posts.parquet" if is_news_source else f"{safe}_posts.parquet"
    posts_path = cfg.TELEGRAM_OUT_DIR / posts_filename
    comments_path = cfg.TELEGRAM_OUT_DIR / f"{safe}_comments.parquet"

    async with semaphore:
        # Пока канал ждал очереди, прогон мог оборваться - проверяем ещё раз.
        # Кезекте тұрғанда прогон үзілуі мүмкін - тағы бір рет тексереміз.
        if state.aborted:
            mark_never_attempted(report, state)
            return None
        # Предполётная проверка связи: не начинаем канал против мёртвого клиента.
        # Ұшу алдындағы тексеру: өлі клиентке қарсы арнаны бастамаймыз.
        if not await ensure_connected(client, state, where=handle, handle=handle):
            mark_never_attempted(report, state)
            return None
        try:
            # Идемпотентность: что уже лежит на диске - не качаем заново.
            # Идемпоттылық: дискіде барды қайта жүктемейміз.
            existing_post_ids = load_existing_ids(posts_path)
            existing_comment_ids = load_existing_ids(comments_path)
            if existing_post_ids:
                logger.info(f"{handle}: уже есть {len(existing_post_ids)} постов — пропущу их.")

            # Для новостных каналов посты помечаются news_source (транзит к комментам).
            # Жаңалық арналары үшін посттар news_source деп белгіленеді (транзит).
            posts = await fetch_channel_posts(
                client,
                handle,
                post_actor_type,
                limit=post_limit,
                skip_ids=existing_post_ids,
                report=report,
                state=state,
            )

            # Ветки берём не только под постами этого прогона: недобранные
            # ветки уже собранных постов тоже подлежат добору.
            targets, n_new_threads, n_repair_threads = select_posts_for_comments(
                posts, posts_path, comments_path, comment_limit=comment_limit
            )
            report["posts_selected_for_new_comments"] = n_new_threads
            report["posts_selected_for_comment_repair"] = n_repair_threads
            if targets:
                logger.info(
                    f"{handle}: веток к обходу {len(targets)} — новых постов "
                    f"{n_new_threads}, добор ранее собранных {n_repair_threads} "
                    f"(потолок комментариев {comment_limit}) / тармақтар: "
                    f"{len(targets)} = {n_new_threads} жаңа + {n_repair_threads} толықтыру"
                )
            elif posts:
                logger.info(f"{handle}: постов с обсуждениями нет / талқылауы бар пост жоқ.")

            all_comments: list[dict[str, Any]] = []

            if targets:
                for post in tqdm(
                    targets,
                    desc=f"💬 {handle} comments",
                    unit="post",
                    leave=False,
                ):
                    post_comments, cap_hit = await fetch_post_comments(
                        client,
                        handle,
                        post["id"],
                        limit=comment_limit,
                        salt=cfg.HASH_SALT,
                        skip_ids=existing_comment_ids,
                        report=report,
                        state=state,
                    )
                    all_comments.extend(post_comments)
                    if cap_hit:
                        report["posts_with_comment_cap_hit"] += 1
                        report["comments_truncated"] = True

            # Сохраняем атомарно в конце канала (посты и комменты вместе).
            # Арна соңында атомарлы сақтаймыз (посттар мен пікірлер бірге).
            df_posts = save_records(posts, posts_path, cfg.POST_COLUMNS)
            df_comments = save_records(all_comments, comments_path, cfg.COMMENT_COLUMNS)

            state.mark_progress()   # канал завершён - прогон точно жив
            posts_label = "news_source-постов" if is_news_source else "постов"
            logger.success(
                f"{handle}: всего {len(df_posts)} {posts_label} / {len(df_comments)} комментариев "
                f"(+{len(posts)} новых постов, +{len(all_comments)} новых комментов)"
            )
            return {
                "handle": handle,
                "actor_type": actor_type,
                "is_news_source": is_news_source,
                "posts_path": posts_path,
                "comments_path": comments_path,
                "n_posts": len(df_posts),
                "n_comments": len(df_comments),
            }

        except asyncio.CancelledError:
            # Сторожевой таймер снял зависший канал. Это не ошибка
            report["stop_reason"] = "aborted_stalled"
            report["error"] = None
            report["truncated"] = False
            logger.error(
                f"{handle}: обход снят сторожевым таймером ({cfg.STALL_TIMEOUT_SECONDS} с без "
                f"продвижения) / аралау күзет таймерімен тоқтатылды."
            )
            raise   # отмену не глотаем - она должна дойти до gather

        except RunAbortedError as exc:
            # Связь потеряна безвозвратно. Различаем первопричину и жертву:
            if state.abort_handle == handle:
                report["error"] = f"{type(exc).__name__}: {exc}"
                report["stop_reason"] = "error: ConnectionError"
                logger.error(
                    f"{handle}: СВЯЗЬ ПОТЕРЯНА ЗДЕСЬ и не восстановлена — прогон прерван. / "
                    f"БАЙЛАНЫС ОСЫ ЖЕРДЕ ЖОҒАЛДЫ — прогон үзілді."
                )
            else:
                report["error"] = None
                report["stop_reason"] = "aborted_connection_lost"
                logger.error(
                    f"{handle}: обход оборван аварией прогона (связь потеряна на "
                    f"{state.abort_handle}) — канал НЕ виноват. / Аралау прогон аварияси "
                    f"салдарынан үзілді."
                )
            report["truncated"] = False
            return None

        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            if report["stop_reason"] in ("not_started", "unknown"):
                # Обход постов не дошёл до собственного финала - фиксируем причину
                # здесь, иначе канал молча исчезнет из сводки.
                report["stop_reason"] = f"error: {type(exc).__name__}"
                _log_walk_outcome(report)
            logger.error(f"{handle}: канал упал, пропускаю / арна құлады, өткіземін — {type(exc).__name__}: {exc}")
            return None


# Оркестрация / Оркестрация
async def stall_watchdog(
    state: RunState,
    tasks: list["asyncio.Future[Any]"],
    *,
    timeout: float | None = None,
    interval: float | None = None,
) -> None:
    """Аварийно снять прогон, если он перестал продвигаться."""
    timeout = cfg.STALL_TIMEOUT_SECONDS if timeout is None else timeout
    interval = cfg.STALL_CHECK_INTERVAL_SECONDS if interval is None else interval
    while not state.finished:
        await asyncio.sleep(interval)
        if state.finished:
            return
        idle = state.seconds_idle()
        if idle < timeout:
            continue
        state.request_abort(
            kind="stall",
            reason=(
                f"нет продвижения {idle:.0f} с (порог {timeout:.0f} с): "
                f"ни одного пройденного сообщения и ни одного завершённого канала"
            ),
            where="watchdog",
        )
        logger.error(
            f"СТОРОЖЕВОЙ ТАЙМЕР: прогон не продвигается {idle:.0f} с "
            f"(порог {timeout:.0f} с) — аварийно останавливаю. / "
            f"КҮЗЕТ ТАЙМЕРІ: прогон {idle:.0f} с ілгерілемеді — авариялық тоқтату."
        )
        for task in tasks:
            if not task.done():
                task.cancel()
        return


async def run_collection(
    channels: list[tuple[dict[str, Any], str]],
    *,
    post_limit: int,
    comment_limit: int,
    skip_verify: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Подключиться к Telegram, верифицировать каналы и собрать их конкурентно."""
    reports: list[dict[str, Any]] = []
    if not cfg.HASH_SALT:
        logger.warning(
            "HASH_SALT пуст в .env: псевдонимизация ослаблена! "
            "Задайте длинную случайную строку. / HASH_SALT бос: ұзын кездейсоқ жол қойыңыз."
        )

    client = TelegramClient(cfg.session_path(), cfg.API_ID, cfg.API_HASH)
    # Telethon сам ждёт при FloodWait <= порога; выше - бросает, и ловим мы.
    # Telethon FloodWait <= шектен сам күтеді; одан жоғары - лақтырады, біз ұстаймыз.
    client.flood_sleep_threshold = cfg.FLOOD_SLEEP_THRESHOLD

    async with client:
        # --- Верификация / Тексеру ---
        if not skip_verify:
            handles = [c["handle"] for c, _ in channels]
            logger.info(f"Верификация {len(handles)} каналов / {len(handles)} арнаны тексеру…")
            verification = await verify_channels(client, handles)
            # Слияние, а не перезапись: прежние handle остаются на месте.
            # Қайта жазу емес, біріктіру: бұрынғы handle-дер сақталады.
            previous = load_verification(cfg.VERIFICATION_PATH)
            merged = merge_verification(
                previous, verification, verified_at=datetime.now().isoformat()
            )
            atomic_write_json(merged, cfg.VERIFICATION_PATH)
            logger.info(
                f"Результат верификации → {cfg.VERIFICATION_PATH} "
                f"(обновлено {len(verification)}, сохранено прежних "
                f"{len(merged) - len(verification)}, всего {len(merged)})"
            )

            # Оставляем только существующие каналы / Тек бар арналарды қалдырамыз.
            channels = [
                (c, a) for (c, a) in channels if verification.get(c["handle"], {}).get("exists")
            ]
            if not channels:
                logger.error("Ни один канал не подтверждён: нечего собирать / расталған арна жоқ.")
                return [], reports

        # --- Конкурентный сбор (<= MAX_CONCURRENT_CHANNELS) ---
        semaphore = asyncio.Semaphore(cfg.MAX_CONCURRENT_CHANNELS)
        state = RunState()
        tasks = [
            asyncio.ensure_future(
                process_channel(
                    client,
                    channel_cfg,
                    actor_type,
                    post_limit=post_limit,
                    comment_limit=comment_limit,
                    semaphore=semaphore,
                    reports=reports,
                    state=state,
                )
            )
            for channel_cfg, actor_type in channels
        ]
        watchdog = asyncio.ensure_future(stall_watchdog(state, tasks))
        try:
            # return_exceptions=True - падение одной задачи не отменяет остальные.
            # return_exceptions=True - бір тапсырманың құлауы қалғанын тоқтатпайды.
            results = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            state.finish()
            watchdog.cancel()
            with suppress(asyncio.CancelledError):
                await watchdog

    if state.aborted:
        # Прогон прерван целиком. Говорим это громко и называем, что осталось
        untouched = [
            r["handle"] for r in reports if r["stop_reason"] in NEVER_ATTEMPTED_REASONS
        ]
        logger.error(
            f"ПРОГОН ПРЕРВАН: {state.abort_reason}. Каналов не начато: {len(untouched)}"
            + (f" — {', '.join(untouched)}" if untouched else "")
            + ". Повторите прогон: собранное на диске сохранено, уже собранные id "
            "пропускаются. / ПРОГОН ҮЗІЛДІ: қайта іске қосыңыз."
        )

    # Отфильтровываем None и исключения / None мен қателерді сүзіп тастаймыз.
    return [r for r in results if isinstance(r, dict)], reports


def _json_default(value: Any) -> str:
    """Сериализация datetime в ISO 8601 для JSON-сводки (как в записях постов)."""
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def window_covered(report: dict[str, Any]) -> bool:
    """Покрыто ли окно этим каналом: обход дошёл до начала окна И данные сохранены."""
    return report["stop_reason"] == "reached_start" and not report.get("error")


def summarize_truncation(
    reports: list[dict[str, Any]],
    *,
    out_path: Path | None = None,
    run_id: str | None = None,
) -> Path | None:
    """Итог по усечению за прогон: блок в лог + logs/truncation_summary_<дата>.json."""
    if not reports:
        logger.info("Сводка об усечении: каналы не обходились / арналар араланбады.")
        return None

    truncated = [r for r in reports if r["truncated"]]
    comment_capped = [r for r in reports if r["comments_truncated"]]
    failed = [r for r in reports if r.get("error")]
    short_history = [r for r in reports if r["stop_reason"] == "channel_exhausted"]
    stale = [r for r in reports if r["stop_reason"] in ("not_started", "unknown")]
    # «канал упал» и «канал даже не начинался» - разные вещи, и
    # раньше они сливались в channels_failed. Читатель сводки должен отличать
    never_attempted = [r for r in reports if r["stop_reason"] in NEVER_ATTEMPTED_REASONS]
    aborted_mid_walk = [r for r in reports if r["stop_reason"] in ABORTED_REASONS]
    reached = [r for r in reports if r["stop_reason"] == "reached_start"]
    # Полноту доказывает только reached_start. Всё остальное - лимит, конец истории
    incomplete = [r for r in reports if not window_covered(r)]

    logger.info("=" * 78)
    logger.info(
        f"СВОДКА ОБ УСЕЧЕНИИ / ҚИЫЛУ ЖИЫНТЫҒЫ — каналов: {len(reports)}, "
        f"окно {cfg.COLLECTION_START:%Y-%m-%d} … {cfg.COLLECTION_END:%Y-%m-%d}"
    )

    if not incomplete and not comment_capped:
        logger.success(
            f"УСЕЧЕНИЯ НЕТ: все {len(reports)} каналов пройдены до начала окна "
            f"{cfg.COLLECTION_START:%Y-%m-%d}. / ҚИЫЛУ ЖОҚ: барлық {len(reports)} арна "
            f"терезе басына дейін толық араланды."
        )
    else:
        if incomplete:
            logger.warning(
                f"ПОЛНОТА НЕ ПОДТВЕРЖДЕНА: {len(incomplete)} из {len(reports)} каналов не покрыли "
                f"окно: не дошли до его начала {cfg.COLLECTION_START:%Y-%m-%d} или данные не "
                f"сохранены. / ТОЛЫҚТЫҒЫ РАСТАЛМАДЫ: {len(reports)} арнаның {len(incomplete)}-і "
                f"терезені жаппады (басына жетпеді немесе деректер сақталмады)."
            )
        if truncated:
            logger.warning(
                f"УСЕЧЕНО ЛИМИТОМ ПОСТОВ / пост шегімен ҚИЫЛҒАН: {len(truncated)} из {len(reports)}"
            )
            for r in sorted(truncated, key=lambda x: -(x["days_not_covered"] or 0)):
                oldest = r["oldest_date_reached"]
                oldest_str = f"{oldest:%Y-%m-%d}" if oldest is not None else "—"
                logger.warning(
                    f"  • {r['handle']:<24} лимит {r['post_limit']}, собрано {r['posts_collected']}, "
                    f"дошли до {oldest_str}, не покрыто {r['days_not_covered']} дн."
                )
        if short_history:
            # Не наш лимит, но окно всё равно не закрыто - молчать об этом нельзя.
            # Біздің шек емес, бірақ терезе бәрібір жабылмаған.
            logger.warning(
                f"НЕ ДОШЛИ ДО НАЧАЛА ОКНА ({len(short_history)} из {len(reports)}), лимит ни при чём: "
                f"кончилась история канала или канал пуст / "
                f"арна тарихы бітті немесе арна бос"
            )
            for r in sorted(short_history, key=lambda x: -(x["days_not_covered"] or 0)):
                oldest = r["oldest_date_reached"]
                oldest_str = f"{oldest:%Y-%m-%d}" if oldest is not None else "—"
                gap = r["days_not_covered"]
                logger.warning(
                    f"  • {r['handle']:<24} собрано {r['posts_collected']}, дошли до {oldest_str}, "
                    f"не покрыто {gap if gap is not None else '?'} дн."
                )
        if comment_capped:
            logger.warning(
                f"УСЕЧЕНЫ ВЕТКИ КОММЕНТАРИЕВ / пікір тармақтары ҚИЫЛҒАН: {len(comment_capped)} каналов"
            )
            for r in sorted(comment_capped, key=lambda x: -x["posts_with_comment_cap_hit"]):
                logger.warning(
                    f"  • {r['handle']:<24} постов с упором в лимит {r['comment_limit']}: "
                    f"{r['posts_with_comment_cap_hit']}"
                )
        if failed:
            logger.warning(f"КАНАЛЫ С ОШИБКОЙ / қатемен аяқталған арналар: {len(failed)}")
            for r in failed:
                logger.warning(f"  • {r['handle']:<24} {r['error']}")
        if aborted_mid_walk:
            # Канал шёл нормально; его оборвала авария прогона. Отдельной строкой,
            logger.warning(
                f"ОБХОД ОБОРВАН АВАРИЕЙ ПРОГОНА (канал не виноват) / прогон аварияси үзді: "
                f"{len(aborted_mid_walk)}"
            )
            for r in aborted_mid_walk:
                logger.warning(f"  • {r['handle']:<24} {r['stop_reason']}")
        if never_attempted:
            logger.warning(
                f"НЕ НАЧАТЫ ВОВСЕ (прогон умер раньше, чем дошёл до них) / мүлде басталмады: "
                f"{len(never_attempted)}"
            )
            logger.warning(f"  {', '.join(r['handle'] for r in never_attempted)}")
            logger.warning(
                "  Эти каналы НЕ проверялись: их состояние на диске осталось прежним. "
                "Повторный прогон обязан покрыть именно их. / Бұл арналар тексерілмеді."
            )
        if stale:
            # Обход не дошёл до собственного финала (прерван снаружи) - состояние
            # неизвестно, и выдавать его за полноту нельзя.
            logger.warning(
                f"ОБХОД НЕ ЗАВЕРШЁН (прерван извне), состояние неизвестно / аралау аяқталмады: "
                f"{', '.join(r['handle'] for r in stale)}"
            )
        if not truncated and not comment_capped:
            logger.info(
                "Лимиты постов и комментариев нигде не исчерпаны / "
                "пост және пікір шектері еш жерде таусылмады."
            )

    # Что нужно повторному прогону
    # После аварии оператор должен видеть три группы, не одну кучу «неполных»:
    if never_attempted or aborted_mid_walk:
        logger.warning("-" * 78)
        logger.warning(
            "ЧТО ДОЛЖЕН ПОКРЫТЬ ПОВТОРНЫЙ ПРОГОН / қайта прогон нені қамтуы керек:"
        )
        logger.warning(
            f"  дошли до начала окна .......... {len(reached):>3} из {len(reports)}"
            + (f" — {', '.join(r['handle'] for r in reached)}" if reached else "")
        )
        logger.warning(
            f"  упали по своей причине ........ {len(failed):>3}"
            + (f" — {', '.join(r['handle'] for r in failed)}" if failed else "")
        )
        logger.warning(
            f"  оборваны аварией прогона ...... {len(aborted_mid_walk):>3}"
            + (f" — {', '.join(r['handle'] for r in aborted_mid_walk)}" if aborted_mid_walk else "")
        )
        logger.warning(
            f"  НЕ начаты вовсе ............... {len(never_attempted):>3}"
            + (f" — {', '.join(r['handle'] for r in never_attempted)}" if never_attempted else "")
        )
        logger.warning(
            "  Повторный прогон безопасен: запись атомарна по каналу, "
            "уже собранные id пропускаются. / Қайта прогон қауіпсіз."
        )
        logger.warning("-" * 78)

    run_id = run_id or new_run_id()
    out_path = out_path or (cfg.LOGS_DIR / f"truncation_summary_{run_id}.json")
    out_path = _non_clobbering_path(out_path)
    payload = {
        "run_id": run_id,
        "generated_at": datetime.now().isoformat(),
        "window_start": cfg.COLLECTION_START,
        "window_end": cfg.COLLECTION_END,
        "channels_total": len(reports),
        "channels_truncated_by_post_limit": len(truncated),
        "channels_with_comment_cap_hit": len(comment_capped),
        "channels_failed": len(failed),
        "channels_never_attempted": len(never_attempted),
        "channels_aborted_mid_walk": len(aborted_mid_walk),
        "channels_reached_window_start": len(reached),
        "channels_not_reaching_window_start": len(reports) - len(reached),
        # Окно не покрыто: обход не дошёл до начала или данные не сохранены.
        # Терезе жабылмаған: басына жетпеді немесе деректер сақталмады.
        "channels_window_not_covered": len(incomplete),
        "resume_needed_handles": [r["handle"] for r in incomplete],
        "any_truncation": bool(truncated or comment_capped),
        # Прогон дошёл до конца сам или был аварийно остановлен.
        # Прогон өз аяғына жетті ме, әлде авариялық тоқтатылды ма.
        "run_aborted": bool(never_attempted or aborted_mid_walk),
        # Полнота окна подтверждается только тем, что каждый канал дошёл до его начала и сохранён.
        # Терезенің толықтығын әр арнаның басына жетуі ғана растайды.
        "all_channels_reached_window_start": not incomplete,
        "channels": reports,
    }
    atomic_write_json(payload, out_path, default=_json_default)
    logger.info(f"Сводка об усечении → {out_path}")
    logger.info("=" * 78)
    return out_path


def show_heads(results: list[dict[str, Any]]) -> None:
    """Вывести head() собранных Parquet для визуальной проверки (через логгер)."""
    for res in results:
        for kind, path in (("POSTS", res["posts_path"]), ("COMMENTS", res["comments_path"])):
            try:
                df = pio.read_parquet(path)
                preview = df.head().to_string(max_colwidth=60)
                logger.info(f"\n=== {res['handle']} {kind} ({len(df)} строк) — {path.name} ===\n{preview}\n")
            except Exception as exc:
                logger.warning(f"Не смог показать {path}: {exc}")


# CLI
def parse_args() -> argparse.Namespace:
    """Разбор аргументов командной строки. / Командалық жол аргументтерін талдау."""
    parser = argparse.ArgumentParser(
        description="Telegram-парсер корпуса экономического дискурса РК (Telethon).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Показать план сбора без подключения к Telegram / қосылмай тек жоспарды көрсету.",
    )
    parser.add_argument(
        "--channels",
        choices=["gov", "blogger", "both"],
        default="both",
        help="Какие категории собирать / қай категорияларды жинау (default: both).",
    )
    parser.add_argument(
        "--limit-per-channel",
        type=int,
        default=cfg.DEFAULT_POST_LIMIT,
        help=f"Потолок постов на канал / арнадағы пост шегі (default: {cfg.DEFAULT_POST_LIMIT}).",
    )
    parser.add_argument(
        "--channel",
        "--only",
        dest="only",
        default=None,
        help="Собрать только один handle, напр. @KZgovernment (для теста) / бір ғана handle.",
    )
    parser.add_argument(
        "--actor-type",
        choices=sorted(set(cfg.CATEGORY_TO_ACTOR.values())),
        default=None,
        help=(
            "actor_type для --channel, которого НЕТ в sources.json. Без него такой "
            "handle отвергается: молча взятый government подмешивал бы канал в S_gov "
            "(аудит 2026-09-04, находка 20). / sources.json-да жоқ handle үшін "
            "actor_type; онсыз мұндай handle қабылданбайды."
        ),
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Пропустить шаг верификации каналов / тексеру қадамын өткізу.",
    )
    parser.add_argument(
        "--include-news",
        action="store_true",
        help=(
            "Также собирать высокоохватные новостные каналы (mass) РАДИ КОММЕНТАРИЕВ; "
            "их посты пишутся отдельно как news_source и НЕ смешиваются с S_bloggers. "
            "/ Жаңалық арналарын да жинау (пікірлер үшін). Default: off."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Точка входа. / Кіру нүктесі."""
    setup_logging()
    args = parse_args()

    run_id = new_run_id()
    logger.info(f"ПРОГОН / ПРОГОН id: {run_id}")

    # Окна печатаем и проверяем до всего остального - до сети, до чтения
    # sources.json и независимо от --dry-run.
    log_window_config()
    try:
        check_collection_window_covers_analysis()
    except WindowConfigError as exc:
        logger.error(str(exc))
        sys.exit(2)

    sources = load_sources()
    try:
        channels = build_channel_list(
            sources,
            args.channels,
            args.only,
            include_news=args.include_news,
            actor_type_override=args.actor_type,
        )
    except UnknownChannelError as exc:
        logger.error(str(exc))
        sys.exit(2)

    logger.info(
        f"К сбору запланировано каналов / жоспарланған арналар: {len(channels)} "
        f"(категории: {args.channels}, новостные/жаңалықтар: {args.include_news}, "
        f"лимит/канал: {args.limit_per_channel}, "
        f"потолок комментариев/пост: {cfg.MAX_COMMENTS_PER_POST})"
    )
    for channel_cfg, actor_type in channels:
        if actor_type == cfg.MASS_NEWS_ACTOR:
            # Новостной канал: комментарии=mass, посты пишутся отдельно как news_source.
            # Жаңалық арнасы: пікірлер=mass, посттар бөлек news_source ретінде.
            logger.info(
                f"  • {channel_cfg['handle']:<22} → actor_type={actor_type} "
                f"(комментарии=mass; посты → {cfg.NEWS_POST_ACTOR}, отдельный файл)"
            )
        else:
            logger.info(f"  • {channel_cfg['handle']:<22} → actor_type={actor_type}")

    # --- DRY-RUN: ничего не качаем, только показываем план ---
    if args.dry_run:
        logger.info("DRY-RUN: подключения к Telegram нет, файлы не пишутся / қосылым жоқ.")
        return

    if not cfg.credentials_present():
        logger.error(
            f"Заданы не все ключи. Создайте .env c {cfg.ENV_API_ID} и {cfg.ENV_API_HASH} "
            f"(получить на https://my.telegram.org). / .env файлын толтырыңыз."
        )
        return

    results, reports = asyncio.run(
        run_collection(
            channels,
            post_limit=args.limit_per_channel,
            comment_limit=cfg.MAX_COMMENTS_PER_POST,
            skip_verify=args.skip_verify,
        )
    )

    if results:
        total_posts = sum(r["n_posts"] for r in results)
        total_comments = sum(r["n_comments"] for r in results)
        logger.success(
            f"Готово / Дайын: {len(results)} каналов, "
            f"{total_posts} постов, {total_comments} комментариев."
        )
        show_heads(results)
    else:
        logger.warning("Ничего не собрано / Ештеңе жиналмады.")

    # Сводка - последней, чтобы её было видно в хвосте лога / соңында шығарамыз.
    summarize_truncation(reports, run_id=run_id)


if __name__ == "__main__":
    main()
