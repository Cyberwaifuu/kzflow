from __future__ import annotations

import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv

# Пути проекта / Жоба жолдары
# config.py лежит в scripts/, поэтому корень проекта - на уровень выше.
# config.py - scripts/ ішінде, сондықтан жоба түбірі (root) бір деңгей жоғары.
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent

# Загружаем .env из корня проекта (а не из cwd) / Жоба түбірінен .env жүктейміз.
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
TELEGRAM_OUT_DIR: Path = RAW_DIR / "telegram"          # один Parquet на канал
LOGS_DIR: Path = PROJECT_ROOT / "logs"
SOURCES_PATH: Path = DATA_DIR / "sources.json"
VERIFICATION_PATH: Path = RAW_DIR / "channel_verification.json"

# Окно сбора
COLLECTION_START: datetime = datetime(2025, 11, 30, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 6 сентября / 6 қыркүйектің соңына дейін қоса.
COLLECTION_END: datetime = datetime(2026, 9, 6, 23, 59, 59, tzinfo=timezone.utc)

# Часовой пояс дневной агрегации
LOCAL_TZ_NAME: str = "Asia/Almaty"
LOCAL_TZ: timezone = timezone(timedelta(hours=5))


def local_day(dt: datetime) -> str:
    """Календарный день Астаны (YYYY-MM-DD) для UTC-момента."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(LOCAL_TZ).strftime("%Y-%m-%d")


# Аналитическое окно
# Окно расширено 2026-09-07: было 01.02-25.05.2026 (114 суток), стало
# 01.12.2025 ... 31.08.2026 (274 суток).
ANALYSIS_START: datetime = datetime(2025, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 31 августа / 31 тамыздың соңына дейін қоса.
ANALYSIS_END: datetime = datetime(2026, 8, 31, 23, 59, 59, tzinfo=timezone.utc)

# Единственный источник истины для членства в окне: календарные дни Астаны.
# Терезеге кірудің жалғыз ақиқат көзі: Астананың күнтізбелік күндері.
ANALYSIS_START_LOCAL_DAY: str = ANALYSIS_START.strftime("%Y-%m-%d")   # 2025-12-01
ANALYSIS_END_LOCAL_DAY: str = ANALYSIS_END.strftime("%Y-%m-%d")       # 2026-08-31

# Окно статьи v1 (заморожено)
# Окно, на котором построен замороженный корпус v1 (all_documents.parquet) и все
# опубликованные на нём цифры. Оно не следует за ANALYSIS_START/END: оно
V1_PAPER_WINDOW: tuple[date, date] = (date(2026, 2, 1), date(2026, 5, 25))
V1_PAPER_WINDOW_DAYS: tuple[str, str] = (
    V1_PAPER_WINDOW[0].isoformat(),
    V1_PAPER_WINDOW[1].isoformat(),
)
# Эталон плотности S_gov на v1 в этом окне: (покрытых дней, пустых дней).
# Осы терезедегі v1 S_gov тығыздығының эталоны: (қамтылған, бос).
V1_PAPER_GOV_BASELINE: tuple[int, int] = (58, 56)


def analysis_local_day_bounds() -> tuple[str, str]:
    """Границы аналитического окна как календарные дни Астаны (обе включительно)."""
    return ANALYSIS_START_LOCAL_DAY, ANALYSIS_END_LOCAL_DAY


def analysis_window_days() -> int:
    """Сколько полных местных суток в аналитическом окне (ожидается 274)."""
    d0 = datetime.strptime(ANALYSIS_START_LOCAL_DAY, "%Y-%m-%d").date()
    d1 = datetime.strptime(ANALYSIS_END_LOCAL_DAY, "%Y-%m-%d").date()
    return (d1 - d0).days + 1


def _as_date(value: str | date | datetime) -> date:
    """Привести YYYY-MM-DD / date / datetime к date. Для datetime берётся календарная"""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return datetime.strptime(value, "%Y-%m-%d").date()


def local_day_utc_bounds(
    start_day: str | date | datetime,
    end_day: str | date | datetime,
) -> tuple[datetime, datetime]:
    """Календарные дни Астаны -> точные UTC-моменты начала первого и конца последнего."""
    d0, d1 = _as_date(start_day), _as_date(end_day)
    i0 = datetime(d0.year, d0.month, d0.day, 0, 0, 0, 0, tzinfo=LOCAL_TZ)
    i1 = datetime(d1.year, d1.month, d1.day, 23, 59, 59, 999999, tzinfo=LOCAL_TZ)
    return i0.astimezone(timezone.utc), i1.astimezone(timezone.utc)


def analysis_utc_instants() -> tuple[datetime, datetime]:
    """Границы аналитического окна как точные UTC-моменты (для логов и сверок)."""
    return local_day_utc_bounds(ANALYSIS_START_LOCAL_DAY, ANALYSIS_END_LOCAL_DAY)

# Параметры сбора
MAX_CONCURRENT_CHANNELS: int = 3      # <= 5 каналов одновременно / бір уақытта <= 5 арна
# Лимит комментариев на пост. 1000, а не 200.
MAX_COMMENTS_PER_POST: int = 1000     # лимит комментариев на пост / посттағы пікір шегі
# Потолок собранных постов на канал по умолчанию (бюджет тратится только на
# реально записанные посты, см. fetch_channel_posts).
DEFAULT_POST_LIMIT: int = 20000       # потолок постов на канал по умолчанию

# Порог авто-ожидания FloodWait внутри Telethon (сек).
FLOOD_SLEEP_THRESHOLD: int = 60

# Разрыв связи и зависание
# Один разрыв соединения на

# Сколько раз пытаться восстановить соединение, прежде чем прервать прогон.
RECONNECT_MAX_ATTEMPTS: int = 5
# Экспоненциальная пауза между попытками: BASE * 2**(n-1) -> 2, 4, 8, 16, 32 с.
# Экспоненциалды кідіріс: 2, 4, 8, 16, 32 с.
RECONNECT_BACKOFF_BASE_SECONDS: float = 2.0
# Жёсткий потолок суммарного ожидания переподключения (сумма пауз выше = 62 с;
RECONNECT_MAX_TOTAL_SECONDS: float = 180.0

# Сторожевой таймер: сколько секунд прогон может не продвигаться, прежде чем его
# аварийно остановят. «Продвижение» - это пройденное сообщение ветки или поста
STALL_TIMEOUT_SECONDS: int = 600
# Как часто сторож проверяет простой (мелкая величина: сама проверка бесплатна).
# Күзетшінің тексеру аралығы.
STALL_CHECK_INTERVAL_SECONDS: int = 30

# Имена переменных окружения
ENV_API_ID: str = "TG_API_ID"
ENV_API_HASH: str = "TG_API_HASH"
ENV_SESSION: str = "TG_SESSION_NAME"
ENV_SALT: str = "HASH_SALT"

# Значения читаем здесь же, один раз / Мәндерді осы жерде бір рет оқимыз.
API_ID: int = int(os.getenv(ENV_API_ID, "0") or "0")
API_HASH: str = os.getenv(ENV_API_HASH, "")
SESSION_NAME: str = os.getenv(ENV_SESSION, "kursach_session")
HASH_SALT: str = os.getenv(ENV_SALT, "")

# Сопоставление категорий sources.json -> actor_type
# sources.json категориясы -> actor_type сәйкестігі.
CATEGORY_TO_ACTOR: dict[str, str] = {
    "government": "government",
    "bloggers": "blogger",
    "mass": "mass",
}

# Категории, которые реально парсим из sources.json. "mass" - особый случай:
PARSEABLE_CATEGORIES: tuple[str, ...] = ("government", "bloggers", "mass")

# --- Новостные каналы массового уровня / Массалық деңгейдегі жаңалық арналары --
# Высокоохватные новостные каналы собираются ради комментариев (mass-уровень).
MASS_NEWS_SECTION: str = "high_reach_news_channels"
# actor_type, которым помечаются комментарии под новостными каналами (S_mass).
# Жаңалық арналарының пікірлері белгіленетін actor_type (S_mass).
MASS_NEWS_ACTOR: str = "mass"
# actor_type, которым помечаются сами посты новостных каналов (транзит к комментам,
# Не сигнал blogger/gov). Жаңалық посттары белгіленетін actor_type (тек транзит).
NEWS_POST_ACTOR: str = "news_source"

# Схема Parquet / Parquet схемасы
# Явный порядок колонок гарантирует стабильную схему даже при пустом DataFrame.
# Бағандардың нақты реті бос DataFrame жағдайында да тұрақты схеманы кепілдейді.
POST_COLUMNS: tuple[str, ...] = (
    "id",
    "channel",
    "date",
    "text",
    "actor_type",
    "views",
    "forwards",
    "replies_count",
)
COMMENT_COLUMNS: tuple[str, ...] = (
    "id",
    "parent_post_id",
    "channel",
    "date",
    "text",
    "actor_type",
    "user_hash",
)


def credentials_present() -> bool:
    """Проверка, заданы ли API-ключи Telegram."""
    return bool(API_ID and API_HASH)


def session_path() -> str:
    """Полный путь к файлу сессии Telethon (привязан к корню проекта, не к cwd)."""
    return str(PROJECT_ROOT / SESSION_NAME)
