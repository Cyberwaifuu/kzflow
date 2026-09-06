from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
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
COLLECTION_START: datetime = datetime(2025, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 4 сентября / 4 қыркүйектің соңына дейін қоса.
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
# Сбор шёл с COLLECTION_START (декабрь), но за дек-янв набирается ~142 документа
# против ~8000 за март-май. Причина этой разреженности - не Telegram API:
ANALYSIS_START: datetime = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 25 мая / 25 мамырдың соңына дейін қоса.
ANALYSIS_END: datetime = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

# Единственный источник истины для членства в окне: календарные дни Астаны.
# Терезеге кірудің жалғыз ақиқат көзі: Астананың күнтізбелік күндері.
ANALYSIS_START_LOCAL_DAY: str = ANALYSIS_START.strftime("%Y-%m-%d")   # 2026-02-01
ANALYSIS_END_LOCAL_DAY: str = ANALYSIS_END.strftime("%Y-%m-%d")       # 2026-05-25


def analysis_local_day_bounds() -> tuple[str, str]:
    """Границы аналитического окна как календарные дни Астаны (обе включительно)."""
    return ANALYSIS_START_LOCAL_DAY, ANALYSIS_END_LOCAL_DAY


def analysis_window_days() -> int:
    """Сколько полных местных суток в аналитическом окне (ожидается 114)."""
    d0 = datetime.strptime(ANALYSIS_START_LOCAL_DAY, "%Y-%m-%d").date()
    d1 = datetime.strptime(ANALYSIS_END_LOCAL_DAY, "%Y-%m-%d").date()
    return (d1 - d0).days + 1


def analysis_utc_instants() -> tuple[datetime, datetime]:
    """Те же границы как точные UTC-моменты (для логов и сверок, не для фильтра)."""
    d0 = datetime.strptime(ANALYSIS_START_LOCAL_DAY, "%Y-%m-%d").replace(tzinfo=LOCAL_TZ)
    d1 = datetime.strptime(ANALYSIS_END_LOCAL_DAY, "%Y-%m-%d").replace(
        hour=23, minute=59, second=59, microsecond=999999, tzinfo=LOCAL_TZ
    )
    return d0.astimezone(timezone.utc), d1.astimezone(timezone.utc)

# Параметры сбора
MAX_CONCURRENT_CHANNELS: int = 3      # <= 5 каналов одновременно / бір уақытта <= 5 арна
# Лимит комментариев на пост. 1000, а не 200.
MAX_COMMENTS_PER_POST: int = 1000     # лимит комментариев на пост / посттағы пікір шегі
# Потолок собранных постов на канал по умолчанию (бюджет тратится только на
# реально записанные посты, см. fetch_channel_posts).
DEFAULT_POST_LIMIT: int = 20000       # потолок постов на канал по умолчанию

# Порог авто-ожидания FloodWait внутри Telethon (сек).
FLOOD_SLEEP_THRESHOLD: int = 60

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
