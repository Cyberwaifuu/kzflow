from __future__ import annotations

import os
from datetime import datetime, timezone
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
# Фиксированные параметры из методологии (draft paper.pdf, Section III-A).
# Методологиядан алынған тұрақты параметрлер (~ 114 күн).
COLLECTION_START: datetime = datetime(2026, 5, 20, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 25 мая / 25 мамырдың соңына дейін қоса.
COLLECTION_END: datetime = datetime(2026, 8, 29, 23, 59, 59, tzinfo=timezone.utc)

# Аналитическое окно
# Сбор шёл с COLLECTION_START (декабрь), но за дек-янв набирается ~142 документа
# против ~8000 за март-май. Причина этой разреженности - не Telegram API:
ANALYSIS_START: datetime = datetime(2026, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
# Конец окна - включительно весь день 25 мая / 25 мамырдың соңына дейін қоса.
ANALYSIS_END: datetime = datetime(2026, 5, 25, 23, 59, 59, tzinfo=timezone.utc)

# Параметры сбора
MAX_CONCURRENT_CHANNELS: int = 3      # <= 5 каналов одновременно / бір уақытта <= 5 арна
MAX_COMMENTS_PER_POST: int = 200      # лимит комментариев на пост / посттағы пікір шегі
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
