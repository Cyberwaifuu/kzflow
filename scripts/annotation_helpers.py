from __future__ import annotations

import json
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

# Пути проекта / Жоба жолдары
# Считаем относительно расположения файла, чтобы не зависеть от cwd
# (тот же приём, что в build_annotation_sample.py / filter_and_annotate.py).
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ANNOTATION_DIR: Path = DATA_DIR / "annotation"
BACKUPS_DIR: Path = ANNOTATION_DIR / "backups"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
SAMPLE_PARQUET: Path = ANNOTATION_DIR / "sample_for_labeling.parquet"

# Контролируемые словари
# Темы строго из build_annotation_sample.py. Порядок и значения
TOPICS: list[str] = [
    "currency", "inflation", "tariffs", "fuel", "taxes",
    "pensions", "wages", "policy_rate", "other", "off_topic",
]

# Подписи тем для UI (ключ остаётся английским - он и пишется в parquet).
# Тақырып белгілері (кілт ағылшынша қалады - parquet-ке сол жазылады).
TOPIC_LABELS_RU: dict[str, str] = {
    "currency": "currency — курс/валюта",
    "inflation": "inflation — инфляция/рост цен",
    "tariffs": "tariffs — тарифы ЖКХ",
    "fuel": "fuel — топливо/ГСМ",
    "taxes": "taxes — налоги",
    "pensions": "pensions — пенсии/ЕНПФ",
    "wages": "wages — зарплаты/МРП",
    "policy_rate": "policy_rate — базовая ставка",
    "other": "other — другая эконом. тема",
    "off_topic": "off_topic — НЕ экономика (исключается)",
}

# Тональность: целые +1 / 0 / -1. Уверенность: 1 / 2 / 3.
SENTIMENTS: list[int] = [1, 0, -1]
CONFIDENCES: list[int] = [1, 2, 3]

# actor_type в корпусе = government / blogger / mass.
ACTOR_CONFIRM_OPTIONS: list[str] = ["gov", "blogger", "mass"]
ASSIGNED_TO_CONFIRM: dict[str, str] = {
    "government": "gov",
    "blogger": "blogger",
    "mass": "mass",
}

# Поля разметки (на старте None). Только их и трогаем при записи.
# Белгілеу өрістері (басында None). Жазғанда тек осыларды өзгертеміз.
LABEL_COLS: list[str] = [
    "label_sentiment",
    "label_topic",
    "label_actor_confirmed",
    "labeled_by",
    "labeled_at",
    "label_confidence",
    "notes",
]

DEFAULT_ANNOTATOR: str = "sabina"

# Логирование настраиваем один раз на процесс (Streamlit гоняет скрипт много
# раз - без этого флага loguru добавил бы десятки одинаковых синков).
_LOG_CONFIGURED: bool = False


# Логи / Логтар
def setup_logging(date_str: str) -> None:
    """Однократно подключает файловый лог logs/annotation_session_{date}.log."""
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.add(
        LOGS_DIR / f"annotation_session_{date_str}.log",
        rotation="5 MB",
        encoding="utf-8",
        enqueue=True,
    )
    _LOG_CONFIGURED = True


# Мелкие утилиты типов
def is_missing(value: Any) -> bool:
    """True, если значение «пустое» (None / NaN / pd.NA). Безопасно для списков:"""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def to_int_or_none(value: Any) -> Optional[int]:
    """Приводит метку (sentiment/confidence) к int или None (parquet мог вернуть float)."""
    if is_missing(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_topics(value: Any) -> list[str]:
    """Читает label_topic обратно в список. Хранение - JSON-строка списка"""
    if is_missing(value):
        return []
    if isinstance(value, (list, tuple)):
        return [str(t) for t in value]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            return []
        if isinstance(parsed, list):
            return [str(t) for t in parsed]
        return []
    return []


def dump_topics(topics: list[str]) -> str:
    """Сериализует список тем в JSON-строку (ensure_ascii=False - без \\uXXXX)."""
    return json.dumps([str(t) for t in topics], ensure_ascii=False)


# Загрузка
def load_dataframe(path: Path = SAMPLE_PARQUET) -> pd.DataFrame:
    """Читает выборку один раз. Поля разметки приводим к object - единый тип,"""
    df = pd.read_parquet(path)
    df = df.reset_index(drop=True)
    for col in LABEL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(object)
    return df


# Сохранение
def _frame_for_disk(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("label_sentiment", "label_confidence"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    return out


def _pinned_schema(out: pd.DataFrame, path: Path) -> "pa.Schema | None":
    """Схема Arrow прежнего файла для тех же колонок; новые колонки - по выводу."""
    if not path.exists():
        return None
    try:
        prev = pq.read_schema(path)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Не прочитал схему {}: {}. Пишу с выводом типов. / Схема оқылмады.",
            path.name, exc,
        )
        return None

    inferred = pa.Schema.from_pandas(out, preserve_index=False)
    fields = []
    for name in out.columns:
        if name in prev.names and not pa.types.is_null(prev.field(name).type):
            fields.append(prev.field(name).with_nullable(True))
        else:
            fields.append(inferred.field(name).with_nullable(True))
    return pa.schema(fields)


def atomic_save(df: pd.DataFrame, path: Path = SAMPLE_PARQUET) -> None:
    """
    Атомарная перезапись всей таблицы: пишем во временный файл рядом, затем
    os.replace (атомарно в пределах одной ФС, в т.ч. на Windows). Если сбой
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        out = _frame_for_disk(df)
        schema = _pinned_schema(out, path)
        table = None
        if schema is not None:
            try:
                table = pa.Table.from_pandas(out, schema=schema, preserve_index=False)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Схема прежнего {} не подошла ({}: {}), пишу с выводом типов. "
                    "Проверьте, не изменился ли смысл колонок. / Ескі схема "
                    "келмеді, типтер автоматты анықталады.",
                    path.name, type(exc).__name__, exc,
                )
        if table is None:
            table = pa.Table.from_pandas(out, preserve_index=False)
        pq.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.remove(tmp)
        except OSError:
            pass
        raise


def make_session_backup(timestamp: str, src: Path = SAMPLE_PARQUET) -> Optional[Path]:
    """
    Один раз за сессию копирует текущий файл в
    data/annotation/backups/sample_before_session_{timestamp}.parquet.
    """
    if not src.exists():
        return None
    BACKUPS_DIR.mkdir(parents=True, exist_ok=True)
    dst = BACKUPS_DIR / f"sample_before_session_{timestamp}.parquet"
    shutil.copy2(src, dst)
    logger.info("Резервная копия перед сессией: {}", dst)
    return dst


# Прогресс и статистика / Прогресс пен статистика
def count_labeled(df: pd.DataFrame) -> int:
    """Сколько строк уже размечено (label_sentiment не пуст)."""
    return int(df["label_sentiment"].map(lambda v: not is_missing(v)).sum())


def first_unlabeled_pos(df: pd.DataFrame) -> Optional[int]:
    """Позиция первого документа без sentiment - точка возобновления."""
    flags = df["label_sentiment"].map(is_missing).tolist()
    for i, missing in enumerate(flags):
        if missing:
            return i
    return None


def compute_stats(df: pd.DataFrame) -> dict:
    """
    Сводка для сайдбара: всего / размечено / осталось, распределение
    тональности по размеченным, число confidence=1 (на повторный проход).
    """
    total = len(df)
    labeled = count_labeled(df)
    sent_dist = {1: 0, 0: 0, -1: 0}
    low_conf = 0
    for s, t in zip(df["label_sentiment"], df["label_topic"]):
        v = to_int_or_none(s)
        if v in sent_dist and "off_topic" not in parse_topics(t):
            sent_dist[v] += 1
    for c in df["label_confidence"]:
        if to_int_or_none(c) == 1:
            low_conf += 1
    return {
        "total": total,
        "labeled": labeled,
        "remaining": total - labeled,
        "sentiment_dist": sent_dist,
        "low_confidence": low_conf,
    }


def normalize_assigned_actor(actor_type: Any) -> str:
    """government->gov, иначе как есть (blogger/mass). Для сравнения с подтверждением."""
    return ASSIGNED_TO_CONFIRM.get(str(actor_type), str(actor_type))
