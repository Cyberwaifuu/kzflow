from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from loguru import logger

import config as cfg


# Логирование / Логтау
def setup_logging() -> None:
    """Настроить loguru: цветной вывод в консоль + файл logs/telegram_{дата}.log."""
    cfg.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # На Windows консоль часто не UTF-8 -> кириллица/эмодзи в кашу. Принудительно UTF-8.
    # Windows-та консоль жиі UTF-8 емес -> кириллица/эмодзи бұзылады. Мәжбүрлеп UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass

    logger.remove()  # убрать дефолтный обработчик / әдепкі өңдеушіні алып тастау

    # Консоль: уровень INFO, чтобы не зашумлять / Консоль: INFO деңгейі.
    logger.add(
        sys.stderr,
        level="INFO",
        format=(
            "<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | "
            "<cyan>{message}</cyan>"
        ),
    )

    # Файл: уровень DEBUG (всё подробно) / Файл: DEBUG деңгейі (толық).
    # Имя файла - по дате запуска / Файл аты - іске қосу күні бойынша.
    log_file = cfg.LOGS_DIR / f"telegram_{datetime.now():%Y-%m-%d}.log"
    logger.add(
        log_file,
        level="DEBUG",
        encoding="utf-8",
        rotation="50 MB",          # не разрастаться бесконечно / шексіз өспеуі үшін
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
    )
    logger.debug(f"Логи пишутся в / Логтар жазылады: {log_file}")


# Псевдонимизация / Псевдонимдеу
def hash_user(username: str | None, user_id: int | None, salt: str) -> str:
    """Необратимый хэш автора комментария (sha256 с солью) для защиты PII."""
    if not username and not user_id:
        # Анонимный отправитель (напр. админ канала «от имени канала»).
        # Анонимді жіберуші (мыс. арна атынан жазатын админ).
        return "anon"
    raw = f"{username or ''}|{user_id or ''}|{salt}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


# Имена файлов / Файл аттары
def sanitize_handle(handle: str) -> str:
    """Превратить '@KZgovernment' в безопасное имя файла 'KZgovernment'."""
    cleaned = handle.strip().lstrip("@")
    # Заменяем всё, кроме букв/цифр/подчёркивания/дефиса / Әріп-сан-_-- қалдырамыз.
    return re.sub(r"[^0-9A-Za-z_\-]", "_", cleaned)


# Даты
def in_window(
    dt: datetime,
    start: datetime = cfg.COLLECTION_START,
    end: datetime = cfg.COLLECTION_END,
) -> bool:
    """Попадает ли дата в окно сбора [start; end] (включительно)."""
    return start <= dt <= end


# Конфиг источников
def load_sources(path: Path = cfg.SOURCES_PATH) -> dict[str, Any]:
    """
    Прочитать data/sources.json. / data/sources.json файлын оқу.
    """
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# Идемпотентность
def load_existing_ids(parquet_path: Path) -> set[int]:
    """Вернуть множество уже скачанных id из существующего Parquet (или пустое)."""
    if not parquet_path.exists():
        return set()
    try:
        df = pd.read_parquet(parquet_path, columns=["id"])
        return set(int(x) for x in df["id"].dropna().tolist())
    except Exception as exc:  # битый файл не должен ронять сбор / бұзылған файл құламасын
        logger.warning(f"Не смог прочитать {parquet_path.name}: {exc}. Считаю пустым.")
        return set()


def save_records(
    records: Iterable[dict[str, Any]],
    parquet_path: Path,
    columns: Iterable[str],
) -> "pd.DataFrame":
    """
    Идемпотентно сохранить записи в Parquet: слить с существующими, убрать
    дубли по id, записать целиком. Возвращает итоговый DataFrame.
    """
    columns = list(columns)
    new_df = pd.DataFrame(list(records), columns=columns)

    if parquet_path.exists():
        try:
            old_df = pd.read_parquet(parquet_path)
            combined = pd.concat([old_df, new_df], ignore_index=True)
            # keep="last" - свежая запись перетирает старую при совпадении id.
            # keep="last" - id сәйкес келсе, жаңа жазба ескісін ауыстырады.
            combined = combined.drop_duplicates(subset=["id"], keep="last")
        except Exception as exc:
            logger.warning(f"Слияние с {parquet_path.name} не удалось ({exc}); пишу только новое.")
            combined = new_df
    else:
        combined = new_df

    # Стабилизируем порядок/состав колонок / Бағандардың ретін тұрақтандырамыз.
    combined = combined.reindex(columns=columns)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(parquet_path, index=False)
    return combined
