from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from loguru import logger

import config as cfg
import parquet_io as pio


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
        diagnose=False,   # без значений локальных переменных в трассировке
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
        diagnose=False,   # соль, имя пользователя и sender_id не попадут в logs/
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
    start: datetime | None = None,
    end: datetime | None = None,
) -> bool:
    """Попадает ли дата в окно сбора [start; end] (включительно)."""
    start = cfg.COLLECTION_START if start is None else start
    end = cfg.COLLECTION_END if end is None else end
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
        df = pio.read_parquet(parquet_path, columns=["id"])
        return set(int(x) for x in df["id"].dropna().tolist())
    except Exception as exc:  # битый файл не должен ронять сбор / бұзылған файл құламасын
        logger.error(
            f"НЕ ПРОЧИТАН {parquet_path}: {exc}. Множество уже собранных id ПУСТОЕ → "
            f"ИДЕМПОТЕНТНОСТЬ ДЛЯ ЭТОГО КАНАЛА В ЭТОМ ПРОГОНЕ НАРУШЕНА: ничего не будет "
            f"пропущено, канал качается заново целиком. Сам файл сейчас не тронут — "
            f"его отложит в сторону save_records, если тоже не сможет прочитать. / "
            f"ОҚЫЛМАДЫ: өткізу жиыны БОС, осы арна үшін идемпоттылық бұзылды, "
            f"бәрі қайта жүктеледі."
        )
        return set()


# Атомарная запись / Атомарлы жазу
def _rowcount_on_disk(parquet_path: Path, columns: list[str]) -> int:
    """Перечитать записанный файл и вернуть число строк."""
    if columns:
        return len(pio.read_parquet(parquet_path, columns=[columns[0]]))
    return len(pio.read_parquet(parquet_path))


def quarantine_unreadable(parquet_path: Path, reason: str) -> Path:
    """
    Отложить нечитаемый файл в сторону (<name>.corrupt_<timestamp>) вместо того,
    чтобы записать поверх него. Старые байты обязаны пережить прогон.
    """
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    aside = parquet_path.with_name(f"{parquet_path.name}.corrupt_{stamp}")
    if aside.exists():  # два карантина в одну секунду / бір секундта екі карантин
        aside = parquet_path.with_name(
            f"{parquet_path.name}.corrupt_{stamp}_{uuid.uuid4().hex[:8]}"
        )
    try:
        os.replace(parquet_path, aside)
    except OSError as move_exc:
        logger.error(
            f"НЕ ПРОЧИТАН {parquet_path}: {reason}. И отложить его в {aside} тоже не "
            f"вышло: {move_exc}. НИЧЕГО НЕ ЗАПИСАНО — иначе история канала была бы "
            f"стёрта. Разберите файл вручную и перезапустите. / "
            f"Оқылмады әрі шетке қойылмады: ештеңе жазылмады."
        )
        raise RuntimeError(
            f"{parquet_path}: не читается ({reason}) и не переносится в карантин ({move_exc})"
        ) from move_exc

    logger.error(
        f"НЕ ПРОЧИТАН {parquet_path}: {reason}. Файл НЕ перезаписан и НЕ удалён — "
        f"отложен в {aside}; на его место пишутся ТОЛЬКО записи этого прогона, "
        f"прежняя история осталась в файле карантина и должна быть слита вручную. / "
        f"Оқылмады: файл {aside} ішіне қойылды, жойылмады."
    )
    return aside


def atomic_write_parquet(
    df: "pd.DataFrame",
    parquet_path: Path,
    columns: list[str],
    *,
    expected_rows: int | None = None,
) -> None:
    """Атомарно записать DataFrame в Parquet и проверить результат."""
    expected = len(df) if expected_rows is None else expected_rows
    if expected != len(df):
        logger.error(
            f"ЗАПИСЬ НЕ НАЧАТА для {parquet_path}: вызывающий ожидает {expected} строк, "
            f"а в DataFrame их {len(df)} — строки потеряны ДО записи. Целевой файл НЕ "
            f"тронут. / Жазу басталмады: күтілген {expected}, DataFrame-де {len(df)}."
        )
        raise RuntimeError(
            f"{parquet_path}: ожидалось {expected} строк, в DataFrame {len(df)}"
        )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = parquet_path.with_name(
        f".{parquet_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    )
    keep_tmp = False
    try:
        pio.to_parquet(df, tmp, index=False)

        # (1) Проверяем temp до подмены: цель ещё цела, откатываться не нужно.
        # (1) Ауыстырудан бұрын temp тексеріледі: мақсат файл әлі бүтін.
        n_tmp = _rowcount_on_disk(tmp, columns)
        if n_tmp != expected:
            keep_tmp = True
            logger.error(
                f"ПРОВЕРКА ЗАПИСИ НЕ ПРОШЛА для {parquet_path}: во временном файле "
                f"{n_tmp} строк вместо {expected}. Целевой файл НЕ тронут, временный "
                f"файл СОХРАНЁН для разбора: {tmp}. / Жазу тексерісі өтпеді: "
                f"мақсат файл тиілмеді, уақытша файл сақталды."
            )
            raise RuntimeError(
                f"{parquet_path}: записано {n_tmp} строк вместо {expected} (temp: {tmp})"
            )

        os.replace(tmp, parquet_path)
    except BaseException:
        # Мусор за собой убираем - кроме temp, сохранённого как улика.
        # Артымыздан жинаймыз - дәлел ретінде сақталған temp-тен басқа.
        if not keep_tmp:
            try:
                if tmp.exists():
                    os.remove(tmp)
            except OSError:
                pass
        raise

    # (2) Контрольное перечитывание цели после os.replace.
    # (2) os.replace-тен кейін мақсат файлды бақылау үшін қайта оқу.
    try:
        n_final = _rowcount_on_disk(parquet_path, columns)
    except Exception as exc:
        n_final = -1
        logger.error(
            f"ПРОВЕРКА ПОСЛЕ ЗАПИСИ НЕ ПРОШЛА: {parquet_path} не перечитывается "
            f"({exc}), хотя запись прошла. / Жазудан кейінгі тексеріс өтпеді."
        )
    if n_final != expected:
        kept = parquet_path.with_name(
            f"{parquet_path.name}.unverified_{datetime.now():%Y%m%d_%H%M%S}"
        )
        try:
            shutil.copy2(parquet_path, kept)
        except OSError as copy_exc:
            logger.error(f"Не удалось сохранить копию {kept}: {copy_exc}")
            kept = parquet_path
        logger.error(
            f"ПРОВЕРКА ПОСЛЕ ЗАПИСИ НЕ ПРОШЛА для {parquet_path}: на диске {n_final} "
            f"строк вместо {expected}. Записанные байты сохранены в {kept}. "
            f"Не считайте этот канал собранным. / Жазудан кейінгі тексеріс өтпеді: "
            f"дискіде {n_final} жол, {expected} емес."
        )
        raise RuntimeError(
            f"{parquet_path}: после записи на диске {n_final} строк вместо {expected}"
        )


def _drop_null_ids(df: "pd.DataFrame", parquet_path: Path) -> tuple["pd.DataFrame", int]:
    """Выбросить строки с пустым id, громко назвав их количество."""
    if "id" not in df.columns:
        return df, 0
    mask = df["id"].isna()
    n_null = int(mask.sum())
    if n_null:
        logger.warning(
            f"{parquet_path.name}: {n_null} строк(и) с ПУСТЫМ id отброшено — такие "
            f"строки нельзя дедуплицировать по id и раньше они молча схлопывались "
            f"в одну. Проверьте источник записей. / {n_null} жолда id БОС — олар "
            f"алынып тасталды (бұрын үнсіз біреуге сығылатын)."
        )
        df = df.loc[~mask]
    return df, n_null


def _union_columns(
    columns: list[str],
    old_df: "pd.DataFrame | None",
    parquet_path: Path,
) -> list[str]:
    """Схема вызывающего + колонки, уже лежащие на диске (в таком порядке)."""
    if old_df is None:
        return list(columns)
    extra = [c for c in old_df.columns if c not in columns]
    if extra:
        logger.warning(
            f"{parquet_path.name}: на диске есть колонки вне текущей схемы: {extra}. "
            f"Они СОХРАНЕНЫ (схема = объединение), а не удалены. Если это остаток "
            f"старого формата — почистите файл осознанно и отдельно. / Дискіде "
            f"схемадан тыс бағандар бар: {extra} — олар САҚТАЛДЫ, жойылған жоқ."
        )
    return list(columns) + extra


def atomic_write_json(payload: Any, path: Path, *, default: Any = None) -> None:
    """Атомарно записать JSON: уникальный temp рядом с целью -> os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=default)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.remove(tmp)
        except OSError:
            pass
        raise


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
    n_new = len(new_df)
    n_old = 0
    old_df: "pd.DataFrame | None" = None

    combined = new_df
    if parquet_path.exists():
        try:
            old_df = pio.read_parquet(parquet_path)
        except Exception as exc:
            # Сливать в файл, который не прочитан, нельзя: что в нём - неизвестно.
            quarantine_unreadable(parquet_path, f"{type(exc).__name__}: {exc}")
            old_df = None
        if old_df is not None:
            n_old = len(old_df)
            if n_new == 0:
                combined = old_df
            else:
                combined = pd.concat([old_df, new_df], ignore_index=True)

    # Строки с пустым id выбрасываем явно и громко - до дедупликации.
    # Бос id-і бар жолдар дедупликацияға дейін анық алынып тасталады.
    combined, n_null = _drop_null_ids(combined, parquet_path)

    n_dupes = 0
    if old_df is not None:
        # keep="last" - свежая запись перетирает старую при совпадении id.
        # keep="last" - id сәйкес келсе, жаңа жазба ескісін ауыстырады.
        before_dedup = len(combined)
        combined = combined.drop_duplicates(subset=["id"], keep="last")
        n_dupes = before_dedup - len(combined)

    # Сверка идёт по независимому подсчёту, а не по len(combined): иначе любая
    # потеря строк внутри этой функции проверяет сама себя и всегда сходится.
    expected_rows = n_old + n_new - n_null - n_dupes
    if len(combined) != expected_rows:
        logger.error(
            f"СВЕРКА СТРОК НЕ СОШЛАСЬ для {parquet_path}: на диске было {n_old}, "
            f"новых {n_new}, отброшено по пустому id {n_null}, дублей {n_dupes} → "
            f"ожидалось {expected_rows}, получилось {len(combined)}. НИЧЕГО НЕ "
            f"ЗАПИСАНО. / Жол есебі сәйкес келмеді: ештеңе жазылмады."
        )
        raise RuntimeError(
            f"{parquet_path}: ожидалось {expected_rows} строк, собрано {len(combined)}"
        )

    # Колонки - объединение схемы вызывающего и того, что уже лежит
    # на диске. reindex(columns=columns) молча удалял всё, чего нет в списке
    final_columns = _union_columns(columns, old_df, parquet_path)
    combined = combined.reindex(columns=final_columns)

    # Инвариант: ни одна колонка с диска не имеет права исчезнуть молча.
    # Инвариант: дискідегі бірде-бір баған үнсіз жоғалмауы керек.
    if old_df is not None:
        lost = [c for c in old_df.columns if c not in combined.columns]
        if lost:
            logger.error(
                f"ЗАПИСЬ ОТМЕНЕНА для {parquet_path}: при сборке кадра потеряны "
                f"колонки, уже лежащие на диске: {lost}. Файл НЕ тронут. / "
                f"Жазу тоқтатылды: дискідегі бағандар жоғалды: {lost}."
            )
            raise RuntimeError(f"{parquet_path}: потеряны колонки с диска: {lost}")

    atomic_write_parquet(
        combined, parquet_path, final_columns, expected_rows=expected_rows
    )
    return combined
