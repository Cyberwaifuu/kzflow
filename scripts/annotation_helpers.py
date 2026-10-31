from __future__ import annotations

import json
import sys
import os
import shutil
import uuid
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pyarrow as pa
from loguru import logger
import parquet_io as pio

# Пути проекта / Жоба жолдары
# Считаем относительно расположения файла, чтобы не зависеть от cwd
# (тот же приём, что в build_annotation_sample.py / filter_and_annotate.py).
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
ANNOTATION_DIR: Path = DATA_DIR / "annotation"
BACKUPS_DIR: Path = ANNOTATION_DIR / "backups"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
# Золотой набор. Это значение по умолчанию для --input интерфейса - и только.
SAMPLE_PARQUET: Path = ANNOTATION_DIR / "sample_for_labeling.parquet"

# Контролируемые словари
# Темы строго из build_annotation_sample.py (этап 07). Порядок и значения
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

LABEL_ARROW_TYPES: dict[str, pa.DataType] = {
    "label_sentiment": pa.int64(),
    "label_topic": pa.large_string(),
    "label_actor_confirmed": pa.large_string(),
    "labeled_by": pa.large_string(),
    "labeled_at": pa.large_string(),
    "label_confidence": pa.int64(),
    "notes": pa.large_string(),
}

# Волна 2: поля разметки сверх схемы золотого набора (есть только в файлах волны 2).
WAVE2_LABEL_COLS: list[str] = ["label_codeswitching"]
WAVE2_ARROW_TYPES: dict[str, pa.DataType] = {"label_codeswitching": pa.large_string()}
# Проверка согласия v1.3 (2026-10-23): сокращённая форма - релевантность и тональность; при слиянии - в группе LABEL_COLS.
AGREEMENT_LABEL_COLS: list[str] = ["label_relevance"]
AGREEMENT_ARROW_TYPES: dict[str, pa.DataType] = {"label_relevance": pa.large_string()}
RELEVANCE_VALUES: list[str] = ["economic", "off_topic"]
RELEVANCE_LABELS_RU: dict[str, str] = {"economic": "Экономика", "off_topic": "off_topic — не экономика"}

# Горячие клавиши слепого режима: клавиша -> ключ кнопки интерфейса (st-key-<ключ>).
# Соқыр режимнің пернелері: перне -> батырма кілті.
BLIND_HOTKEYS: dict[str, str] = {
    "1": "btn_w_sentiment_1", "2": "btn_w_sentiment_0", "3": "btn_w_sentiment_-1",
    "4": "btn_w_confidence_1", "5": "btn_w_confidence_2", "6": "btn_w_confidence_3",
    "y": "btn_w_cs_yes", "n": "btn_w_cs_no", "enter": "nav_save",
}

# Пресеты off_topic слепого режима (2026-10-15): кнопка (и клавиша) только заполняет
# форму - тональность, темы, уверенность; сохранение - отдельный Enter. Code-switching
BLIND_PRESETS: dict[str, dict] = {
    "A": {"sentiment": 0, "topics": ["off_topic"], "confidence": 3},
    "B": {"sentiment": 0, "topics": ["off_topic"], "confidence": 2},
}
BLIND_PRESET_HOTKEYS: dict[str, str] = {"0": "btn_preset_A", "9": "btn_preset_B"}
# (2026-10-21). BLIND_HOTKEYS не меняется: из него собирается пакет второго разметчика.
BLIND_UI_HOTKEYS: dict[str, str] = {k: v for k, v in {**BLIND_HOTKEYS, **BLIND_PRESET_HOTKEYS}.items() if k != "enter"}
REDUCED_HOTKEYS: dict[str, str] = {
    "1": "btn_w_sentiment_1", "2": "btn_w_sentiment_0", "3": "btn_w_sentiment_-1",
    "e": "btn_w_relevance_economic", "o": "btn_w_relevance_off_topic", "0": "btn_w_relevance_off_topic",
    "enter": "nav_save",
}
REDUCED_UI_HOTKEYS: dict[str, str] = {k: v for k, v in REDUCED_HOTKEYS.items() if k != "enter"}


def hotkeys_js(mapping: dict[str, str]) -> str:
    return (
        "<script>\n(function () {\n"
        "  const doc = window.parent.document;\n"
        f"  const map = {json.dumps(mapping)};\n"
        "  const handler = function (e) {\n"
        "    const t = e.target, tag = ((t && t.tagName) || '').toLowerCase();\n"
        "    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (t && t.isContentEditable)) return;\n"
        "    if (e.ctrlKey || e.altKey || e.metaKey) return;\n"
        "    const key = map[(e.key || '').toLowerCase()];\n"
        "    if (!key) return;\n"
        "    const box = doc.querySelector('.st-key-' + CSS.escape(key));\n"
        "    const btn = box && box.querySelector('button');\n"
        "    if (btn) { e.preventDefault(); btn.click(); }\n"
        "  };\n"
        "  if (doc.__w2HotkeyHandler) doc.removeEventListener('keydown', doc.__w2HotkeyHandler);\n"
        "  doc.__w2HotkeyHandler = handler;\n"
        "  doc.addEventListener('keydown', handler);\n"
        "})();\n</script>"
    )


def save_hotkey_js(save_key: str, unchanged_key: str | None = None) -> str:
    """JS клавиши сохранения (2026-10-21): Enter жмёт кнопку save_key, Shift+Enter - unchanged_key (если задан)."""
    return (
        "<script>\n(function () {\n"
        "  const doc = window.parent.document;\n"
        f"  const SAVE = {json.dumps(save_key)}, UNCHANGED = {json.dumps(unchanged_key)};\n"
        "  const handler = function (e) {\n"
        "    if (e.code !== 'Enter' && e.code !== 'NumpadEnter') return;\n"
        "    const t = e.target, tag = ((t && t.tagName) || '').toLowerCase();\n"
        "    if (tag === 'input' || tag === 'textarea' || tag === 'select' || (t && t.isContentEditable)) return;\n"
        "    if (e.ctrlKey || e.altKey || e.metaKey) return;\n"
        "    if (e.repeat) { e.preventDefault(); return; }\n"
        "    const key = e.shiftKey ? UNCHANGED : SAVE;\n"
        "    if (!key) return;\n"
        "    const box = doc.querySelector('.st-key-' + CSS.escape(key));\n"
        "    const btn = box && box.querySelector('button');\n"
        "    if (btn) { e.preventDefault(); btn.click(); }\n"
        "  };\n"
        "  if (doc.__w2SaveHotkeyHandler) doc.removeEventListener('keydown', doc.__w2SaveHotkeyHandler);\n"
        "  doc.__w2SaveHotkeyHandler = handler;\n"
        "  doc.addEventListener('keydown', handler);\n"
        "})();\n</script>"
    )


DEFAULT_ANNOTATOR: str = "sabina"


class ForeignSampleError(RuntimeError):
    """На диске лежит другая выборка, чем та, что размечает эта сессия."""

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
    logger.remove()   # встроенный консольный обработчик печатал значения переменных (diagnose=True)
    logger.add(sys.stderr, level="DEBUG", diagnose=False)
    logger.add(
        LOGS_DIR / f"annotation_session_{date_str}.log",
        rotation="5 MB",
        encoding="utf-8",
        enqueue=True,
        diagnose=False,   # без значений локальных переменных в трассировке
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


def is_gold_sample(path: Path) -> bool:
    """True, если path - это файл золотого набора (SAMPLE_PARQUET)."""
    try:
        return os.path.samefile(path, SAMPLE_PARQUET)
    except OSError:
        return (os.path.normcase(os.path.abspath(path))
                == os.path.normcase(os.path.abspath(SAMPLE_PARQUET)))


# Загрузка
def load_dataframe(path: Path) -> pd.DataFrame:
    """Читает выборку один раз. Поля разметки приводим к object - единый тип,"""
    df = pio.read_parquet(path)
    df = df.reset_index(drop=True)
    for col in LABEL_COLS + WAVE2_LABEL_COLS + AGREEMENT_LABEL_COLS:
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
    prev = None
    if path.exists():
        try:
            prev = pio.read_schema(path)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Не прочитал схему {}: {}. Пишу с выводом типов. / Схема оқылмады.",
                path.name, exc,
            )
            return None

    inferred = pa.Schema.from_pandas(out, preserve_index=False)
    fields = []
    for name in out.columns:
        if prev is not None and name in prev.names and not pa.types.is_null(prev.field(name).type):
            fields.append(prev.field(name).with_nullable(True))
        elif name in LABEL_ARROW_TYPES:
            fields.append(pa.field(name, LABEL_ARROW_TYPES[name], nullable=True))
        elif name in WAVE2_ARROW_TYPES:
            fields.append(pa.field(name, WAVE2_ARROW_TYPES[name], nullable=True))
        elif name in AGREEMENT_ARROW_TYPES:
            fields.append(pa.field(name, AGREEMENT_ARROW_TYPES[name], nullable=True))
        else:
            fields.append(inferred.field(name).with_nullable(True))
    return pa.schema(fields)


def _label_ts(value: Any) -> str:
    """labeled_at как сравнимая строка ('' если пусто). ISO-8601 сравнивается лексикографически."""
    return "" if is_missing(value) else str(value)


def _row_is_labeled(value: Any) -> bool:
    """Считаем строку размеченной, если проставлена тональность."""
    return not is_missing(value)


def merge_labels_from_disk(df: pd.DataFrame, path: Path) -> tuple[pd.DataFrame, dict]:
    """Влить в кадр метки, появившиеся в файле после того, как мы его прочитали."""
    stats = {"merged": False, "rescued": 0, "conflicts_ours_won": 0, "reason": ""}
    if not path.exists():
        stats["reason"] = "файла ещё нет"
        return df, stats
    if "doc_id" not in df.columns or "label_sentiment" not in df.columns:
        stats["reason"] = "кадр не похож на разметку (нет doc_id/label_sentiment)"
        return df, stats

    try:
        disk = pio.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        # Читать не смогли - сливать не с чем. Но и молча писать поверх нельзя:
        aside = path.with_name(f"{path.name}.unreadable_{os.getpid()}_{uuid.uuid4().hex[:8]}")
        try:
            shutil.copy2(path, aside)
            kept = f"копия сохранена в {aside.name}"
        except OSError as copy_exc:
            kept = f"копию сохранить НЕ удалось ({copy_exc})"
        logger.error(
            "НЕ ПРОЧИТАН {} ({}: {}), слияние меток невозможно, {}. Записываю свою "
            "копию; если параллельно кто-то размечал, его метки могли остаться только "
            "в отложенном файле. / Оқылмады: біріктіру мүмкін емес.",
            path.name, type(exc).__name__, exc, kept,
        )
        stats["reason"] = f"файл не читается ({type(exc).__name__})"
        return df, stats

    if "doc_id" not in disk.columns or "label_sentiment" not in disk.columns:
        stats["reason"] = "на диске другой формат (нет doc_id/label_sentiment)"
        return df, stats

    ours_ids = df["doc_id"].astype(str)
    disk_ids = disk["doc_id"].astype(str)
    if len(disk) != len(df) or set(disk_ids) != set(ours_ids):
        # Не пишем поверх. На диске другая выборка, её метки нам не принадлежат.
        n_disk_labeled = int(disk["label_sentiment"].map(lambda v: not is_missing(v)).sum())
        logger.error(
            "ОТКАЗ ЗАПИСИ: в {} лежит ДРУГАЯ выборка ({} строк против {} в сессии; "
            "размеченных там {}). Запись отменена: иначе чужая разметка была бы "
            "уничтожена. Похоже, выборку пересобрали во время сессии: закройте "
            "интерфейс, разберитесь, какой файл верный, и перезапустите. / "
            "ЖАЗУДАН БАС ТАРТУ: дискіде басқа таңдама, оның белгілері жойылар еді.",
            path.name, len(disk), len(df), n_disk_labeled,
        )
        raise ForeignSampleError(
            f"{path.name}: на диске другая выборка ({len(disk)} строк, размечено "
            f"{n_disk_labeled}) — запись отменена, чтобы не уничтожить её разметку"
        )

    cols = [c for c in LABEL_COLS + WAVE2_LABEL_COLS + AGREEMENT_LABEL_COLS if c in df.columns and c in disk.columns]
    if not cols:
        stats["reason"] = "нет общих колонок разметки"
        return df, stats

    disk_by_id = {}
    for pos, doc_id in enumerate(disk_ids):
        disk_by_id[doc_id] = pos

    out = df.copy()
    # Колонки разметки держим object - ровно как их отдаёт load_dataframe. Иначе
    for c in cols:
        if out[c].dtype != object:
            out[c] = out[c].astype(object)
    rescued = 0
    ours_won = 0
    for pos, doc_id in enumerate(ours_ids):
        d_pos = disk_by_id.get(doc_id)
        if d_pos is None:
            continue
        ours_lab = _row_is_labeled(df.iloc[pos].get("label_sentiment"))
        disk_lab = _row_is_labeled(disk.iloc[d_pos].get("label_sentiment"))
        if not disk_lab:
            continue                      # на диске метки нет - брать нечего
        if not ours_lab:
            take_disk = True              # чужая метка, которой у нас не было
        else:
            ours_ts = _label_ts(df.iloc[pos].get("labeled_at"))
            disk_ts = _label_ts(disk.iloc[d_pos].get("labeled_at"))
            take_disk = disk_ts > ours_ts
            if not take_disk:
                ours_won += 1
        if take_disk:
            for c in cols:
                out.iat[pos, out.columns.get_loc(c)] = disk.iloc[d_pos][c]
            rescued += 1

    stats.update(merged=True, rescued=rescued, conflicts_ours_won=ours_won)
    if rescued:
        logger.warning(
            "СЛИЯНИЕ РАЗМЕТКИ: {} строк(и) размечены в другом сеансе после того, как эта "
            "сессия прочитала файл,: их метки сохранены, а не затёрты. Похоже, открыто "
            "больше одной вкладки. / {} жол басқа сеанста белгіленген: белгілер сақталды.",
            rescued, rescued,
        )
    return out, stats


def atomic_save(df: pd.DataFrame, path: Path) -> pd.DataFrame:
    """
    Атомарная перезапись всей таблицы: пишем во временный файл рядом, затем
    os.replace (атомарно в пределах одной ФС, в т.ч. на Windows). Если сбой
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df, _merge_stats = merge_labels_from_disk(df, path)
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
        pio.write_table(table, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                os.remove(tmp)
        except OSError:
            pass
        raise
    return df


def session_backup_path(src: Path, timestamp: str) -> Path:
    prefix = "sample" if is_gold_sample(src) else src.stem
    return src.parent / "backups" / f"{prefix}_before_session_{timestamp}.parquet"


def make_session_backup(timestamp: str, src: Path) -> Optional[Path]:
    """Один раз за сессию копирует размечаемый файл в session_backup_path(src)."""
    if not src.exists():
        return None
    dst = session_backup_path(src, timestamp)
    dst.parent.mkdir(parents=True, exist_ok=True)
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
    relevance = df["label_relevance"] if "label_relevance" in df.columns else [None] * len(df)
    for s, t, r in zip(df["label_sentiment"], df["label_topic"], relevance):
        v = to_int_or_none(s)
        if v in sent_dist and "off_topic" not in parse_topics(t) and r != "off_topic":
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
