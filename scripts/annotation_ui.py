from __future__ import annotations

import argparse
import html
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from loguru import logger

# Импортируем helpers устойчиво к cwd: streamlit запускает файл напрямую,
# поэтому добавляем папку scripts/ в путь, как в остальных модулях проекта.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotation_helpers as H  # noqa: E402
from utils import atomic_write_json  # noqa: E402


# Какой файл размечаем
def parse_args(argv: list[str]) -> argparse.Namespace:
    """Аргументы скрипта. Streamlit передаёт их после `--`:"""
    parser = argparse.ArgumentParser(
        prog="annotation_ui.py",
        description="Ручная разметка тональности (Streamlit).",
    )
    parser.add_argument(
        "--input", type=Path, default=H.SAMPLE_PARQUET,
        help="parquet для разметки; по умолчанию золотой набор "
             "data/annotation/sample_for_labeling.parquet",
    )
    parser.add_argument(
        "--order-file", type=Path, default=None,
        help="режим списка: CSV с колонками doc_id, priority, rules (и, по желанию, "
             "document) — обходятся только эти документы и в этом порядке",
    )
    parser.add_argument(
        "--official-field", action="store_true",
        help="режим списка: поле «оценка чиновника» (−1 / 0 / +1 / нет) на каждом документе; "
             "пишется в <список>.official.json по doc_id, не в файл меток",
    )
    return parser.parse_args(argv)


# Streamlit перезапускает скрипт на каждый клик, sys.argv при этом тот же.
# Относительный путь - от каталога запуска (запускайте из корня проекта).
try:
    _ARGS = parse_args(sys.argv[1:])
    INPUT_PATH: Optional[Path] = _ARGS.input.resolve()
    ORDER_FILE: Optional[Path] = _ARGS.order_file.resolve() if _ARGS.order_file else None
    OFFICIAL_FIELD: bool = bool(_ARGS.official_field)
except SystemExit:  # argparse уже напечатал причину в терминал
    INPUT_PATH, ORDER_FILE, OFFICIAL_FIELD = None, None, False

st.set_page_config(
    page_title=("Разметка тональности" if INPUT_PATH is None or H.is_gold_sample(INPUT_PATH)
                else f"⚠ НЕ золотой набор · {INPUT_PATH.name}"),
    page_icon="📝",
    layout="wide",
)

# Колонки, которые интерфейс читает на каждом документе. Файл без них - не
REQUIRED_COLS: list[str] = [
    "doc_id", "actor_type", "language", "date", "channel_or_portal", "text",
    "char_length", "word_count", "stratum_id", *H.LABEL_COLS,
]

# Опциональные hot-keys (бонус, не требование)
# streamlit-shortcuts капризен и зависит от версии. Поэтому: импорт в try, а сам
# JS-инжект включается только по галочке в сайдбаре. Базовый путь - мышь.
try:
    from streamlit_shortcuts import add_keyboard_shortcuts  # type: ignore
    _SHORTCUTS_AVAILABLE = True
except Exception:  # noqa: BLE001 - любой сбой импорта = просто нет hot-keys
    _SHORTCUTS_AVAILABLE = False

# Подписи кнопок тональности (используются и для hot-keys по тексту кнопки).
SENT_LABELS = {1: "⊕ Позитив (+1)", 0: "○ Нейтрал (0)", -1: "⊖ Негатив (−1)"}
SAVE_LABEL = "Сохранить и далее →"
# Сохранение клавишей (Enter / Shift+Enter) - не раньше чем через столько секунд после показа документа (2026-10-21).
HOTKEY_MIN_SECONDS = 2.0
CONF_LABELS = {1: "1 — low", 2: "2 — med", 3: "3 — high"}
# Подписи кнопок пресетов слепого режима (annotation_helpers.BLIND_PRESETS).
PRESET_LABELS = {"A": "[0] off_topic · тон 0 · уверенность 3",
                 "B": "[9] off_topic · тон 0 · уверенность 2"}

# Слепой режим (волна 2)
# Файл разметки волны 2 (scripts/wave2_labelling.py): doc_id - нейтральный id позиции,
# источника в файле нет. Толқын 2 белгілеу файлы: дереккөз жоқ.
BLIND_REQUIRED_COLS: list[str] = ["doc_id", "text", "date", "word_count", "is_comment",
                                  *H.LABEL_COLS, *H.WAVE2_LABEL_COLS]
CS_LABELS = {"yes": "Да — есть code-switching", "no": "Нет code-switching"}
# Поле «оценка чиновника» (--official-field): значения в файле оценок и подписи кнопок.
OFFICIAL_VALUES: tuple[str, ...] = ("-1", "0", "+1", "none")
OFFICIAL_LABELS = {"-1": "⊖ −1", "0": "○ 0", "+1": "⊕ +1", "none": "нет"}


def is_blind_frame(df) -> bool:
    """Файл разметки волны 2: нет канала, есть все поля слепого режима."""
    return "channel_or_portal" not in df.columns and all(c in df.columns for c in BLIND_REQUIRED_COLS)


def is_reduced_frame(df) -> bool:
    """Файл проверки согласия v1.3: слепой файл с колонкой релевантности (сокращённая форма)."""
    return is_blind_frame(df) and all(c in df.columns for c in H.AGREEMENT_LABEL_COLS)


def events_path(input_path: Path) -> Path:
    """Журнал событий рядом с файлом разметки. / Оқиғалар журналы."""
    return input_path.with_name(input_path.stem + ".events.jsonl")


def log_event(event: str, **data) -> None:
    """Событие слепой сессии в журнал (время - для оценки времени на поле). / Оқиға."""
    if not st.session_state.get("blind"):
        return
    item = str(st.session_state.df.iloc[current_abs_pos()]["doc_id"])
    rec = {"t": round(time.time(), 3), "item": item, "event": event, **data}
    with open(events_path(st.session_state.input_path), "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def display_path(path: Path) -> str:
    """Путь для глаз: от корня проекта, если файл внутри него, иначе полный."""
    try:
        return path.relative_to(H.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# Режим списка
ORDER_COLS: tuple[str, ...] = ("doc_id", "priority", "rules")


def load_order_file(path: Path, df) -> tuple[list[int], dict[int, dict]]:
    """Список для перепроверки -> (позиции в df в порядке списка, {позиция: метаданные})."""
    if not path.is_file():
        raise ValueError(f"файл списка не найден: `{path}`")
    lst = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [c for c in ORDER_COLS if c not in lst.columns]
    if missing:
        raise ValueError(f"в файле списка нет колонок {missing} (нужны {list(ORDER_COLS)})")
    if lst.empty:
        raise ValueError("список пуст")
    dup = sorted(lst.loc[lst["doc_id"].duplicated(), "doc_id"].unique())
    if dup:
        raise ValueError(f"doc_id повторяется в списке: {dup[:5]}")
    pos_of = {str(d): i for i, d in enumerate(df["doc_id"])}
    unknown = [d for d in lst["doc_id"] if d not in pos_of]
    if unknown:
        raise ValueError(f"{len(unknown)} doc_id из списка нет в файле разметки, например {unknown[:5]}")
    order = [pos_of[d] for d in lst["doc_id"]]
    meta = {
        pos_of[r["doc_id"]]: {
            "priority": r["priority"], "rules": r["rules"],
            "document": r.get("document") or r["doc_id"],
        }
        for r in lst.to_dict("records")
    }
    return order, meta


def blind_list_refusal(df, input_path: Path) -> Optional[str]:
    left = int(df["label_sentiment"].isna().sum())
    if left:
        return (f"Слепой файл волны 2 размечается в своём порядке: режим списка — только после конца "
                f"волны (не размечено {left}).")
    import wave2_labelling as wl   # лениво: тянет сборщик выборки, нужен только здесь
    frozen_dir = input_path.parent / wl.FROZEN_DIRNAME
    record = input_path.parent.parent / wl.FROZEN_RECORD_PATH.name
    try:
        verified = wl.verify_frozen(frozen_dir, record)
    except (OSError, ValueError, KeyError, TypeError) as exc:   # запись не читается - сказать словами
        verified, why = False, f" (запись не читается: {type(exc).__name__})"
    else:
        why = ""
    if not verified:
        return ("Режим списка для файла волны 2 — только после снимка меток (`wave2_labelling.py freeze`): "
                f"снимка нет или он не совпадает с записью{why}.")
    return None


def progress_path(order_file: Path) -> Path:
    """Файл прогресса рядом со списком. / Тізім жанындағы прогресс файлы."""
    return order_file.with_suffix(".progress.json")


def load_progress(order_file: Path) -> dict[str, dict]:
    path = progress_path(order_file)
    if not path.is_file():
        return {}
    reviewed = json.loads(path.read_text(encoding="utf-8")).get("reviewed", {})
    return reviewed if isinstance(reviewed, dict) else {}


def mark_reviewed(doc_id, action: str) -> None:
    """
    Отметить документ списка проверенным (saved / unchanged) и записать прогресс
    атомарно. / Тізім құжатын тексерілген деп белгілеу.
    """
    progress = st.session_state.list_progress
    progress[str(doc_id)] = {"action": action, "at": datetime.now().isoformat(timespec="seconds")}
    atomic_write_json(
        {
            "order_file": st.session_state.order_file.name,
            "input_file": st.session_state.input_path.name,
            "reviewed": progress,
        },
        progress_path(st.session_state.order_file),
    )


def official_path(order_file: Path) -> Path:
    """Файл оценок чиновника рядом со списком (--official-field). / Шенеунік бағасының файлы."""
    return order_file.with_suffix(".official.json")


def load_official(order_file: Path, input_path: Path) -> dict[str, dict]:
    """Оценки, записанные раньше: {doc_id: {"value", "at"}}; файла нет - пусто. Нечитаемый"""
    path = official_path(order_file)
    if not path.is_file():
        return {}
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"файл оценок `{path.name}` не читается ({type(exc).__name__})") from exc
    if not isinstance(rec, dict) or (rec.get("order_file"), rec.get("input_file")) != (order_file.name, input_path.name):
        raise ValueError(f"файл оценок `{path.name}` записан для другого списка или файла меток")
    values = rec.get("values")
    if not isinstance(values, dict) or any(not isinstance(v, dict) or v.get("value") not in OFFICIAL_VALUES
                                           for v in values.values()):
        raise ValueError(f"файл оценок `{path.name}` не читается: значения не из {list(OFFICIAL_VALUES)}")
    return values


def official_mode() -> bool:
    return bool(st.session_state.get("official_field"))


def saved_official(doc_id) -> Optional[str]:
    """Сохранённая оценка чиновника документа или None. / Сақталған баға."""
    return st.session_state.official_values.get(str(doc_id), {}).get("value")


def official_missing() -> bool:
    """Поле оценки включено, а оценка текущего документа не выбрана."""
    return official_mode() and st.session_state.get("w_official") is None


def write_official(doc_id) -> None:
    """Записать выбранную оценку документа в отдельный файл атомарно (файл меток не трогается)."""
    values = st.session_state.official_values
    values[str(doc_id)] = {"value": st.session_state.w_official, "at": datetime.now().isoformat(timespec="seconds")}
    record = {"order_file": st.session_state.order_file.name, "input_file": st.session_state.input_path.name,
              "field": "official_evaluation", "values": values}
    atomic_write_json(record, official_path(st.session_state.order_file))


def first_unreviewed_ptr() -> int:
    """Первый непроверенный документ списка; если проверены все - последний."""
    df, progress = st.session_state.df, st.session_state.list_progress
    for i, pos in enumerate(st.session_state.order):
        if str(df.iloc[pos]["doc_id"]) not in progress:
            return i
    return len(st.session_state.order) - 1


# Инициализация сессии / Сессияны баптау
def init_session(input_path: Path, order_file: Optional[Path] = None, official_field: bool = False) -> None:
    """Один раз на сессию: читаем parquet, ставим точку возобновления, таймеры."""
    # Кадр в памяти пишется только в тот файл, из которого прочитан: если сессия
    # держит кадр другого файла, читаем заново, а не сохраняем его сюда.
    if (
        "df" in st.session_state
        and st.session_state.get("input_path") == input_path
        and st.session_state.get("order_file") == order_file
        and st.session_state.get("official_field") == official_field
    ):
        return
    if official_field and order_file is None:
        st.error("Поле «оценка чиновника» (--official-field) — только в режиме списка: нужен --order-file. "
                 "Ничего не записано.")
        st.stop()
    now = datetime.now()
    st.session_state.session_ts = now.strftime("%Y%m%d_%H%M%S")
    st.session_state.session_date = now.strftime("%Y-%m-%d")
    H.setup_logging(st.session_state.session_date)

    if not input_path.is_file():
        st.error(f"Файл для разметки не найден: `{input_path}`. Ничего не создано.")
        st.stop()
    try:
        df = H.load_dataframe(input_path)
    except Exception as exc:  # noqa: BLE001 - показать словами, а не трассировкой
        st.error(f"Не удалось прочитать `{input_path}`: {type(exc).__name__}: {exc}")
        st.stop()
    blind = is_blind_frame(df)
    reduced = is_reduced_frame(df)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing and not blind:
        st.error(f"`{input_path.name}` — не выборка для разметки: нет колонок {missing}.")
        st.stop()
    if reduced and order_file is not None:
        st.error("Режим списка (--order-file) к файлу проверки согласия не применяется. Ничего не записано.")
        st.stop()
    if blind and order_file is not None:
        refusal = blind_list_refusal(df, input_path)
        if refusal:
            st.error(refusal)
            st.stop()
    list_order, list_meta = None, {}
    if order_file is not None:
        try:
            list_order, list_meta = load_order_file(order_file, df)
        except Exception as exc:  # noqa: BLE001 - показать словами; ничего не записано
            st.error(f"Режим списка не запущен: {exc}. Ничего не записано.")
            st.stop()
    official_values: dict[str, dict] = {}
    if official_field:
        try:
            official_values = load_official(order_file, input_path)
        except ValueError as exc:
            st.error(f"Режим списка не запущен: {exc}. Ничего не записано.")
            st.stop()
    st.session_state.input_path = input_path
    st.session_state.order_file = order_file
    st.session_state.official_field = official_field
    st.session_state.official_values = official_values
    st.session_state.df = df
    st.session_state.blind = blind
    st.session_state.reduced = reduced
    st.session_state.list_mode = list_order is not None
    st.session_state.list_meta = list_meta
    if list_order is not None:
        st.session_state.order = list_order                 # обход - только список, в его порядке
        st.session_state.filter_name = f"список {order_file.name}"
        st.session_state.list_progress = load_progress(order_file)
        st.session_state.ptr = first_unreviewed_ptr()
    else:
        st.session_state.order = list(range(len(df)))      # порядок обхода (фильтры меняют)
        st.session_state.filter_name = "все"
        st.session_state.list_progress = {}
        start = H.first_unlabeled_pos(df)
        st.session_state.ptr = start if start is not None else len(df) - 1
    st.session_state.loaded_pos = -1                       # форсируем загрузку строки в модель

    st.session_state.session_backup_done = False
    st.session_state.session_labeled_ids = set()           # размечено в этой сессии (по doc_id)
    st.session_state.time_samples = []                     # секунды на документ (первый проход)
    st.session_state.doc_start_time = time.time()
    st.session_state.annotator = H.DEFAULT_ANNOTATOR
    st.session_state.flash = None                          # (level, message)

    logger.info(
        "Сессия запущена: файл {} ({}), {} строк, размечено {}, старт с позиции {}",
        display_path(input_path),
        "золотой набор" if H.is_gold_sample(input_path) else "НЕ золотой набор",
        len(df), H.count_labeled(df), st.session_state.ptr,
    )


def current_abs_pos() -> int:
    """Абсолютная позиция текущего документа в df (через order/ptr)."""
    return st.session_state.order[st.session_state.ptr]


# Загрузка значений строки в «модель» виджетов
MODEL_KEYS: tuple[str, ...] = ("w_sentiment", "w_topics", "w_confidence", "w_notes",
                               "w_actor_ok", "w_actor_fix", "w_cs", "w_relevance")


def model_from_row(row) -> dict:
    """Значения формы, соответствующие сохранённым меткам документа."""
    cs = row.get("label_codeswitching") if hasattr(row, "get") else None
    rel = row.get("label_relevance") if hasattr(row, "get") else None
    model = {
        "w_relevance": None if H.is_missing(rel) else str(rel),
        "w_sentiment": H.to_int_or_none(row["label_sentiment"]),
        "w_topics": H.parse_topics(row["label_topic"]),
        "w_confidence": H.to_int_or_none(row["label_confidence"]),
        "w_notes": "" if H.is_missing(row["notes"]) else str(row["notes"]),
        "w_actor_ok": None,
        "w_actor_fix": None,
        "w_cs": None if H.is_missing(cs) else str(cs),
    }
    confirmed = row["label_actor_confirmed"]
    if "actor_type" in row.index and not H.is_missing(confirmed):
        confirmed = str(confirmed)
        if confirmed == H.normalize_assigned_actor(row["actor_type"]):
            model["w_actor_ok"] = "Да"
        else:
            model["w_actor_ok"], model["w_actor_fix"] = "Нет", confirmed
    return model


def load_row_into_model(row) -> None:
    """Кладёт сохранённые значения документа в session_state до отрисовки виджетов."""
    for key, value in model_from_row(row).items():
        st.session_state[key] = value
    st.session_state.w_form_doc = str(row["doc_id"])      # форма несёт doc_id, для которого отрисована
    if official_mode():
        # Оценка чиновника - не метка: из файла оценок, в form_differs_from_row не входит.
        st.session_state.w_official = saved_official(row["doc_id"])


def form_differs_from_row(row) -> bool:
    """Отличается ли форма от сохранённых меток документа (темы - без учёта порядка)."""
    saved = model_from_row(row)
    for key in MODEL_KEYS:
        cur, was = st.session_state.get(key), saved[key]
        if key == "w_topics":
            cur, was = sorted(cur or []), sorted(was or [])
        elif key == "w_notes":
            cur, was = (cur or "").strip(), (was or "").strip()
        if cur != was:
            return True
    return False


# Колбэки выбора
def _set_choice(state_key: str, value) -> None:
    """on_click-колбэк одиночного выбора. Колбэк выполняется до тела скрипта,"""
    st.session_state[state_key] = value
    log_event("set", field=state_key, value=value)


def _set_relevance(value: str) -> None:
    """on_click релевантности (сокращённая форма): off_topic - не экономика, тональность 0 (кодбук §3.5)."""
    st.session_state.w_relevance = value
    log_event("set", field="w_relevance", value=value)
    if value == "off_topic" and st.session_state.get("w_sentiment") != 0:
        st.session_state.w_sentiment = 0
        log_event("set", field="w_sentiment", value=0, auto="off_topic")


def _topics_changed() -> None:
    """on_change мульти-выбора тем - только запись в журнал слепой сессии."""
    log_event("set", field="w_topics", value=list(st.session_state.get("w_topics") or []))


def _apply_preset(name: str) -> None:
    """on_click пресета off_topic (слепой режим): заполняет тональность, темы и
    уверенность. Не сохраняет - сохранение отдельным Enter; code-switching и примечания
    """
    for field, value in H.BLIND_PRESETS[name].items():
        st.session_state[f"w_{field}"] = list(value) if isinstance(value, list) else value
        log_event("set", field=f"w_{field}", value=value, preset=name)


# Навигация / Навигация
def advance() -> None:
    """Перейти к следующему документу в наборе (в конце - остаёмся на месте;"""
    if st.session_state.ptr < len(st.session_state.order) - 1:
        st.session_state.ptr += 1


def go_back() -> None:
    if st.session_state.ptr > 0:
        log_event("back")
        st.session_state.ptr -= 1


def current_is_comment() -> bool:
    """Слепой режим: текущий документ - комментарий (поле code-switching)."""
    if not st.session_state.get("blind"):
        return False
    return bool(st.session_state.df.iloc[current_abs_pos()]["is_comment"])


def validate() -> list[str]:
    """Проверка обязательных полей перед сохранением. Возвращает список проблем."""
    problems: list[str] = []
    if st.session_state.get("reduced"):
        rel = st.session_state.get("w_relevance")
        if rel is None:
            problems.append("выберите РЕЛЕВАНТНОСТЬ (экономика / off_topic)")
        if st.session_state.w_sentiment is None:
            problems.append("выберите ТОНАЛЬНОСТЬ (+1 / 0 / −1)")
        if rel == "off_topic" and st.session_state.w_sentiment not in (None, 0):
            problems.append("для off_topic тональность должна быть Нейтрал (0)")
        return problems
    topics = st.session_state.w_topics or []
    if st.session_state.w_sentiment is None:
        problems.append("выберите ТОНАЛЬНОСТЬ (+1 / 0 / −1)")
    if not topics:
        problems.append("выберите хотя бы одну ТЕМУ")
    if st.session_state.w_confidence is None:
        problems.append("выберите УВЕРЕННОСТЬ (1 / 2 / 3)")
    if st.session_state.get("blind"):
        # Слепой режим: actor-type не спрашивается (слой - из метаданных).
        if current_is_comment() and st.session_state.get("w_cs") is None:
            problems.append("ответьте, есть ли CODE-SWITCHING (да / нет)")
    else:
        if st.session_state.w_actor_ok is None:
            problems.append("ответьте, верен ли ACTOR-TYPE")
        if st.session_state.w_actor_ok == "Нет" and not st.session_state.w_actor_fix:
            problems.append("укажите правильный actor (gov / blogger / mass)")
    # off_topic - не экономика: единственная тема и тональность Нейтрал(0),
    # чтобы downstream исключал её по теме, а живая статистика тона не плыла.
    if "off_topic" in topics:
        if len(topics) > 1:
            problems.append("off_topic не комбинируется с другими темами")
        if st.session_state.w_sentiment not in (None, 0):
            problems.append("для off_topic тональность должна быть Нейтрал (0)")
    if official_missing():
        problems.append("выберите ОЦЕНКУ ЧИНОВНИКА (−1 / 0 / +1 / нет)")
    return problems


def ensure_backup() -> None:
    """Один раз за сессию - резервная копия перед первой записью."""
    if not st.session_state.session_backup_done:
        H.make_session_backup(st.session_state.session_ts, st.session_state.input_path)
        st.session_state.session_backup_done = True


def save_frame(df) -> bool:
    """Сохранить таблицу и принять слитый кадр как состояние сессии."""
    try:
        st.session_state.df = H.atomic_save(df, st.session_state.input_path)
        return True
    except H.ForeignSampleError as exc:
        st.session_state.flash = (
            "error",
            f"НЕ СОХРАНЕНО: {exc} Закройте вкладку и разберитесь, какой файл верный — "
            f"ваша работа осталась в этой сессии, файл на диске не тронут.",
        )
        return False


def _record_session_progress(doc_id) -> None:
    """Счётчик «в этой сессии» и среднее время - по первому сохранению документа
    (повторное сохранение через «Назад» не искажает среднее время)."""
    if doc_id in st.session_state.session_labeled_ids:
        return
    st.session_state.session_labeled_ids.add(doc_id)
    dt = time.time() - st.session_state.doc_start_time
    if 0 < dt < 3600:
        st.session_state.time_samples.append(dt)


def form_mismatch() -> str | None:
    """Причина отказа записи или None. Форма несёт doc_id, для которого её отрисовали (поле w_form_doc приходит из"""
    on_screen = str(st.session_state.df.iloc[current_abs_pos()]["doc_id"])
    form_doc = st.session_state.get("w_form_doc")
    if form_doc != on_screen:
        return f"форма относится к документу {form_doc}, а на экране {on_screen}"
    if st.session_state.get("form_ready_doc") != on_screen:
        return f"форма документа {on_screen} ещё не отрисована"
    return None


def refuse_stale_form(reason: str) -> None:
    """Отказ записи: ничего не пишется; форма заново заполняется сохранёнными значениями документа на экране."""
    row = st.session_state.df.iloc[current_abs_pos()]
    load_row_into_model(row)
    log_event("refused", reason="stale_form")
    logger.warning("Отказ записи [{}] doc_id={}: {}", st.session_state.input_path.name, row["doc_id"], reason)
    st.session_state.flash = ("error", f"НЕ СОХРАНЕНО: {reason}. Форма заново заполнена сохранёнными значениями "
                                       f"этого документа — проверьте её и сохраните ещё раз.")


def save_and_next() -> None:
    """on_click: валидирует, пишет строку, атомарно сохраняет всю таблицу, идёт
    дальше. При ошибке валидации - flash и остаёмся на документе (ввод цел).
    """
    reason = form_mismatch()
    if reason:
        refuse_stale_form(reason)
        return
    problems = validate()
    if problems:
        st.session_state.flash = ("error", "Нельзя сохранить: " + "; ".join(problems) + ".")
        return

    abs_pos = current_abs_pos()
    df = st.session_state.df
    row = df.iloc[abs_pos]
    blind = bool(st.session_state.get("blind"))

    notes = (st.session_state.w_notes or "").strip()
    if blind:
        confirmed = None                      # слепой режим: actor-type не спрашивается
    else:
        assigned_confirm = H.normalize_assigned_actor(row["actor_type"])
        if st.session_state.w_actor_ok == "Да":
            confirmed = assigned_confirm
        else:
            confirmed = st.session_state.w_actor_fix
        # Конфликт-обнаружение: разметчик сменил actor -> автопометка в notes.
        if confirmed != assigned_confirm:
            tag = f"[actor изменён: {row['actor_type']}→{confirmed}]"
            if tag not in notes:
                notes = (notes + " " + tag).strip()

    ensure_backup()
    now_iso = datetime.now().isoformat(timespec="seconds")
    reduced = bool(st.session_state.get("reduced"))     # сокращённая форма: тем, уверенности и code-switching нет
    df.at[abs_pos, "label_sentiment"] = int(st.session_state.w_sentiment)
    df.at[abs_pos, "label_topic"] = None if reduced else H.dump_topics(st.session_state.w_topics)
    df.at[abs_pos, "label_confidence"] = None if reduced else int(st.session_state.w_confidence)
    df.at[abs_pos, "label_actor_confirmed"] = confirmed
    df.at[abs_pos, "labeled_by"] = st.session_state.annotator
    df.at[abs_pos, "labeled_at"] = now_iso
    df.at[abs_pos, "notes"] = notes
    if blind:
        df.at[abs_pos, "label_codeswitching"] = (st.session_state.get("w_cs") if current_is_comment() and not reduced
                                                 else None)
    if reduced:
        df.at[abs_pos, "label_relevance"] = st.session_state.w_relevance
    # Слияние + запись + принятие результата; при отказе записи
    # остаёмся на документе и не делаем вид, что сохранились.
    if not save_frame(df):
        return

    log_event("save")
    _record_session_progress(row["doc_id"])
    if official_mode():
        write_official(row["doc_id"])
    if st.session_state.list_mode:
        mark_reviewed(row["doc_id"], "saved")
    logger.info(
        "Сохранён [{}] doc_id={} sentiment={} topics={} conf={} actor={}",
        st.session_state.input_path.name, row["doc_id"], st.session_state.w_sentiment,
        st.session_state.w_topics, st.session_state.w_confidence, confirmed,
    )
    st.session_state.flash = ("success", f"Сохранено (doc_id={row['doc_id']}).")
    advance()


def unchanged_and_next() -> None:
    """
    on_click «Без изменений -> дальше» (режим списка): метки верны, в parquet
    ничего не пишется (labeled_at не трогается), документ отмечается в прогрессе.
    """
    reason = form_mismatch()
    if reason:
        refuse_stale_form(reason)
        return
    row = st.session_state.df.iloc[current_abs_pos()]
    if form_differs_from_row(row):
        st.session_state.flash = (
            "error",
            "Форма изменена — «Без изменений» не применено. Нажмите «Сохранить и далее», "
            "чтобы сохранить изменения, или верните прежние значения.",
        )
        return
    if official_missing():
        st.session_state.flash = ("error", "Выберите ОЦЕНКУ ЧИНОВНИКА (−1 / 0 / +1 / нет) — «Без изменений» не применено.")
        return
    if official_mode():
        write_official(row["doc_id"])
    mark_reviewed(row["doc_id"], "unchanged")
    logger.info("Без изменений [{}] doc_id={}", st.session_state.input_path.name, row["doc_id"])
    st.session_state.flash = ("info", f"Без изменений (doc_id={row['doc_id']}).")
    advance()


def skip_doc() -> None:
    """
    on_click «Пропустить»: помечает skip в notes, sentiment остаётся None (чтобы
    вернуться позже), сохраняет и идёт дальше. Валидация не требуется.
    """
    reason = form_mismatch()
    if reason:
        refuse_stale_form(reason)
        return
    abs_pos = current_abs_pos()
    df = st.session_state.df
    row = df.iloc[abs_pos]
    ensure_backup()
    now_iso = datetime.now().isoformat(timespec="seconds")
    notes = (st.session_state.w_notes or "").strip()
    if "[ПРОПУЩЕН" not in notes:
        notes = (notes + f" [ПРОПУЩЕН {now_iso}]").strip()
    df.at[abs_pos, "notes"] = notes
    log_event("skip")
    # См. save_and_next. «Пропуск» не ставит label_sentiment, поэтому если этот
    if not save_frame(df):
        return
    logger.info("Пропущен [{}] doc_id={}", st.session_state.input_path.name, row["doc_id"])
    st.session_state.flash = ("info", f"Пропущено (doc_id={row['doc_id']}). Вернётесь позже.")
    advance()


# Горячие клавиши сохранения
def hotkey_refusal() -> str | None:
    """Причина отказа сохранения клавишей или None: документ показан меньше HOTKEY_MIN_SECONDS назад."""
    ready_at = st.session_state.get("form_ready_at")
    if ready_at is None:
        return "форма документа ещё не отрисована"
    dt = time.time() - ready_at
    if dt < HOTKEY_MIN_SECONDS:
        return (f"документ показан {dt:.1f} с назад — клавишей можно сохранить не раньше чем через "
                f"{HOTKEY_MIN_SECONDS:.0f} с")
    return None


def _refuse_hotkey(reason: str, keys: str) -> None:
    row = st.session_state.df.iloc[current_abs_pos()]
    log_event("refused", reason="hotkey_early")
    logger.info("Клавиша {} отклонена [{}] doc_id={}: {}", keys, st.session_state.input_path.name, row["doc_id"], reason)
    st.session_state.flash = ("warning", f"НЕ СОХРАНЕНО ({keys}): {reason}. Проверьте документ и нажмите ещё раз.")


def hotkey_save() -> None:
    """on_click скрытой кнопки Enter: правило 2 с, затем save_and_next (проверка формы - внутри него)."""
    reason = hotkey_refusal()
    if reason:
        _refuse_hotkey(reason, "Enter")
        return
    save_and_next()


def hotkey_unchanged() -> None:
    """on_click скрытой кнопки Shift+Enter: правило 2 с, затем unchanged_and_next (проверка формы - внутри)."""
    reason = hotkey_refusal()
    if reason:
        _refuse_hotkey(reason, "Shift+Enter")
        return
    unchanged_and_next()


# Фильтры
def set_filter(name: str) -> None:
    """on_click: меняет набор обхода (order) и сбрасывает указатель."""
    df = st.session_state.df
    if name == "unlabeled":
        flags = df["label_sentiment"].map(H.is_missing).tolist()
        order = [i for i, m in enumerate(flags) if m]
    elif name == "low_conf":
        order = [i for i, c in enumerate(df["label_confidence"]) if H.to_int_or_none(c) == 1]
    elif name.startswith("stratum:"):
        target = name.split(":", 1)[1]
        order = [i for i, s in enumerate(df["stratum_id"].astype(str)) if s == target]
    else:  # "все"
        order = list(range(len(df)))
    st.session_state.order = order
    st.session_state.filter_name = (
        f"стратум {name.split(':', 1)[1]}" if name.startswith("stratum:") else name
    )
    st.session_state.ptr = 0
    st.session_state.loaded_pos = -1


def set_filter_from_stratum() -> None:
    """on_click для кнопки фильтра по выбранному стратуму."""
    chosen = st.session_state.get("stratum_select", "—")
    if chosen and chosen != "—":
        set_filter(f"stratum:{chosen}")


# Группа кнопок одиночного выбора
def choice_buttons(state_key: str, options: list, labels: dict) -> None:
    """Кнопки одиночного выбора вместо st.radio. Так надёжнее: «нет выбора по"""
    cur = st.session_state.get(state_key)
    cols = st.columns(len(options))
    for col, opt in zip(cols, options):
        col.button(
            labels[opt],
            key=f"btn_{state_key}_{opt}",
            type=("primary" if cur == opt else "secondary"),
            use_container_width=True,
            on_click=_set_choice,
            args=(state_key, opt),
        )


# Баннер файла
def render_file_banner() -> None:
    """Первая строка экрана: какой файл открыт. Золотой набор - синий, любой"""
    path = st.session_state.input_path
    df = st.session_state.df
    where = html.escape(display_path(path))
    if H.is_gold_sample(path):
        background, head = "#1d4ed8", "ЗОЛОТОЙ НАБОР"
    else:
        background, head = "#c2410c", "⚠ НЕ ЗОЛОТОЙ НАБОР"
    extra = ""
    if "sampled_reason" in df.columns:
        reasons = sorted(df["sampled_reason"].dropna().astype(str).unique())
        if reasons:
            extra = " · sampled_reason: " + html.escape(", ".join(reasons))
    st.markdown(
        f'<div style="background:{background};color:#ffffff;padding:0.6rem 1rem;'
        f'border-radius:0.5rem;font-weight:600;">{head} · файл <code style="color:#ffffff;'
        f'background:rgba(0,0,0,0.25);">{where}</code> · {len(df)} док.{extra}</div>',
        unsafe_allow_html=True,
    )


# Сайдбар: статистика и фильтры
def render_sidebar() -> None:
    df = st.session_state.df
    stats = H.compute_stats(df)
    with st.sidebar:
        st.header("Сессия")
        # Баннер уезжает при прокрутке - в сайдбаре файл виден всегда.
        name = st.session_state.input_path.name
        if H.is_gold_sample(st.session_state.input_path):
            st.caption(f"Золотой набор: `{name}`")
        else:
            st.warning(f"НЕ золотой набор: `{name}`")
        st.metric("Размечено в этой сессии", len(st.session_state.session_labeled_ids))
        c1, c2 = st.columns(2)
        c1.metric("Всего размечено", stats["labeled"])
        c2.metric("Осталось", stats["remaining"])

        samples = st.session_state.time_samples
        if samples:
            avg = sum(samples) / len(samples)
            st.metric("Среднее время / документ", f"{avg:.0f} сек")
        else:
            st.caption("Среднее время появится после первого сохранения в сессии.")

        st.subheader("Распределение тональности")
        d = stats["sentiment_dist"]
        st.write(f"⊕ +1: **{d[1]}**  ·  ○ 0: **{d[0]}**  ·  ⊖ −1: **{d[-1]}**")
        st.caption("(off_topic не учитывается — исключается downstream по теме)")
        st.caption(f"confidence = 1 (на повторный проход): **{stats['low_confidence']}**")

        st.divider()
        st.subheader("Фильтр набора")
        st.caption(f"Текущий: «{st.session_state.filter_name}» — {len(st.session_state.order)} док.")
        if st.session_state.list_mode:
            # Фильтр заменил бы список - в режиме списка фильтров нет.
            st.caption("Режим списка: обход только документов списка, фильтры отключены.")
        else:
            st.button("Все документы", use_container_width=True,
                      on_click=set_filter, args=("все",))
            st.button("Только неразмеченные", use_container_width=True,
                      on_click=set_filter, args=("unlabeled",))
            st.button("Только confidence = 1", use_container_width=True,
                      on_click=set_filter, args=("low_conf",))
            if not st.session_state.get("blind"):
                # В слепом файле страты нет: фильтр выдал бы состав выборки.
                strata = sorted(df["stratum_id"].astype(str).unique().tolist())
                st.selectbox("По стратуму", ["—"] + strata, key="stratum_select")
                st.button("Показать стратум", use_container_width=True,
                          on_click=set_filter_from_stratum)

        st.divider()
        st.text_input("Разметчик (labeled_by)", key="annotator")

        st.divider()
        if st.session_state.get("reduced"):
            st.subheader("Горячие клавиши")
            st.checkbox("Включить", value=True, key="use_hotkeys_blind",
                        help="e — экономика; o или 0 — off_topic (тональность 0); 1/2/3 — тональность +1/0/−1; "
                             "Enter — сохранить; клавишей — не раньше чем через 2 с после показа документа. "
                             "Буквы — в английской раскладке. В поле примечаний клавиши не срабатывают.")
            return
        if st.session_state.get("blind"):
            st.subheader("Горячие клавиши")
            st.checkbox("Включить", value=True, key="use_hotkeys_blind",
                        help="1/2/3 — тональность +1/0/−1; 4/5/6 — уверенность 1/2/3; "
                             "y/n — code-switching да/нет; Enter — сохранить, Shift+Enter — без изменений "
                             "(режим списка); клавишей — не раньше чем через 2 с после показа документа. "
                             "0 — пресет off_topic: тон 0, уверенность 3; 9 — то же, уверенность 2. "
                             "Пресет только заполняет форму: code-switching — вручную, сохранить — Enter. "
                             "В поле ввода (темы, примечания) клавиши не срабатывают.")
            return
        st.subheader("Hot-keys (β)")
        st.checkbox("Enter — сохранить, Shift+Enter — без изменений", value=True, key="use_save_hotkey",
                    help="Shift+Enter — только в режиме списка. Клавишей — не раньше чем через 2 с после показа "
                         "документа; в примечаниях Enter — перевод строки. Раскладка не важна.")
        if _SHORTCUTS_AVAILABLE:
            st.checkbox(
                "Включить 1/2/3", key="use_hotkeys",
                help="1=Позитив, 2=Нейтрал, 3=Негатив. Бета — если мешает, выключите.",
            )
        else:
            st.session_state.use_hotkeys = False
            st.caption("streamlit-shortcuts не установлен — работаем мышью. "
                       "Установить: pip install streamlit-shortcuts")


# Режим списка: счётчик и строка документа
def render_list_status(row) -> None:
    """Счётчик перепроверки и приоритет/правила текущего документа."""
    order, progress = st.session_state.order, st.session_state.list_progress
    df = st.session_state.df
    ids = [str(df.iloc[pos]["doc_id"]) for pos in order]
    done = [progress[d]["action"] for d in ids if d in progress]
    n_saved, n_unchanged = done.count("saved"), done.count("unchanged")
    st.markdown(
        f"**Перепроверено {len(done)} из {len(order)}** "
        f"(сохранено {n_saved} · без изменений {n_unchanged})"
    )
    meta = st.session_state.list_meta.get(current_abs_pos(), {})
    status = progress.get(str(row["doc_id"]))
    line = (f"Приоритет {meta.get('priority', '?')} · правила: {meta.get('rules', '?')} · "
            f"{meta.get('document', row['doc_id'])}")
    if status:
        line += f" · ✓ уже проверен ({status['action']}, {status['at']})"
    st.info(line)
    if len(done) == len(order):
        st.success(f"Все {len(order)} документов списка проверены.")


def render_reduced_fields() -> None:
    """Сокращённая форма (проверка согласия v1.3): релевантность и тональность; off_topic ставит тональность 0."""
    st.markdown("**РЕЛЕВАНТНОСТЬ** (обязательно)")
    cur = st.session_state.get("w_relevance")
    for col, opt in zip(st.columns(len(H.RELEVANCE_VALUES)), H.RELEVANCE_VALUES):
        col.button(H.RELEVANCE_LABELS_RU[opt], key=f"btn_w_relevance_{opt}",
                   type="primary" if cur == opt else "secondary", use_container_width=True,
                   on_click=_set_relevance, args=(opt,))
    st.markdown("**ТОНАЛЬНОСТЬ** (обязательно; у off_topic — 0)")
    choice_buttons("w_sentiment", [1, 0, -1], SENT_LABELS)


# Основной экран документа
def render_document() -> None:
    df = st.session_state.df
    total = len(df)
    order = st.session_state.order

    # Пустой набор под фильтр.
    if not order:
        st.warning("Под текущий фильтр нет документов. Сбросьте фильтр в сайдбаре.")
        st.button("← Вернуть «Все документы»", on_click=set_filter, args=("все",))
        st.stop()

    # Защита указателя от выхода за границы (на случай смены набора).
    st.session_state.ptr = max(0, min(st.session_state.ptr, len(order) - 1))
    abs_pos = current_abs_pos()

    # Смена документа -> загрузить его значения в модель и перезапустить таймер.
    if st.session_state.loaded_pos != abs_pos:
        load_row_into_model(df.iloc[abs_pos])
        st.session_state.loaded_pos = abs_pos
        st.session_state.doc_start_time = time.time()
        log_event("shown")
    blind = bool(st.session_state.get("blind"))

    row = df.iloc[abs_pos]
    labeled = H.count_labeled(df)

    # --- Прогресс ---
    st.progress(labeled / total if total else 0.0)
    at_last = st.session_state.ptr >= len(order) - 1
    st.markdown(
        f"**Размечено: {labeled} / {total}** &nbsp;·&nbsp; осталось {total - labeled} "
        f"&nbsp;·&nbsp; позиция {st.session_state.ptr + 1} из {len(order)} "
        f"в наборе «{st.session_state.filter_name}»"
    )
    if st.session_state.list_mode:
        render_list_status(row)

    # --- Flash-сообщение прошлого действия (не затирается концом набора) ---
    flash = st.session_state.flash
    if flash:
        level, msg = flash
        getattr(st, level if level in ("success", "error", "info", "warning") else "info")(msg)
        st.session_state.flash = None
    if at_last:
        st.caption("⟂ Это последний документ в текущем наборе.")

    st.divider()
    left, right = st.columns([3, 2], gap="large")

    # --- Левая колонка: метаданные + текст ---
    with left:
        if blind:
            # Только нейтральный id, дата (как её записал сборщик) и длина.
            date = "" if H.is_missing(row["date"]) else str(row["date"])
            st.markdown(
                f"**Документ:** `{row['doc_id']}`  \n"
                + (f"**Дата:** {date}  \n" if date else "")
                + f"**Длина:** {int(row['word_count'])} слов"
            )
        else:
            lang = str(row["language"])
            st.markdown(
                f"**doc_id:** `{row['doc_id']}`  \n"
                f"**Источник / канал:** `{row['channel_or_portal']}`  \n"
                f"**Дата:** {str(row['date'])[:10]}  \n"
                f"**Длина:** {int(row['word_count'])} слов / {int(row['char_length'])} симв.  \n"
                f"**Actor-type (присвоено):** `{row['actor_type']}`  \n"
                f"**Язык (авто):** `{lang}` — *автоопределение, может ошибаться*  \n"
                f"**Стратум:** `{row['stratum_id']}`"
            )
        st.markdown("**ТЕКСТ:**")
        # Прокручиваемый контейнер фиксированной высоты - длинные тексты (до
        # ~280 слов) не обрезаются, а пролистываются.
        with st.container(height=320, border=True):
            # Дословно: через st.markdown «$100 ... $200» становилось формулой, «***» -
            st.html(
                '<div style="white-space: pre-wrap; overflow-wrap: anywhere;">'
                + html.escape(str(row["text"])) + "</div>"
            )

    # --- Правая колонка: разметка ---
    with right:
        if st.session_state.get("reduced"):
            render_reduced_fields()
        else:
            # Тональность - кнопки (обязательно). Подсказок тона нет.
            st.markdown("**ТОНАЛЬНОСТЬ** (обязательно)")
            choice_buttons("w_sentiment", [1, 0, -1], SENT_LABELS)

            # Тема - мульти-выбор. Keyed: состояние держит сам виджет (надёжно),
            # значение для документа кладётся в session_state до отрисовки.
            st.multiselect(
                "ТЕМА (обязательно ≥ 1; можно несколько)",
                options=H.TOPICS,
                key="w_topics",
                format_func=lambda t: H.TOPIC_LABELS_RU.get(t, t),
                on_change=_topics_changed,
            )

            # Уверенность - кнопки (обязательно).
            st.markdown("**УВЕРЕННОСТЬ** (обязательно)")
            choice_buttons("w_confidence", [1, 2, 3], CONF_LABELS)

            if blind:
                # Пресеты off_topic: только заполняют поля выше; сохранение - Enter.
                st.caption("Пресет off_topic (только заполняет форму; сохранить — Enter):")
                for col, name in zip(st.columns(len(H.BLIND_PRESETS)), H.BLIND_PRESETS):
                    col.button(PRESET_LABELS[name], key=f"btn_preset_{name}", use_container_width=True,
                               on_click=_apply_preset, args=(name,))
                # Слепой режим: actor-type не спрашивается; у комментария - code-switching.
                if bool(row["is_comment"]):
                    st.markdown("**ЕСТЬ CODE-SWITCHING?** (обязательно для комментария)")
                    choice_buttons("w_cs", ["yes", "no"], CS_LABELS)
            else:
                # ACTOR-TYPE верный? - кнопки Да/Нет; при «Нет» - выбор правильного.
                assigned_confirm = H.normalize_assigned_actor(row["actor_type"])
                st.markdown(
                    f"**ACTOR-TYPE верный?** (присвоено: `{row['actor_type']}` → `{assigned_confirm}`)"
                )
                choice_buttons("w_actor_ok", ["Да", "Нет"], {"Да": "✓ Да", "Нет": "✗ Нет"})
                if st.session_state.w_actor_ok == "Нет":
                    st.caption("Правильный actor:")
                    choice_buttons("w_actor_fix", H.ACTOR_CONFIRM_OPTIONS,
                                   {"gov": "gov", "blogger": "blogger", "mass": "mass"})
                else:
                    # «Да»/нет ответа -> правильный actor совпадает с присвоенным.
                    st.session_state.w_actor_fix = None

        if official_mode():
            st.markdown("**ОЦЕНКА ЧИНОВНИКА** (правило (e); обязательно; пишется в отдельный файл, не в метки)")
            choice_buttons("w_official", list(OFFICIAL_VALUES), OFFICIAL_LABELS)

        # Примечания - keyed textarea. Принимает кириллицу и казахские буквы.
        st.text_area(
            "ПРИМЕЧАНИЯ (опционально)",
            key="w_notes",
            height=90,
            help="Кириллица и казахские буквы (ә ғ қ ң ө ұ ү і һ) поддерживаются.",
        )
        # полями; запись проверяет, что это документ на экране (form_mismatch). Только для чтения.
        st.text_input("Форма документа", key="w_form_doc", disabled=True)

    # --- Кнопки навигации (on_click - без st.rerun) ---
    st.divider()
    b1, b2, b3 = st.columns([1, 2, 1])
    b1.button("← Назад", key="nav_back", use_container_width=True,
              disabled=st.session_state.ptr == 0, on_click=go_back)
    b2.button(SAVE_LABEL, key="nav_save", type="primary",
              use_container_width=True, on_click=save_and_next)
    if st.session_state.list_mode:
        # «Пропустить» пишет пометку в notes - при перепроверке файл трогать нельзя.
        b3.button("Без изменений → дальше", key="nav_unchanged", use_container_width=True,
                  on_click=unchanged_and_next)
    else:
        b3.button("Пропустить", key="nav_skip", use_container_width=True, on_click=skip_doc)
    # Скрытые кнопки клавиш сохранения (2026-10-21): Enter / Shift+Enter жмут их, а не видимые кнопки, - колбэк
    st.html("<style>.st-key-nav_save_hotkey, .st-key-nav_unchanged_hotkey {display: none;}</style>")
    st.button("Enter", key="nav_save_hotkey", on_click=hotkey_save)
    if st.session_state.list_mode:
        st.button("Shift+Enter", key="nav_unchanged_hotkey", on_click=hotkey_unchanged)
    # время первой отрисовки - для правила 2 с у клавиш.
    if st.session_state.get("form_ready_doc") != str(row["doc_id"]):
        st.session_state.form_ready_at = time.time()
    st.session_state.form_ready_doc = str(row["doc_id"])

    if st.session_state.get("use_hotkeys_blind", True) if blind else st.session_state.get("use_save_hotkey", True):
        st.iframe(H.save_hotkey_js("nav_save_hotkey", "nav_unchanged_hotkey" if st.session_state.list_mode else None),
                  width=1, height=1)
    if blind:
        if st.session_state.get("use_hotkeys_blind", True):
            keymap = H.REDUCED_UI_HOTKEYS if st.session_state.get("reduced") else H.BLIND_UI_HOTKEYS
            st.iframe(H.hotkeys_js(keymap), width=1, height=1)
        return

    if st.session_state.get("use_hotkeys") and _SHORTCUTS_AVAILABLE:
        try:
            add_keyboard_shortcuts({
                "1": SENT_LABELS[1],
                "2": SENT_LABELS[0],
                "3": SENT_LABELS[-1],
            })
        except Exception:  # noqa: BLE001 - hot-keys необязательны, рендер не ломаем
            pass


def main() -> None:
    if INPUT_PATH is None:
        st.error(
            "Неверные аргументы скрипта (причина — в терминале). Запуск: "
            "`streamlit run scripts/annotation_ui.py -- --input <файл.parquet>`. "
            "Золотой набор НЕ открыт."
        )
        st.stop()
    init_session(INPUT_PATH, ORDER_FILE, OFFICIAL_FIELD)
    render_file_banner()
    st.title("Ручная разметка тональности")
    render_sidebar()
    render_document()


main()
