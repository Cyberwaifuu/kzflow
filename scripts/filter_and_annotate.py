from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm
from lingua import Language, LanguageDetectorBuilder

# Конфиг проекта (окна сбора/анализа) лежит рядом в scripts/; добавляем его в
# sys.path, чтобы import работал независимо от cwd (как в parse_telegram.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
from utils import atomic_write_json, atomic_write_parquet  # noqa: E402
import parquet_io as pio  # noqa: E402


class UnreadableInputError(RuntimeError):
    """Хотя бы один входной parquet не прочитан. / Кемінде бір кіріс файл оқылмады."""


class OutputExistsError(RuntimeError):
    """Целевой файл уже существует, а --force не задан."""

# Пути проекта / Жоба жолдары
# Модуль лежит в scripts/, корень проекта - на уровень выше (не зависим от cwd).
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_TG_DIR: Path = DATA_DIR / "raw" / "telegram"
FILTERED_DIR: Path = DATA_DIR / "filtered"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
KEYWORDS_PATH: Path = DATA_DIR / "keywords_economic_discourse.json"

# Замороженный корпус v1 - в него никогда не пишем по умолчанию.
# Мұздатылған v1 корпусы - әдепкіде оған ешқашан жазбаймыз.
FROZEN_V1: Path = FILTERED_DIR / "all_documents.parquet"

# Путь вывода по умолчанию - новая версия.
DEFAULT_OUT_PARQUET: Path = FILTERED_DIR / "all_documents_v3.parquet"

# Константы фильтрации
MIN_CHARS: int = 10        # документы короче - отсеять / қысқа құжаттарды алып тастау
MAX_CHARS: int = 20000     # длиннее - обрезать (с запасом над наблюдённым максимумом)
SHORT_KEY_LEN: int = 3     # ключи <= этой длины матчатся по полной границе слова

# Ключи, которые длиннее SHORT_KEY_LEN, но всё равно требуют полной границы слова.
FORCE_WORD_BOUNDARY_KEYS: frozenset[str] = frozenset({"евро", "еуро"})

# Короткий текст (<= этого) метим как "mixed" только при наличии казахских букв:
MIXED_SHORT_LEN: int = 40

# URL/handle убираем перед языковой детекцией: латиница внутри ссылок занижала
# долю кириллицы и уводила русские тексты в "other".
_URL_RE = re.compile(r"(?:https?://|www\.|t\.me/|@)\S+", re.IGNORECASE)

# actor_type, помечающий посты новостных каналов (не контент, только справочник).
# Жаңалық арналарының посттарын белгілейтін actor_type (контент емес, анықтамалық).
NEWS_POST_ACTOR: str = "news_source"

# Сопоставление типа файла -> значение поля source в унифицированной схеме.
SOURCE_LABELS: dict[str, str] = {
    "posts": "telegram_post",
    "comments": "telegram_comment",
}

# Префикс doc_id по источнику - как nbweb_<id> в parse_nationalbank_web.py.
DOC_ID_PREFIX: dict[str, str] = {
    "telegram_post": "tgpost",
    "telegram_comment": "tgcomment",
}

# Казахско-специфичные кириллические буквы (для эвристики code-switching).
# Қазақша ерекше әріптер - code-switching эвристикасы үшін.
KAZAKH_SPECIFIC: frozenset[str] = frozenset("әғқңөұүіһ")

PARALLEL_MIN_BLOCK_LETTERS: int = 20
PARALLEL_BLOCK_CONF: float = 0.70
# Одна полоса для постов и комментариев (решение 2026-09-29): у комментария те же
# абзацы на двух языках дают "mixed", а не "parallel". Ниже полосы - обычно русский
PARALLEL_MIN_SIDE_SHARE: float = 0.35

_TOKEN_RE = re.compile(r"[^\W\d_]+(?:[-‐'’][^\W\d_]+)*")
_SENTENCE_BOUNDARY: frozenset[str] = frozenset(".!?…\n:")


# 1. Загрузка словаря и построение матчеров
def load_keywords() -> tuple[list[str], list[str]]:
    """
    Возвращает (russian_keywords, kazakh_keywords) - плоские списки в нижнем
    регистре. / (орысша, қазақша) кілт сөздердің тізімін қайтарады.
    """
    data = json.loads(KEYWORDS_PATH.read_text(encoding="utf-8"))
    ru = [w.lower() for group in data["russian"].values() for w in group]
    kz = [w.lower() for group in data["kazakh"].values() for w in group]
    # dedup, сохраняя порядок длинные->короткие (longest-match-first в alternation)
    ru = sorted(dict.fromkeys(ru), key=len, reverse=True)
    kz = sorted(dict.fromkeys(kz), key=len, reverse=True)
    return ru, kz


def build_matcher(keywords: list[str]) -> re.Pattern:
    """Строит regex гибридного сопоставления (см. docstring модуля)."""
    parts: list[str] = []
    for w in keywords:
        esc = re.escape(w)
        if len(w) <= SHORT_KEY_LEN or w in FORCE_WORD_BOUNDARY_KEYS:
            # полная граница слова - «су» не матчит «суд», «евро» не матчит «Европа»
            parts.append(rf"(?<!\w){esc}(?!\w)")
        else:
            # левая граница + любое окончание - «теңге» матчит «теңгеге»
            parts.append(rf"(?<!\w){esc}")
    return re.compile("|".join(parts), re.IGNORECASE)


def matched_keywords(text: str, matcher: re.Pattern) -> list[str]:
    """
    Все уникальные ключевые слова словаря, сработавшие в тексте (в нижнем
    регистре). / Мәтінде табылған бірегей кілт сөздер.
    """
    if not text:
        return []
    # group(0) для префиксного шаблона равен самому ключу словаря (суффикс не
    # захватывается), поэтому surface form == каноничный ключ.
    return sorted({m.group(0).lower() for m in matcher.finditer(text)})


# Как устроены семейства ключей - явно, потому что от этого зависит публикуемая
# таблица. / Кілт семьялары қалай құрылады - ашық жазылған.
def build_family_map(all_keys: list[str]) -> dict[str, str]:
    """Карта «ключ -> корень семейства» (см. пояснение выше)."""
    roots = {k for k in all_keys if " " not in k and len(k) >= 4}
    family_map: dict[str, str] = {}
    for key in all_keys:
        best, best_len = key, len(key)
        for r in roots:
            if r != key and len(r) < best_len and key.startswith(r):
                best, best_len = r, len(r)
        family_map[key] = best
    return family_map


def make_doc_id(source: str, source_id: str) -> str:
    """Детерминированный doc_id из (source, source_id): «tgpost_@zakonkz:15836»."""
    prefix = DOC_ID_PREFIX.get(source, source)
    return f"{prefix}_{source_id}"


# 2. Детекция языка и code-switching
# Детектор строим только для русского и казахского (закрытый набор языков),
# как требует поправка к заданию (вместо fasttext-langdetect).
_DETECTOR = (
    LanguageDetectorBuilder.from_languages(Language.RUSSIAN, Language.KAZAKH).build()
)


def _cyrillic_share(letters: list[str]) -> float:
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    return cyr / len(letters)


def _is_sentence_initial(text: str, start: int) -> bool:
    """
    Стоит ли слово в начале предложения: слева от него до границы (.!?...:, перевод
    строки, начало текста) нет букв, цифр, запятых и тире. Кавычки, скобки и эмодзи
    """
    i = start - 1
    while i >= 0:
        c = text[i]
        if c in _SENTENCE_BOUNDARY:
            return True
        if c.isalnum() or c in ",-–—":
            return False
        i -= 1
    return True


def _mask_proper_nouns(text: str) -> str:
    """
    Убирает слова с заглавной буквы не в начале предложения, содержащие казахскую
    букву, - имена собственные не входят в долю казахского. Текст, написанный
    """
    letters = [c for c in text if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) > 0.5 * len(letters):
        return text
    parts: list[str] = []
    last = 0
    for m in _TOKEN_RE.finditer(text):
        token = m.group(0)
        if (
            token[0].isupper()
            and any(c in KAZAKH_SPECIFIC for c in token.lower())
            and not _is_sentence_initial(text, m.start())
        ):
            parts.append(text[last:m.start()])
            parts.append(" ")
            last = m.end()
    parts.append(text[last:])
    return "".join(parts)


def _split_blocks(text: str) -> list[str]:
    """Абзацные блоки. Граница - строка без букв и цифр: пустая или разделитель любого"""
    blocks: list[str] = []
    current: list[str] = []
    for line in text.split("\n"):
        if any(c.isalnum() for c in line):
            current.append(line)
        elif current:
            blocks.append("\n".join(current))
            current = []
    if current:
        blocks.append("\n".join(current))
    return blocks


def _lingua_block(text: str) -> tuple[str | None, int]:
    """Язык фрагмента по lingua ("kz" / "ru" / None) и число букв. / Фрагмент тілі."""
    letters = [c for c in text.lower() if c.isalpha()]
    if len(letters) < PARALLEL_MIN_BLOCK_LETTERS or _cyrillic_share(letters) < 0.5:
        return None, len(letters)
    conf = {c.language: c.value for c in _DETECTOR.compute_language_confidence_values(text)}
    if conf.get(Language.KAZAKH, 0.0) >= PARALLEL_BLOCK_CONF:
        return "kz", len(letters)
    if conf.get(Language.RUSSIAN, 0.0) >= PARALLEL_BLOCK_CONF:
        return "ru", len(letters)
    return None, len(letters)


def _block_language(block: str) -> tuple[str | None, int]:
    """Язык абзаца ("kz" / "ru" / None - не определён) и число букв в нём. Абзац,"""
    clean = _URL_RE.sub(" ", block)
    lang, n = _lingua_block(clean)
    if lang != "ru":
        masked = _mask_proper_nouns(clean)
        if masked != clean:
            masked_lang, masked_n = _lingua_block(masked)
            if masked_lang == "ru":
                return masked_lang, masked_n
    return lang, n


def _bilingual_blocks(text: str) -> bool:
    if not any(c in KAZAKH_SPECIFIC for c in text.lower()):
        return False
    blocks = _split_blocks(text)
    if len(blocks) < 2:
        return False
    letters = {"kz": 0, "ru": 0}
    for block in blocks:
        lang, n = _block_language(block)
        if lang is not None:
            letters[lang] += n
    total = letters["kz"] + letters["ru"]
    return total > 0 and min(letters.values()) >= PARALLEL_MIN_SIDE_SHARE * total


def split_parallel(text: str) -> tuple[str, str]:
    """
    Делит параллельный пост на (казахская половина, русская половина) по тем же
    абзацам и тому же языку абзаца, что и детектор (_split_blocks, _block_language).
    """
    if not isinstance(text, str):
        return "", ""
    halves: dict[str, list[str]] = {"kz": [], "ru": []}
    for block in _split_blocks(text):
        lang, _ = _block_language(block)
        if lang is not None:
            halves[lang].append(block)
    return "\n\n".join(halves["kz"]), "\n\n".join(halves["ru"])


def detect_language(text: str, *, comment: bool = False) -> tuple[str, bool]:
    """Возвращает (language, is_codeswitched)."""
    # Не строка (None, NaN, pd.NA) - текста нет. run() считает такие входы отдельно
    if not isinstance(text, str) or not text.strip():
        return "other", False

    # (П) Абзацы на двух языках - до анализа текста целиком. У поста это перевод,
    if _bilingual_blocks(text):
        return ("mixed", True) if comment else ("parallel", False)

    result = _classify_text(text)

    if result[0] in ("kz", "mixed"):
        masked = _mask_proper_nouns(text)
        if (
            masked != text
            and any(c.isalpha() for c in masked)
            and _classify_text(masked)[0] == "ru"
        ):
            return "ru", False
    return result


def _classify_text(text: str) -> tuple[str, bool]:
    """Шаги 0-3 detect_language для текста целиком - прежняя логика, без изменений."""
    # Убираем URL/handle: латиница внутри ссылок занижает долю кириллицы и
    # уводит содержательные русские тексты в "other".
    clean = _URL_RE.sub(" ", text).strip()
    if not clean:
        clean = text  # текст состоял только из ссылки - анализируем как есть

    low = clean.lower()
    letters = [c for c in low if c.isalpha()]
    if not letters:
        return "other", False

    cyr_share = _cyrillic_share(letters)
    kk_specific = sum(1 for c in low if c in KAZAKH_SPECIFIC)
    n = len(clean)
    kk_char_share = kk_specific / n if n else 0.0
    # «заметная доля» казахских букв (эвристика задания: доля > 0.5% и длина > 50).
    kk_notable = kk_specific > 0 and kk_char_share > 0.005 and n > 50

    conf = {c.language: c.value for c in _DETECTOR.compute_language_confidence_values(clean)}
    p_ru = conf.get(Language.RUSSIAN, 0.0)
    p_kk = conf.get(Language.KAZAKH, 0.0)

    # (0) Текст не русский/казахский (другой алфавит) или lingua без сигнала.
    if cyr_share < 0.5 or max(p_ru, p_kk) <= 0.0:
        return "other", False

    if p_kk >= p_ru:
        top, p1, p2 = "kz", p_kk, p_ru
    else:
        top, p1, p2 = "ru", p_ru, p_kk

    # (1) lingua видит оба языка -> потенциально code-switching.
    if p2 > 0.15 and (n > MIXED_SHORT_LEN or kk_specific > 0):
        return "mixed", True

    # (2) Уверенный один язык.
    if p1 > 0.85:
        # Русский текст с заметным вкраплением казахских букв -> code-switch.
        # (Русифицированный казахский без спец-букв сюда не попадёт - это known limitation.)
        if top == "ru" and kk_notable:
            return "mixed", True
        return top, False

    # (3) Неоднозначно (0.5 < p1 <= 0.85): решаем по казахским буквам.
    if kk_specific > 0:
        # Есть казахские буквы. Если lingua дала вес и русскому - это смесь.
        if top == "ru":
            return "mixed", True
        return "kz", False
    return top, False


# 3. Чтение источников
def classify_file(name: str) -> str | None:
    """Тип файла по имени / атауы бойынша файл түрі."""
    if name.endswith("_news_posts.parquet"):
        return "news_posts"
    if name.endswith("_comments.parquet"):
        return "comments"
    if name.endswith("_posts.parquet"):
        return "posts"
    return None


def _is_missing(value) -> bool:
    """Значение отсутствует: None, NaN, pd.NA. Строка (в том числе пустая) - не"""
    if value is None or isinstance(value, str):
        return value is None
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):   # не скаляр (список, массив) - значение есть
        return False


def safe_read_parquet(
    path: Path,
    failures: list[dict] | None = None,
    *,
    role: str = "content",
) -> pd.DataFrame | None:
    """Чтение с регистрацией сбоя / оқу, ақаулықты тіркеп отырып."""
    try:
        return pio.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 - намеренно широкий перехват
        logger.error(
            "НЕ ПРОЧИТАН {} ({}): {}. Прогон будет остановлен до записи. / "
            "ОҚЫЛМАДЫ: жазуға дейін прогон тоқтатылады.",
            path.name, role, exc,
        )
        if failures is not None:
            failures.append({"file": path.name, "role": role, "error": f"{type(exc).__name__}: {exc}"})
        return None


def build_parent_index(
    files: list[Path],
    econ_matcher_ru: re.Pattern,
    econ_matcher_kz: re.Pattern,
    failures: list[dict] | None = None,
) -> tuple[dict[tuple[str, int], bool], int]:
    """Индекс родительских постов: (channel, post_id) -> проходит ли пост keyword-фильтр."""
    index: dict[tuple[str, int], bool] = {}
    n_news_rows = 0
    for path in files:
        kind = classify_file(path.name)
        if kind not in ("posts", "news_posts"):
            continue
        df = safe_read_parquet(
            path, failures, role="parent_index" if kind == "news_posts" else "content"
        )
        if df is None or df.empty:
            continue
        if kind == "news_posts":
            n_news_rows += len(df)
        for ch, pid, txt in zip(df["channel"], df["id"], df["text"].fillna("")):
            t = str(txt)
            is_econ = bool(econ_matcher_ru.search(t) or econ_matcher_kz.search(t))
            index[(str(ch), int(pid))] = is_econ
    return index, n_news_rows


# 3-bis. Идентичность прогона и пути вывода
def derive_output_paths(output: Path) -> tuple[Path, Path, Path]:
    """Три артефакта одного прогона выводятся из --output и живут рядом."""
    full = output.with_name(f"{output.stem}_collection_window{output.suffix}")
    report = output.with_name(f"{output.stem}_report.json")
    return output, full, report


def input_inventory(files: list[Path]) -> tuple[list[dict], str]:
    """Опись входных файлов (имя + число строк) и её короткий хэш."""
    inventory: list[dict] = []
    for path in files:
        kind = classify_file(path.name)
        try:
            rows = len(pio.read_parquet(path, columns=["id"]))
        except Exception as exc:  # noqa: BLE001
            rows = -1
            logger.warning("Опись: не смог сосчитать строки в {}: {}", path.name, exc)
        inventory.append({"file": path.name, "kind": kind, "rows": rows})
    payload = "\n".join(f"{item['file']}:{item['rows']}" for item in inventory)
    fingerprint = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return inventory, fingerprint


def check_outputs_free(paths: list[Path], *, force: bool) -> None:
    """Отказаться писать поверх существующих артефактов без --force."""
    for path in paths:
        if path.resolve() == FROZEN_V1.resolve():
            logger.warning(
                "ЦЕЛЬ: ЗАМОРОЖЕННЫЙ КОРПУС v1 ({}). Он служит ключом соединения "
                "для 500 размеченных документов, и doc_id при пересборке НЕ "
                "воспроизводятся (находка 2): восстановить связь после перезаписи "
                "нельзя, только откатить файл из git. / МҰЗДАТЫЛҒАН v1 корпусы.",
                path.name,
            )
    existing = [p for p in paths if p.exists()]
    if not existing:
        return
    if force:
        logger.warning(
            "--force: перезаписываю существующие файлы: {} / бар файлдар басып жазылады.",
            ", ".join(p.name for p in existing),
        )
        return
    raise OutputExistsError(
        "\n".join(
            ["ЦЕЛЕВЫЕ ФАЙЛЫ УЖЕ СУЩЕСТВУЮТ: ничего не записано:"]
            + [f"    • {p}" for p in existing]
            + [
                "    Укажите другой --output (по умолчанию версии нумеруются: v3, v4, …)",
                "    или подтвердите перезапись флагом --force.",
                "    / МАҚСАТ ФАЙЛДАР БАР — ештеңе жазылмады; --output өзгертіңіз "
                "немесе --force қосыңыз.",
            ]
        )
    )


# 4. Основной конвейер
def normalize_for_hash(text: str) -> str:
    """lower-case + удаление пунктуации + схлопывание пробелов (для near-dup)."""
    t = text.lower()
    t = re.sub(r"[^\w\s]", "", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _json_default(value):
    """Сериализация numpy/pandas-скаляров в JSON. / numpy скалярларын JSON-ға."""
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return item()
        except Exception:  # noqa: BLE001
            pass
    return str(value)


def run(
    *,
    input_dir: Path = RAW_TG_DIR,
    output: Path = DEFAULT_OUT_PARQUET,
    dry_run: bool = False,
    force: bool = False,
    argv: list[str] | None = None,
) -> dict:
    """Полный конвейер: чтение -> фильтр -> дедуп -> аннотация -> три артефакта."""
    started_at = datetime.now()
    run_id = f"{started_at:%Y-%m-%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    out_parquet, out_collection, out_report = derive_output_paths(output)

    logger.info("ПРОГОН ФИЛЬТРАЦИИ / СҮЗУ ПРОГОНЫ: id {}", run_id)
    logger.info("  вход / кіріс:        {}", input_dir)
    logger.info("  корпус / корпус:     {}", out_parquet)
    logger.info("  окно сбора:          {}", out_collection)
    logger.info("  отчёт / есеп:        {}", out_report)
    _a_start, _a_end = cfg.analysis_local_day_bounds()
    _i_start, _i_end = cfg.analysis_utc_instants()
    logger.info(
        "  окно анализа:        {} … {}, {} полных суток по календарю {} (UTC+5)",
        _a_start, _a_end, cfg.analysis_window_days(), cfg.LOCAL_TZ_NAME,
    )
    logger.info(
        "  то же в UTC:         {} … {} (членство И корзины, по местному дню; "
        "сами даты хранятся в UTC)",
        _i_start.isoformat(), _i_end.isoformat(),
    )
    logger.info("  MIN_CHARS={}, MAX_CHARS={}", MIN_CHARS, MAX_CHARS)

    # --- Коллизии целевых файлов проверяем до любой работы ---
    if dry_run:
        clash = [p for p in (out_parquet, out_collection, out_report) if p.exists()]
        if clash:
            logger.warning(
                "DRY-RUN: уже существуют и без --force записаны НЕ будут: {} / "
                "бұл файлдар бар, --force-сыз жазылмайды.",
                ", ".join(p.name for p in clash),
            )
    else:
        check_outputs_free([out_parquet, out_collection, out_report], force=force)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)

    ru_keywords, kz_keywords = load_keywords()
    rx_ru = build_matcher(ru_keywords)
    rx_kz = build_matcher(kz_keywords)
    logger.info("Словарь: {} ru-ключей, {} kz-ключей", len(ru_keywords), len(kz_keywords))

    files = sorted(input_dir.glob("*.parquet"))
    logger.info("Найдено {} parquet-файлов в {}", len(files), input_dir)
    inventory, fingerprint = input_inventory(files)
    logger.info("Отпечаток входа / кіріс таңбасы: {}", fingerprint)

    # Нечитаемые файлы копим и падаем до записи.
    read_failures: list[dict] = []

    # Индекс родителей строим из постов + news-постов.
    logger.info("Строю индекс родительских постов (posts + news_posts)…")
    parent_econ, news_reference = build_parent_index(files, rx_ru, rx_kz, read_failures)
    logger.info(
        "В индексе {} постов-родителей; news_source-постов прочитано {} (справочник, не контент)",
        len(parent_econ), news_reference,
    )

    # --- Счётчики отчёта / Есеп санауыштары ---
    total_raw = 0            # контент-кандидаты (posts + comments), без news_posts
    language_input_missing = 0   # строки без текста (None/NaN) - не анализировались
    after_minlen = 0
    keyword_pass_prededup = 0   # v5: прошли бы прежний фильтр (до дедупа); не отсеиваются
    orphan_comments_encountered = 0
    truncated_docs: list[dict] = []   # Обрезка перестала быть молчаливой

    candidates: list[dict] = []  # все документы после minlen (до дедупа)

    content_files = [f for f in files if classify_file(f.name) in ("posts", "comments")]
    for path in tqdm(content_files, desc="Чтение и фильтрация", unit="file"):
        kind = classify_file(path.name)
        df = safe_read_parquet(path, read_failures, role="content")
        if df is None or df.empty:
            continue

        df = df.assign(parsed_ts=pd.to_datetime(df["date"], utc=True, errors="coerce"))

        for row in df.itertuples(index=False):
            text_value = getattr(row, "text", None)
            total_raw += 1

            # Текста нет (None/NaN) - это не «короткий текст» и не язык "other":
            if _is_missing(text_value):
                language_input_missing += 1
                continue
            raw_text = str(text_value)

            # (5) минимальная длина
            if len(raw_text.strip()) < MIN_CHARS:
                continue
            after_minlen += 1

            # (6) максимальная длина - обрезаем перед матчингом и сохранением
            original_chars = len(raw_text)
            text = raw_text[:MAX_CHARS]
            was_truncated = original_chars > MAX_CHARS

            channel = str(getattr(row, "channel", "") or "")
            src_id = str(getattr(row, "id", ""))
            self_ru = matched_keywords(text, rx_ru)
            self_kz = matched_keywords(text, rx_kz)
            self_econ = bool(self_ru or self_kz)

            # --- Раздельная логика фильтра: решение записывается, не отсеивает ---
            # parent_ok - у постов и сирот None (родителя нет или он не найден).
            parent_ok = None
            if kind == "posts":
                actor = str(getattr(row, "actor_type", "") or "")
                keep = self_econ
                kept_reason = "self" if keep else ""
            else:  # comments -> actor_type = mass
                actor = "mass"
                pid = getattr(row, "parent_post_id", None)
                if pid is not None and not pd.isna(pid):
                    parent_ok = parent_econ.get((channel, int(pid)))
                if parent_ok is None:
                    # сирота: родитель не найден -> fallback на текст комментария
                    orphan_comments_encountered += 1
                    keep = self_econ
                    kept_reason = "orphan_self" if keep else ""
                else:
                    keep = bool(parent_ok or self_econ)
                    if keep:
                        if parent_ok and self_econ:
                            kept_reason = "both"
                        elif parent_ok:
                            kept_reason = "parent"
                        else:
                            kept_reason = "self"
                    else:
                        kept_reason = ""

            # (v5) Решение фильтра - колонка keyword_pass, документ остаётся в корпусе:
            if keep:
                keyword_pass_prededup += 1

            if was_truncated:
                truncated_docs.append({
                    "source_id": f"{channel}:{src_id}",
                    "channel": channel,
                    "source_file": path.name,
                    "original_chars": original_chars,
                    "stored_chars": len(text),
                })
                logger.warning(
                    "ОБРЕЗАН по MAX_CHARS={}: {}:{}, {} символов → {}. Истинная длина "
                    "сохранена в char_length_original. / MAX_CHARS бойынша қиылды.",
                    MAX_CHARS, channel, src_id, original_chars, len(text),
                )

            ts = getattr(row, "parsed_ts", None)
            day_local = None if ts is None or pd.isna(ts) else cfg.local_day(ts)

            # --- raw_metadata (исходные поля платформы) -> JSON-строка ---
            meta = {
                "platform_id": src_id,
                "channel": channel,
                "original_date": str(getattr(row, "date", "")),
                "source_file": path.name,
                "kept_reason": kept_reason,
            }
            if kind == "posts":
                meta.update(
                    views=int(getattr(row, "views", 0) or 0),
                    forwards=int(getattr(row, "forwards", 0) or 0),
                    replies_count=int(getattr(row, "replies_count", 0) or 0),
                )
            else:
                meta.update(
                    parent_post_id=(None if pd.isna(getattr(row, "parent_post_id", None))
                                    else int(getattr(row, "parent_post_id"))),
                    user_hash=str(getattr(row, "user_hash", "") or ""),
                )

            candidates.append(
                {
                    "source": SOURCE_LABELS[kind],
                    "source_id": f"{channel}:{src_id}",
                    "channel_or_portal": channel,
                    "actor_type": actor,
                    "date": str(getattr(row, "date", "")),
                    "local_day": day_local,
                    "text": text,
                    "matched_keywords_ru": self_ru,
                    "matched_keywords_kz": self_kz,
                    # Ключ из обоих словарей - один раз.
                    "n_keywords_self": len(set(self_ru) | set(self_kz)),
                    "parent_keyword_pass": parent_ok,
                    "keyword_pass": keep,
                    "char_length_original": original_chars,
                    "raw_metadata": json.dumps(meta, ensure_ascii=False),
                }
            )

    # --- Нечитаемый вход = остановка прогона, до всякой записи ---
    if read_failures:
        # Один файл может не прочитаться дважды (индекс родителей + контент) -
        # в отчёт он должен попасть один раз.
        read_failures = list({f["file"]: f for f in read_failures}.values())
        listing = "; ".join(f"{f['file']} [{f['role']}] {f['error']}" for f in read_failures)
        logger.error(
            "ПРОГОН ОСТАНОВЛЕН: не прочитано входных файлов, {}. Ничего не записано. "
            "Пропуск такого файла молча выкидывает канал из корпуса (или превращает "
            "его комментарии в сирот), а отчёт при этом остаётся внутренне "
            "непротиворечивым. Список: {} / ПРОГОН ТОҚТАТЫЛДЫ: {} файл оқылмады.",
            len(read_failures), listing, len(read_failures),
        )
        raise UnreadableInputError(
            f"не прочитано {len(read_failures)} входных файлов: {listing}"
        )

    # (v5) Инвариант: каждый документ, прошедший minlen, стал кандидатом. Прежний
    if len(candidates) != after_minlen:
        logger.error(
            "ПОТЕРЯ ДОКУМЕНТОВ: minlen прошли {}, кандидатов {}. Ничего не записано. / "
            "Құжаттар жоғалды: {} орнына {}.",
            after_minlen, len(candidates), after_minlen, len(candidates),
        )
        raise RuntimeError(f"minlen прошли {after_minlen}, кандидатов {len(candidates)}")

    if truncated_docs:
        logger.warning(
            "Обрезано по MAX_CHARS={}: {} документов (максимум {} символов). / "
            "MAX_CHARS бойынша {} құжат қиылды.",
            MAX_CHARS, len(truncated_docs),
            max(d["original_chars"] for d in truncated_docs), len(truncated_docs),
        )
    else:
        logger.info("Обрезки по MAX_CHARS={} не было / MAX_CHARS бойынша қиылу болған жоқ.", MAX_CHARS)

    # (7) Дедупликация / Дедупликация
    # (source, source_id) - глобально, как и было: id платформы уникальны, эта
    # проверка ловит только буквальное двойное чтение одной записи.
    logger.info("Дедупликация {} кандидатов…", len(candidates))
    seen_pair: set[tuple[str, str]] = set()
    seen_post_hash: set[tuple[str, str, str]] = set()
    seen_comment_hash: set[str] = set()   # только считаем, ничего не удаляем
    deduped: list[dict] = []
    dup_pair = 0
    dup_hash_posts = 0
    comment_text_repeats = 0
    for doc in candidates:
        pair = (doc["source"], doc["source_id"])
        if pair in seen_pair:
            dup_pair += 1
            continue
        seen_pair.add(pair)

        h = hashlib.sha1(normalize_for_hash(doc["text"]).encode("utf-8")).hexdigest()
        if doc["source"] == "telegram_post":
            key = (doc["channel_or_portal"], doc["local_day"] or "NaT", h)
            if key in seen_post_hash:
                dup_hash_posts += 1
                continue
            seen_post_hash.add(key)
        else:
            # Комментарии не дедуплицируются по тексту. Повторы считаем, чтобы
            if h in seen_comment_hash:
                comment_text_repeats += 1
            else:
                seen_comment_hash.add(h)
        deduped.append(doc)
    logger.info(
        "Удалено дублей: {} по (source,id); {} постов по хэшу текста внутри "
        "(канал, местный день). Комментариев с повторяющимся текстом СОХРАНЕНО: {}",
        dup_pair, dup_hash_posts, comment_text_repeats,
    )

    # --- Аннотация языка + финальные поля (на выживших) / Тілді аннотациялау ---
    logger.info("Детекция языка для {} документов…", len(deduped))
    for doc in tqdm(deduped, desc="Детекция языка", unit="doc"):
        lang, codeswitched = detect_language(
            doc["text"], comment=doc["source"] == SOURCE_LABELS["comments"],
        )
        doc["doc_id"] = make_doc_id(doc["source"], doc["source_id"])
        doc["build_run_id"] = run_id
        doc["language"] = lang
        doc["is_codeswitched"] = codeswitched
        doc["char_length"] = len(doc["text"])
        doc["word_count"] = len(doc["text"].split())

    columns = [
        "doc_id", "source", "source_id", "channel_or_portal", "actor_type",
        "date", "local_day", "text", "language", "is_codeswitched",
        "matched_keywords_ru", "matched_keywords_kz",
        "n_keywords_self", "parent_keyword_pass", "keyword_pass",
        "char_length", "char_length_original", "word_count",
        "build_run_id", "raw_metadata",
    ]
    # Типы - явно: у прогона без комментариев parent_keyword_pass весь пуст, и
    # без приведения Arrow записал бы тип null вместо bool (правило 3).
    collection_df = pd.DataFrame(deduped, columns=columns).astype({
        "n_keywords_self": "int64",
        "parent_keyword_pass": "boolean",
        "keyword_pass": "bool",
    })

    # doc_id теперь детерминирован, поэтому его уникальность - проверяемый
    # инвариант, а не свойство генератора случайных чисел.
    n_dup_ids = int(collection_df["doc_id"].duplicated().sum())
    if n_dup_ids:
        example = collection_df.loc[collection_df["doc_id"].duplicated(keep=False), "doc_id"].head(3).tolist()
        logger.error(
            "НЕУНИКАЛЬНЫЕ doc_id: {} повторов, например {}. Ничего не записано, "
            "doc_id служит ключом соединения с разметкой. / doc_id бірегей емес: "
            "{} қайталау, ештеңе жазылмады.",
            n_dup_ids, example, n_dup_ids,
        )
        raise RuntimeError(f"неуникальных doc_id: {n_dup_ids}")

    # Аналитическое окно: членство по календарному дню Астаны
    # Раньше членство считалось по UTC-моменту, а корзины - по местному дню.
    ts_series = pd.to_datetime(collection_df["date"], utc=True, errors="coerce")
    unparseable_dates = int(ts_series.isna().sum())
    if unparseable_dates:
        logger.warning(
            "НЕПАРСИМЫХ ДАТ: {}, эти документы НЕ попадут в аналитическое окно и "
            "считаются отдельно от честного «вне окна» (находка 26). / {} құжаттың "
            "күні талданбады.",
            unparseable_dates, unparseable_dates,
        )

    a_start, a_end = cfg.analysis_local_day_bounds()
    expected_days = cfg.analysis_window_days()
    # "" вместо пропуска: строковое сравнение с None бросает, а пустая строка
    # заведомо меньше любой даты и сама собой выпадает из окна.
    local_days_all = collection_df["local_day"].fillna("")
    in_window = (local_days_all >= a_start) & (local_days_all <= a_end)

    # Перекрёстная проверка: те же границы как точные UTC-моменты обязаны дать
    # То же множество. Расхождение означало бы рассинхрон local_day и date.
    i_start, i_end = cfg.analysis_utc_instants()
    instant_window = ts_series.notna() & (ts_series >= i_start) & (ts_series <= i_end)
    mismatch = int((instant_window != in_window).sum())
    if mismatch:
        logger.error(
            "РАССИНХРОН ГРАНИЦ: отбор по местному дню и отбор по UTC-моменту "
            "({} … {}) разошлись на {} документов. Ничего не записано. / "
            "Шекаралар сәйкес келмеді: {} құжат.",
            i_start.isoformat(), i_end.isoformat(), mismatch, mismatch,
        )
        raise RuntimeError(f"границы окна разошлись на {mismatch} документов")

    # Что изменилось против прежнего, UTC-моментного членства - по каждому краю.
    # Бұрынғы UTC-мүшелікпен салыстырғанда әр шетте не өзгерді.
    prev_window = (
        ts_series.notna()
        & (ts_series >= cfg.ANALYSIS_START)
        & (ts_series <= cfg.ANALYSIS_END)
    )
    entered = in_window & ~prev_window
    left = prev_window & ~in_window
    boundary = {
        "entered_at_start": int((entered & (local_days_all == a_start)).sum()),
        "entered_at_end": int((entered & (local_days_all == a_end)).sum()),
        "entered_total": int(entered.sum()),
        "left_at_start": int((left & (local_days_all < a_start)).sum()),
        "left_at_end": int((left & (local_days_all > a_end)).sum()),
        "left_total": int(left.sum()),
    }
    boundary["net_change"] = boundary["entered_total"] - boundary["left_total"]

    out_df = collection_df[in_window].reset_index(drop=True)
    ts_out = ts_series[in_window].reset_index(drop=True)
    n_collection = len(collection_df)
    n_final = len(out_df)
    dropped_outside = int((ts_series.notna() & ~in_window).sum())
    logger.success(
        "Аналитическое окно [{} … {}] по календарю Астаны, {} полных суток: "
        "{} из {} документов (вне окна {}, непарсимых дат {})",
        a_start, a_end, expected_days, n_final, n_collection,
        dropped_outside, unparseable_dates,
    )
    logger.info(
        "Смена системы координат окна: вошло {} (у начала {}, у конца {}), "
        "вышло {} (у начала {}, у конца {}), нетто {:+d}",
        boundary["entered_total"], boundary["entered_at_start"], boundary["entered_at_end"],
        boundary["left_total"], boundary["left_at_start"], boundary["left_at_end"],
        boundary["net_change"],
    )

    # 5. Отчёт / Есеп (по суженному корпусу out_df)
    by_actor = Counter(out_df["actor_type"])
    by_language = Counter(out_df["language"])
    by_source = Counter(out_df["source"])
    by_channel = Counter(out_df["channel_or_portal"])

    # Один документ - один голос за ключ. 14 ключей присутствуют в
    kw_counter: Counter = Counter()
    # (Требование 2026-09-04) Семейства тоже считаются по документам: документ
    # добавляет 1 к семейству независимо от того, сколько его ключей совпало.
    family_map = build_family_map(ru_keywords + kz_keywords)
    kw_families: Counter = Counter()
    family_members: dict[str, set[str]] = {}
    for ru_list, kz_list in zip(out_df["matched_keywords_ru"], out_df["matched_keywords_kz"]):
        keys = set(ru_list) | set(kz_list)
        kw_counter.update(keys)
        fams = set()
        for key in keys:
            root = family_map.get(key, key)
            fams.add(root)
            family_members.setdefault(root, set()).add(key)
        kw_families.update(fams)

    # Дневные корзины - по календарю Астаны; UTC-версия рядом,
    # чтобы разница была зафиксирована, а не осталась незамеченной.
    by_day_local: Counter = Counter(d for d in out_df["local_day"] if d)
    utc_days = ts_out.dt.strftime("%Y-%m-%d") if n_final else pd.Series([], dtype="object")
    by_day_utc: Counter = Counter(utc_days)
    shifted = int((utc_days != out_df["local_day"]).sum()) if n_final else 0

    comment_reasons = Counter(
        json.loads(m).get("kept_reason")
        for src, m in zip(out_df["source"], out_df["raw_metadata"])
        if src == "telegram_comment"
    )

    # (v5) Решение прежнего фильтра - по слоям окна, без отсева.
    # (v5) Бұрынғы сүзгі шешімі - терезе қабаттары бойынша.
    kw_pass = out_df["keyword_pass"].astype(bool)
    keyword_pass_by_actor = {
        actor: {"true": int((kw_pass & (out_df["actor_type"] == actor)).sum()),
                "false": int((~kw_pass & (out_df["actor_type"] == actor)).sum())}
        for actor in sorted(by_actor)
    }
    parent_pass = Counter(
        "null" if pd.isna(v) else ("true" if v else "false")
        for v in out_df.loc[out_df["source"] == SOURCE_LABELS["comments"], "parent_keyword_pass"]
    )
    n_self = out_df["n_keywords_self"]

    codeswitched_n = int(out_df["is_codeswitched"].sum())

    report = {
        # Идентичность прогона - первым блоком: по нему корпус,
        # отчёт и набор входных файлов связываются между собой.
        "run_identity": {
            "run_id": run_id,
            "generated_at": started_at.isoformat(),
            "finished_at": datetime.now().isoformat(),
            "argv": list(sys.argv if argv is None else argv),
            "dry_run": dry_run,
            "force": force,
            "input_dir": str(input_dir),
            "input_fingerprint": fingerprint,
            "input_files": inventory,
            "input_files_total": len(inventory),
            "input_rows_total": sum(i["rows"] for i in inventory if i["rows"] >= 0),
            "outputs": {
                "corpus": str(out_parquet),
                "collection_window": str(out_collection),
                "report": str(out_report),
            },
            "settings": {
                "MIN_CHARS": MIN_CHARS,
                "MAX_CHARS": MAX_CHARS,
                "keywords_ru": len(ru_keywords),
                "keywords_kz": len(kz_keywords),
                "keywords_file": KEYWORDS_PATH.name,
            },
        },
        "unreadable_input_files": read_failures,   # пусто: иначе прогон не дошёл бы сюда
        "total_raw": total_raw,
        "news_reference_posts_excluded": news_reference,
        # Строки без текста (None/NaN): не входят в after_minlen_filter и не
        # получают язык. / Мәтіні жоқ жолдар: тілі анықталмайды.
        "language_input_missing": language_input_missing,
        "after_minlen_filter": after_minlen,
        # v5: этапа «после keyword-фильтра» нет - решение фильтра в keyword_gate.
        "after_dedup": n_collection,
        "after_analysis_window": n_final,
        # Две разные операции - два разных числа.
        "dedup_removed": {
            "by_source_id": dup_pair,
            "by_text_hash_posts_within_channel_and_local_day": dup_hash_posts,
            "comment_text_repeats_kept_on_purpose": comment_text_repeats,
            "policy": (
                "(source, source_id) — глобально. Хэш текста — только посты и только "
                "внутри (канал, местный день). Комментарии по тексту НЕ "
                "дедуплицируются: повтор реплики — отдельное наблюдение настроения."
            ),
        },
        # Обрезка перестала быть молчаливой.
        "truncation": {
            "max_chars": MAX_CHARS,
            "documents_truncated": len(truncated_docs),
            "longest_original_chars": (
                max(d["original_chars"] for d in truncated_docs) if truncated_docs else None
            ),
            "documents": truncated_docs[:50],
            "note": (
                "char_length — длина СОХРАНЁННОГО текста; char_length_original — "
                "истинная длина до обрезки."
            ),
        },
        # Часовой пояс дневной агрегации - явно и с ценой решения.
        "day_bucketing": {
            "timezone": f"{cfg.LOCAL_TZ_NAME} (UTC+5)",
            "storage": "даты хранятся в UTC и не преобразуются",
            "canonical_column": "local_day",
            "distinct_days_local": len(by_day_local),
            "distinct_days_utc": len(by_day_utc),
            "documents_on_different_day_vs_utc": shifted,
            "note": (
                "Вечерняя активность после 19:00 UTC — уже следующий день в "
                "Казахстане; по UTC она приписывалась предыдущему."
            ),
        },
        "analysis_window": {
            "collection": {
                "start": cfg.COLLECTION_START.strftime("%Y-%m-%d"),
                "end": cfg.COLLECTION_END.strftime("%Y-%m-%d"),
            },
            "analysis": {"start": a_start, "end": a_end},
            "filter_basis": (
                "КАЛЕНДАРНЫЙ ДЕНЬ АСТАНЫ (UTC+5), обе границы включительно — то же "
                "основание, что и у дневных корзин, поэтому неполных суток по краям "
                "окна нет. Даты в корпусе остаются в UTC."
            ),
            "local_days_in_window": expected_days,
            "utc_instants": [i_start.isoformat(), i_end.isoformat()],
            # Что дала смена основания членства с UTC-момента на местный день.
            # Мүшелік негізін ауыстыру нәтижесі.
            "boundary_migration_vs_utc_membership": boundary,
            "collection_window_documents": n_collection,
            "analysis_window_documents": n_final,
            "dropped_outside_analysis_window": dropped_outside,
            "dropped_unparseable_date": unparseable_dates,
            "collection_window_parquet": out_collection.name,
            # Формулировка обновлена 2026-09-08 вместе с расширением
            # окна. Прежняя описывала, почему корпус сужался до 01.02-25.05.2026,
            "rationale": (
                "Окно РАСШИРЕНО 2026-09-07 до 2025-12-01 … 2026-08-31 (274 полных "
                "местных суток). Прежнее окно 01.02–25.05.2026 было сужено потому, "
                "что декабрь–март выглядели почти пустыми; ПРИЧИНОЙ была НЕ "
                "разреженность дискурса и НЕ Telegram API, а усечение первой волны "
                "сбора (2026-05-29 шёл с --limit-per-channel 500; обход идёт назад "
                "от конца окна, поэтому у 23 из 25 каналов бюджет кончался задолго "
                "до декабря, и старая часть окна молча не собиралась вместе с "
                "ветками комментариев) — см. docs/TRUNCATION_CHECK_2026-08-31.md. "
                "Волна 3 (прогон 2026-09-06_225312_58d618) это усечение УСТРАНИЛА: "
                "все 26 каналов дошли до начала окна, ни одна строка бэкапа не "
                "потеряна — см. docs/WAVE3_VERIFICATION_2026-09-07.html. "
                "ГРАНИЦА НАЧАЛА взята по пред-регистрированному правилу: первый "
                "день, с которого у mass-слоя ≥3 комментариев в день на протяжении "
                "≥7 подряд идущих дней. После волны 3 правило выполняется с "
                "2025-12-01: в декабре–январе условие держится все 62 дня подряд "
                "при минимуме 146 комментариев в день. "
                "ГРАНИЦА КОНЦА — 2026-08-31, а не 2026-09-06: сентябрь 2026 собран "
                "лишь на 6 дней, и неполный месяц исказил бы месячные агрегаты."
            ),
        },
        # (v5) Ключевые слова - признаки, а не фильтр. / Кілт сөздер - белгі, сүзгі емес.
        "keyword_gate": {
            "applied": False,
            "policy": (
                "С v5 (2026-10-01) в корпусе все документы окна после minlen и "
                "дедупа. keyword_pass — решение прежнего фильтра: пост — свои ключи; "
                "комментарий — ключи родителя ИЛИ свои; сирота — свои. "
                "parent_keyword_pass — у комментариев с найденным родителем, у постов "
                "и сирот пусто. n_keywords_self — число разных ключей в самом тексте. "
                "Фильтр удерживает около 60 % экономических документов "
                "(docs/RECALL_CHECK_2026-09-29.md §F)."
            ),
            "keyword_pass_prededup": {
                "true": keyword_pass_prededup,
                "false": after_minlen - keyword_pass_prededup,
            },
            "keyword_pass_by_actor": keyword_pass_by_actor,
            "parent_keyword_pass_comments": {
                "true": parent_pass.get("true", 0),
                "false": parent_pass.get("false", 0),
                "null": parent_pass.get("null", 0),
            },
            "n_keywords_self": {
                "0": int((n_self == 0).sum()),
                "1": int((n_self == 1).sum()),
                "2": int((n_self == 2).sum()),
                "3": int((n_self == 3).sum()),
                "4+": int((n_self >= 4).sum()),
            },
        },
        "comment_retention_path": {
            "kept_by_parent_only": comment_reasons.get("parent", 0),
            "kept_by_self_only": comment_reasons.get("self", 0),
            "kept_by_both": comment_reasons.get("both", 0),
            "kept_by_orphan_self": comment_reasons.get("orphan_self", 0),
            # v5: комментарии, которые прежний фильтр отбросил бы (kept_reason пуст).
            "not_passed": comment_reasons.get("", 0),
            "orphan_comments_encountered_prededup": orphan_comments_encountered,
        },
        "posts_kept_by_keyword": int(((out_df["source"] == "telegram_post") & kw_pass).sum()),
        "by_actor": dict(by_actor),
        "by_language": dict(by_language),
        "by_source": dict(by_source),
        "by_channel": dict(by_channel.most_common()),
        "codeswitched": {
            "count": codeswitched_n,
            "share": round(codeswitched_n / n_final, 4) if n_final else 0.0,
        },
        "top_keywords": kw_counter.most_common(20),
        "top_keyword_families": kw_families.most_common(20),
        # Состав семейств из топа - чтобы читатель видел, что «тенге» и «теңге»
        # стоят двумя строками, и почему.
        "top_keyword_families_detail": [
            {
                "family": fam,
                "documents": cnt,
                "member_keys": sorted(family_members.get(fam, {fam})),
            }
            for fam, cnt in kw_families.most_common(20)
        ],
        "keyword_family_policy": {
            "counting": (
                "ПО ДОКУМЕНТАМ: документ добавляет 1 к семейству независимо от того, "
                "сколько его ключей совпало (и 1 к каждому ключу — top_keywords)."
            ),
            "merged": (
                "Строго-префиксные однословные ключи одного написания: "
                "налог/налоги/налогообложение → налог; тариф/тарифы/тарифтер → тариф."
            ),
            "not_merged": (
                "Пары «одно понятие, два языка, разное написание» — тенге/теңге, "
                "курс/бағам, цены/бағалар, налог/салық — остаются РАЗНЫМИ семействами: "
                "словарь не содержит сопоставления понятий между языками. Ключи с "
                "ОДИНАКОВЫМ написанием в обоих словарях (доллар, бюджет, инфляция, "
                "бензин, тариф, экономика — всего 14) образуют одно семейство."
            ),
        },
        "corpus_window": {
            "min_local_day": min(by_day_local) if by_day_local else None,
            "max_local_day": max(by_day_local) if by_day_local else None,
            "days_covered_local": len(by_day_local),
            "days_covered_utc": len(by_day_utc),
        },
        "by_day": dict(sorted(by_day_local.items())),          # канонические (Астана)
        "by_day_utc": dict(sorted(by_day_utc.items())),        # для сверки, один раз
    }

    # --- Запись трёх артефактов / Үш артефактіні жазу ---
    if dry_run:
        logger.warning(
            "DRY-RUN: НИЧЕГО НЕ ЗАПИСАНО. Были бы записаны: {} ({} строк), {} ({} строк), {}. "
            "/ DRY-RUN: ештеңе жазылмады.",
            out_parquet.name, n_final, out_collection.name, n_collection, out_report.name,
        )
    else:
        # Ожидание - по счётчикам цикла, а не len(collection_df): minlen - дубли.
        atomic_write_parquet(collection_df, out_collection, columns,
                             expected_rows=after_minlen - dup_pair - dup_hash_posts)
        logger.success("Окно сбора: {} документов → {}", n_collection, out_collection)
        atomic_write_parquet(out_df, out_parquet, columns, expected_rows=n_final)
        logger.success("Аналитическое окно: {} документов → {}", n_final, out_parquet)
        atomic_write_json(report, out_report, default=_json_default)
        logger.success("Отчёт сохранён → {}", out_report)
    return report


def _print_summary(report: dict) -> None:
    """Краткая консольная сводка / қысқа консольдік қорытынды."""
    line = "=" * 64
    ident = report["run_identity"]
    print(f"\n{line}\nФИЛЬТРАЦИЯ ЗАВЕРШЕНА / СҮЗУ АЯҚТАЛДЫ\n{line}")
    print(f"  прогон:  {ident['run_id']}"
          f"{'   (DRY-RUN, ничего не записано)' if ident['dry_run'] else ''}")
    print(f"  вход:    {ident['input_files_total']} файлов, "
          f"{ident['input_rows_total']} строк, отпечаток {ident['input_fingerprint']}")
    print(f"  сырых контент-документов (posts+comments): {report['total_raw']}")
    print(f"  без текста (None/NaN), не анализировались: {report['language_input_missing']}")
    print(f"  после minlen-фильтра:                      {report['after_minlen_filter']}")
    kg = report["keyword_gate"]
    print(f"  keyword_pass до дедупа (фильтр НЕ применяется): "
          f"{kg['keyword_pass_prededup']['true']} да / {kg['keyword_pass_prededup']['false']} нет")
    print(f"  после дедупликации (всё окно сбора):        {report['after_dedup']}")
    aw = report["analysis_window"]
    print(f"  аналитическое окно {aw['analysis']['start']} … {aw['analysis']['end']} "
          f"(ФИНАЛ):  {report['after_analysis_window']}  "
          f"(вне окна: {aw['dropped_outside_analysis_window']}, "
          f"непарсимых дат: {aw['dropped_unparseable_date']})")
    dd = report["dedup_removed"]
    print(f"  дедуп: по (source,id) {dd['by_source_id']}, "
          f"постов по тексту в (канал,день) {dd['by_text_hash_posts_within_channel_and_local_day']}, "
          f"повторов текста среди комментариев СОХРАНЕНО {dd['comment_text_repeats_kept_on_purpose']}")
    tr = report["truncation"]
    longest = tr["longest_original_chars"]
    longest_note = f" (самый длинный: {longest} символов)" if longest else ""
    print(f"  обрезано по MAX_CHARS={tr['max_chars']}: "
          f"{tr['documents_truncated']}{longest_note}")
    db = report["day_bucketing"]
    print(f"  дни: {db['distinct_days_local']} местных ({db['timezone']}) / "
          f"{db['distinct_days_utc']} по UTC; сдвинулось документов: "
          f"{db['documents_on_different_day_vs_utc']}")
    print(f"  по actor_type:  {report['by_actor']}")
    print(f"  по source:      {report['by_source']}")
    print(f"  по языку:       {report['by_language']}")
    cs = report["codeswitched"]
    print(f"  code-switched:  {cs['count']} ({cs['share']*100:.1f}%)")
    cr = report["comment_retention_path"]
    print(f"  комментарии: по теме родителя {cr['kept_by_parent_only']}, "
          f"по своему слову {cr['kept_by_self_only']}, по обоим {cr['kept_by_both']}, "
          f"сироты {cr['kept_by_orphan_self']}, фильтр не прошли {cr['not_passed']}")
    print(f"  посты по ключу: {report['posts_kept_by_keyword']}")
    print(f"  keyword_pass по слоям (окно): {kg['keyword_pass_by_actor']}")
    print(f"  n_keywords_self (окно): {kg['n_keywords_self']}")
    cw = report["corpus_window"]
    print(f"  охват корпуса: {cw['min_local_day']} … {cw['max_local_day']} "
          f"({cw['days_covered_local']} местных дней)")
    print("  топ-10 ключевых слов (семейства лемм):")
    for kw, cnt in report["top_keyword_families"][:10]:
        print(f"      {kw:<24} {cnt}")
    print(line)


# 6. CLI
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбор аргументов / Аргументтерді талдау."""
    parser = argparse.ArgumentParser(
        description=(
            "Тематическая фильтрация и аннотация корпуса экономического дискурса РК. "
            "По умолчанию пишет НОВУЮ версию корпуса и не трогает замороженный v1."
        ),
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=RAW_TG_DIR,
        help=f"Каталог с сырыми parquet Telegram / шикі parquet каталогы (default: {RAW_TG_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUT_PARQUET,
        help=(
            "Куда писать корпус аналитического окна. Имена файла окна сбора и "
            "отчёта выводятся отсюда же. / Корпус жолы (default: "
            f"{DEFAULT_OUT_PARQUET.name})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Полный проход БЕЗ записи: показывает, что получилось бы. / "
            "Жазусыз толық өту."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Разрешить перезапись существующих целевых файлов. Без него прогон "
            "отказывается их трогать. / Бар файлдарды басып жазуға рұқсат."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Точка входа / Кіру нүктесі."""
    sys.stdout.reconfigure(encoding="utf-8")  # кириллица в Windows-консоли
    args = parse_args(argv)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()   # встроенный консольный обработчик печатал значения переменных (diagnose=True)
    logger.add(sys.stderr, level="DEBUG", diagnose=False)
    logger.add(LOGS_DIR / "filter_and_annotate.log", rotation="5 MB", encoding="utf-8",
               diagnose=False)   # без значений локальных переменных в трассировке
    try:
        report = run(
            input_dir=args.input_dir,
            output=args.output,
            dry_run=args.dry_run,
            force=args.force,
            argv=sys.argv if argv is None else ["filter_and_annotate.py", *argv],
        )
    except OutputExistsError as exc:
        logger.error(str(exc))
        return 2
    except UnreadableInputError as exc:
        logger.error("Прогон остановлен: {}", exc)
        return 3
    _print_summary(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
