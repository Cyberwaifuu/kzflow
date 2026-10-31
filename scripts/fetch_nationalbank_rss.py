from __future__ import annotations

import hashlib
import html
import json
import re
import sys
import time
import uuid
from collections import Counter
from datetime import timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import feedparser
import pandas as pd
import requests
from loguru import logger

# Конфиг и общая логика фильтра лежат рядом в scripts/; добавляем в sys.path,
# чтобы import работал независимо от cwd (как в самих этих модулях).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import filter_and_annotate as fa  # noqa: E402  (переиспользуем функции фильтра)
import utils  # noqa: E402
import parquet_io as pio  # noqa: E402

# Пути проекта / Жоба жолдары
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_NEWS_DIR: Path = DATA_DIR / "raw" / "news"
FILTERED_DIR: Path = DATA_DIR / "filtered"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

NB_TG_POSTS: Path = DATA_DIR / "raw" / "telegram" / "nationalbank_kz_posts.parquet"
ALL_DOCS: Path = FILTERED_DIR / "all_documents.parquet"

OUT_RAW: Path = RAW_NEWS_DIR / "nationalbank_rss.parquet"
OUT_MERGED: Path = FILTERED_DIR / "all_documents_with_gov.parquet"
OUT_DENSITY: Path = FILTERED_DIR / "gov_density_report.json"

# Параметры источника
FEEDS: tuple[tuple[str, str], ...] = (
    ("ru", "https://nationalbank.kz/rss_news_russian.xml"),
    ("kz", "https://nationalbank.kz/rss_news_kazakh.xml"),
)
USER_AGENT: str = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT: int = 30
SLEEP_BETWEEN: float = 1.5   # вежливая пауза между запросами (всего 2 запроса)

# Значения полей унифицированной схемы для этого источника
SOURCE: str = "government_press_release"
CHANNEL: str = "nationalbank.kz"
ACTOR: str = "government"
SOURCE_FILE: str = OUT_RAW.name

# Унифицированная 14-полевая схема (порядок как в all_documents.parquet).
SCHEMA_COLUMNS: list[str] = [
    "doc_id", "source", "source_id", "channel_or_portal", "actor_type",
    "date", "text", "language", "is_codeswitched",
    "matched_keywords_ru", "matched_keywords_kz",
    "char_length", "word_count", "raw_metadata",
]

# Дата в <title> в тегах <b>...</b>, формат RFC 822: «Thu, 28 May 2026 16:41:00 +0500».
_TAG_RE = re.compile(r"<[^>]+>")
_RFC822_RE = re.compile(
    r"[A-Za-z]{3},\s*\d{1,2}\s+[A-Za-z]{3}\s+\d{4}\s+\d{1,2}:\d{2}:\d{2}\s*[+-]\d{4}"
)


# Утилиты разбора фида
def clean_text(raw: str) -> str:
    """
    Очистка поля RSS: снять HTML-теги (description иногда с разметкой) и
    раскодировать HTML-сущности, схлопнуть пробелы.
    """
    if not raw:
        return ""
    t = html.unescape(raw)
    t = _TAG_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def parse_pubdate(title_raw: str) -> str | None:
    """
    Извлечь дату из <title> (RFC 822, по Алматы +05:00) -> ISO 8601 в UTC,
    как хранятся даты в корпусе («2026-05-25T05:47:00+00:00»).
    """
    if not title_raw:
        return None
    m = _RFC822_RE.search(title_raw)
    candidate = m.group(0) if m else _TAG_RE.sub("", title_raw).strip()
    try:
        dt = parsedate_to_datetime(candidate)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:                       # без TZ трактуем как Алматы +05:00
        dt = dt.replace(tzinfo=timezone(timedelta(hours=5)))
    return dt.astimezone(timezone.utc).isoformat()


def release_id_from_link(link: str) -> str:
    """ID релиза = последний сегмент URL (.../informacionnye-soobshcheniya/19493)."""
    return link.rstrip("/").rsplit("/", 1)[-1] if link else ""


def text_hash(text: str) -> str:
    """sha1 по нормализованному тексту - та же схема near-dup, что в фильтре."""
    return hashlib.sha1(fa.normalize_for_hash(text).encode("utf-8")).hexdigest()


def merge_rss_raw_layer(new_df: pd.DataFrame, path: Path) -> dict:
    """Накопить сырые релизы в файле, а не заменить его содержимым текущего фида."""
    stats = {"existing_rows": 0, "feed_rows": int(len(new_df)), "updated": 0,
             "added": 0, "carried_over": 0, "total_rows": int(len(new_df)),
             "quarantined_unreadable": False, "skipped_empty_feed": False}

    old_df: pd.DataFrame | None = None
    if path.exists():
        try:
            old_df = pio.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            utils.quarantine_unreadable(path, f"{type(exc).__name__}: {exc}")
            stats["quarantined_unreadable"] = True
            old_df = None

    has_old = old_df is not None and not old_df.empty and "link" in old_df.columns
    if new_df.empty:
        if has_old:
            stats.update(existing_rows=int(len(old_df)), carried_over=int(len(old_df)),
                         total_rows=int(len(old_df)), skipped_empty_feed=True)
            logger.error(
                "Фиды не дали НИ ОДНОЙ записи. Сырой слой {} НЕ трогаю: в нём {} строк, "
                "которые из фида уже не вернуть. / Фидтер бос: {} файлы өзгертілмейді.",
                path.name, len(old_df), path.name,
            )
            return stats
        logger.warning("Фиды не дали записей и прежнего файла нет: писать нечего.")
        stats["skipped_empty_feed"] = True
        stats["total_rows"] = 0
        return stats

    if not has_old:
        utils.atomic_write_parquet(new_df, path, list(new_df.columns))
        stats["added"] = int(len(new_df))
        logger.info("Сырой слой RSS: {} строк (прежнего файла нет/пуст) → {}", len(new_df), path.name)
        return stats

    stats["existing_rows"] = int(len(old_df))

    # Ключ обязан быть непустым. fetch_feed делает link = (e.get("link") or "").strip(),
    def _keys(frame: pd.DataFrame) -> pd.Series:
        s = frame["link"]
        return s.where(s.notna(), "").astype(str).str.strip()

    new_key = _keys(new_df)
    old_key = _keys(old_df)
    new_links = set(new_key[new_key != ""])
    old_links = set(old_key[old_key != ""])
    stats["updated"] = len(new_links & old_links)
    stats["added"] = len(new_links - old_links)
    stats["rows_without_key"] = int((new_key == "").sum() + (old_key == "").sum())
    if stats["rows_without_key"]:
        logger.warning(
            "В RSS-слое {} записей без ссылки: они не участвуют в дедупликации и "
            "переносятся как есть (иначе одна такая запись вытеснила бы все прочие). / "
            "Сілтемесіз {} жазба дедупликацияға қатыспайды.",
            stats["rows_without_key"], stats["rows_without_key"],
        )

    carried = old_df[~old_key.isin(new_links) | (old_key == "")]
    stats["carried_over"] = int(len(carried))

    # Объединение колонок, а не сужение к текущим: колонка, once записанная на
    # диск, не должна исчезнуть из-за того, что код изменился.
    cols = list(dict.fromkeys(list(old_df.columns) + list(new_df.columns)))
    merged = pd.concat(
        [carried.reindex(columns=cols), new_df.reindex(columns=cols)], ignore_index=True
    )
    if "published_iso" in merged.columns:
        merged = merged.sort_values(
            ["published_iso", "link"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    stats["total_rows"] = int(len(merged))

    # Проверка по ключам, А не по числу строк. Сравнение len(merged) с
    merged_links = set(_keys(merged)) - {""}
    lost = (old_links | new_links) - merged_links
    if lost:
        raise RuntimeError(
            f"Слияние RSS-слоя потеряло {len(lost)} ключей: {sorted(lost)[:5]}"
        )

    utils.atomic_write_parquet(merged, path, cols)
    logger.success(
        "Сырой слой RSS накоплен: {} строк = {} прежних (сохранено) + {} новых "
        "+ {} обновлённых; было {}. / RSS шикі қабаты жинақталды.",
        stats["total_rows"], stats["carried_over"], stats["added"],
        stats["updated"], stats["existing_rows"],
    )
    return stats


def fetch_feed(lang: str, url: str) -> list[dict]:
    """Скачать и распарсить один RSS-фид. Реальный User-Agent, явный timeout."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/rss+xml, application/xml, text/xml"}
    resp = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT)
    resp.raise_for_status()
    parsed = feedparser.parse(resp.content)
    if parsed.bozo:
        logger.warning("Фид {} помечен bozo (возможна нестрогая разметка): {}", lang, parsed.bozo_exception)

    items: list[dict] = []
    for e in parsed.entries:
        link = (e.get("link") or "").strip()
        title_raw = e.get("title") or ""
        summary_raw = e.get("summary") or e.get("description") or ""
        published_iso = parse_pubdate(title_raw)
        text = clean_text(summary_raw)
        items.append(
            {
                "feed_lang": lang,
                "link": link,
                "release_id": release_id_from_link(link),
                "title_raw": title_raw,
                "summary_raw": summary_raw,
                "text": text,
                "published_iso": published_iso,
                "published_day": (published_iso[:10] if published_iso else None),
            }
        )
    logger.info("Фид {}: получено {} записей", lang, len(items))
    return items


# Основной конвейер
def run() -> dict:
    RAW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()   # встроенный консольный обработчик печатал значения переменных (diagnose=True)
    logger.add(sys.stderr, level="DEBUG", diagnose=False)
    logger.add(LOGS_DIR / "fetch_nationalbank_rss.log", rotation="5 MB", encoding="utf-8",
               diagnose=False)   # без значений локальных переменных в трассировке

    # Архивный скрипт: окно заморожено на cfg.V1_PAPER_WINDOW и не следует за
    # ANALYSIS_START/END (см. баннер в начале файла).
    a_start, a_end = cfg.V1_PAPER_WINDOW_DAYS
    logger.warning(
        "АРХИВНЫЙ СКРИПТ. Окно ЗАМОРОЖЕНО на окне статьи v1: {} … {} "
        "(текущее аналитическое окно {} … {}: ЗДЕСЬ НЕ ПРИМЕНЯЕТСЯ). "
        "Для добора S_gov используйте parse_nationalbank_web.py. / "
        "Архивтік скрипт: терезе қатырылған.",
        a_start, a_end,
        cfg.ANALYSIS_START_LOCAL_DAY, cfg.ANALYSIS_END_LOCAL_DAY,
    )

    # --- keyword-матчеры (тот же словарь и логика, что в основном фильтре) ---
    ru_keywords, kz_keywords = fa.load_keywords()
    rx_ru = fa.build_matcher(ru_keywords)
    rx_kz = fa.build_matcher(kz_keywords)

    # 1. Скачивание обоих фидов
    raw_items: list[dict] = []
    feed_coverage: dict[str, dict] = {}
    for i, (lang, url) in enumerate(FEEDS):
        if i > 0:
            time.sleep(SLEEP_BETWEEN)
        try:
            items = fetch_feed(lang, url)
        except Exception as exc:  # noqa: BLE001 - сеть ненадёжна; не валим весь прогон
            logger.error("Не удалось скачать фид {} ({}): {}", lang, url, exc)
            feed_coverage[lang] = {"entries": 0, "error": str(exc)}
            continue
        days = sorted(d for d in (it["published_day"] for it in items) if d)
        coverage = {
            "entries": len(items),
            "oldest_day": days[0] if days else None,
            "newest_day": days[-1] if days else None,
            "undated_entries": sum(1 for it in items if not it["published_day"]),
        }
        feed_coverage[lang] = coverage
        # Честная диагностика покрытия начала окна.
        if days and days[0] > a_start:
            logger.warning(
                "RSS ({}) НЕ покрывает начало окна {}: доступны записи только с {} по {}",
                lang, a_start, days[0], days[-1],
            )
        raw_items.extend(items)

    # --- Сохраняем сырые релизы (до слияния) с диагностическими флагами ---
    raw_rows = []
    for it in raw_items:
        self_ru = fa.matched_keywords(it["text"], rx_ru)
        self_kz = fa.matched_keywords(it["text"], rx_kz)
        in_window = bool(it["published_day"] and a_start <= it["published_day"] <= a_end)
        raw_rows.append(
            {
                "feed_lang": it["feed_lang"],
                "release_id": it["release_id"],
                "link": it["link"],
                "published_iso": it["published_iso"],
                "published_day": it["published_day"],
                "title_raw": it["title_raw"],
                "summary_raw": it["summary_raw"],
                "text": it["text"],
                "char_length": len(it["text"]),
                "in_analysis_window": in_window,
                "matched_keywords_ru": self_ru,
                "matched_keywords_kz": self_kz,
                "passes_keyword": bool(self_ru or self_kz),
            }
        )
    # Пустой список дал бы DataFrame вообще без колонок - фиксируем схему явно,
    # чтобы слияние ниже всегда имело колонку link. Бос тізім үшін схема нақты.
    raw_columns = [
        "feed_lang", "release_id", "link", "published_iso", "published_day",
        "title_raw", "summary_raw", "text", "char_length", "in_analysis_window",
        "matched_keywords_ru", "matched_keywords_kz", "passes_keyword",
    ]
    raw_df = pd.DataFrame(raw_rows, columns=raw_columns)
    # Накопительное слияние, а не перезапись - фид отдаёт лишь ~10
    # последних записей, выпавшие из него взять больше негде.
    raw_stats = merge_rss_raw_layer(raw_df, OUT_RAW)

    # 2. Дедуп (а): внутри RSS по link
    by_link: dict[str, dict] = {}
    dup_link = 0
    for it in raw_items:
        if not it["link"]:
            continue
        if it["link"] in by_link:
            dup_link += 1
            continue
        by_link[it["link"]] = it
    items = list(by_link.values())
    logger.info("Дедуп по link: убрано {}, осталось {}", dup_link, len(items))

    # 3. Фильтр по дате (аналитическое окно)
    in_window, undated, after_end, before_start = [], 0, 0, 0
    for it in items:
        day = it["published_day"]
        if not day:
            undated += 1
            continue
        if day < a_start:
            before_start += 1
        elif day > a_end:
            after_end += 1
        else:
            in_window.append(it)
    logger.info(
        "Дата-фильтр: в окне {}, вне окна (раньше {}) {}, (позже {}) {}, без даты {}",
        len(in_window), a_start, before_start, a_end, after_end, undated,
    )

    # 4. Длина + keyword-фильтр
    after_minlen, kept_kw = 0, []
    dropped_admin = 0
    for it in in_window:
        text = it["text"][: fa.MAX_CHARS]
        if len(text.strip()) < fa.MIN_CHARS:
            continue
        after_minlen += 1
        self_ru = fa.matched_keywords(text, rx_ru)
        self_kz = fa.matched_keywords(text, rx_kz)
        if not (self_ru or self_kz):
            dropped_admin += 1          # чисто административный релиз (кадры и т.п.)
            logger.debug("Отсеян (нет ключевых слов): {} | {}", it["published_day"], text[:80])
            continue
        it = dict(it, text=text, matched_keywords_ru=self_ru, matched_keywords_kz=self_kz)
        kept_kw.append(it)
    logger.info("После keyword-фильтра: {} (отсеяно административных: {})", len(kept_kw), dropped_admin)

    # 5. Дедуп (б): по нормализованному тексту внутри добора
    seen_hash: set[str] = set()
    deduped: list[dict] = []
    dup_text_internal = 0
    for it in kept_kw:
        h = text_hash(it["text"])
        if h in seen_hash:
            dup_text_internal += 1
            continue
        seen_hash.add(h)
        it = dict(it, _hash=h)
        deduped.append(it)
    logger.info("Дедуп по тексту (внутри добора): убрано {}, осталось {}", dup_text_internal, len(deduped))

    # 6. Дедуп (в): кросс-сверка с уже собранным government
    #    (NBK-Telegram + government-строки all_documents).
    #    Нацбанк дублирует релизы в свой Telegram - отбрасываем такие.
    cross_hashes: set[str] = set()
    nb_tg_texts = 0
    if NB_TG_POSTS.exists():
        nb_df = fa.safe_read_parquet(NB_TG_POSTS)
        if nb_df is not None and not nb_df.empty and "text" in nb_df.columns:
            for t in nb_df["text"].fillna(""):
                t = str(t)
                if t.strip():
                    cross_hashes.add(text_hash(t))
                    nb_tg_texts += 1
    logger.info("Кросс-словарь NBK-Telegram: {} текстов (файл пуст ⇒ 0)", nb_tg_texts)

    existing_all: pd.DataFrame | None = fa.safe_read_parquet(ALL_DOCS)
    if existing_all is None:
        raise FileNotFoundError(f"Не найден базовый корпус {ALL_DOCS}")
    gov_existing = existing_all[existing_all["actor_type"] == ACTOR]
    gov_existing_hashes = {text_hash(str(t)) for t in gov_existing["text"].fillna("")}
    cross_hashes |= gov_existing_hashes
    logger.info("Кросс-словарь government-корпуса: {} текстов", len(gov_existing_hashes))

    final_new: list[dict] = []
    dup_cross = 0
    for it in deduped:
        if it["_hash"] in cross_hashes:
            dup_cross += 1
            logger.debug("Дубль уже собранного government: {} | {}", it["published_day"], it["text"][:80])
            continue
        final_new.append(it)
    logger.info("Кросс-сверка: отброшено как дубли {}, новых релизов {}", dup_cross, len(final_new))

    # 7. Приведение к 14-полевой схеме + язык (lingua)
    new_rows: list[dict] = []
    for it in final_new:
        text = it["text"]
        lang_det, codeswitched = fa.detect_language(text)
        meta = {
            "platform_id": it["release_id"],
            "channel": CHANNEL,
            "original_date": it["published_iso"],
            "source_file": SOURCE_FILE,
            "kept_reason": "self",
            "feed_lang": it["feed_lang"],
            "link": it["link"],
            "rss_pubdate_raw": _TAG_RE.sub("", it["title_raw"]).strip(),
        }
        new_rows.append(
            {
                "doc_id": str(uuid.uuid4()),
                "source": SOURCE,
                "source_id": f"{CHANNEL}:{it['link']}",
                "channel_or_portal": CHANNEL,
                "actor_type": ACTOR,
                "date": it["published_iso"],
                "text": text,
                "language": lang_det,
                "is_codeswitched": codeswitched,
                "matched_keywords_ru": it["matched_keywords_ru"],
                "matched_keywords_kz": it["matched_keywords_kz"],
                "char_length": len(text),
                "word_count": len(text.split()),
                "raw_metadata": json.dumps(meta, ensure_ascii=False),
                "_feed_lang": it["feed_lang"],   # служебное (для отчёта), уберём перед сохранением
                "_hash": it["_hash"],
            }
        )

    full_corpus_hashes = {text_hash(str(t)) for t in existing_all["text"].fillna("")}
    existing_ids = set(existing_all["doc_id"].astype(str))
    merged_new: list[dict] = []
    dup_merge_text = 0
    for r in new_rows:
        if r["_hash"] in full_corpus_hashes:      # дубль против всего корпуса (надмножество gov-сверки)
            dup_merge_text += 1
            continue
        if r["doc_id"] in existing_ids:           # коллизия uuid практически невозможна, но проверяем
            continue
        merged_new.append(r)
    logger.info("Слияние: добавлено {}, отброшено как текст-дубли против всего корпуса {}",
                len(merged_new), dup_merge_text)

    new_gov_df = pd.DataFrame(
        [{k: v for k, v in r.items() if not k.startswith("_")} for r in merged_new],
        columns=SCHEMA_COLUMNS,
    )
    merged_df = pd.concat([existing_all, new_gov_df], ignore_index=True)
    utils.atomic_write_parquet(merged_df, OUT_MERGED, list(merged_df.columns))
    logger.success(
        "Слияние сохранено: {} = {} (исходный) + {} (новые government) → {}",
        len(merged_df), len(existing_all), len(new_gov_df), OUT_MERGED,
    )

    # 9. Диагностика плотности S_gov (главное)
    # Календарь окна: замороженное окно статьи v1 включительно (114 дней).
    d0, d1 = cfg.V1_PAPER_WINDOW
    window_days = [
        (d0 + timedelta(days=k)).isoformat() for k in range((d1 - d0).days + 1)
    ]

    def day_counts(dates: list[str]) -> Counter:
        """Счётчик government-документов по дню (только внутри окна)."""
        c: Counter = Counter()
        for d in dates:
            day = str(d)[:10]
            if a_start <= day <= a_end:
                c[day] += 1
        return c

    def density_buckets(counts: Counter) -> dict:
        """Сколько дней окна имеют 0 / ровно 1 / 2+ government-документов."""
        zero = one = two_plus = 0
        for day in window_days:
            n = counts.get(day, 0)
            if n == 0:
                zero += 1
            elif n == 1:
                one += 1
            else:
                two_plus += 1
        return {"days_zero": zero, "days_exactly_1": one, "days_2plus": two_plus,
                "days_covered": one + two_plus}

    before_counts = day_counts(list(gov_existing["date"]))
    added_counts = day_counts([r["date"] for r in merged_new])
    after_counts = before_counts + added_counts   # Counter сложение по дням

    # Разбивка добранных релизов по языку: по фиду (источник, однозначно) и по
    # детектированному языку (lingua) - для прозрачности.
    by_feed_lang = Counter(r["_feed_lang"] for r in merged_new)
    by_detected_lang = Counter(r["language"] for r in merged_new)
    # Уникальные «события» (по release_id) - т.к. ru и kz - это один релиз на 2 языках.
    distinct_release_days = sorted({str(r["date"])[:10] for r in merged_new})

    density_report = {
        "generated_for": "S_gov(t) densification via National Bank of KZ official RSS",
        "analysis_window": {"start": a_start, "end": a_end, "total_days": len(window_days)},
        "feed_coverage": feed_coverage,
        # Накопительный сырой слой: сколько строк принёс этот прогон
        # и сколько сохранено от прежних. RSS шикі қабатының жинақталу есебі.
        "raw_layer": raw_stats,
        "rss_covers_window_start": all(
            (c.get("oldest_day") is not None and c["oldest_day"] <= a_start)
            for c in feed_coverage.values() if c.get("entries")
        ),
        "pipeline_counts": {
            "raw_entries_both_feeds": len(raw_items),
            "after_dedup_link": len(items),
            "in_analysis_window": len(in_window),
            "out_of_window_after_end": after_end,
            "out_of_window_before_start": before_start,
            "undated": undated,
            "after_minlen": after_minlen,
            "dropped_no_keyword_admin": dropped_admin,
            "after_keyword": len(kept_kw),
            "dup_text_internal": dup_text_internal,
            "dup_cross_already_collected": dup_cross,
            "dup_text_vs_full_corpus_at_merge": dup_merge_text,
            "new_government_releases_added": len(merged_new),
        },
        "added_by_feed_language": dict(by_feed_lang),
        "added_by_detected_language": dict(by_detected_lang),
        "added_distinct_release_days": distinct_release_days,
        "added_distinct_release_day_count": len(distinct_release_days),
        "s_gov_density": {
            "before": {
                "total_gov_documents": int(sum(before_counts.values())),
                **density_buckets(before_counts),
            },
            "after": {
                "total_gov_documents": int(sum(after_counts.values())),
                **density_buckets(after_counts),
            },
        },
        "s_gov_density_delta": {
            "documents_added": int(sum(added_counts.values())),
            "empty_days_before": density_buckets(before_counts)["days_zero"],
            "empty_days_after": density_buckets(after_counts)["days_zero"],
            "empty_days_closed": (
                density_buckets(before_counts)["days_zero"]
                - density_buckets(after_counts)["days_zero"]
            ),
        },
        "added_per_day": dict(sorted(added_counts.items())),
        "outputs": {
            "raw_releases_parquet": str(OUT_RAW.relative_to(PROJECT_ROOT)),
            "merged_corpus_parquet": str(OUT_MERGED.relative_to(PROJECT_ROOT)),
            "original_corpus_untouched": str(ALL_DOCS.relative_to(PROJECT_ROOT)),
        },
    }
    OUT_DENSITY.write_text(json.dumps(density_report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.success("Отчёт плотности сохранён → {}", OUT_DENSITY)
    return density_report


def _print_summary(rep: dict) -> None:
    line = "=" * 68
    print(f"\n{line}\nДОБОР GOVERNMENT (Нацбанк РК RSS) — ИТОГ\n{line}")
    aw = rep["analysis_window"]
    print(f"  Окно анализа: {aw['start']} … {aw['end']}  ({aw['total_days']} дней)")
    print("  Покрытие фидов (что реально отдал RSS):")
    for lang, c in rep["feed_coverage"].items():
        if c.get("entries"):
            print(f"     {lang}: {c['entries']} записей, {c['oldest_day']} … {c['newest_day']}")
        else:
            print(f"     {lang}: 0 записей ({c.get('error','—')})")
    print(f"  RSS покрывает начало окна ({aw['start']})? "
          f"{'ДА' if rep['rss_covers_window_start'] else 'НЕТ'}")
    pc = rep["pipeline_counts"]
    print(f"\n  Воронка: сырых {pc['raw_entries_both_feeds']} → по link {pc['after_dedup_link']} "
          f"→ в окне {pc['in_analysis_window']} "
          f"(позже {aw['end']}: {pc['out_of_window_after_end']}) "
          f"→ по ключу {pc['after_keyword']} "
          f"→ −внутр.дубли {pc['dup_text_internal']} "
          f"→ −кросс-дубли {pc['dup_cross_already_collected']} "
          f"→ ДОБАВЛЕНО {pc['new_government_releases_added']}")
    print(f"  По языку (фид): {rep['added_by_feed_language']}   "
          f"(детектор: {rep['added_by_detected_language']})")
    print(f"  Уникальных дней-релизов добрано: {rep['added_distinct_release_day_count']} "
          f"{rep['added_distinct_release_days']}")
    b = rep["s_gov_density"]["before"]; a = rep["s_gov_density"]["after"]
    print(f"\n  ПЛОТНОСТЬ S_gov по дням окна ({aw['total_days']} дней):")
    print(f"    ДО:    0 док — {b['days_zero']:>3} дн | ровно 1 — {b['days_exactly_1']:>3} | "
          f"2+ — {b['days_2plus']:>3}   (всего док: {b['total_gov_documents']})")
    print(f"    ПОСЛЕ: 0 док — {a['days_zero']:>3} дн | ровно 1 — {a['days_exactly_1']:>3} | "
          f"2+ — {a['days_2plus']:>3}   (всего док: {a['total_gov_documents']})")
    d = rep["s_gov_density_delta"]
    print(f"    Закрыто пустых дней: {d['empty_days_closed']}  "
          f"(было пустых {d['empty_days_before']} → стало {d['empty_days_after']})")
    print(line)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # корректный вывод кириллицы в Windows-консоли
    _rep = run()
    _print_summary(_rep)
