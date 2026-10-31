from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import uuid
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin
from urllib.robotparser import RobotFileParser

import pandas as pd
import pyarrow as pa
import requests
from bs4 import BeautifulSoup
from loguru import logger

# Конфиг и логика фильтра лежат рядом в scripts/; добавляем в sys.path, чтобы
# import работал независимо от cwd (как в parse_telegram / fetch_nationalbank_rss).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
import filter_and_annotate as fa  # noqa: E402  (переиспользуем фильтр/язык/дедуп)
import parquet_io as pio  # noqa: E402

# Пути проекта / Жоба жолдары
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_NEWS_DIR: Path = DATA_DIR / "raw" / "news"
HTML_CACHE_DIR: Path = RAW_NEWS_DIR / "nationalbank_html"
FILTERED_DIR: Path = DATA_DIR / "filtered"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

V1_FROZEN: Path = FILTERED_DIR / "all_documents.parquet"        # Заморожен - только чтение
OUT_V2: Path = FILTERED_DIR / "all_documents_v2.parquet"        # v1 + новые government
OUT_RAW: Path = RAW_NEWS_DIR / "nationalbank_web.parquet"       # сырой слой (все in-window)
OUT_REPORT: Path = FILTERED_DIR / "gov_web_report_v2.json"

# Параметры источника
BASE: str = "https://nationalbank.kz"
ROBOTS_URL: str = f"{BASE}/robots.txt"
CONTACT_EMAIL: str = "contact@example.org"
USER_AGENT: str = f"AITU-research-parser/1.0 (masters dissertation; contact: {CONTACT_EMAIL})"
HEADERS: dict[str, str] = {"User-Agent": USER_AGENT, "Accept-Language": "ru,en;q=0.5"}

REQUEST_TIMEOUT: int = 30
SLEEP_MIN: float = 1.5           # вежливая пауза между запросами (случайная)
SLEEP_MAX: float = 2.5
MAX_RETRIES: int = 3             # ретраи на 5xx/timeout
BACKOFF_BASE: float = 2.0        # экспоненциальный backoff: BACKOFF_BASE**attempt
MAX_CONSECUTIVE_FAILURES: int = 10  # подряд неудач -> аварийная остановка

# Валидация кэша статей
# Кэш-файл принимается только если он похож на настоящую статью. Мягкий 404,
MIN_CACHED_HTML_BYTES: int = 2000    # меньше - это не страница сайта
MIN_CACHED_BODY_CHARS: int = 100     # меньше - тело не извлеклось по-настоящему
# Много отказов подряд = скорее всего сменилась вёрстка, а не битый кэш.
# Көп бас тарту = вёрстка өзгерген болуы мүмкін.
CACHE_REJECT_ALARM: int = 10

# Подвыборка для пересчёта word_count в validate_rows: фиксированный seed, чтобы
# «валидация пройдена» означало одно и то же при повторном прогоне.
VALIDATION_SAMPLE_SEED: int = 20260906
VALIDATION_SAMPLE_SIZE: int = 20

# Сколько элементов сайт кладёт на одну страницу листинга (замер по кэшу
# 2026-09-06: 140 элементов на 14 страницах). Нужно, чтобы отличить «последняя
LISTING_PAGE_SIZE: int = 10

# Казахстан (Алматы) - фиксированный UTC+5 круглый год (DST отменён), как в RSS-доборе.
ALMATY_TZ = timezone(timedelta(hours=5))

# Значения унифицированной схемы для этого источника.
SOURCE: str = "gov_web_release"
CHANNEL: str = "nationalbank.kz"
ACTOR: str = "government"
DOC_ID_PREFIX: str = "nbweb"     # v1 использует голые uuid4 (без префикса); наш префикс
                                 # различим И идемпотентен: id релиза стабилен между прогонами.

# 14-полевая схема (порядок как в all_documents.parquet).
SCHEMA_COLUMNS: list[str] = [
    "doc_id", "source", "source_id", "channel_or_portal", "actor_type",
    "date", "text", "language", "is_codeswitched",
    "matched_keywords_ru", "matched_keywords_kz",
    "char_length", "word_count", "raw_metadata",
]

# Разделы-статьи (HTML-тело есть). known_rubrics - фолбэк, если год не найден
# среди year-filter ссылок на странице раздела (обычно находится динамически).
ARTICLE_SECTIONS: dict[str, dict] = {
    "informacionnye-soobshcheniya": {
        "name": "Информационные сообщения",
        "known_rubrics": {2026: 2313, 2025: 2274},
    },
    "press-relizy": {
        "name": "Пресс-релизы",
        "known_rubrics": {2026: 2367, 2025: 2275},
    },
}
# Разделы, которые явно исключены (для прозрачного отчёта и валидации --sections).
EXCLUDED_SECTIONS: dict[str, str] = {
    "daydzhest-novostey-finansovogo-rynka-": "robots.txt Disallow (раздел запрещён к обходу)",
    "doklady-i-vystupleniya": "библиотека PDF-файлов, HTML-тела нет; PDF по заданию не качаем",
}

_ART_LINK_RE = re.compile(r"/news/([a-z0-9-]+)/(\d+)(?:[/?#]|$)")
_DATE_DDMMYYYY_RE = re.compile(r"\b(\d{2}\.\d{2}\.\d{4})\b")
_WS_RE = re.compile(r"\s+")


# Утилиты / Утилиталар
def setup_logging() -> None:
    """loguru: консоль INFO + файл logs/nationalbank_web_<date>.log (стиль проекта)."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    logger.remove()
    logger.add(
        sys.stderr, level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{message}</cyan>",
        diagnose=False,   # без значений локальных переменных в трассировке
    )
    log_file = LOGS_DIR / f"nationalbank_web_{datetime.now():%Y-%m-%d}.log"
    logger.add(
        log_file, level="DEBUG", encoding="utf-8", rotation="20 MB",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
        diagnose=False,   # без значений локальных переменных в трассировке
    )
    logger.debug("Логи → {}", log_file)


def make_soup(html: str) -> BeautifulSoup:
    """Предпочитаем lxml; фолбэк на встроенный html.parser (сайт статичен, оба ок)."""
    try:
        return BeautifulSoup(html, "lxml")
    except Exception:  # noqa: BLE001 - lxml может быть не установлен
        return BeautifulSoup(html, "html.parser")


def clean_ws(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def find_body_element(soup: BeautifulSoup):
    """Найти узел с телом статьи - единственное место, где перечислены селекторы."""
    return (soup.find("div", class_="post__content-text")
            or soup.find("div", class_="post__content")
            or soup.find(class_="formatted-body")
            or soup.find("article", class_="post"))


def extract_body_text(soup: BeautifulSoup) -> str:
    """Чистый текст тела статьи ('' если тела нет). Мақала денесінің таза мәтіні."""
    el = find_body_element(soup)
    return clean_ws(el.get_text(" ", strip=True)) if el else ""


def validate_article_html(html: str | None) -> tuple[bool, str]:
    """Похож ли HTML на настоящую статью? Возвращает (ok, причина_отказа)."""
    if html is None:
        return False, "нет содержимого"
    if len(html) < MIN_CACHED_HTML_BYTES:
        return False, f"слишком короткий HTML ({len(html)} б < {MIN_CACHED_HTML_BYTES})"
    body = extract_body_text(make_soup(html))
    if not body:
        return False, "тело статьи не извлекается (нет ни одного известного селектора)"
    if len(body) < MIN_CACHED_BODY_CHARS:
        return False, f"тело подозрительно короткое ({len(body)} симв. < {MIN_CACHED_BODY_CHARS})"
    return True, ""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_hash(text: str) -> str:
    """sha1 по нормализованному тексту - та же near-dup схема, что в фильтре."""
    return hashlib.sha1(fa.normalize_for_hash(text).encode("utf-8")).hexdigest()


def _tmp_path(path: Path) -> Path:
    """Уникальное имя временного файла рядом с целью: точка-префикс + pid + uuid."""
    return path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")


def _cleanup_tmp(tmp: Path) -> None:
    """Убрать temp после сбоя, не маскируя исходное исключение."""
    try:
        if tmp.exists():
            os.remove(tmp)
    except OSError:
        pass


def atomic_to_parquet(df: pd.DataFrame, path: Path) -> None:
    """Атомарная запись parquet: уникальный temp в той же папке + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        pio.to_parquet(df, tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        _cleanup_tmp(tmp)
        raise


def atomic_write_v2(df: pd.DataFrame) -> None:
    """
    Атомарная запись v2 строго по arrow-схеме замороженного v1 (включая large_string и
    pandas-метаданные). Приведение к схеме исключает дрейф типов при записи: например,
    """
    v1_schema = pio.read_schema(V1_FROZEN)
    table = pa.Table.from_pandas(df, schema=v1_schema, preserve_index=False)
    OUT_V2.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(OUT_V2)
    try:
        pio.write_table(table, tmp)
        os.replace(tmp, OUT_V2)
    except BaseException:
        _cleanup_tmp(tmp)
        raise


def atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        _cleanup_tmp(tmp)
        raise


def quarantine_unreadable(path: Path, reason: str) -> Path:
    """Отложить нечитаемый файл в сторону вместо записи поверх него."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    aside = path.with_name(f"{path.name}.corrupt_{stamp}")
    if aside.exists():
        aside = path.with_name(f"{path.name}.corrupt_{stamp}_{uuid.uuid4().hex[:8]}")
    try:
        os.replace(path, aside)
    except OSError as move_exc:
        logger.error(
            "НЕ ПРОЧИТАН {}: {}. И отложить его в {} не вышло: {}. НИЧЕГО НЕ ЗАПИСАНО. / "
            "Оқылмады әрі шетке қойылмады: ештеңе жазылмады.",
            path, reason, aside, move_exc,
        )
        raise RuntimeError(f"{path}: не читается ({reason}) и не переносится ({move_exc})")
    logger.error(
        "НЕ ПРОЧИТАН {}: {}. Файл НЕ перезаписан и НЕ удалён, отложен в {}; на его "
        "место пишутся ТОЛЬКО строки этого прогона, прежние остались в карантине. / "
        "Оқылмады: файл {} ішіне қойылды.",
        path, reason, aside, aside,
    )
    return aside


def merge_raw_layer(new_df: pd.DataFrame, path: Path) -> dict:
    """Слить строки прогона в существующий сырой слой по source_id, а не заменить его."""
    stats = {"existing_rows": 0, "run_rows": int(len(new_df)), "updated": 0,
             "added": 0, "carried_over": 0, "total_rows": int(len(new_df)),
             "rows_without_key": 0, "quarantined_unreadable": False,
             "skipped_empty_run": False}

    old_df: pd.DataFrame | None = None
    if path.exists():
        try:
            old_df = pio.read_parquet(path)
        except Exception as exc:  # noqa: BLE001
            quarantine_unreadable(path, f"{type(exc).__name__}: {exc}")
            stats["quarantined_unreadable"] = True
            old_df = None

    if old_df is None or old_df.empty:
        atomic_to_parquet(new_df, path)
        stats["added"] = int(len(new_df))
        logger.info("Сырой слой: {} строк (прежнего файла нет/пуст) → {}", len(new_df), path.name)
        return stats

    stats["existing_rows"] = int(len(old_df))
    if "source_id" not in old_df.columns:
        # Не наш формат - трогать нельзя, иначе потеряем неизвестно что.
        quarantine_unreadable(path, "нет колонки source_id (чужой формат файла)")
        stats["quarantined_unreadable"] = True
        atomic_to_parquet(new_df, path)
        stats["added"] = int(len(new_df))
        return stats

    # Прогон не дал ни одной строки -> накопленное не переписываем вовсе.
    if new_df.empty:
        stats.update(carried_over=int(len(old_df)), total_rows=int(len(old_df)),
                     skipped_empty_run=True)
        logger.info(
            "Прогон не дал строк в окне: сырой слой {} не переписываю ({} строк на месте). / "
            "Прогон бос: {} файлы өзгертілмейді.",
            path.name, len(old_df), path.name,
        )
        return stats

    def _keys(frame: pd.DataFrame) -> pd.Series:
        """Ключ слияния как непустая строка; пустой ключ в вытеснении не участвует."""
        s = frame["source_id"]
        return s.where(s.notna(), "").astype(str).str.strip()

    new_key = _keys(new_df)
    old_key = _keys(old_df)
    new_ids = set(new_key[new_key != ""])
    old_ids = set(old_key[old_key != ""])
    stats["updated"] = len(new_ids & old_ids)
    stats["added"] = len(new_ids - old_ids)
    # Строка без source_id не должна вытеснять все прежние безключевые строки
    # (дефект батча A с NaN-id, повторённый бы здесь через isin("")).
    stats["rows_without_key"] = int((new_key == "").sum() + (old_key == "").sum())
    if stats["rows_without_key"]:
        logger.warning(
            "В сыром слое {} строк без source_id: в дедупликации не участвуют, "
            "переносятся как есть. / {} жол кілтсіз: дедупликацияға қатыспайды.",
            stats["rows_without_key"], stats["rows_without_key"],
        )

    carried = old_df[~old_key.isin(new_ids) | (old_key == "")]
    stats["carried_over"] = int(len(carried))

    # Объединение колонок: ни одна колонка, уже лежащая на диске, не теряется.
    cols = list(dict.fromkeys(list(old_df.columns) + list(new_df.columns)))
    merged = pd.concat(
        [carried.reindex(columns=cols), new_df.reindex(columns=cols)],
        ignore_index=True,
    )
    # Порядок стабильный и осмысленный - по дате, затем по id.
    if "date" in merged.columns:
        merged = merged.sort_values(
            ["date", "source_id"], kind="mergesort", na_position="last"
        ).reset_index(drop=True)
    stats["total_rows"] = int(len(merged))

    merged_keys = set(_keys(merged)) - {""}
    lost = (old_ids | new_ids) - merged_keys
    if lost:
        raise RuntimeError(
            f"Слияние сырого слоя потеряло {len(lost)} ключей: {sorted(lost)[:5]}"
        )

    atomic_to_parquet(merged, path)
    # Контрольное перечитывание: запись обязана быть проверена по файлу, а не по
    # кадру в памяти. Жазылғанды файлдан қайта оқып тексереміз.
    n_disk = len(pio.read_parquet(path, columns=["source_id"]))
    if n_disk != stats["total_rows"]:
        raise RuntimeError(
            f"{path}: после записи на диске {n_disk} строк вместо {stats['total_rows']}"
        )
    logger.success(
        "Сырой слой слит по source_id: {} строк = {} прежних (сохранено) + {} новых "
        "+ {} обновлённых; было {}. / Шикі қабат source_id бойынша біріктірілді.",
        stats["total_rows"], stats["carried_over"], stats["added"],
        stats["updated"], stats["existing_rows"],
    )
    return stats


# Fetcher: robots + вежливость + ретраи + аварийная остановка
class Fetcher:
    """HTTP-клиент с уважением к robots.txt, паузами, ретраями и кэшем статей."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        self.consecutive_failures = 0
        self.n_requests = 0
        # Счётчики кэша статей - попадают в отчёт, чтобы
        # «переиспользовали мусор» нельзя было спутать с «всё скачалось».
        self.cache_hits = 0
        self.cache_rejected = 0
        self.cache_written = 0
        self.robots = RobotFileParser()
        self._load_robots()

    def _load_robots(self) -> None:
        """Скачать и распарсить robots.txt. Не смогли -> fail-closed (не скрейпим вслепую)."""
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                r = self.session.get(ROBOTS_URL, timeout=REQUEST_TIMEOUT)
                r.raise_for_status()
                r.encoding = "utf-8"
                self.robots.parse(r.text.splitlines())
                logger.info("robots.txt загружен ({} байт), правила уважаются", len(r.text))
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("robots.txt попытка {}/{} не удалась: {}", attempt, MAX_RETRIES, exc)
                time.sleep(BACKOFF_BASE ** attempt)
        raise RuntimeError(
            "Не удалось получить robots.txt: отказываюсь скрейпить вслепую (fail-closed)."
        )

    def allowed(self, url: str) -> bool:
        return self.robots.can_fetch(USER_AGENT, url)

    def get(self, url: str) -> str | None:
        """Вежливый GET с уважением robots, паузой, ретраями на 5xx/timeout."""
        if not self.allowed(url):
            logger.warning("robots.txt ЗАПРЕЩАЕТ, пропускаю: {}", url)
            return None

        time.sleep(random.uniform(SLEEP_MIN, SLEEP_MAX))
        last_exc: Exception | None = None
        total_attempts = MAX_RETRIES + 1  # 1 первичная попытка + MAX_RETRIES ретраев
        for attempt in range(1, total_attempts + 1):
            try:
                self.n_requests += 1
                r = self.session.get(url, timeout=REQUEST_TIMEOUT)
                code = r.status_code
                if code >= 500 or code == 429:
                    raise requests.HTTPError(f"HTTP {code}")
                if 400 <= code < 500:
                    logger.warning("HTTP {} (не ретраю): {}", code, url)
                    self._register_failure()
                    return None
                r.raise_for_status()
                r.encoding = "utf-8"
                self.consecutive_failures = 0
                return r.text
            except (requests.Timeout, requests.ConnectionError, requests.HTTPError) as exc:
                last_exc = exc
                if attempt < total_attempts:
                    backoff = BACKOFF_BASE ** attempt + random.uniform(0, 0.5)
                    logger.warning("Запрос {} попытка {}/{}: {} → backoff {:.1f}s",
                                   url, attempt, total_attempts, exc, backoff)
                    time.sleep(backoff)
                else:
                    # Последняя попытка провалилась - не спим (никакого следующего запроса не будет).
                    logger.warning("Запрос {} попытка {}/{}: {} (последняя, без backoff)",
                                   url, attempt, total_attempts, exc)
        logger.error("Исчерпаны попытки ({}) для {}: {}", total_attempts, url, last_exc)
        self._register_failure()
        return None

    def _register_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(
                f"{MAX_CONSECUTIVE_FAILURES} неудач подряд — аварийная остановка "
                "(сеть/сайт недоступны или блокировка)."
            )

    def get_article_html(self, section: str, art_id: str, url: str) -> str | None:
        """Кэш статьи (resume-safe) С проверкой содержимого."""
        cache = HTML_CACHE_DIR / section / f"{art_id}.html"
        meta_path = cache.with_suffix(".meta.json")

        if cache.exists():
            cached = cache.read_text(encoding="utf-8", errors="replace")
            ok, reason = validate_article_html(cached)
            # Sidecar есть -> сверяем длину: файл могли обрезать после записи.
            if ok and meta_path.exists():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    recorded = int(meta.get("content_length", -1))
                    if recorded >= 0 and recorded != len(cached):
                        ok, reason = False, (
                            f"длина не совпала с записанной при кэшировании "
                            f"({len(cached)} != {recorded}) — файл изменился/обрезан"
                        )
                except Exception as exc:  # noqa: BLE001 - sidecar не критичен
                    logger.warning(
                        "Кэш {}/{}: не читается meta-файл ({}: {}); проверяю только по содержимому.",
                        section, art_id, type(exc).__name__, exc,
                    )
            if ok:
                self.cache_hits += 1
                logger.debug("Кэш-хит статьи {}/{} (проверен)", section, art_id)
                return cached
            self.cache_rejected += 1
            logger.warning(
                "КЭШ ОТКЛОНЁН {}/{}: {}. Считаю промахом и перекачиваю, иначе эта "
                "статья молча выпала бы из корпуса. / Кэш қабылданбады: қайта жүктеймін.",
                section, art_id, reason,
            )
            if self.cache_rejected == CACHE_REJECT_ALARM:
                logger.error(
                    "Отклонено кэш-файлов подряд: {}. Это больше похоже на смену вёрстки "
                    "сайта, чем на битый кэш: проверьте селекторы в find_body_element, "
                    "иначе прогон перекачает весь кэш и всё равно не найдёт тел статей. / "
                    "Вёрстка өзгерген болуы мүмкін: find_body_element селекторларын тексеріңіз.",
                    self.cache_rejected,
                )

        html = self.get(url)
        if html is None:
            return None

        ok, reason = validate_article_html(html)
        if not ok:
            # Мусор в кэш не кладём: иначе следующий прогон опять его отвергнет
            # и снова сходит в сеть. Мәтінсіз бетті кэшке салмаймыз.
            logger.warning(
                "Скачанная статья {}/{} не прошла проверку: {}. В кэш НЕ кладу. / "
                "Жүктелген бет тексерістен өтпеді, кэшке салынбайды.",
                section, art_id, reason,
            )
            return html

        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = _tmp_path(cache)
        try:
            tmp.write_text(html, encoding="utf-8")
            os.replace(tmp, cache)
        except BaseException:
            _cleanup_tmp(tmp)
            raise
        meta = {
            "section": section,
            "article_id": art_id,
            "url": url,
            "content_length": len(html),
            "body_present": True,
            "body_length": len(extract_body_text(make_soup(html))),
            "cached_at": datetime.now(ALMATY_TZ).isoformat(),
            "validator": {
                "min_html_bytes": MIN_CACHED_HTML_BYTES,
                "min_body_chars": MIN_CACHED_BODY_CHARS,
            },
        }
        try:
            atomic_write_text(json.dumps(meta, ensure_ascii=False, indent=2), meta_path)
        except OSError as exc:
            logger.warning("Не записал meta для {}/{}: {}", section, art_id, exc)
        self.cache_written += 1
        return html


# Разбор листингов и статей
def discover_year_rubrics(soup: BeautifulSoup, slug: str) -> dict[int, str]:
    """Собрать {год: абсолютный_url_рубрики} из year-filter ссылок на странице раздела."""
    out: dict[int, str] = {}
    needle = f"/{slug}/rubrics/"
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if needle not in href:
            continue
        txt = clean_ws(a.get_text(" ", strip=True))
        if re.fullmatch(r"20\d{2}", txt):
            year = int(txt)
            out.setdefault(year, urljoin(BASE, href))
    return out


def parse_listing(html: str) -> list[dict]:
    """Из HTML страницы-листинга вернуть список item'ов: {id, url, title, list_date}."""
    soup = make_soup(html)
    items: list[dict] = []
    seen: set[str] = set()
    containers = soup.find_all("div", class_="posts__item")
    if not containers:
        # Нет ни одного posts__item -> это не страница-листинг (пусто/шелл/сменился шаблон).
        return items
    for box in containers:
        link = None
        for a in box.find_all("a", href=True):
            m = _ART_LINK_RE.search(a["href"])
            if m and m.group(1) in ARTICLE_SECTIONS:
                link = a
                art_id = m.group(2)
                break
        if link is None:
            continue
        if art_id in seen:
            continue
        seen.add(art_id)
        box_text = clean_ws(box.get_text(" ", strip=True))
        dm = _DATE_DDMMYYYY_RE.search(box_text)
        list_date = None
        if dm:
            try:
                list_date = datetime.strptime(dm.group(1), "%d.%m.%Y").date()
            except ValueError:
                list_date = None
        # title = текст ссылки, без хвостовой даты
        title = clean_ws(link.get_text(" ", strip=True))
        if dm:
            title = title.replace(dm.group(1), "").strip()
        items.append({
            "id": art_id,
            "url": urljoin(BASE, link["href"]),
            "title": title,
            "list_date": list_date,
        })
    return items


def _meta(soup: BeautifulSoup, prop: str) -> str | None:
    m = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop})
    if m and m.get("content"):
        return m["content"].strip()
    return None


def parse_article(html: str, section: str, art_id: str, fetched_url: str) -> dict | None:
    """
    Извлечь из HTML статьи: заголовок, чистое тело, og-время (локальное Алматы),
    pdf-ссылку, ru/kz URL. Возвращает dict или None, если тела нет.
    """
    soup = make_soup(html)
    published_local = _meta(soup, "og:article:published_time")
    og_title = _meta(soup, "og:title")
    og_url = _meta(soup, "og:url")

    # Селекторы тела живут в find_body_element - там же, где их видит валидация
    # кэша. Не дублировать здесь. Дене селекторлары - бір жерде.
    body = extract_body_text(soup)

    pdf_url = None
    for a in soup.find_all("a", href=True):
        if "/file/download/" in a["href"]:
            pdf_url = urljoin(BASE, a["href"])
            break

    ru_rel = og_url if (og_url and og_url.startswith("/")) else fetched_url
    ru_url = urljoin(BASE, ru_rel)
    # kz-версия того же id: первый сегмент пути /ru/ -> /kz/ (для raw_metadata.kz_url)
    kz_rel = re.sub(r"^/ru/", "/kz/", ru_rel) if ru_rel.startswith("/ru/") else ru_rel
    kz_url = urljoin(BASE, kz_rel)

    title = og_title or (body[:120] if body else None)
    return {
        "title": title,
        "body": body,
        "published_local": published_local,
        "pdf_url": pdf_url,
        "ru_url": ru_url,
        "kz_url": kz_url,
    }


def to_utc_iso(published_local: str | None, list_date: date | None) -> tuple[str | None, bool]:
    """
    og-время '2026-08-19 16:04:00' (локальное Алматы, UTC+5) -> ISO 8601 в UTC,
    как в корпусе ('2026-05-25T11:40:07+00:00'). Возвращает (iso, used_fallback).
    """
    if published_local:
        try:
            dt = datetime.strptime(published_local, "%Y-%m-%d %H:%M:%S")
            dt = dt.replace(tzinfo=ALMATY_TZ)
            return dt.astimezone(timezone.utc).isoformat(), False
        except ValueError:
            logger.warning("Не распознал og:published_time '{}', фолбэк на дату листинга", published_local)
    if list_date is not None:
        # Полдень по Алматы: при сдвиге -5ч в UTC календарный день сохраняется
        # (00:00 местного ушло бы на предыдущий день -> систематический сдвиг -1 день).
        dt = datetime(list_date.year, list_date.month, list_date.day, 12, 0, 0, tzinfo=ALMATY_TZ)
        return dt.astimezone(timezone.utc).isoformat(), True
    return None, True


# Сбор кандидатов по разделам
def collect_candidates(
    fetcher: Fetcher, sections: list[str], d_from: date, d_to: date, max_pages: int | None
) -> tuple[list[dict], dict]:
    """
    Пройти листинги нужных разделов/годов, вернуть кандидатов (id,url,section,list_date,title),
    у которых дата листинга в окне [from-1д; to+1д] (запас на сдвиг TZ; точный фильтр - по UTC позже).
    """
    margin_lo = d_from - timedelta(days=1)
    margin_hi = d_to + timedelta(days=1)
    needed_years = list(range(d_from.year, d_to.year + 1))

    candidates: dict[str, dict] = {}   # id -> candidate (глобально уникальный id -> дедуп между разделами)
    diag: dict = {
        "pages_fetched": {}, "items_found": {}, "items_in_window": {},
        "pages_failed": {},              # страниц-листингов, не отдавшихся вовсе
        "listing_empty_stops": {},       # пустых листингов (норма или смена вёрстки)
        "sections_skipped": [],          # раздел не открылся целиком
        "rubric_years_missing": [],      # год не найден среди рубрик раздела
        "rubric_years_empty": [],        # год закрыт, но не дал ни одного элемента
        "pagination_markup_missing": [], # полная страница без ссылок ?page=
        "incomplete_rubric_years": [],   # год, обойдённый не до конца, с причиной
        "max_pages_truncated": [],       # обход оборван нашим же --max-pages
    }

    def _mark_incomplete(section: str, year: int, page: int, reason: str) -> None:
        """Зафиксировать рубрику-год, обойдённую не до конца, и сказать об этом вслух."""
        diag["incomplete_rubric_years"].append(
            {"section": section, "year": year, "stopped_at_page": page, "reason": reason}
        )

    for slug in sections:
        diag["pages_fetched"][slug] = 0
        diag["items_found"][slug] = 0
        diag["items_in_window"][slug] = 0
        diag["pages_failed"][slug] = 0
        diag["listing_empty_stops"][slug] = 0

        base_html = fetcher.get(f"{BASE}/ru/news/{slug}")
        if base_html is None:
            logger.error(
                "Раздел {}: страница раздела не получена, ПРОПУСКАЮ ВЕСЬ РАЗДЕЛ, "
                "ни один год не обойдён. Это НЕ пустой раздел, это несобранные данные. / "
                "Бөлім ашылмады — БҮКІЛ БӨЛІМ өткізілді, деректер жиналмады.",
                slug,
            )
            diag["sections_skipped"].append(slug)
            continue
        year_map = discover_year_rubrics(make_soup(base_html), slug)
        # фолбэк к известным рубрикам
        for y, rid in ARTICLE_SECTIONS[slug]["known_rubrics"].items():
            year_map.setdefault(y, f"{BASE}/ru/news/{slug}/rubrics/{rid}")
        logger.info("Раздел {} ({}): рубрики по годам обнаружены: {}",
                    slug, ARTICLE_SECTIONS[slug]["name"],
                    {y: year_map[y] for y in sorted(year_map)})

        for year in needed_years:
            rubric_url = year_map.get(year)
            if not rubric_url:
                logger.warning(
                    "Раздел {}: рубрика за {} не найдена среди year-ссылок и не покрыта "
                    "known_rubrics: год НЕ обойдён (это несобранные данные, не пустой год). / "
                    "{} жылғы рубрика табылмады — жыл аралданбады.",
                    slug, year, year,
                )
                diag["rubric_years_missing"].append({"section": slug, "year": year})
                _mark_incomplete(slug, year, 0, "рубрика за год не найдена")
                continue
            page = 1
            items_this_year = 0
            while True:
                if max_pages is not None and page > max_pages:
                    logger.warning(
                        "Раздел {} год {}: обход оборван НАШИМ ЖЕ --max-pages={} на странице {}. "
                        "Оставшиеся страницы года не просмотрены. / "
                        "--max-pages={} себебінен аралау үзілді.",
                        slug, year, max_pages, page, max_pages,
                    )
                    diag["max_pages_truncated"].append(
                        {"section": slug, "year": year, "max_pages": max_pages}
                    )
                    _mark_incomplete(slug, year, page, f"--max-pages={max_pages}")
                    break
                page_url = rubric_url if page == 1 else f"{rubric_url}?page={page}"
                html = fetcher.get(page_url)
                if html is None:
                    # Раньше здесь стоял голый `break` - без единой строки в логе.
                    # Бұрын мұнда логсыз `break` тұрған.
                    diag["pages_failed"][slug] += 1
                    logger.warning(
                        "Раздел {} год {}: страница {} НЕ получена ({}), пагинация года "
                        "оборвана. Всё, что лежит дальше этой страницы, в корпус НЕ попало; "
                        "не читайте отсутствующие дни как молчание Нацбанка. / "
                        "{} жылдың {}-беті алынбады — аралау үзілді, деректер толық емес.",
                        slug, year, page, page_url, year, page,
                    )
                    _mark_incomplete(slug, year, page, "страница листинга не получена")
                    break
                diag["pages_fetched"][slug] += 1
                items = parse_listing(html)
                if not items:
                    # Пустой листинг = либо страница за последней (норма), либо
                    # исчез div.posts__item (смена вёрстки/JS-пагинация). Отличить
                    diag["listing_empty_stops"][slug] += 1
                    logger.warning(
                        "Раздел {} год {}: страница {} не содержит ни одного div.posts__item, "
                        "стоп пагинации. Либо страниц действительно больше нет, либо сменилась "
                        "вёрстка листинга и год собран НЕ полностью; из кода это неразличимо. / "
                        "{}-бетте элемент жоқ: не беттер бітті, не вёрстка өзгерді.",
                        slug, year, page, page,
                    )
                    _mark_incomplete(slug, year, page, "пустой листинг (конец страниц или смена вёрстки)")
                    if page == 1:
                        # Первая же страница пуста -> за год не найдено ничего.
                        logger.error(
                            "Раздел {} год {}: на ПЕРВОЙ странице рубрики нет ни одного элемента, "
                            "за этот год не собрано НИЧЕГО. Проверьте вёрстку листинга "
                            "(div.posts__item) прежде чем считать год пустым. / "
                            "Бірінші бет бос: бұл жыл бойынша ештеңе жиналмады.",
                            slug, year,
                        )
                        diag["rubric_years_empty"].append({"section": slug, "year": year})
                    break
                items_this_year += len(items)
                diag["items_found"][slug] += len(items)

                # ранняя остановка: если все item'ы старше окна (листинг новые->старые)
                dates_present = [it["list_date"] for it in items if it["list_date"]]
                all_older = bool(dates_present) and all(d < margin_lo for d in dates_present)

                for it in items:
                    ld = it["list_date"]
                    if ld is not None and not (margin_lo <= ld <= margin_hi):
                        continue
                    diag["items_in_window"][slug] += 1
                    if it["id"] not in candidates:
                        candidates[it["id"]] = {**it, "section": slug}

                # определить, есть ли следующая страница (по пагинации листинга)
                soup = make_soup(html)
                page_nums = {int(m.group(1))
                             for a in soup.find_all("a", href=True)
                             for m in [re.search(r"[?&]page=(\d+)", a["href"])] if m}
                last_page = max(page_nums) if page_nums else page
                if all_older:
                    logger.info("Раздел {} год {}: страница {} целиком старше окна, стоп", slug, year, page)
                    break
                if page >= last_page:
                    # Штатный конец пагинации - единственный обрыв, который
                    # действительно означает «данные кончились». Но если ссылок
                    if not page_nums and len(items) >= LISTING_PAGE_SIZE:
                        diag["pagination_markup_missing"].append(
                            {"section": slug, "year": year, "page": page, "items_on_page": len(items)}
                        )
                        logger.warning(
                            "Раздел {} год {}: страница {} полная ({} элементов), но ссылок "
                            "?page= на ней нет: считаю её последней. Если сайт перешёл на "
                            "JS-пагинацию, дальше этой страницы год НЕ собран. / "
                            "Бет толы, бірақ пагинация сілтемелері жоқ — жыл толық жиналмауы мүмкін.",
                            slug, year, page, len(items),
                        )
                        _mark_incomplete(slug, year, page,
                                         "полная страница без ссылок пагинации (возможна JS-пагинация)")
                    break
                page += 1

            if items_this_year == 0 and rubric_url:
                # Год закрыт, но не дал ни одного элемента - фиксируем отдельно от
                # «страница пуста», чтобы это попало в crawl_completeness.
                if not any(d["section"] == slug and d["year"] == year
                           for d in diag["rubric_years_empty"]):
                    diag["rubric_years_empty"].append({"section": slug, "year": year})

    return list(candidates.values()), diag


def build_rows(
    fetcher: Fetcher, candidates: list[dict], d_from: date, d_to: date,
    rx_ru, rx_kz,
) -> tuple[list[dict], dict]:
    """Скачать/распарсить статьи кандидатов, собрать строки в схеме v1 + диагностику."""
    from_s = d_from.isoformat()
    to_s = d_to.isoformat()
    rows: list[dict] = []
    diag = {"fetched": 0, "fetch_failed": 0, "failed_articles": [],
            "no_body": 0, "no_date": 0, "no_timestamp_fallback": 0,
            "out_of_window_utc": 0, "in_window": 0}

    for c in candidates:
        html = fetcher.get_article_html(c["section"], c["id"], c["url"])
        if html is None:
            diag["fetch_failed"] += 1
            diag["failed_articles"].append(
                {"section": c["section"], "id": c["id"], "url": c["url"],
                 "list_date": c["list_date"].isoformat() if c["list_date"] else None}
            )
            logger.warning(
                "Статья {}/{} НЕ скачана ({}): кандидат из листинга есть, документа не "
                "будет. Дата листинга: {}. / Мақала жүктелмеді: құжат корпусқа кірмейді.",
                c["section"], c["id"], c["url"], c["list_date"],
            )
            continue
        diag["fetched"] += 1
        art = parse_article(html, c["section"], c["id"], c["url"])
        if not art or not art["body"]:
            diag["no_body"] += 1
            logger.warning("Статья {}/{}: пустое тело, пропускаю (сюрприз)", c["section"], c["id"])
            continue

        utc_iso, used_fallback = to_utc_iso(art["published_local"], c["list_date"])
        if used_fallback:
            diag["no_timestamp_fallback"] += 1
        if utc_iso is None:
            diag["no_date"] += 1
            logger.warning("Статья {}/{}: нет даты вообще, пропускаю", c["section"], c["id"])
            continue

        day = utc_iso[:10]
        if not (from_s <= day <= to_s):
            diag["out_of_window_utc"] += 1
            continue
        diag["in_window"] += 1

        text = art["body"][:fa.MAX_CHARS]
        ru_kw = fa.matched_keywords(text, rx_ru)
        kz_kw = fa.matched_keywords(text, rx_kz)
        lang, codeswitched = fa.detect_language(text)

        meta = {
            "title": art["title"],
            "url": art["ru_url"],
            "kz_url": art["kz_url"],
            "pdf_url": art["pdf_url"],
            "section": c["section"],
            "published_time_local": art["published_local"],
            "platform_id": c["id"],
            "source_file": OUT_RAW.name,
        }
        rows.append({
            "doc_id": f"{DOC_ID_PREFIX}_{c['id']}",
            "source": SOURCE,
            "source_id": str(c["id"]),
            "channel_or_portal": CHANNEL,
            "actor_type": ACTOR,
            "date": utc_iso,
            "text": text,
            "language": lang,
            "is_codeswitched": bool(codeswitched),
            "matched_keywords_ru": ru_kw,
            "matched_keywords_kz": kz_kw,
            "char_length": len(text),
            "word_count": len(text.split()),
            "raw_metadata": json.dumps(meta, ensure_ascii=False),
            # диагностические поля (в raw-слой; не в схему при слиянии)
            "passes_minlen": len(text.strip()) >= fa.MIN_CHARS,
            "passes_keyword": bool(ru_kw or kz_kw),
            "_hash": text_hash(text),
        })
    return rows, diag


# Валидация / Валидация (встроенные ассерты)
def validate_rows(rows: list[dict], d_from: date, d_to: date) -> None:
    """Ассерты: окно, уникальность doc_id, непустой текст, язык, пересчёт word_count."""
    from_s, to_s = d_from.isoformat(), d_to.isoformat()
    doc_ids = set()
    valid_langs = {"ru", "kz", "mixed", "parallel", "other"}
    for r in rows:
        assert from_s <= r["date"][:10] <= to_s, f"date вне окна: {r['date']} ({r['doc_id']})"
        assert r["doc_id"] not in doc_ids, f"дубль doc_id: {r['doc_id']}"
        doc_ids.add(r["doc_id"])
        assert r["text"] and r["text"].strip(), f"пустой text: {r['doc_id']}"
        assert r["language"] in valid_langs, f"язык вне набора: {r['language']} ({r['doc_id']})"
    # Пересчёт word_count на подвыборке. Здесь
    rng = random.Random(VALIDATION_SAMPLE_SEED)
    sample = rows if len(rows) <= VALIDATION_SAMPLE_SIZE else rng.sample(rows, VALIDATION_SAMPLE_SIZE)
    for r in sample:
        assert r["word_count"] == len(r["text"].split()), f"word_count расходится: {r['doc_id']}"
    logger.info(
        "Валидация пройдена: {} строк, {} уникальных doc_id (word_count пересчитан на {} "
        "строках, seed={})",
        len(rows), len(doc_ids), len(sample), VALIDATION_SAMPLE_SEED,
    )


# Плотность S_gov
def _day_counts(dates, start_s: str, end_s: str) -> Counter:
    c: Counter = Counter()
    for d in dates:
        day = str(d)[:10]
        if start_s <= day <= end_s:
            c[day] += 1
    return c


def _density(counts: Counter, start: date, end: date) -> dict:
    days = [(start + timedelta(days=k)).isoformat() for k in range((end - start).days + 1)]
    zero = one = two_plus = 0
    for day in days:
        n = counts.get(day, 0)
        if n == 0:
            zero += 1
        elif n == 1:
            one += 1
        else:
            two_plus += 1
    return {"total_days": len(days), "days_zero": zero, "days_exactly_1": one,
            "days_2plus": two_plus, "days_covered": one + two_plus,
            "total_gov_documents": int(sum(counts.get(d, 0) for d in days))}


# Слияние + отчёт
def crawl_completeness(diag_collect: dict, diag_build: dict) -> dict:
    """Свести все обрывы обхода в один флаг и список причин."""
    reasons: list[str] = []
    if diag_collect.get("sections_skipped"):
        reasons.append(f"разделы не открылись: {', '.join(diag_collect['sections_skipped'])}")
    n_failed_pages = sum(diag_collect.get("pages_failed", {}).values())
    if n_failed_pages:
        reasons.append(f"страниц-листингов не получено: {n_failed_pages}")
    if diag_collect.get("rubric_years_missing"):
        years = ", ".join(f"{d['section']}/{d['year']}" for d in diag_collect["rubric_years_missing"])
        reasons.append(f"рубрики-годы не найдены: {years}")
    if diag_collect.get("rubric_years_empty"):
        # Рубрика-год, не давшая ни одного элемента, - это не «пустой год», а не
        # разобранный листинг, пока не доказано обратное. Без этой строки смена
        years = ", ".join(f"{d['section']}/{d['year']}" for d in diag_collect["rubric_years_empty"])
        reasons.append(
            f"рубрики-годы не дали ни одного элемента (проверьте вёрстку листинга): {years}"
        )
    if diag_collect.get("pagination_markup_missing"):
        reasons.append(
            f"полных страниц без ссылок пагинации: {len(diag_collect['pagination_markup_missing'])} "
            f"(возможен переход сайта на JS-пагинацию — обход мог стать однастраничным)"
        )
    if diag_collect.get("max_pages_truncated"):
        reasons.append(f"обход оборван --max-pages в {len(diag_collect['max_pages_truncated'])} рубрико-годах")
    n_empty = sum(diag_collect.get("listing_empty_stops", {}).values())
    if diag_build.get("fetch_failed"):
        reasons.append(f"статей не скачано: {diag_build['fetch_failed']}")
    if diag_build.get("no_body"):
        reasons.append(f"статей без тела: {diag_build['no_body']}")
    if diag_build.get("no_date"):
        reasons.append(f"статей без даты: {diag_build['no_date']}")

    # Замыкающее правило. Любая рубрика-год, помеченная _mark_incomplete, по
    incomplete = diag_collect.get("incomplete_rubric_years", [])
    if incomplete and not reasons:
        listed = ", ".join(
            f"{d['section']}/{d['year']} (стр. {d['stopped_at_page']}: {d['reason']})"
            for d in incomplete[:5]
        )
        reasons.append(f"рубрики-годы обойдены не до конца: {listed}")

    return {
        "crawl_complete": not reasons,
        "incomplete_reasons": reasons,
        "empty_listing_stops": n_empty,
        "empty_listing_note": (
            "пустой листинг — это либо конец страниц (норма), либо смена вёрстки; "
            "различить изнутри нельзя, см. WARNING в логе прогона"
        ),
        "incomplete_rubric_years": diag_collect.get("incomplete_rubric_years", []),
    }


def merge_and_report(
    rows: list[dict], diag_collect: dict, diag_build: dict,
    d_from: date, d_to: date, sections: list[str], do_merge: bool,
    raw_stats: dict | None = None, cache_stats: dict | None = None,
) -> dict:
    """Фильтры слияния, дедуп vs base, атомарная запись v2, проверка v1, отчёт."""
    assert OUT_V2 != V1_FROZEN, "Защита: v2 не должен указывать на замороженный v1"

    v1 = fa.safe_read_parquet(V1_FROZEN)
    if v1 is None:
        raise FileNotFoundError(f"Не найден замороженный v1: {V1_FROZEN}")
    v1_hash_before = file_sha256(V1_FROZEN)

    # --- фильтры слияния: minlen + keyword (логируем дропы) ---
    n_in_window = len(rows)
    after_minlen = [r for r in rows if r["passes_minlen"]]
    dropped_minlen = n_in_window - len(after_minlen)
    kept = [r for r in after_minlen if r["passes_keyword"]]
    dropped_keyword = len(after_minlen) - len(kept)
    logger.info("Фильтры слияния: in-window {} → −minlen {} → −no-keyword {} → кандидатов {}",
                n_in_window, dropped_minlen, dropped_keyword, len(kept))

    # --- база слияния: прежний v2, иначе v1 ---
    base_path = OUT_V2 if OUT_V2.exists() else V1_FROZEN
    base = fa.safe_read_parquet(base_path)
    if base is None:
        raise FileNotFoundError(f"Не читается база слияния: {base_path}")
    logger.info("База слияния: {} ({} строк)", base_path.name, len(base))

    base_source_ids = set(base["source_id"].astype(str))
    base_hashes = {text_hash(str(t)) for t in base["text"].fillna("")}
    base_doc_ids = set(base["doc_id"].astype(str))

    # --- дедуп новых vs base И внутри батча (по source_id или хэшу текста) ---
    seen_ids: set[str] = set()
    seen_hash: set[str] = set()
    final_new: list[dict] = []
    dup_source_id = dup_text_hash = 0
    for r in kept:
        sid, h = r["source_id"], r["_hash"]
        if sid in base_source_ids or sid in seen_ids or r["doc_id"] in base_doc_ids:
            dup_source_id += 1
            continue
        if h in base_hashes or h in seen_hash:
            dup_text_hash += 1
            continue
        seen_ids.add(sid)
        seen_hash.add(h)
        final_new.append(r)
    logger.info("Дедуп vs base+батч: −source_id {}, −text_hash {}, к добавлению {}",
                dup_source_id, dup_text_hash, len(final_new))

    validate_rows(final_new, d_from, d_to)

    new_df = pd.DataFrame(
        [{k: r[k] for k in SCHEMA_COLUMNS} for r in final_new],
        columns=SCHEMA_COLUMNS,
    )
    # Пустой добор -> у new_df все колонки object; pd.concat поднял бы base до object и
    # исказил бы схему v2 (large_string->string). Поэтому пустой добор = base как есть;
    merged_candidate = base.copy() if new_df.empty else pd.concat([base, new_df], ignore_index=True)

    # Контроль v1 - до записи v2: раньше v2 заменялся,
    # а проверка падала уже после, оставляя на диске слияние, которому нельзя верить.
    v1_gov_dates = list(v1[v1["actor_type"] == ACTOR]["date"])

    # Контроль целостности v1 (на замороженном окне статьи)
    # Эталон «58 покрытых / 56 пустых gov-дней» верен только на окне, по которому
    # построен корпус v1 (01.02-25.05.2026). Аналитическое окно расширено
    p_start, p_end = cfg.V1_PAPER_WINDOW
    p_start_s, p_end_s = cfg.V1_PAPER_WINDOW_DAYS
    exp_covered, exp_empty = cfg.V1_PAPER_GOV_BASELINE
    before_paper = _density(_day_counts(v1_gov_dates, p_start_s, p_end_s), p_start, p_end)
    if not (before_paper["days_covered"] == exp_covered
            and before_paper["days_zero"] == exp_empty):
        raise RuntimeError(
            f"Baseline v1 не воспроизводит {exp_covered}/{exp_empty} на окне статьи "
            f"{p_start_s}…{p_end_s} (получено covered={before_paper['days_covered']}, "
            f"empty={before_paper['days_zero']}). Останов — разобраться."
        )
    logger.success(
        "Baseline v1 воспроизведён на окне статьи {}…{}: {} covered / {} empty ✓",
        p_start_s, p_end_s, exp_covered, exp_empty,
    )

    merged_df = None
    v1_hash_after = v1_hash_before
    if do_merge:
        atomic_write_v2(merged_candidate)
        merged_df = pio.read_parquet(OUT_V2)   # перечитываем ровно как записано (схема v1)
        v1_hash_after = file_sha256(V1_FROZEN)
        logger.success("Слияние записано: {} = {} (база) + {} (новые) → {}",
                       len(merged_df), len(base), len(new_df), OUT_V2.name)
        if v1_hash_after != v1_hash_before:
            raise RuntimeError("ЦЕЛОСТНОСТЬ v1 НАРУШЕНА! sha256 изменился: прерываю.")
        if not pio.read_schema(OUT_V2).remove_metadata().equals(
                pio.read_schema(V1_FROZEN).remove_metadata()):
            raise RuntimeError("Схема v2 (arrow) отличается от v1: прерываю.")
        logger.success("v1 неизменен (sha256 совпал) и схема v2 ≡ v1 ✓ ({}…)", v1_hash_before[:16])
    else:
        logger.info("--merge не задан: v2 не пишу (проекция «после» считается от base+добор)")

    # S_gov density: аналитическое окно (фикс) + расширенное [from; to]
    # before = v1 (government); after = финальный v2 government (или base+добор, если без merge)
    a_start = cfg.ANALYSIS_START.date()
    a_end = cfg.ANALYSIS_END.date()
    a_start_s, a_end_s = a_start.isoformat(), a_end.isoformat()

    if merged_df is not None:
        after_gov_dates = list(merged_df[merged_df["actor_type"] == ACTOR]["date"])
    else:
        # Проекция без записи: «после» = government базы слияния (v2, если уже есть, иначе v1)
        # + новые. Не от v1 напрямую - иначе уже добранные в v2 строки не были бы учтены.
        base_gov_dates = list(base[base["actor_type"] == ACTOR]["date"])
        after_gov_dates = base_gov_dates + [r["date"] for r in final_new]
    added_dates = [r["date"] for r in final_new]


    # Плотность S_gov - на текущем аналитическом окне
    logger.info("Плотность S_gov считается на аналитическом окне {} … {} ({} сут.)",
                a_start_s, a_end_s, (a_end - a_start).days + 1)
    # Четыре величины, попарно: до/после x аналитическое окно / расширенное окно.
    before_analysis = _density(_day_counts(v1_gov_dates, a_start_s, a_end_s), a_start, a_end)
    after_analysis = _density(_day_counts(after_gov_dates, a_start_s, a_end_s), a_start, a_end)
    before_ext = _density(_day_counts(v1_gov_dates, d_from.isoformat(), d_to.isoformat()), d_from, d_to)
    after_ext = _density(_day_counts(after_gov_dates, d_from.isoformat(), d_to.isoformat()), d_from, d_to)

    added_per_day = dict(sorted(_day_counts(added_dates, d_from.isoformat(), d_to.isoformat()).items()))
    added_per_month = dict(sorted(Counter(d[:7] for d in added_dates).items()))
    distinct_days = sorted({d[:10] for d in added_dates})
    by_detected_lang = Counter(r["language"] for r in final_new)
    by_section = Counter(json.loads(r["raw_metadata"])["section"] for r in final_new)

    report = {
        "generated_for": "S_gov(t) densification via National Bank of KZ web archive (HTML sections)",
        "run": {
            "from": d_from.isoformat(), "to": d_to.isoformat(),
            "sections_harvested": sections,
            "sections_excluded": EXCLUDED_SECTIONS,
            "merged": do_merge,
            "http_requests": None,  # заполним в run()
        },
        "analysis_window": {"start": a_start_s, "end": a_end_s, "total_days": before_analysis["total_days"]},
        # Замороженное окно корпуса v1 - на нём и только на нём считается
        # baseline-контроль целостности v1 (см. Контроль целостности выше).
        "v1_paper_window": {
            "start": p_start_s, "end": p_end_s,
            "total_days": before_paper["total_days"],
            "baseline_expected": {"days_covered": exp_covered, "days_zero": exp_empty},
            "baseline_actual": {"days_covered": before_paper["days_covered"],
                                "days_zero": before_paper["days_zero"]},
            "note": ("Окно, на котором построен замороженный корпус v1. НЕ следует за "
                     "ANALYSIS_START/END (расширено 2026-09-07): контроль целостности v1 "
                     "обязан считаться на исходном окне, иначе он падает на исправных данных."),
        },
        "extended_window": {"start": d_from.isoformat(), "end": d_to.isoformat(),
                            "total_days": before_ext["total_days"]},
        # Полнота обхода - читать перед плотностью S_gov.
        # Аралаудың толықтығы - S_gov тығыздығынан бұрын оқу керек.
        "crawl_completeness": crawl_completeness(diag_collect, diag_build),
        "listing_diagnostics": {
            "pages_fetched": diag_collect["pages_fetched"],
            "items_found": diag_collect["items_found"],
            "items_in_window_by_listing_date": diag_collect["items_in_window"],
            "pages_failed": diag_collect.get("pages_failed", {}),
            "listing_empty_stops": diag_collect.get("listing_empty_stops", {}),
            "sections_skipped": diag_collect.get("sections_skipped", []),
            "rubric_years_missing": diag_collect.get("rubric_years_missing", []),
            "rubric_years_empty": diag_collect.get("rubric_years_empty", []),
            "pagination_markup_missing": diag_collect.get("pagination_markup_missing", []),
            "max_pages_truncated": diag_collect.get("max_pages_truncated", []),
        },
        "article_cache": cache_stats or {},
        "raw_layer": raw_stats or {},
        "pipeline_counts": {
            "articles_fetched": diag_build["fetched"],
            "articles_fetch_failed": diag_build.get("fetch_failed", 0),
            "articles_failed_list": diag_build.get("failed_articles", []),
            "articles_no_body": diag_build["no_body"],
            "articles_no_date": diag_build.get("no_date", 0),
            "articles_timestamp_fallback": diag_build["no_timestamp_fallback"],
            "out_of_window_utc": diag_build["out_of_window_utc"],
            "in_window_rows": diag_build["in_window"],
            "dropped_by_minlen": dropped_minlen,
            "dropped_no_keyword": dropped_keyword,
            "candidates_after_filters": len(kept),
            "duplicates_removed": {"by_source_id": dup_source_id, "by_text_hash": dup_text_hash},
            "new_government_rows_added": len(final_new),
        },
        "added_by_section": dict(by_section),
        "added_by_detected_language": dict(by_detected_lang),
        "added_per_month": added_per_month,
        "added_per_day": added_per_day,
        "added_distinct_release_days": distinct_days,
        "added_distinct_release_day_count": len(distinct_days),
        "s_gov_density": {
            "analysis_window": {"before": before_analysis, "after": after_analysis},
            "extended_window": {"before": before_ext, "after": after_ext},
        },
        "s_gov_density_delta": {
            "analysis_window_empty_days_closed":
                before_analysis["days_zero"] - after_analysis["days_zero"],
            "extended_window_empty_days_closed":
                before_ext["days_zero"] - after_ext["days_zero"],
            "documents_added_in_extended_window": int(sum(added_per_day.values())),
        },
        "v1_integrity": {
            "path": str(V1_FROZEN.relative_to(PROJECT_ROOT)),
            "sha256_before": v1_hash_before,
            "sha256_after": v1_hash_after,
            "unchanged": v1_hash_before == v1_hash_after,
        },
        "outputs": {
            "raw_web_parquet": str(OUT_RAW.relative_to(PROJECT_ROOT)),
            "merged_corpus_v2_parquet": str(OUT_V2.relative_to(PROJECT_ROOT)),
            "frozen_v1_untouched": str(V1_FROZEN.relative_to(PROJECT_ROOT)),
        },
    }
    return report


# Печать образцов (self-verification)
def print_samples(rows: list[dict], n: int = 3) -> None:
    line = "=" * 72
    print(f"\n{line}\nОБРАЗЦЫ РАЗБОРА (self-verification) — первые {n}\n{line}")
    for r in rows[:n]:
        meta = json.loads(r["raw_metadata"])
        print(f"\n  doc_id      : {r['doc_id']}   source_id={r['source_id']}   section={meta['section']}")
        print(f"  title       : {meta['title']}")
        print(f"  local time  : {meta['published_time_local']}  (Asia/Almaty, UTC+5)")
        print(f"  UTC date    : {r['date']}")
        print(f"  language    : {r['language']}   codeswitched={r['is_codeswitched']}   "
              f"chars={r['char_length']} words={r['word_count']}")
        print(f"  kw_ru       : {r['matched_keywords_ru']}")
        print(f"  kw_kz       : {r['matched_keywords_kz']}")
        print(f"  pdf_url     : {meta['pdf_url']}")
        print(f"  kz_url      : {meta['kz_url']}")
        print(f"  text[:300]  : {r['text'][:300]}")
    print(f"\n{line}")


def print_report_summary(rep: dict) -> None:
    line = "=" * 72
    print(f"\n{line}\nДОБОР GOVERNMENT (Нацбанк РК — веб-архив) — ИТОГ\n{line}")
    print(f"  Разделы: {rep['run']['sections_harvested']}  | merge={rep['run']['merged']}")
    print(f"  Окно прогона: {rep['run']['from']} … {rep['run']['to']}")
    pc = rep["pipeline_counts"]
    print(f"  Воронка: статей скачано {pc['articles_fetched']} → в окне(UTC) {pc['in_window_rows']} "
          f"→ −minlen {pc['dropped_by_minlen']} → −no-keyword {pc['dropped_no_keyword']} "
          f"→ −дубли(sid {pc['duplicates_removed']['by_source_id']}, txt {pc['duplicates_removed']['by_text_hash']}) "
          f"→ ДОБАВЛЕНО {pc['new_government_rows_added']}")

    # Полнота обхода - печатается до плотности, потому что решает, как её читать.
    # Аралаудың толықтығы тығыздықтан бұрын басылады.
    cc = rep.get("crawl_completeness", {})
    complete = cc.get("crawl_complete")
    if complete is True:
        print("  Полнота обхода: ПОЛНЫЙ, обрывов не зафиксировано.")
    elif complete is None:
        print("  Полнота обхода: НЕ ПРОВЕРЯЛАСЬ (--report-only, сеть не использовалась).")
    else:
        print("  ⚠ Полнота обхода: НЕПОЛНЫЙ ОБХОД. Пустые дни в S_gov ниже НЕЛЬЗЯ читать")
        print("    как отсутствие публикаций: часть окна просто не собрана:")
        for r in cc.get("incomplete_reasons", []):
            print(f"      • {r}")
    if cc.get("empty_listing_stops"):
        print(f"    (пустых листингов, оборвавших пагинацию: {cc['empty_listing_stops']} — "
              f"конец страниц или смена вёрстки, см. лог)")
    ac = rep.get("article_cache") or {}
    if ac.get("rejected_refetched"):
        print(f"    (кэш статей: отклонено и перекачано {ac['rejected_refetched']}, "
              f"принято из кэша {ac.get('hits_validated', 0)})")
    rl = rep.get("raw_layer") or {}
    if rl.get("total_rows") is not None:
        print(f"  Сырой слой: {rl.get('total_rows')} строк "
              f"(было {rl.get('existing_rows', 0)}, перенесено {rl.get('carried_over', 0)}, "
              f"новых {rl.get('added', 0)}, обновлено {rl.get('updated', 0)})")
    print(f"  По разделам: {rep['added_by_section']}   по языку: {rep['added_by_detected_language']}")
    print(f"  Добор по месяцам: {rep['added_per_month']}")
    print(f"  Уникальных дней-релизов добрано: {rep['added_distinct_release_day_count']}")
    aw = rep["s_gov_density"]["analysis_window"]
    print(f"\n  S_gov в АНАЛИТ. окне ({rep['analysis_window']['start']}…{rep['analysis_window']['end']}, "
          f"{aw['before']['total_days']} дн):")
    print(f"    ДО:    покрыто {aw['before']['days_covered']:>3} | пусто {aw['before']['days_zero']:>3}  "
          f"(док {aw['before']['total_gov_documents']})")
    print(f"    ПОСЛЕ: покрыто {aw['after']['days_covered']:>3} | пусто {aw['after']['days_zero']:>3}  "
          f"(док {aw['after']['total_gov_documents']})")
    ew = rep["s_gov_density"]["extended_window"]
    print(f"  S_gov в РАСШИР. окне ({rep['extended_window']['start']}…{rep['extended_window']['end']}, "
          f"{ew['before']['total_days']} дн):")
    print(f"    ДО:    покрыто {ew['before']['days_covered']:>3} | пусто {ew['before']['days_zero']:>3}")
    print(f"    ПОСЛЕ: покрыто {ew['after']['days_covered']:>3} | пусто {ew['after']['days_zero']:>3}  "
          f"(закрыто пустых: {rep['s_gov_density_delta']['extended_window_empty_days_closed']})")
    vi = rep["v1_integrity"]
    print(f"\n  v1 целостность: unchanged={vi['unchanged']}  sha256={vi['sha256_before'][:16]}…")
    print(line)


# main
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Парсер веб-архива Нацбанка РК (S_gov добор).")
    # По умолчанию - начало текущего аналитического окна, а не вшитая дата:
    p.add_argument("--from", dest="d_from", default=cfg.ANALYSIS_START.strftime("%Y-%m-%d"),
                   help="начало окна YYYY-MM-DD (по умолчанию ANALYSIS_START)")
    p.add_argument("--to", dest="d_to", default=datetime.now().strftime("%Y-%m-%d"),
                   help="конец окна YYYY-MM-DD (по умолчанию сегодня)")
    p.add_argument("--sections", default="all",
                   help="'all' или список slug через запятую (informacionnye-soobshcheniya,press-relizy)")
    p.add_argument("--dry-run", action="store_true", help="парсить и показать образцы, без записи на диск")
    p.add_argument("--max-pages", type=int, default=None, help="лимит страниц-листингов на рубрику")
    p.add_argument("--merge", action="store_true", help="слить в all_documents_v2.parquet")
    p.add_argument("--report-only", action="store_true",
                   help="только пересчитать отчёт из существующих parquet (без сети)")
    return p.parse_args(argv)


def resolve_sections(arg: str) -> list[str]:
    if arg.strip().lower() == "all":
        return list(ARTICLE_SECTIONS.keys())
    out: list[str] = []
    for s in arg.split(","):
        s = s.strip()
        if not s:
            continue
        if s in ARTICLE_SECTIONS:
            out.append(s)
        elif s in EXCLUDED_SECTIONS:
            logger.warning("Раздел '{}' исключён: {}, пропускаю", s, EXCLUDED_SECTIONS[s])
        else:
            logger.warning("Неизвестный раздел '{}': пропускаю", s)
    return out


def run(args: argparse.Namespace) -> dict:
    RAW_NEWS_DIR.mkdir(parents=True, exist_ok=True)
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)

    d_from = datetime.strptime(args.d_from, "%Y-%m-%d").date()
    d_to = datetime.strptime(args.d_to, "%Y-%m-%d").date()
    if d_from > d_to:
        raise SystemExit(f"--from {d_from} позже --to {d_to}")
    sections = resolve_sections(args.sections)
    if not sections:
        raise SystemExit("Нет валидных разделов для обхода.")
    logger.info("Окно: {} … {} | разделы: {} | max_pages={} | dry_run={} | merge={}",
                d_from, d_to, sections, args.max_pages, args.dry_run, args.merge)

    if args.report_only:
        return report_only(d_from, d_to, sections)

    ru_keywords, kz_keywords = fa.load_keywords()
    rx_ru = fa.build_matcher(ru_keywords)
    rx_kz = fa.build_matcher(kz_keywords)

    fetcher = Fetcher()
    candidates, diag_collect = collect_candidates(fetcher, sections, d_from, d_to, args.max_pages)
    logger.info("Кандидатов (по дате листинга, с запасом ±1д): {}", len(candidates))

    rows, diag_build = build_rows(fetcher, candidates, d_from, d_to, rx_ru, rx_kz)
    logger.info("Строк в точном окне UTC [{}; {}]: {}", d_from, d_to, len(rows))

    # Валидация всех in-window строк (не только добавляемых).
    validate_rows(rows, d_from, d_to)

    if args.dry_run:
        print_samples(rows, n=3)
        logger.info("DRY-RUN: на диск ничего не пишу (кроме кэша HTML). HTTP-запросов: {}", fetcher.n_requests)
        return {"dry_run": True, "rows": len(rows), "http_requests": fetcher.n_requests}

    # --- сырой слой: строки этого прогона сливаются с прежними ---
    raw_cols = SCHEMA_COLUMNS + ["passes_minlen", "passes_keyword"]
    raw_df = pd.DataFrame([{k: r[k] for k in raw_cols} for r in rows], columns=raw_cols)
    raw_stats = merge_raw_layer(raw_df, OUT_RAW)

    cache_stats = {
        "hits_validated": fetcher.cache_hits,
        "rejected_refetched": fetcher.cache_rejected,
        "written": fetcher.cache_written,
        "min_html_bytes": MIN_CACHED_HTML_BYTES,
        "min_body_chars": MIN_CACHED_BODY_CHARS,
    }
    report = merge_and_report(
        rows, diag_collect, diag_build, d_from, d_to, sections, args.merge,
        raw_stats=raw_stats, cache_stats=cache_stats,
    )
    report["run"]["http_requests"] = fetcher.n_requests
    atomic_write_text(json.dumps(report, ensure_ascii=False, indent=2), OUT_REPORT)
    logger.success("Отчёт → {}", OUT_REPORT.name)
    return report


def report_only(d_from: date, d_to: date, sections: list[str]) -> dict:
    """Пересчёт отчёта из существующих parquet (raw + v2/v1), без сети."""
    raw = fa.safe_read_parquet(OUT_RAW)
    if raw is None:
        raise FileNotFoundError(f"Нет сырого слоя {OUT_RAW} — сначала обычный прогон.")
    from_s, to_s = d_from.isoformat(), d_to.isoformat()
    rows, outside = [], 0
    for rec in raw.to_dict("records"):
        day = str(rec.get("date", ""))[:10]
        if not (from_s <= day <= to_s):
            outside += 1
            continue
        rec["_hash"] = text_hash(str(rec["text"]))
        if "passes_minlen" not in rec:
            rec["passes_minlen"] = len(str(rec["text"]).strip()) >= fa.MIN_CHARS
        if "passes_keyword" not in rec:
            rec["passes_keyword"] = bool(len(rec.get("matched_keywords_ru", []))
                                         or len(rec.get("matched_keywords_kz", [])))
        rows.append(rec)
    logger.info(
        "--report-only: в сыром слое {} строк, в окне [{}; {}], {} (вне окна {}, "
        "они остаются в файле и не теряются). / Шикі қабатта {} жол, терезеде {}.",
        len(raw), from_s, to_s, len(rows), outside, len(raw), len(rows),
    )
    diag = {"pages_fetched": {}, "items_found": {}, "items_in_window": {},
            "pages_failed": {}, "listing_empty_stops": {}, "sections_skipped": [],
            "rubric_years_missing": [], "incomplete_rubric_years": [],
            "rubric_years_empty": [], "pagination_markup_missing": [],
            "max_pages_truncated": []}
    dbuild = {"fetched": len(rows), "fetch_failed": 0, "failed_articles": [],
              "no_body": 0, "no_date": 0, "no_timestamp_fallback": 0,
              "out_of_window_utc": 0, "in_window": len(rows)}
    rep = merge_and_report(
        rows, diag, dbuild, d_from, d_to, sections, do_merge=False,
        raw_stats={"existing_rows": int(len(raw)), "rows_in_window": len(rows),
                   "rows_outside_window_kept": outside},
    )
    # Полнота обхода из пересчёта не доказывается: сеть не трогали.
    # Аралаудың толықтығы бұл жерде дәлелденбейді - желі қолданылмады.
    rep["crawl_completeness"] = {
        "crawl_complete": None,
        "incomplete_reasons": ["--report-only: обход не выполнялся, полнота не проверялась"],
        "empty_listing_stops": 0,
        "incomplete_rubric_years": [],
    }
    rep["run"]["http_requests"] = 0
    atomic_write_text(json.dumps(rep, ensure_ascii=False, indent=2), OUT_REPORT)
    return rep


if __name__ == "__main__":
    setup_logging()
    _args = parse_args()
    _rep = run(_args)
    if not _rep.get("dry_run"):
        print_report_summary(_rep)
