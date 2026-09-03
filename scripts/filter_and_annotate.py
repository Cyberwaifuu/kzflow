from __future__ import annotations

import hashlib
import json
import re
import sys
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from loguru import logger
from tqdm import tqdm
from lingua import Language, LanguageDetectorBuilder

# Конфиг проекта (окна сбора/анализа) лежит рядом в scripts/; добавляем его в
# sys.path, чтобы import работал независимо от cwd (как в parse_telegram.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402

# Пути проекта / Жоба жолдары
# Модуль лежит в scripts/, корень проекта - на уровень выше (не зависим от cwd).
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_TG_DIR: Path = DATA_DIR / "raw" / "telegram"
FILTERED_DIR: Path = DATA_DIR / "filtered"
LOGS_DIR: Path = PROJECT_ROOT / "logs"
KEYWORDS_PATH: Path = DATA_DIR / "keywords_economic_discourse.json"

OUT_PARQUET: Path = FILTERED_DIR / "all_documents.parquet"               # суженный (рабочий)
OUT_PARQUET_FULL: Path = FILTERED_DIR / "all_documents_full_window.parquet"  # полное окно (контекст)
OUT_REPORT: Path = FILTERED_DIR / "filter_report.json"

# Константы фильтрации
MIN_CHARS: int = 10        # документы короче - отсеять / қысқа құжаттарды алып тастау
MAX_CHARS: int = 5000      # длиннее - обрезать (лимит токенов mBERT) / шектен қию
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

# Казахско-специфичные кириллические буквы (для эвристики code-switching).
# Қазақша ерекше әріптер - code-switching эвристикасы үшін.
KAZAKH_SPECIFIC: frozenset[str] = frozenset("әғқңөұүіһ")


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


def collapse_keyword_families(counts: Counter, all_keys: list[str]) -> Counter:
    roots = {k for k in all_keys if " " not in k and len(k) >= 4}
    cache: dict[str, str] = {}

    def root_of(key: str) -> str:
        best, best_len = key, len(key)
        for r in roots:
            if r != key and len(r) < best_len and key.startswith(r):
                best, best_len = r, len(r)
        return best

    families: Counter = Counter()
    for key, cnt in counts.items():
        if key not in cache:
            cache[key] = root_of(key)
        families[cache[key]] += cnt
    return families


# 2. Детекция языка и code-switching
# Детектор строим только для русского и казахского (закрытый набор языков),
# вместо fasttext-langdetect.
_DETECTOR = (
    LanguageDetectorBuilder.from_languages(Language.RUSSIAN, Language.KAZAKH).build()
)


def _cyrillic_share(letters: list[str]) -> float:
    if not letters:
        return 0.0
    cyr = sum(1 for c in letters if "Ѐ" <= c <= "ӿ")
    return cyr / len(letters)


def detect_language(text: str) -> tuple[str, bool]:
    """Возвращает (language, is_codeswitched)."""
    if not text or not text.strip():
        return "other", False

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
    # «заметная доля» казахских букв (эвристика: доля > 0.5% и длина > 50).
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


def safe_read_parquet(path: Path) -> pd.DataFrame | None:
    """Чтение с защитой от повреждённых файлов / бүлінген файлдан қорғаныс."""
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001 - намеренно широкий перехват
        logger.warning("Повреждён/нечитаем, пропускаю {}: {}", path.name, exc)
        return None


def build_parent_index(
    files: list[Path], econ_matcher_ru: re.Pattern, econ_matcher_kz: re.Pattern
) -> tuple[dict[tuple[str, int], bool], int]:
    """Индекс родительских постов: (channel, post_id) -> проходит ли пост keyword-фильтр."""
    index: dict[tuple[str, int], bool] = {}
    n_news_rows = 0
    for path in files:
        kind = classify_file(path.name)
        if kind not in ("posts", "news_posts"):
            continue
        df = safe_read_parquet(path)
        if df is None or df.empty:
            continue
        if kind == "news_posts":
            n_news_rows += len(df)
        for ch, pid, txt in zip(df["channel"], df["id"], df["text"].fillna("")):
            t = str(txt)
            is_econ = bool(econ_matcher_ru.search(t) or econ_matcher_kz.search(t))
            index[(str(ch), int(pid))] = is_econ
    return index, n_news_rows


# 4. Основной конвейер
def normalize_for_hash(text: str) -> str:
    """lower-case + удаление пунктуации + схлопывание пробелов (для near-dup)."""
    t = text.lower()
    t = re.sub(r"[^\w\s]", "", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def run() -> dict:
    FILTERED_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.add(LOGS_DIR / "filter_and_annotate.log", rotation="5 MB", encoding="utf-8")

    ru_keywords, kz_keywords = load_keywords()
    rx_ru = build_matcher(ru_keywords)
    rx_kz = build_matcher(kz_keywords)
    logger.info("Словарь: {} ru-ключей, {} kz-ключей", len(ru_keywords), len(kz_keywords))

    files = sorted(RAW_TG_DIR.glob("*.parquet"))
    logger.info("Найдено {} parquet-файлов в {}", len(files), RAW_TG_DIR)

    # Индекс родителей строим из постов + news-постов.
    logger.info("Строю индекс родительских постов (posts + news_posts)…")
    parent_econ, news_reference = build_parent_index(files, rx_ru, rx_kz)
    logger.info("В индексе {} постов-родителей; news_source-постов прочитано {} (справочник, не контент)",
                len(parent_econ), news_reference)

    # --- Счётчики отчёта / Есеп санауыштары ---
    total_raw = 0            # контент-кандидаты (posts + comments), без news_posts
    after_minlen = 0
    after_keyword = 0
    # Диагностика: сколько комментариев встретилось без найденного родителя
    # (структурное свойство данных, до дедупа). Само удержание сирот считается
    orphan_comments_encountered = 0

    candidates: list[dict] = []  # пережившие keyword-фильтр (до дедупа)

    content_files = [f for f in files if classify_file(f.name) in ("posts", "comments")]
    for path in tqdm(content_files, desc="Чтение и фильтрация", unit="file"):
        kind = classify_file(path.name)
        df = safe_read_parquet(path)
        if df is None or df.empty:
            continue

        for row in df.itertuples(index=False):
            raw_text = str(getattr(row, "text", "") or "")
            total_raw += 1

            # (5) минимальная длина
            if len(raw_text.strip()) < MIN_CHARS:
                continue
            after_minlen += 1

            # (6) максимальная длина - обрезаем перед матчингом и сохранением
            text = raw_text[:MAX_CHARS]

            channel = str(getattr(row, "channel", "") or "")
            src_id = str(getattr(row, "id", ""))
            self_ru = matched_keywords(text, rx_ru)
            self_kz = matched_keywords(text, rx_kz)
            self_econ = bool(self_ru or self_kz)

            # --- Раздельная логика удержания ---
            if kind == "posts":
                actor = str(getattr(row, "actor_type", "") or "")
                keep = self_econ
                kept_reason = "self" if keep else ""
            else:  # comments -> actor_type = mass
                actor = "mass"
                pid = getattr(row, "parent_post_id", None)
                parent_ok = None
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

            if not keep:
                continue
            after_keyword += 1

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
                    "text": text,
                    "matched_keywords_ru": self_ru,
                    "matched_keywords_kz": self_kz,
                    "raw_metadata": json.dumps(meta, ensure_ascii=False),
                }
            )

    # --- (7) Дедупликация / Дедупликация ---
    logger.info("Дедупликация {} кандидатов…", len(candidates))
    seen_pair: set[tuple[str, str]] = set()
    seen_hash: set[str] = set()
    deduped: list[dict] = []
    dup_pair = dup_hash = 0
    for doc in candidates:
        pair = (doc["source"], doc["source_id"])
        if pair in seen_pair:
            dup_pair += 1
            continue
        seen_pair.add(pair)
        h = hashlib.sha1(normalize_for_hash(doc["text"]).encode("utf-8")).hexdigest()
        if h in seen_hash:
            dup_hash += 1
            continue
        seen_hash.add(h)
        deduped.append(doc)
    logger.info("Удалено дублей: {} по (source,id), {} по хэшу текста", dup_pair, dup_hash)

    # --- Аннотация языка + финальные поля (на выживших) / Тілді аннотациялау ---
    logger.info("Детекция языка для {} документов…", len(deduped))
    for doc in tqdm(deduped, desc="Детекция языка", unit="doc"):
        lang, codeswitched = detect_language(doc["text"])
        doc["doc_id"] = str(uuid.uuid4())
        doc["language"] = lang
        doc["is_codeswitched"] = codeswitched
        doc["char_length"] = len(doc["text"])
        doc["word_count"] = len(doc["text"].split())

    # --- Сборка DataFrame в порядке унифицированной схемы ---
    columns = [
        "doc_id", "source", "source_id", "channel_or_portal", "actor_type",
        "date", "text", "language", "is_codeswitched",
        "matched_keywords_ru", "matched_keywords_kz",
        "char_length", "word_count", "raw_metadata",
    ]
    full_df = pd.DataFrame(deduped, columns=columns)

    # --- Полное окно сбора: сохраняем целиком (контекст дек-янв на всякий случай) ---
    # Сырьё (data/raw/) не трогаем; этот файл - полный пройденный фильтр корпус.
    full_df.to_parquet(OUT_PARQUET_FULL, index=False)
    logger.success("Полное окно сбора: {} документов → {}", len(full_df), OUT_PARQUET_FULL)

    a_start = cfg.ANALYSIS_START.strftime("%Y-%m-%d")
    a_end = cfg.ANALYSIS_END.strftime("%Y-%m-%d")
    day_prefix = full_df["date"].astype(str).str.slice(0, 10)
    in_window = (day_prefix >= a_start) & (day_prefix <= a_end)
    out_df = full_df[in_window].reset_index(drop=True)
    n_full = len(full_df)
    dropped_outside = n_full - len(out_df)
    out_df.to_parquet(OUT_PARQUET, index=False)
    logger.success(
        "Аналитическое окно [{} … {}]: {} из {} документов (отброшено {}) → {}",
        a_start, a_end, len(out_df), n_full, dropped_outside, OUT_PARQUET,
    )

    # 5. Отчёт / Есеп (по суженному корпусу out_df)
    by_actor = Counter(out_df["actor_type"])
    by_language = Counter(out_df["language"])
    by_source = Counter(out_df["source"])
    by_channel = Counter(out_df["channel_or_portal"])

    kw_counter: Counter = Counter()
    for ru_list, kz_list in zip(out_df["matched_keywords_ru"], out_df["matched_keywords_kz"]):
        kw_counter.update(ru_list)
        kw_counter.update(kz_list)
    # Семейства лемм: префиксный матчер дробит одну лемму на разные ключи
    # (налог/налоги/налогообложение). Для отчёта схлопываем строго-префиксные
    kw_families = collapse_keyword_families(kw_counter, ru_keywords + kz_keywords)

    by_day: Counter = Counter()
    for d in out_df["date"]:
        by_day[str(d)[:10]] += 1  # YYYY-MM-DD

    # Путь удержания комментариев - считаем на финальном корпусе из kept_reason:
    # взаимоисключающие корзины, сумма == числу комментариев (сверяется с by_source).
    comment_reasons = Counter(
        json.loads(m).get("kept_reason")
        for src, m in zip(out_df["source"], out_df["raw_metadata"])
        if src == "telegram_comment"
    )

    codeswitched_n = int(out_df["is_codeswitched"].sum())
    n_final = len(out_df)

    report = {
        "total_raw": total_raw,
        "news_reference_posts_excluded": news_reference,  # справочник тем, не контент
        "after_minlen_filter": after_minlen,
        "after_keyword_filter": after_keyword,
        "after_dedup": n_full,            # полное окно сбора, после дедупа
        "after_analysis_window": n_final,  # суженный рабочий корпус (финал)
        "dedup_removed": {"by_source_id": dup_pair, "by_text_hash": dup_hash},
        # Окна: сбор (как собирали сырьё) vs анализ (как сужен итоговый корпус).
        "analysis_window": {
            "collection": {
                "start": cfg.COLLECTION_START.strftime("%Y-%m-%d"),
                "end": cfg.COLLECTION_END.strftime("%Y-%m-%d"),
            },
            "analysis": {"start": a_start, "end": a_end},
            "full_window_documents": n_full,        # после дедупа, всё окно сбора
            "analysis_window_documents": n_final,   # суженный рабочий корпус
            "dropped_outside_analysis_window": dropped_outside,
            "full_window_parquet": OUT_PARQUET_FULL.name,
            "rationale": (
                "Сбор с декабря, но плотность массовых комментариев до февраля "
                "недостаточна для дневной агрегации H1 (Telegram API плохо отдаёт "
                "старые ветки обсуждений): ~142 документа за дек–янв против ~8000 "
                "за март–май."
            ),
        },
        # Взаимоисключающие корзины на финальном корпусе; сумма == by_source[telegram_comment].
        "comment_retention_path": {
            "kept_by_parent_only": comment_reasons.get("parent", 0),
            "kept_by_self_only": comment_reasons.get("self", 0),
            "kept_by_both": comment_reasons.get("both", 0),
            "kept_by_orphan_self": comment_reasons.get("orphan_self", 0),
            "orphan_comments_encountered_prededup": orphan_comments_encountered,
        },
        "posts_kept_by_keyword": int((out_df["source"] == "telegram_post").sum()),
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
        # Фактический охват суженного корпуса (не путать с config-окнами выше).
        "corpus_window": {
            "min_date": min(by_day) if by_day else None,
            "max_date": max(by_day) if by_day else None,
            "days_covered": len(by_day),
        },
        "by_day": dict(sorted(by_day.items())),
    }

    OUT_REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.success("Отчёт сохранён → {}", OUT_REPORT)
    return report


def _print_summary(report: dict) -> None:
    """Краткая консольная сводка / қысқа консольдік қорытынды."""
    line = "=" * 64
    print(f"\n{line}\nФИЛЬТРАЦИЯ ЗАВЕРШЕНА / СҮЗУ АЯҚТАЛДЫ\n{line}")
    print(f"  сырых контент-документов (posts+comments): {report['total_raw']}")
    print(f"  после minlen-фильтра:                      {report['after_minlen_filter']}")
    print(f"  после keyword/parent-фильтра:              {report['after_keyword_filter']}")
    print(f"  после дедупликации (полное окно):          {report['after_dedup']}")
    aw = report["analysis_window"]
    print(f"  аналитическое окно {aw['analysis']['start']} … {aw['analysis']['end']} "
          f"(ФИНАЛ):  {report['after_analysis_window']}  "
          f"(отброшено вне окна: {aw['dropped_outside_analysis_window']})")
    print(f"  по actor_type:  {report['by_actor']}")
    print(f"  по source:      {report['by_source']}")
    print(f"  по языку:       {report['by_language']}")
    cs = report["codeswitched"]
    print(f"  code-switched:  {cs['count']} ({cs['share']*100:.1f}%)")
    cr = report["comment_retention_path"]
    print(f"  комментарии: по теме родителя {cr['kept_by_parent_only']}, "
          f"по своему слову {cr['kept_by_self_only']}, по обоим {cr['kept_by_both']}, "
          f"сироты {cr['kept_by_orphan_self']}")
    print(f"  посты по ключу: {report['posts_kept_by_keyword']}")
    cw = report["corpus_window"]
    print(f"  охват корпуса: {cw['min_date']} … {cw['max_date']} ({cw['days_covered']} дней)")
    print("  топ-10 ключевых слов (семейства лемм):")
    for kw, cnt in report["top_keyword_families"][:10]:
        print(f"      {kw:<24} {cnt}")
    print(line)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # корректный вывод кириллицы в Windows-консоли
    _report = run()
    _print_summary(_report)
