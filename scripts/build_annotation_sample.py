from __future__ import annotations

import argparse
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from loguru import logger

# Конфиг проекта (аналитическое окно) лежит рядом в scripts/; добавляем его в
# sys.path, чтобы import работал независимо от cwd (как в filter_and_annotate.py).
sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as cfg  # noqa: E402
from annotation_helpers import make_session_backup  # noqa: E402
import parquet_io as pio  # noqa: E402


class AnnotationOverwriteError(RuntimeError):
    """Целевой файл содержит готовую разметку, а --force не задан."""

# Пути проекта / Жоба жолдары
SCRIPTS_DIR: Path = Path(__file__).resolve().parent
PROJECT_ROOT: Path = SCRIPTS_DIR.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
FILTERED_DIR: Path = DATA_DIR / "filtered"
ANNOTATION_DIR: Path = DATA_DIR / "annotation"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

# Значения по умолчанию. Раньше вход был жёстко
DEFAULT_IN_PARQUET: Path = FILTERED_DIR / "all_documents.parquet"
DEFAULT_OUT_PARQUET: Path = ANNOTATION_DIR / "sample_for_labeling.parquet"
DEFAULT_OUT_REPORT: Path = ANNOTATION_DIR / "sampling_report.json"

# Совместимость с прежними именами (их читают старые скрипты/ноутбуки).
IN_PARQUET: Path = DEFAULT_IN_PARQUET
OUT_PARQUET: Path = DEFAULT_OUT_PARQUET
OUT_REPORT: Path = DEFAULT_OUT_REPORT

# Параметры стратификации
# Доли по actor_type (смягчённый баланс, не сырое распределение).
# actor_type бойынша үлестер (жұмсартылған баланс).
ACTOR_SHARES: dict[str, float] = {
    "mass": 0.55,
    "blogger": 0.30,
    "government": 0.15,
}
# Целевая минимальная доля kz внутри страты actor_type (upsampling редкого kz).
# actor_type ішіндегі kz үшін мақсатты ең аз үлес.
KZ_MIN_SHARE: float = 0.25
MIXED_MAX_SHARE: float = 0.20
# Основание дня для диверсификации (round-robin по дням). "local" - календарный
DAY_BASES: tuple[str, ...] = ("local", "utc")
DEFAULT_DAY_BASIS: str = "local"
# Языки, образующие именованные страты (mixed - до MIXED_MAX_SHARE; ru/kz по квотам).
STRATUM_LANGS: tuple[str, ...] = ("mixed", "parallel", "kz", "ru")
# Приоритет языков при доборе дефицита внутри actor-группы (kz первичен - upsampling).
FALLBACK_LANG_PRIORITY: tuple[str, ...] = ("kz", "ru", "mixed", "parallel", "other")

# Критерии отбора
MIN_WORDS: int = 10
MAX_WORDS: int = 280
MAX_URLS: int = 2                 # > 2 ссылок ⇒ вероятный спам/реклама ⇒ прочь
CHANNEL_CAP_SHARE: float = 0.20   # <= 20 % всей выборки из одного канала

# URL-паттерн: реальные гиперссылки (не @-упоминания, которые в норме часты).
# URL үлгісі: нақты сілтемелер (@-аталымдар емес).
URL_RE = re.compile(r"https?://|www\.|t\.me/", re.IGNORECASE)

# Пустые поля разметки на старте (None) / Бастапқыда бос белгілеу өрістері.
LABEL_FIELDS: dict[str, object] = {
    "label_sentiment": None,        # +1 / 0 / -1
    "label_topic": None,            # currency/inflation/tariffs/fuel/taxes/pensions/wages/policy_rate/other
    "label_actor_confirmed": None,  # gov/blogger/mass (sanity-check разметчика)
    "labeled_by": None,             # имя разметчика
    "labeled_at": None,             # ISO timestamp
    "label_confidence": None,       # 1 (low) / 2 (medium) / 3 (high)
    "notes": None,                  # свободный текст
}


def count_urls(text: str) -> int:
    """Число URL-подобных токенов в тексте / Мәтіндегі URL-токендер саны."""
    return len(URL_RE.findall(text or ""))


def load_eligible(in_path: Path, *, day_basis: str = DEFAULT_DAY_BASIS) -> tuple[pd.DataFrame, dict]:
    """Читает корпус и оставляет годных кандидатов для разметки."""
    if day_basis not in DAY_BASES:
        raise ValueError(f"day_basis={day_basis!r}: допустимо {DAY_BASES}")
    df = pio.read_parquet(in_path)
    n_input = len(df)
    logger.info("Корпус прочитан: {} документов из {}", n_input, in_path)

    # Дата -> день (для диверсификации) и фильтр по аналитическому окну.
    # Күн -> диверсификация үшін; талдау терезесі бойынша сүзу.
    dt = pd.to_datetime(df["date"], utc=True, errors="coerce")
    a_start, a_end = cfg.analysis_local_day_bounds()
    local_day = dt.map(lambda t: cfg.local_day(t) if pd.notna(t) else "")
    in_window = (local_day >= a_start) & (local_day <= a_end)
    # Непарсимая дата - не «вне окна»: считаем отдельно, как в сборке
    # корпуса. Талданбаған күн терезеден тыс деп саналмайды - бөлек есептеледі.
    parsed = dt.notna()
    day = local_day if day_basis == "local" else dt.dt.date.astype("string")
    df = df.assign(day=day.astype("string"))

    n_urls = df["text"].fillna("").map(count_urls)
    non_empty = df["text"].fillna("").str.strip() != ""
    good_len = (df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)
    good_url = n_urls <= MAX_URLS

    mask = in_window & non_empty & good_len & good_url
    elig = df[mask].copy()

    diag = {
        "n_input": int(n_input),
        "dropped_unparseable_date": int((~parsed).sum()),
        "dropped_out_of_window": int((parsed & ~in_window).sum()),
        "dropped_empty_text": int((~non_empty & in_window).sum()),
        "dropped_bad_length": int((~good_len & in_window & non_empty).sum()),
        "dropped_url_spam": int((~good_url & in_window & non_empty & good_len).sum()),
        "n_eligible": int(len(elig)),
    }
    logger.info(
        "Годных кандидатов: {} (непарсимая дата −{}, вне окна −{}, пусто −{}, длина −{}, "
        "URL-спам −{})",
        diag["n_eligible"], diag["dropped_unparseable_date"], diag["dropped_out_of_window"],
        diag["dropped_empty_text"],
        diag["dropped_bad_length"], diag["dropped_url_spam"],
    )
    return elig, diag


def allocate_actor_quotas(n: int) -> dict[str, int]:
    """Квоты по actor_type методом наибольшего остатка (сумма == n)."""
    raw = {a: n * s for a, s in ACTOR_SHARES.items()}
    floors = {a: int(math.floor(v)) for a, v in raw.items()}
    remainder = n - sum(floors.values())
    # Остаток отдаём актёрам с наибольшей дробной частью.
    order = sorted(raw, key=lambda a: raw[a] - floors[a], reverse=True)
    for i in range(remainder):
        floors[order[i]] += 1
    return floors


def allocate_language_targets(quota: int, avail: dict[str, int]) -> dict[str, int]:
    """Раскладывает квоту actor_type по языкам ru/kz/mixed под доступность."""
    take: dict[str, int] = {}
    mixed_cap = math.floor(MIXED_MAX_SHARE * quota)
    take["mixed"] = min(avail.get("mixed", 0), mixed_cap)    # весь mixed, но <= потолка
    rem = quota - take["mixed"]
    kz_target = round(KZ_MIN_SHARE * quota)
    take["kz"] = min(avail.get("kz", 0), kz_target, rem)     # kz >= 25 %, если есть
    rem -= take["kz"]
    take["ru"] = min(avail.get("ru", 0), rem)                # остаток - ru
    return take


def select_by_day_roundrobin(
    pool: pd.DataFrame,
    k: int,
    channel_counts: dict[str, int],
    channel_cap: int,
    rng: random.Random,
) -> list:
    """
    Отбирает до k строк из pool с диверсификацией по дню и глобальным лимитом
    канала. Возвращает список индексов pool; channel_counts обновляется на месте.
    """
    if k <= 0 or pool.empty:
        return []

    # Очередь документов на каждый день, перемешанная детерминированно (seed).
    # Әр күнге арналған құжаттар кезегі (детерминирленген араластыру).
    per_day: dict[str, list] = {}
    for day, grp in pool.groupby("day"):
        idx = grp.index.tolist()
        rng.shuffle(idx)
        per_day[day] = idx
    day_order = sorted(per_day.keys())  # детерминированный порядок дней

    selected: list = []
    progress = True
    while len(selected) < k and progress:
        progress = False
        for day in day_order:
            if len(selected) >= k:
                break
            queue = per_day[day]
            # Берём первый годный документ дня, чей канал ещё не упёрся в лимит.
            # Лимиттен аспаған арнасы бар алғашқы жарамды құжатты аламыз.
            while queue:
                cand = queue.pop()
                ch = pool.at[cand, "channel_or_portal"]
                if channel_counts.get(ch, 0) >= channel_cap:
                    continue  # канал переполнен - пропускаем кандидата насовсем
                selected.append(cand)
                channel_counts[ch] = channel_counts.get(ch, 0) + 1
                progress = True
                break
    return selected


def build_sample(elig: pd.DataFrame, target_size: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Главный алгоритм стратификации и отбора."""
    rng = random.Random(seed)
    channel_cap = max(1, int(math.floor(CHANNEL_CAP_SHARE * target_size)))
    actor_quotas = allocate_actor_quotas(target_size)
    logger.info("Квоты по actor_type: {} (лимит канала ≤ {})", actor_quotas, channel_cap)

    channel_counts: dict[str, int] = {}     # глобальный счётчик по каналам
    chosen_idx: list = []                    # выбранные индексы elig
    strata_report: list[dict] = []           # отчёт по каждой страте
    actor_fill_report: dict[str, dict] = {}  # чем восполнен дефицит актёра

    # Доступность по (actor, language) среди годных кандидатов.
    avail = (
        elig.groupby(["actor_type", "language"]).size()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )

    # Фаза A: первичный набор именованных страт
    # Порядок: сначала редкие языки (mixed, kz) во всех актёрах - чтобы лимит
    # канала не «съел» их бюджет до того, как дойдём до обильного ru.
    lang_targets: dict[str, dict[str, int]] = {}
    for actor in ACTOR_SHARES:
        a_avail = avail.get(actor, {})
        lang_targets[actor] = allocate_language_targets(actor_quotas[actor], a_avail)

    selected_per_actor_lang: dict[tuple[str, str], int] = defaultdict(int)
    for lang in STRATUM_LANGS:  # mixed -> kz -> ru
        for actor in ACTOR_SHARES:
            target = lang_targets[actor].get(lang, 0)
            if target <= 0:
                continue
            pool = elig[(elig.actor_type == actor) & (elig.language == lang)]
            picked = select_by_day_roundrobin(pool, target, channel_counts, channel_cap, rng)
            chosen_idx.extend(picked)
            selected_per_actor_lang[(actor, lang)] = len(picked)

    # Фаза B: добор дефицита квоты actor_type (язык вторичен)
    # Приоритет - сохранить квоту по actor_type; недостающее берём из той же
    # actor-группы другим языком (kz -> ru -> mixed -> other).
    chosen_set = set(chosen_idx)
    for actor in ACTOR_SHARES:
        got = sum(v for (a, _l), v in selected_per_actor_lang.items() if a == actor)
        deficit = actor_quotas[actor] - got
        if deficit <= 0:
            continue
        filled: dict[str, int] = {}
        remaining = elig[(elig.actor_type == actor) & (~elig.index.isin(chosen_set))]
        for lang in FALLBACK_LANG_PRIORITY:
            if deficit <= 0:
                break
            pool = remaining[remaining.language == lang]
            picked = select_by_day_roundrobin(pool, deficit, channel_counts, channel_cap, rng)
            if picked:
                chosen_idx.extend(picked)
                chosen_set.update(picked)
                filled[lang] = len(picked)
                deficit -= len(picked)
        actor_fill_report[actor] = {
            "deficit_before_fill": int(actor_quotas[actor] - got),
            "filled_from": filled,
            "still_short": int(max(0, deficit)),
        }
        if deficit > 0:
            logger.warning(
                "actor '{}': недобор квоты {} док., в корпусе не хватает годных кандидатов",
                actor, deficit,
            )

    # Отчёт по страте (target vs получено + чем восполнено)
    for actor in ACTOR_SHARES:
        for lang in STRATUM_LANGS:
            target = lang_targets[actor].get(lang, 0)
            got = selected_per_actor_lang.get((actor, lang), 0)
            stratum_id = f"{actor}_{lang}"
            row = {
                "stratum_id": stratum_id,
                "actor_type": actor,
                "language": lang,
                "target": int(target),
                "selected": int(got),
                "deficit": int(max(0, target - got)),
                "available_eligible": int(avail.get(actor, {}).get(lang, 0)),
            }
            if row["deficit"] > 0:
                src = actor_fill_report.get(actor, {}).get("filled_from", {})
                row["note"] = (
                    f"страта {stratum_id}: получено {got} из target {target}, "
                    f"дефицит восполнен из actor-группы '{actor}' языками {src or '—'}"
                )
                logger.warning(row["note"])
            strata_report.append(row)

    # Сборка выходного DataFrame
    sample = elig.loc[chosen_idx].copy()
    sample["stratum_id"] = sample["actor_type"].astype(str) + "_" + sample["language"].astype(str)
    out = pd.DataFrame({
        "doc_id": sample["doc_id"].astype(str).values,
        "actor_type": sample["actor_type"].values,
        "language": sample["language"].values,
        "is_codeswitched": sample["is_codeswitched"].values,
        "date": sample["date"].astype(str).values,
        "channel_or_portal": sample["channel_or_portal"].values,
        "text": sample["text"].values,
        "char_length": sample["char_length"].astype(int).values,
        "word_count": sample["word_count"].astype(int).values,
        "stratum_id": sample["stratum_id"].values,
    })
    for col, default in LABEL_FIELDS.items():
        out[col] = default

    # Перемешиваем порядок строк (чтобы разметчик не шёл стратами подряд),
    # детерминированно по seed. Жолдар ретін seed бойынша араластырамыз.
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    meta = {
        "actor_quotas": actor_quotas,
        "channel_cap": channel_cap,
        "lang_targets": lang_targets,
        "strata": strata_report,
        "actor_deficit_fill": actor_fill_report,
        "avail_by_actor_lang": {a: {k: int(v) for k, v in d.items()} for a, d in avail.items()},
        "channel_counts": dict(channel_counts),
    }
    return out, meta


def stats_block(series: pd.Series) -> dict:
    """mean/median/min/max для числовой серии / сандық серия статистикасы."""
    return {
        "mean": round(float(series.mean()), 1),
        "median": float(series.median()),
        "min": int(series.min()),
        "max": int(series.max()),
    }


def build_report(sample: pd.DataFrame, meta: dict, diag: dict, elig: pd.DataFrame,
                 in_path: Path, target_size: int, seed: int, *, output: Path,
                 day_basis: str) -> dict:
    """Собирает sampling_report.json и печатает sanity-checks в консоль."""
    n = len(sample)
    actor_actual = sample["actor_type"].value_counts().to_dict()
    lang_actual = sample["language"].value_counts().to_dict()

    actor_target = meta["actor_quotas"]
    actor_cmp = {
        a: {
            "target": int(actor_target.get(a, 0)),
            "actual": int(actor_actual.get(a, 0)),
            "target_share": round(actor_target.get(a, 0) / n, 3) if n else 0.0,
            "actual_share": round(actor_actual.get(a, 0) / n, 3) if n else 0.0,
        }
        for a in sorted(set(actor_target) | set(actor_actual))
    }

    # mixed: всего в корпусе vs годных vs включено.
    mixed_total = int((pio.read_parquet(in_path, columns=["language"])["language"] == "mixed").sum())
    mixed_eligible = int((elig["language"] == "mixed").sum())
    mixed_included = int((sample["language"] == "mixed").sum())

    cap = meta["channel_cap"]
    ch_counts = sample["channel_or_portal"].value_counts()
    channels_at_cap = ch_counts[ch_counts >= cap].index.tolist()

    day_counts = sample["date"].map(lambda s: str(s)[:10]).value_counts()

    report = {
        "input_file": str(in_path),
        "output_file": str(output),   # настоящий --output
        "target_size": int(target_size),
        "seed": int(seed),
        # Методологические параметры - рядом с seed: без них выборку не воспроизвести.
        "mixed_max_share": MIXED_MAX_SHARE,
        "day_basis": day_basis,
        "total_selected": int(n),
        "eligibility": {
            "word_count_range": [MIN_WORDS, MAX_WORDS],
            "max_urls": MAX_URLS,
            "analysis_window": [cfg.ANALYSIS_START.isoformat(), cfg.ANALYSIS_END.isoformat()],
            **diag,
        },
        "actor_distribution": actor_cmp,
        "language_distribution": {
            "concept": "mixed=все доступные, но ≤ mixed_max_share квоты (upsampling); "
                       "kz≥25% страты; ru=остаток",
            "actual": {k: int(v) for k, v in lang_actual.items()},
        },
        "mixed_codeswitch": {
            "total_in_corpus": mixed_total,
            "eligible_after_filters": mixed_eligible,
            "included_in_sample": mixed_included,
            "excluded_by_filters": mixed_total - mixed_eligible,
            "note": "mixed взяты целиком (осознанный upsampling code-switching); "
                    f"{mixed_total - mixed_eligible} отсеяны по длине/URL-фильтру",
        },
        "strata": meta["strata"],
        "actor_deficit_fill": meta["actor_deficit_fill"],
        "channels": {
            "cap_per_channel": cap,
            "cap_share": CHANNEL_CAP_SHARE,
            "distinct_channels": int(ch_counts.size),
            "max_from_one_channel": int(ch_counts.max()) if not ch_counts.empty else 0,
            "channels_at_cap": channels_at_cap,
            "counts": {k: int(v) for k, v in ch_counts.items()},
        },
        "days": {
            "distinct_days": int(day_counts.size),
            "min_per_day": int(day_counts.min()) if not day_counts.empty else 0,
            "max_per_day": int(day_counts.max()) if not day_counts.empty else 0,
            "date_min": str(sample["date"].map(lambda s: str(s)[:10]).min()),
            "date_max": str(sample["date"].map(lambda s: str(s)[:10]).max()),
        },
        "length_words": stats_block(sample["word_count"]),
        "length_chars": stats_block(sample["char_length"]),
        "warnings": [],
    }

    # Глобальный недобор (если совокупно не дотянули до target_size).
    if n < target_size:
        w = f"совокупный недобор: {n} из {target_size} — в корпусе не хватило годных кандидатов"
        report["warnings"].append(w)
        logger.warning(w)

    # Печать sanity-checks в консоль / Консольге sanity-check басу
    logger.info("=" * 70)
    logger.info("SANITY-CHECKS / Выборка: {} документов (target {})", n, target_size)
    logger.info("--- actor_type: target → actual ---")
    for a, c in actor_cmp.items():
        logger.info("  {:<11} target {:>3} ({:>4.0%}) → actual {:>3} ({:>4.0%})",
                    a, c["target"], c["target_share"], c["actual"], c["actual_share"])
    logger.info("--- language: actual ---")
    for lng, c in sorted(lang_actual.items(), key=lambda kv: -kv[1]):
        logger.info("  {:<6} {}", lng, c)
    logger.info("--- mixed (code-switch): в корпусе {} / годных {} / включено {} ---",
                mixed_total, mixed_eligible, mixed_included)
    logger.info("--- каналы: лимит {}/канал; макс из одного = {}; на лимите: {} ---",
                cap, report["channels"]["max_from_one_channel"], channels_at_cap or "нет")
    for ch, c in ch_counts.head(10).items():
        logger.info("  {:<24} {}", ch, c)
    logger.info("--- дни: {} уникальных, {}…{}, макс/день = {} ---",
                report["days"]["distinct_days"], report["days"]["date_min"],
                report["days"]["date_max"], report["days"]["max_per_day"])
    logger.info("--- длина (слова): mean {} median {} min {} max {} ---",
                report["length_words"]["mean"], report["length_words"]["median"],
                report["length_words"]["min"], report["length_words"]["max"])
    logger.info("--- страты (target/selected/deficit) ---")
    for s in meta["strata"]:
        flag = "  ⚠ НЕДОБОР" if s["deficit"] > 0 else ""
        logger.info("  {:<16} {:>3}/{:>3} (avail {:>4}){}",
                    s["stratum_id"], s["target"], s["selected"], s["available_eligible"], flag)
    logger.info("=" * 70)
    return report


def derive_report_path(output: Path) -> Path:
    """Путь отчёта рядом с выборкой. Историческое имя сохраняем для пути по умолчанию."""
    if output.resolve() == DEFAULT_OUT_PARQUET.resolve():
        return DEFAULT_OUT_REPORT
    return output.with_name(f"{output.stem}_sampling_report.json")


def check_output_safe(output: Path, *, force: bool) -> None:
    """Отказаться писать поверх файла, в котором есть готовая разметка."""
    if not output.exists():
        return

    try:
        existing = pio.read_parquet(output)
    except Exception as exc:  # noqa: BLE001
        raise AnnotationOverwriteError(
            f"{output} существует, но не читается ({type(exc).__name__}: {exc}). "
            f"Пока не доказано, что разметки в нём нет, перезаписывать нельзя. "
            f"Разберите файл вручную или укажите другой --output."
        ) from exc

    if "label_sentiment" not in existing.columns:
        raise AnnotationOverwriteError(
            f"{output} существует, но в нём нет колонки label_sentiment — это не "
            f"файл разметки нашего формата. Перезапись отменена: укажите другой "
            f"--output или удалите файл осознанно."
        )

    n_labeled = int(existing["label_sentiment"].notna().sum())
    if n_labeled == 0:
        logger.warning(
            "{} существует, но разметки в нём нет (0 из {} строк): перезаписываю. "
            "/ Файл бар, бірақ белгілеу жоқ: қайта жазылады.",
            output, len(existing),
        )
        return

    if not force:
        raise AnnotationOverwriteError(
            f"{output} содержит ГОТОВУЮ РАЗМЕТКУ: {n_labeled} из {len(existing)} "
            f"строк с непустым label_sentiment. Каждая строка, которую пишет этот "
            f"скрипт, обнуляет поля разметки, поэтому запись ОТМЕНЕНА и файл не "
            f"тронут.\n"
            f"    Пишите в другой путь: --output <новый файл>\n"
            f"    Либо подтвердите потерю разметки флагом --force (перед записью "
            f"будет сделана резервная копия в data/annotation/backups/).\n"
            f"    / Файлда {n_labeled} дайын белгі бар — жазу тоқтатылды."
        )

    logger.warning(
        "--force: перезаписываю {} с {} готовыми метками. Резервная копия будет "
        "сделана перед записью. / --force: {} дайын белгі басып жазылады.",
        output, n_labeled, n_labeled,
    )


def run(
    target_size: int,
    seed: int,
    output: Path,
    *,
    input_path: Path,        # без значения по умолчанию: иначе вызов без него молча брал v1
    force: bool = False,
    day_basis: str = DEFAULT_DAY_BASIS,
) -> dict:
    """Точка входа / Кіру нүктесі."""
    # Каталог - тот, куда пишем, а не всегда data/annotation/: run() с другим
    # --output не должен трогать живой каталог разметки.
    output.parent.mkdir(parents=True, exist_ok=True)

    report_path = derive_report_path(output)
    logger.info("Вход:   {}", input_path)
    logger.info("Выход:  {}", output)
    logger.info("Отчёт:  {}", report_path)

    # Проверяем до всей работы: незачем считать выборку, если писать её некуда.
    # Барлық жұмысқа дейін тексереміз.
    check_output_safe(output, force=force)

    elig, diag = load_eligible(input_path, day_basis=day_basis)
    sample, meta = build_sample(elig, target_size, seed)

    # Резервная копия - перед записью, как это делает annotation_ui за сессию.
    # Жазуға дейін резервтік көшірме.
    backup = make_session_backup(
        datetime.now().strftime("%Y%m%d_%H%M%S"), src=output
    )
    if backup is not None:
        logger.info("Резервная копия прежнего файла: {}", backup)

    pio.to_parquet(sample, output, index=False)
    logger.info("Выборка сохранена: {} ({} строк)", output, len(sample))

    report = build_report(sample, meta, diag, elig, input_path, target_size, seed,
                          output=output, day_basis=day_basis)
    import json
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Отчёт сохранён: {}", report_path)
    return report


# Только кириллица и ASCII: сообщение печатается при каждом пропуске --input и
# должно проходить через консоль cp1251.
INPUT_REQUIRED_MSG: str = (
    "--input обязателен: укажите корпус явно (раньше без него сэмплер молча брал "
    "замороженный v1). Воспроизвести золотой набор 2026: --input "
    "data/filtered/all_documents.parquet --day-basis utc --seed 42 --output "
    "<временный файл, не живой sample_for_labeling.parquet>. Новая выборка: "
    "--input <текущий рабочий корпус> --day-basis local."
)
OUTPUT_REQUIRED_MSG: str = (
    "--output обязателен: укажите, куда писать выборку (раньше по умолчанию это был "
    "живой золотой набор data/annotation/sample_for_labeling.parquet). Новая выборка: "
    "--output data/annotation/<новый файл>.parquet; воспроизведение набора 2026: "
    "--output <временный файл>."
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбор аргументов / Аргументтерді талдау."""
    parser = argparse.ArgumentParser(
        description="Стратифицированная выборка для ручной разметки тональности "
                    "(этап 07). Стратификацияланған таңдама.",
    )
    parser.add_argument("--target-size", type=int, default=500,
                        help="Целевой размер выборки (по умолчанию 500; спринт-минимум 300).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed воспроизводимости (по умолчанию 42).")
    parser.add_argument("--input", dest="input_path", type=Path, default=None,
                        help=(
                            "ОБЯЗАТЕЛЕН. Корпус, из которого рисуем выборку. Значения по "
                            "умолчанию нет: раньше им был замороженный v1 "
                            f"({DEFAULT_IN_PARQUET.name}), и запуск без --input молча "
                            "рисовал из него. / Таңдама алынатын корпус (міндетті)."
                        ))
    parser.add_argument("--output", type=Path, default=None,
                        help=(
                            "ОБЯЗАТЕЛЕН. Путь к выходному Parquet. Значения по умолчанию "
                            "нет: раньше им был живой золотой набор "
                            f"({DEFAULT_OUT_PARQUET.name})."
                        ))
    parser.add_argument("--force", action="store_true",
                        help=(
                            "Разрешить перезапись файла с ГОТОВОЙ разметкой. Без него "
                            "такая запись отменяется (находка 3). / Дайын белгілеуі бар "
                            "файлды басып жазуға рұқсат."
                        ))
    parser.add_argument("--day-basis", choices=DAY_BASES, default=DEFAULT_DAY_BASIS,
                        help=(
                            "Основание дня для диверсификации: local (день Астаны, по "
                            "умолчанию) или utc. Золотой набор 2026 года нарисован с utc. / "
                            "Күн негізі: local (әдепкі) немесе utc."
                        ))
    args = parser.parse_args(argv)
    # Пустое значение даёт Path("."): это не файл, а тот же пропуск.
    if args.input_path is None or args.input_path == Path("."):
        parser.error(INPUT_REQUIRED_MSG)
    if args.output is None or args.output == Path("."):
        parser.error(OUTPUT_REQUIRED_MSG)
    return args


def main(argv: list[str] | None = None) -> int:
    """Точка входа / Кіру нүктесі."""
    args = parse_args(argv)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger.remove()   # встроенный консольный обработчик печатал значения переменных (diagnose=True)
    logger.add(sys.stderr, level="DEBUG", diagnose=False)
    sink = logger.add(LOGS_DIR / "build_annotation_sample.log", rotation="5 MB", encoding="utf-8",
                      diagnose=False)   # без значений локальных переменных в трассировке
    try:
        run(
            target_size=args.target_size,
            seed=args.seed,
            output=args.output,
            input_path=args.input_path,
            force=args.force,
            day_basis=args.day_basis,
        )
    except AnnotationOverwriteError as exc:
        logger.error(str(exc))
        return 2
    finally:
        logger.remove(sink)
    return 0


if __name__ == "__main__":
    sys.exit(main())
