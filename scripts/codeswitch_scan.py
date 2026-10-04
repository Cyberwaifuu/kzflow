"""
Скан вероятного переключения кодов (code-switching) внутри предложения - правило
RECALL_CHECK_2026-09-29 §E (строки 376-381). До 2026-10-05 оно жило только в
скретч-скрипте сессии 2026-10-01; здесь - код пайплайна, по которому строится
страта code-switching волны 2 разметки. Детектор языка не меняется: метки language
только читаются.
Сөйлем ішіндегі код ауыстыру сканы (RECALL_CHECK §E ережесі); тіл детекторы өзгермейді.
  venv\\Scripts\\python scripts\\codeswitch_scan.py --input data/filtered/all_documents_v5.parquet --summary logs/wave2/codeswitch_scan_v5.json
  venv\\Scripts\\python scripts\\codeswitch_scan.py --input data/filtered/all_documents_v4.parquet --labels-from data/filtered/all_documents_v5.parquet --summary logs/wave2/codeswitch_scan_v4.json
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from typing import Iterable, NamedTuple

import pandas as pd
from loguru import logger

import filter_and_annotate as fa
import relevance_v0 as rv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Параметры правила (скретч-скан 2026-10-01; RECALL_CHECK §E) / Ереже параметрлері ---
KZ_LETTERS: frozenset[str] = fa.KAZAKH_SPECIFIC
RATIO = 20                     # «в 20 раз чаще» по доле документов
MIN_DF = 20                    # слово словаря частот - не реже чем в 20 документах
STEM_MIN_LEN = 5               # русская основа перед казахским окончанием
STEM_WORD_MAX_KZ_DF = 2        # само слово в казахских документах - не чаще
STEM_FAMILY_MAX_KZ_DF = 5      # все слова на эту основу в казахских документах - не чаще
# Русские слова, которые есть и в казахском, и буквы-единицы: я «или», от «огонь»,
# а (междометие), с/к/у/о («Мбит/с», «К5»). Екі тілде де бар сөздер.
HOMOGRAPHS: frozenset[str] = frozenset({"я", "от", "а", "с", "к", "у", "о"})
SINGLE_LETTER_RU: frozenset[str] = frozenset({"и", "в"})
CURRENCY_PREFIX = "теңге"      # казахское написание валюты в русском тексте
KZ_SUFFIXES: tuple[str, ...] = tuple(sorted(set("""
    сы сі ы і ын ін ның нің дың дің тың тің ға ге қа ке на не а е
    да де та те нда нде дан ден тан тен нан нен мен бен пен ды ді ты ті ны ні н
    лар лер дар дер тар тер ларды лерді дарды дерді тарды терді лары лері дары дері тары тері
    ларға лерге дарға дерге тарға терге сын сін сына сіне сында сінде ларын лерін
""".split()), key=lambda s: (-len(s), s)))
CANDIDATE_LANGS: tuple[str, ...] = ("kz", "ru")

QUOTE_RE = re.compile(r"«[^»\n]{0,120}»|“[^”\n]{0,120}”|\"[^\"\n]{0,120}\"|„[^“\n]{0,120}“")
HASHTAG_RE = re.compile(r"#[\w\-]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…:;])\s+|\n+")
CYRILLIC_WORD_RE = re.compile(r"^[а-яёәғқңөұүіһ\-‐'’]+$")

INPUT_COLUMNS: tuple[str, ...] = ("doc_id", "source", "actor_type", "channel_or_portal", "language",
                                  "text", "raw_metadata")
RESULT_COLUMNS: tuple[str, ...] = ("doc_id", "source", "actor_type", "channel_or_portal", "language",
                                   "user_hash", "strict", "n_mixed_sentences", "flag")
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
CAPS: tuple[int, ...] = (1, 2, 3)


# 1. Предложения и слова
def _as_text(text) -> str:
    """Строка или пусто (None, NaN, pd.NA -> ""). / Мәтін немесе бос."""
    return text if isinstance(text, str) else ""


def has_kazakh_letter(text) -> bool:
    """Есть ли казахская буква. / Қазақ әрпі бар ма."""
    return not KZ_LETTERS.isdisjoint(_as_text(text).lower())


def sentences(text) -> list[str]:
    """Предложения без ссылок, @-упоминаний, хештегов и фрагментов в кавычках."""
    t = fa._URL_RE.sub(" ", _as_text(text))
    t = HASHTAG_RE.sub(" ", t)
    t = QUOTE_RE.sub(" ", t)          # цитаты и названия в кавычках - не переключение
    return [s for s in SENTENCE_SPLIT_RE.split(t) if s.strip()]


def tokens(sentence: str) -> list[tuple[str, bool, bool]]:
    """Кириллические слова предложения: (в нижнем регистре, с заглавной, первое слово)."""
    out = []
    for i, m in enumerate(fa._TOKEN_RE.finditer(sentence)):
        raw = m.group(0)
        low = raw.lower()
        if not CYRILLIC_WORD_RE.match(low):
            continue                   # латиница (Dow Jones), смешанное письмо
        if len(raw) >= 2 and raw.isupper():
            continue                   # аббревиатура
        if len(raw) == 1 and raw.isupper() and i > 0:
            continue                   # инициал
        out.append((low, raw[0].isupper(), i == 0))
    return out


def doc_words(text) -> set[str]:
    """Разные слова документа (для частот). / Құжаттың әртүрлі сөздері."""
    return {w for s in sentences(text) for w, _, _ in tokens(s)}


# 2. Частоты слов по корпусу
@dataclass(frozen=True)
class Lexicon:
    """
    Документные частоты: df_ru - в n_ru чисто русских документах, df_kz - в n_kz
    казахских. Семья основы считается префиксной суммой по отсортированным словам.
    """
    df_ru: Counter
    df_kz: Counter
    n_ru: int
    n_kz: int
    _kz_words: tuple[str, ...] = field(default=(), repr=False)
    _kz_cum: tuple[int, ...] = field(default=(0,), repr=False)

    @classmethod
    def from_counts(cls, df_ru: Counter, df_kz: Counter, n_ru: int, n_kz: int) -> "Lexicon":
        if n_ru <= 0 or n_kz <= 0:
            raise ValueError(f"нужны и чисто русские, и казахские документы: n_ru={n_ru}, n_kz={n_kz}")
        words = tuple(sorted(w for w, n in df_kz.items() if n > 0))
        cum = tuple(accumulate((df_kz[w] for w in words), initial=0))
        return cls(Counter(df_ru), Counter(df_kz), n_ru, n_kz, words, cum)

    def kz_family(self, stem: str) -> int:
        """Сумма df_kz всех слов, начинающихся с stem. / stem-нен басталатын сөздер."""
        lo = bisect.bisect_left(self._kz_words, stem)
        hi = bisect.bisect_left(self._kz_words, stem + "\U0010ffff")
        return self._kz_cum[hi] - self._kz_cum[lo]


def build_lexicon(pure_ru_texts: Iterable, kz_texts: Iterable) -> Lexicon:
    """Частоты по чисто русским и казахским текстам; пустая сторона - ValueError."""
    df_ru, df_kz = Counter(), Counter()
    n_ru = n_kz = 0
    for t in pure_ru_texts:
        df_ru.update(doc_words(t))
        n_ru += 1
    for t in kz_texts:
        df_kz.update(doc_words(t))
        n_kz += 1
    return Lexicon.from_counts(df_ru, df_kz, n_ru, n_kz)


def build_corpus_lexicon(df: pd.DataFrame) -> Lexicon:
    """Чисто русские - метка ru без казахских букв; казахские - метка kz."""
    kz_letter = df["text"].map(has_kazakh_letter).astype(bool)
    pure_ru = df.loc[(df["language"] == "ru") & ~kz_letter, "text"]
    kz_only = df.loc[df["language"] == "kz", "text"]
    lex = build_lexicon(pure_ru, kz_only)
    logger.info("Частоты: {} чисто русских, {} казахских документов; слов {} / {}",
                lex.n_ru, lex.n_kz, len(lex.df_ru), len(lex.df_kz))
    return lex


# 3. Правило / Ереже
def is_ru_word(w: str, lex: Lexicon) -> bool:
    """Русское по частоте. / Жиілігі бойынша орысша."""
    if w in HOMOGRAPHS or (len(w) == 1 and w not in SINGLE_LETTER_RU):
        return False
    if not KZ_LETTERS.isdisjoint(w):
        return False
    r = lex.df_ru[w]
    return r >= MIN_DF and r / lex.n_ru >= RATIO * lex.df_kz[w] / lex.n_kz


def is_kz_lexical(w: str, lex: Lexicon) -> bool:
    """Казахское по частоте (без казахских букв: «отыр», «жолы»). / Жиілігі бойынша қазақша."""
    k = lex.df_kz[w]
    return k >= MIN_DF and k / lex.n_kz >= RATIO * lex.df_ru[w] / lex.n_ru


def is_kz_token(w: str, lex: Lexicon) -> bool:
    """Казахское: казахская буква или частота. / Қазақ сөзі."""
    return not KZ_LETTERS.isdisjoint(w) or is_kz_lexical(w, lex)


def is_ru_marked(w: str, lex: Lexicon) -> bool:
    """Русское слово или русская основа с казахским окончанием («качествасы»)."""
    if is_ru_word(w, lex):
        return True
    if lex.df_kz[w] > STEM_WORD_MAX_KZ_DF:
        return False
    for suffix in KZ_SUFFIXES:
        if not w.endswith(suffix):
            continue
        stem = w[: -len(suffix)]
        if (len(stem) >= STEM_MIN_LEN and is_ru_word(stem, lex)
                and lex.kz_family(stem) <= STEM_FAMILY_MAX_KZ_DF):
            return True
    return False


def mark_sentence(sentence: str, lex: Lexicon) -> tuple[list[str], list[str]]:
    """(казахские слова, русские слова) предложения, по порядку, с повторами."""
    kz_t, ru_t = [], []
    in_name = False
    for low, cap, initial in tokens(sentence):
        is_kz = is_kz_token(low, lex)
        if low.startswith(CURRENCY_PREFIX):
            in_name = False
            continue
        if is_kz and cap and not initial:
            in_name = True             # имя собственное; дальше - его строчный хвост
            continue
        if is_kz and in_name and not cap:
            continue                   # «Қазақстан темір жолы» -> «темір жолы»
        in_name = False
        if is_kz:
            kz_t.append(low)
        elif is_ru_marked(low, lex) and not (cap and not initial):
            ru_t.append(low)           # с заглавной в середине - имя («Эпштейнмен»)
    return kz_t, ru_t


class ScanResult(NamedTuple):
    strict: bool               # есть предложение с >= 2 + >= 2 разными словами
    n_mixed_sentences: int     # предложений с >= 1 + >= 1
    flag: bool                 # strict или >= 2 таких предложения


def scan_text(text, lex: Lexicon) -> ScanResult:
    """Флаг документа по правилу. / Құжат белгісі."""
    strict = False
    n_mixed = 0
    for s in sentences(text):
        kz_t, ru_t = mark_sentence(s, lex)
        kz_d, ru_d = set(kz_t), set(ru_t)
        if len(kz_d) >= 2 and len(ru_d) >= 2:
            strict = True
        if kz_d and ru_d:
            n_mixed += 1
    return ScanResult(strict, n_mixed, strict or n_mixed >= 2)


# 4. Корпус / Корпус
def candidate_mask(df: pd.DataFrame) -> pd.Series:
    """Метка kz или ru и казахская буква. / kz не ru белгісі және қазақ әрпі."""
    return (df["language"].isin(CANDIDATE_LANGS) & df["text"].map(has_kazakh_letter).astype(bool)).astype(bool)


def user_hash_of(raw_metadata) -> str | None:
    """user_hash из raw_metadata (JSON); нет или пусто - None. / raw_metadata-дан user_hash."""
    try:
        meta = json.loads(raw_metadata)
    except (TypeError, ValueError):
        return None
    value = meta.get("user_hash") if isinstance(meta, dict) else None
    return value if isinstance(value, str) and value else None


def scan_corpus(df: pd.DataFrame, lexicon: Lexicon | None = None) -> pd.DataFrame:
    """Результат по кандидатам (RESULT_COLUMNS). Частоты - по самому df, если lexicon не задан."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"нет колонок {missing}")
    lex = build_corpus_lexicon(df) if lexicon is None else lexicon
    cand = df.loc[candidate_mask(df)]
    results = [scan_text(t, lex) for t in cand["text"]]
    out = pd.DataFrame({c: cand[c].to_numpy() for c in RESULT_COLUMNS[:5]})
    out["user_hash"] = [user_hash_of(r) for r in cand["raw_metadata"]]
    out["strict"] = pd.Series([r.strict for r in results], dtype=bool)
    out["n_mixed_sentences"] = pd.Series([r.n_mixed_sentences for r in results], dtype="int64")
    out["flag"] = pd.Series([r.flag for r in results], dtype=bool)
    logger.info("Кандидатов {}, флагов {}", len(out), int(out["flag"].sum()))
    return out[list(RESULT_COLUMNS)]


def summarize(res: pd.DataFrame, df: pd.DataFrame, lex: Lexicon) -> dict:
    """Счётчики для сводки: без текстов и без user_hash."""
    def by(frame: pd.DataFrame, cols: list[str]) -> dict:
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v)
                for k, v in frame.groupby(cols).size().items()}

    flagged = res[res["flag"]]
    mass = flagged[(flagged["actor_type"] == "mass") & (flagged["source"] == "telegram_comment")]
    per_account = mass["user_hash"].value_counts()
    out = {
        "rows_in": int(len(df)),
        "rows_in_by_layer": by(df, ["actor_type"]),
        "lexicon": {"pure_ru_docs": lex.n_ru, "kz_docs": lex.n_kz,
                    "ru_words": len(lex.df_ru), "kz_words": len(lex.df_kz)},
        "candidates_by_layer_language": by(res, ["actor_type", "language"]),
        "flagged_by_layer_language": by(flagged, ["actor_type", "language"]),
        "strict_by_layer": by(res[res["strict"]], ["actor_type"]),
        "flagged_by_layer_source": by(flagged, ["actor_type", "source"]),
        "mass_comments_flagged": {
            "documents": int(len(mass)),
            "user_hash_missing": int(mass["user_hash"].isna().sum()),
            "accounts": int(per_account.size),
            "top1_top5_top10_documents": [int(per_account.head(k).sum()) for k in (1, 5, 10)],
            "pool_at_cap": {str(c): int(per_account.clip(upper=c).sum() + mass["user_hash"].isna().sum())
                            for c in CAPS},
            "by_channel_top10": {str(k): int(v) for k, v in mass["channel_or_portal"].value_counts().head(10).items()},
        },
    }
    if "keyword_pass" in df.columns:
        kp = df.set_index("doc_id")["keyword_pass"]
        out["mass_comments_flagged"]["keyword_pass"] = {str(k): int(v) for k, v in
                                                        kp.reindex(mass["doc_id"]).value_counts().items()}
    if "is_codeswitched" in df.columns:
        m = df[(df["actor_type"] == "mass") & (df["source"] == "telegram_comment")]
        flag_ids = set(mass["doc_id"])
        f = m["doc_id"].isin(flag_ids)
        cs_col = m["is_codeswitched"].fillna(False).astype(bool)
        out["mass_comments_vs_detector"] = {
            "mass_comments": int(len(m)),
            "flagged": int(f.sum()),
            "is_codeswitched": int(cs_col.sum()),
            "language_mixed": int((m["language"] == "mixed").sum()),
            "flagged_and_is_codeswitched": int((f & cs_col).sum()),
            "flagged_and_mixed": int((f & (m["language"] == "mixed")).sum()),
            "is_codeswitched_by_language": by(m[cs_col], ["language"]),
            "flagged_by_language": by(m[f], ["language"]),
        }
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_input(path: Path, labels_from: Path | None) -> tuple[pd.DataFrame, dict]:
    """
    Корпус; с labels_from - language заменяется метками того файла по doc_id
    (каждый doc_id должен найтись). / Корпус; labels_from - белгілер сол файлдан.
    """
    import pyarrow.parquet as pq
    names = set(pq.read_schema(path).names)
    extra = [c for c in ("keyword_pass", "is_codeswitched") if c in names]
    df = pd.read_parquet(path, columns=list(INPUT_COLUMNS) + extra)
    info = {"input": str(path), "input_sha256": _sha256(path), "labels_from": None}
    if labels_from is not None:
        labels = pd.read_parquet(labels_from, columns=["doc_id", "language"])
        joined = df.drop(columns="language").merge(labels, on="doc_id", how="left", validate="one_to_one")
        lost = int(joined["language"].isna().sum())
        if lost:
            raise ValueError(f"{lost} doc_id из {path} нет в {labels_from}")
        changed = int((joined["language"].to_numpy() != df["language"].to_numpy()).sum())
        info.update(labels_from=str(labels_from), labels_from_sha256=_sha256(labels_from),
                    labels_changed=changed)
        df = joined[df.columns.tolist()]
    return df, info


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--input", type=Path, required=True, help="parquet корпуса (v4 или v5)")
    p.add_argument("--labels-from", type=Path, default=None,
                   help="parquet с метками language по doc_id (v5 для воспроизведения на v4)")
    p.add_argument("--summary", type=Path, required=True, help="куда записать сводку JSON")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    df, info = load_input(args.input, args.labels_from)
    lex = build_corpus_lexicon(df)
    res = scan_corpus(df, lexicon=lex)
    summary = {"run_identity": rv.run_identity(), **info, "rule": {
        "ratio": RATIO, "min_df": MIN_DF, "stem_min_len": STEM_MIN_LEN,
        "stem_word_max_kz_df": STEM_WORD_MAX_KZ_DF, "stem_family_max_kz_df": STEM_FAMILY_MAX_KZ_DF,
        "homographs": sorted(HOMOGRAPHS)}, **summarize(res, df, lex)}
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.summary.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(args.summary)
    logger.success("Сводка → {}", args.summary)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
