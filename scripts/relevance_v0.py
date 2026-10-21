from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import FunctionTransformer

import annotation_helpers as ah
import build_annotation_sample as bas
import filter_and_annotate as fa

# 0. Пути и константы
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
GOLD_PATH: Path = PROJECT_ROOT / "data" / "annotation" / "sample_for_labeling.parquet"
RECALL_PATH: Path = PROJECT_ROOT / "data" / "annotation" / "filter_rejected_sample_2026-09-10.parquet"
V5_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5.parquet"
V1_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents.parquet"
SUMMARY_DIR: Path = PROJECT_ROOT / "logs" / "relevance_v0"
TRAINING_DIR: Path = PROJECT_ROOT / "logs" / "relevance_v1"
LABEL_FILES: dict[str, Path] = {"gold": GOLD_PATH, "recall": RECALL_PATH}

# pre-check B4: 500 + 120 строк, on-topic 214 + 19. / 620 жол, 233 тақырыптық.
EXPECTED_ROWS: int = 620
EXPECTED_ON_TOPIC: int = 233

# Колонки v5, которые нужны классификатору (только они читаются: ~2 ГБ свободной памяти).
# v5-тен тек қажетті бағандар оқылады.
V5_COLUMNS: tuple[str, ...] = (
    "doc_id", "actor_type", "source", "language", "text", "word_count",
    "n_keywords_self", "parent_keyword_pass", "keyword_pass",
)
V5_RENAME: dict[str, str] = {
    "actor_type": "layer", "source": "doc_type", "language": "lang_v5",
    "text": "text_v5", "word_count": "word_count_v5",
}

# Параметры золотого выборщика, установленные воспроизведением (pre-check D2, D4).
# Алтын іріктегіштің параметрлері (pre-check D2, D4).
GOLD_TARGET_SIZE: int = 500
GOLD_SEED: int = 42
GOLD_DAY_BASIS: str = "utc"

# Пул keyword-отвергнутых, 10-280 слов, до дедупликации, старый детектор:
RECALL_POOL_10_280: dict[tuple[str, str], int] = {
    ("government", "ru"): 6596, ("government", "kz"): 12274,
    ("government", "mixed"): 318, ("government", "other"): 12,
    ("blogger", "ru"): 20548, ("blogger", "kz"): 4611,
    ("blogger", "mixed"): 415, ("blogger", "other"): 6,
    ("mass", "ru"): 62398, ("mass", "kz"): 4279,
    ("mass", "mixed"): 854, ("mass", "other"): 62,
}

# Две группы near-dup (J >= 0.8) золотого набора, pre-check I: каждая - в одном фолде.
# Near-dup топтары: әрқайсысы бір фолдта.
NEAR_DUP_GROUPS: tuple[tuple[str, ...], ...] = (
    ("tgpost_@aqorda_resmi:32621", "tgpost_@tv24kz_rus:25635"),
    ("tgcomment_@manualanomics:1717", "tgcomment_@manualanomics:1862",
     "tgcomment_@manualanomics:1972"),
)
N_FOLDS: int = 5
FOLD_SEED: int = 42
MIN_CELL: int = 5

# Признаки строятся только из этих колонок: канал, слой, источник выборки, дата и тип
# документа запрещены (тест R8). parent_keyword_pass у постов null -> 0 - это неявно
ALLOWED_FEATURE_INPUTS: tuple[str, ...] = ("text", "n_keywords_self", "parent_keyword_pass")
# Наборы ключевых признаков. В разметке они почти повторяют источник выборки
KEYWORD_SETS: dict[str, dict[str, bool]] = {
    "self+parent": {"with_self": True, "with_parent": True},
    "self": {"with_self": True, "with_parent": False},
    "none": {"with_self": False, "with_parent": False},
}

# Конфигурация моделей v0 (без дообучения трансформеров). Ревизии - pre-check §2.
# v0 модельдерінің конфигурациясы.
TOKENIZER_REPO: str = "FacebookAI/xlm-roberta-base"
TOKENIZER_REVISION: str = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
MAX_TOKENS: int = 256
MODEL_CONFIG: dict[str, dict] = {
    "M1": {
        "features": "TF-IDF word 1–2 (min_df 2, sublinear) + char_wb 3–5 (min_df 2, sublinear)"
                    " [+ keyword set: log1p(n_keywords_self) [+ parent_keyword_pass]]",
        "model": "LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear')",
        "length_limit": None,
    },
    "M2": {
        "tokenizer": f"{TOKENIZER_REPO}@{TOKENIZER_REVISION}",
        "embedding": "full XLM-R input-embedding matrix (250,002 × 768), float16, frozen; read from safetensors"
                     " by plain file reads (same rows in CV and v5 scoring)",
        "encoder": "BiLSTM 1 layer, hidden 128 per direction, dropout 0.3, masked mean+max pooling",
        "head": "concat keyword set (self+parent or self) → Linear → logit",
        "loss": "BCEWithLogits, pos_weight = n_neg/n_pos (class weighting only)",
        "optim": "Adam lr 1e-3, batch 32, max 30 epochs, early stopping patience 4 on val loss",
        "validation": "one of 7 group-aware splits (~14 %) of the training fold, seed 42; picks the threshold"
                      " and fits Platt",
        "length_limit": MAX_TOKENS,
    },
    "M3": {
        "encoders": {
            "labse": {"repo": "sentence-transformers/LaBSE",
                      "revision": "836121a0533e5664b21c7aacc5d22951f2b8b25b", "prefix": ""},
            "e5-base": {"repo": "intfloat/multilingual-e5-base",
                        "revision": "d128750597153bb5987e10b1c3493a34e5a4502a", "prefix": "query: "},
            "e5-small": {"repo": "intfloat/multilingual-e5-small",
                         "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3", "prefix": "query: "},
        },
        "features": "frozen sentence embedding (normalised) [+ keyword set]",
        "long_texts": "(a) truncate at 256 tokens; (b) truncate at 512; (c) 256-token chunks, mean of chunk"
                      " embeddings, L2-normalised",
        "model": "StandardScaler → LogisticRegression(C=1.0, class_weight='balanced', lbfgs)",
        "trust_remote_code": False,
        "length_limit": MAX_TOKENS,
    },
    "threshold": "on-topic recall ≥ 0.90 unweighted, chosen inside each outer training fold (inner 5-fold CV"
                 " for M1/M3, validation split for M2)",
    "calibration": "Platt on the same inner out-of-fold scores; reliability and Brier on OOF before/after",
    "training_weights": "none (class weighting only); evaluation weights never reach a training call",
}


# 1. Разметка
def read_labelled(path: Path) -> pa.Table:
    """Файл разметки, приведённый к LABEL_ARROW_TYPES; результат проверяется. Нет"""
    tbl = pq.read_table(path)
    missing = [c for c in ah.LABEL_ARROW_TYPES if c not in tbl.schema.names]
    if missing:
        raise ValueError(f"{path.name}: нет колонок разметки {missing}")
    for name, typ in ah.LABEL_ARROW_TYPES.items():
        i = tbl.schema.get_field_index(name)
        tbl = tbl.set_column(i, pa.field(name, typ), tbl.column(i).cast(typ))
    wrong = {n: str(tbl.schema.field(n).type) for n, t in ah.LABEL_ARROW_TYPES.items()
             if tbl.schema.field(n).type != t}
    if wrong:
        raise ValueError(f"{path.name}: после приведения типы {wrong}")
    return tbl


def parse_on_topic(raw) -> bool:
    """on_topic = "off_topic" нет в label_topic (JSON-список строк). Пустой список,"""
    if not isinstance(raw, str):
        raise ValueError(f"label_topic не строка: {raw!r}")
    topics = json.loads(raw)
    if not isinstance(topics, list) or not topics or not all(isinstance(t, str) for t in topics):
        raise ValueError(f"label_topic не непустой список строк: {raw!r}")
    return "off_topic" not in topics


def load_labels(files: dict[str, Path] | None = None, *, expected_rows: int = EXPECTED_ROWS,
                expected_on: int = EXPECTED_ON_TOPIC) -> pd.DataFrame:
    """Разметка всех файлов с label_source (gold / recall) и on_topic. Число строк и"""
    frames = []
    for source, path in (files or LABEL_FILES).items():
        df = read_labelled(path).to_pandas()
        df["label_source"] = source
        frames.append(df)
    labels = pd.concat(frames, ignore_index=True)
    labels["on_topic"] = labels["label_topic"].map(parse_on_topic).astype(bool)
    if labels["doc_id_v3"].duplicated().any():
        raise ValueError("doc_id_v3 повторяется между файлами разметки")
    n_on = int(labels["on_topic"].sum())
    if len(labels) != expected_rows or n_on != expected_on:
        raise ValueError(f"разметка: {len(labels)} строк / {n_on} on-topic, "
                         f"ожидали {expected_rows} / {expected_on}")
    return labels


def join_v5(labels: pd.DataFrame, *, v5_path: Path = V5_PATH, key: str = "doc_id_v3") -> pd.DataFrame:
    """
    Разметка + колонки v5 (переименованные: layer, doc_type, lang_v5, text_v5, ...)
    по labels[key] = v5.doc_id. Читаются только V5_COLUMNS и только нужные строки.
    """
    # Множество значений - с типом колонки v5: пустой список иначе получает тип null.
    # Мәндер жиыны v5 бағанының типімен.
    id_type = pq.read_schema(v5_path).field("doc_id").type
    ids = pa.array(labels[key].astype(str).tolist(), type=id_type)
    v5 = pq.read_table(v5_path, columns=list(V5_COLUMNS),
                       filters=pc.field("doc_id").isin(ids)).to_pandas()
    v5 = v5.rename(columns={"doc_id": "_v5_doc_id", **V5_RENAME})
    if v5["_v5_doc_id"].duplicated().any():
        raise ValueError("doc_id в v5 не уникален")
    joined = labels.merge(v5, left_on=key, right_on="_v5_doc_id", how="left", validate="one_to_one")
    missing = int(joined["_v5_doc_id"].isna().sum())
    if missing:
        raise ValueError(f"join по {key}: найдено {len(labels) - missing}/{len(labels)} в v5")
    joined.index = labels.index
    return joined.drop(columns="_v5_doc_id")


# 2. Веса оценки - только для метрик
def roundrobin_counts(day_counts: dict[str, int], k: int) -> dict[str, int]:
    """Сколько документов round-robin выборщика (build_annotation_sample."""
    m = {d: 0 for d in day_counts}
    order = sorted(day_counts)
    taken, progress = 0, True
    while taken < k and progress:
        progress = False
        for d in order:
            if taken >= k:
                break
            if m[d] < day_counts[d]:
                m[d] += 1
                taken += 1
                progress = True
    return m


def frame_g_inclusion(v1_path: Path = V1_PATH) -> pd.DataFrame:
    """Точная вероятность включения каждого годного документа v1 в золотой набор."""
    elig, _ = bas.load_eligible(v1_path, day_basis=GOLD_DAY_BASIS)
    quotas = bas.allocate_actor_quotas(GOLD_TARGET_SIZE)
    avail = elig.groupby(["actor_type", "language"]).size()
    targets: dict[tuple[str, str], int] = {}
    for actor in bas.ACTOR_SHARES:
        a_avail = {lang: int(n) for (a, lang), n in avail.items() if a == actor}
        take = bas.allocate_language_targets(quotas[actor], a_avail)
        if sum(take.values()) != quotas[actor]:
            raise ValueError(f"{actor}: квота {quotas[actor]}, страты {take} — шёл добор фазы B, "
                             "π = m_d/c_d неточны")
        targets.update({(actor, lang): k for lang, k in take.items()})
    rows = []
    for (actor, lang), grp in elig.groupby(["actor_type", "language"]):
        k = targets.get((actor, lang), 0) if lang in bas.STRATUM_LANGS else 0
        c = grp.groupby("day").size()
        m = roundrobin_counts({d: int(n) for d, n in c.items()}, k)
        rows.append(pd.DataFrame({
            "doc_id": grp["doc_id"].astype(str).values,
            "stratum_id": f"{actor}_{lang}",
            "actor_type": actor,
            "language": lang,
            "day": grp["day"].astype(str).values,
            "c_d": grp["day"].map(c).astype(int).values,
            "m_d": grp["day"].map(m).astype(int).values,
        }))
    incl = pd.concat(rows, ignore_index=True)
    incl["pi"] = incl["m_d"] / incl["c_d"]
    return incl


def frame_g_population(incl: pd.DataFrame) -> pd.DataFrame:
    """Совокупность оценок Frame G: π > 0. / Frame G жиынтығы: π > 0."""
    return incl[incl["pi"] > 0]


def frame_g_gap(incl: pd.DataFrame) -> pd.Series:
    """Единицы с π = 0 по стратам - пробел покрытия. / Қамту олқылығы."""
    zero = incl[incl["pi"] == 0]
    return zero.groupby("stratum_id").size().astype(int)


def frame_g_weights(labels: pd.DataFrame, incl: pd.DataFrame) -> pd.Series:
    """Вес 1/π_i для каждого золотого документа (индекс labels). Документ без π или с"""
    gold = labels[labels["label_source"] == "gold"]
    pi = gold["doc_id"].astype(str).map(incl.set_index("doc_id")["pi"])
    if pi.isna().any() or (pi <= 0).any():
        raise ValueError(f"золотые документы без π > 0: {int(pi.isna().sum() + (pi <= 0).sum())}")
    return (1.0 / pi).rename("weight")


def frame_r_weights(labels: pd.DataFrame) -> pd.Series:
    """Вес N_h/n_h для каждого recall-документа (индекс labels), h = слой x старый язык."""
    rec = labels[labels["label_source"] == "recall"]
    cells = list(zip(rec["actor_type"], rec["language"]))
    unknown = sorted(set(cells) - set(RECALL_POOL_10_280))
    if unknown:
        raise ValueError(f"страты recall вне пула: {unknown}")
    n_h = Counter(cells)
    return pd.Series([RECALL_POOL_10_280[c] / n_h[c] for c in cells], index=rec.index, name="weight")


def frame_r_gap(labels: pd.DataFrame) -> dict[tuple[str, str], int]:
    """Ячейки пула без единой выбранной единицы (n_h = 0). / Таңдалмаған ұяшықтар."""
    rec = labels[labels["label_source"] == "recall"]
    sampled = set(zip(rec["actor_type"], rec["language"]))
    return {c: n for c, n in RECALL_POOL_10_280.items() if c not in sampled}


def kish_neff(weights: pd.Series) -> float:
    """Эффективный объём по Кишу (Σw)²/Σw². / Kish тиімді көлемі."""
    w = np.asarray(weights, dtype=float)
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


# 3. Фолды / Фолдтар
def fold_strata(labels: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """Ключ стратификации «метка|источник|слой». Ячейка < MIN_CELL сливается с"""
    key = (labels["on_topic"].map({True: "on", False: "off"}) + "|"
           + labels["label_source"] + "|" + labels["actor_type"])
    merges: dict[str, str] = {}
    while True:
        sizes = key.value_counts()
        small = sizes[sizes < MIN_CELL].sort_values()
        if small.empty:
            return key, merges
        cell = small.index[0]
        label, source, layer = cell.split("|")
        other_source = "recall" if source == "gold" else "gold"
        other_label = "off" if label == "on" else "on"
        for target in (f"{label}|{other_source}|{layer}", f"{other_label}|{source}|{layer}"):
            if target in sizes.index and target != cell:
                break
        else:
            raise ValueError(f"ячейке {cell} не с кем слиться в слое {layer}")
        merges[cell] = target
        key = key.where(key != cell, target)


def group_ids(labels: pd.DataFrame) -> pd.Series:
    """Группа документа: doc_id_v3, у near-dup - общая. / Құжат тобы."""
    groups = labels["doc_id_v3"].astype(str).copy()
    for members in NEAR_DUP_GROUPS:
        groups[groups.isin(members)] = f"neardup:{members[0]}"
    return groups.rename("group")


def make_folds(labels: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """
    Фолд каждого документа (индекс labels): StratifiedGroupKFold по fold_strata и
    group_ids. / Әр құжаттың фолды.
    """
    key, _ = fold_strata(labels)
    groups = group_ids(labels)
    fold = np.full(len(labels), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(labels)), key, groups)):
        fold[test] = i
    return pd.Series(fold, index=labels.index, name="fold")


def expand_parallel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Строки обучения/оценки: parallel-документ (lang_v5 == "parallel") -> две строки
    (half = "kz" / "ru") с половинами split_parallel; остальные - как есть (half = "").
    """
    if df.empty:
        return df.assign(unit_id=pd.Series(dtype=str), half=pd.Series(dtype=str))
    rows = []
    for _, row in df.iterrows():
        if row["lang_v5"] != "parallel":
            rows.append({**row.to_dict(), "unit_id": row["doc_id_v3"], "half": ""})
            continue
        kz, ru = fa.split_parallel(row["text"])
        if not kz or not ru:
            raise ValueError(f"{row['doc_id_v3']}: parallel без одной из половин")
        for half, text in (("kz", kz), ("ru", ru)):
            rows.append({**row.to_dict(), "text": text, "unit_id": f"{row['doc_id_v3']}#{half}",
                         "half": half})
    return pd.DataFrame(rows)


def group_violations(units: pd.DataFrame) -> list[str]:
    """Группы и документы, попавшие в разные фолды. / Әртүрлі фолдтағы топтар."""
    bad = []
    for col in ("group", "doc_id_v3"):
        n = units.groupby(col)["fold"].nunique()
        bad += [f"{col}={g}" for g in n[n > 1].index]
    return bad


# 4. Признаки
def feature_frame(df: pd.DataFrame, *, with_parent: bool, with_self: bool = True) -> pd.DataFrame:
    """Входы признаков - только ALLOWED_FEATURE_INPUTS. parent_keyword_pass: null (пост)"""
    out = pd.DataFrame({"text": df["text"].astype(str)}, index=df.index)
    if with_self:
        out["n_keywords_self"] = df["n_keywords_self"].astype("int64")
    if with_parent:
        out["parent_keyword_pass"] = df["parent_keyword_pass"].astype("boolean").fillna(False).astype("int64")
    return out


def make_transformer(with_parent: bool, with_self: bool = True) -> ColumnTransformer:
    """TF-IDF word 1-2 + char_wb 3-5 по text [+ log1p(n_keywords_self)] [+ parent_keyword_pass]."""
    parts = [
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True), "text"),
    ]
    if with_self:
        parts.append(("kw", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), ["n_keywords_self"]))
    if with_parent:
        parts.append(("parent", "passthrough", ["parent_keyword_pass"]))
    return ColumnTransformer(parts, sparse_threshold=1.0)


# 5. Сводка checkpoint 1
def mc_check_inclusion(incl: pd.DataFrame, runs: int) -> dict:
    """Монте-Карло проверка точных π: выборщик с seed 0...runs-1 на тех же годных v1."""
    elig, _ = bas.load_eligible(V1_PATH, day_basis=GOLD_DAY_BASIS)
    cap = max(1, int(np.floor(bas.CHANNEL_CAP_SHARE * GOLD_TARGET_SIZE)))
    hits: Counter = Counter()
    max_channel = 0
    t0 = time.time()
    for seed in range(runs):
        out, meta = bas.build_sample(elig, GOLD_TARGET_SIZE, seed)
        hits.update(out["doc_id"].astype(str))
        max_channel = max(max_channel, max(meta["channel_counts"].values()))
    freq = incl["doc_id"].map(hits).fillna(0) / runs
    inner = (incl["pi"] > 0) & (incl["pi"] < 1)
    se = np.sqrt(incl["pi"] * (1 - incl["pi"]) / runs)
    z = ((freq - incl["pi"]) / se)[inner]
    return {
        "runs": runs, "seconds": round(time.time() - t0, 1),
        "max_abs_z": round(float(z.abs().max()), 2),
        "share_abs_z_gt_3": round(float((z.abs() > 3).mean()), 4),
        "expected_share_abs_z_gt_3_normal": 0.0027,
        "max_abs_freq_minus_pi": round(float((freq - incl["pi"]).abs().max()), 4),
        "max_mc_se": round(float(se.max()), 4),
        "pi0_units_ever_selected": int((freq[incl["pi"] == 0] > 0).sum()),
        "pi1_units_not_always_selected": int((freq[incl["pi"] == 1] < 1).sum()),
        "max_docs_one_channel": int(max_channel), "channel_cap": cap,
    }


def checkpoint1_summary(mc_runs: int) -> dict:
    """Все таблицы checkpoint 1 (без обучения). / Checkpoint 1 кестелері."""
    labels = load_labels()
    joined = join_v5(labels)
    incl = frame_g_inclusion()
    wg = frame_g_weights(labels, incl)
    wr = frame_r_weights(labels)
    folds = make_folds(labels)
    key, merges = fold_strata(labels)
    raw_key = (labels["on_topic"].map({True: "on", False: "off"}) + "|"
               + labels["label_source"] + "|" + labels["actor_type"])
    joined = joined.assign(fold=folds.values, group=group_ids(labels).values)
    units = expand_parallel(joined)

    def counts(df: pd.DataFrame, by: list[str]) -> dict:
        t = df.groupby(by + ["on_topic"]).size().unstack(fill_value=0)
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k):
                {"on": int(r.get(True, 0)), "off": int(r.get(False, 0))} for k, r in t.iterrows()}

    strata = []
    for sid, s in incl.groupby("stratum_id"):
        g = labels[(labels["label_source"] == "gold") & (labels["stratum_id"] == sid)]
        strata.append({
            "stratum": sid, "N": len(s), "n": len(g), "days": int(s["day"].nunique()),
            "days_reached": int(s.loc[s["m_d"] > 0, "day"].nunique()),
            "pi_min": round(float(s["pi"].min()), 4), "pi_max": round(float(s["pi"].max()), 4),
            "zero_pi_units": int((s["pi"] == 0).sum()),
            "zero_pi_share": round(float((s["pi"] == 0).mean()), 4),
            "zero_pi_days": ([str(s.loc[s["pi"] == 0, "day"].min()), str(s.loc[s["pi"] == 0, "day"].max())]
                             if (s["pi"] == 0).any() else None),
            "sum_pi": round(float(s["pi"].sum()), 6),
        })
    gold = labels[labels["label_source"] == "gold"]
    rec = labels[labels["label_source"] == "recall"]
    fold_table = []
    for f in range(N_FOLDS):
        d = joined[joined["fold"] == f]
        fold_table.append({
            "fold": f, "n": len(d), "on_topic": int(d["on_topic"].sum()),
            "by_source": d["label_source"].value_counts().to_dict(),
            "by_layer": d["actor_type"].value_counts().to_dict(),
            "on_by_layer": d[d["on_topic"]]["actor_type"].value_counts().to_dict(),
            "by_lang_v5": d["lang_v5"].value_counts().to_dict(),
            "units_after_split": int((units["fold"] == f).sum()),
        })
    layer_mismatch = int((joined["actor_type"] != joined["layer"]).sum())
    return {
        "inputs": {"gold": str(GOLD_PATH.relative_to(PROJECT_ROOT)),
                   "recall": str(RECALL_PATH.relative_to(PROJECT_ROOT)),
                   "v5": str(V5_PATH.relative_to(PROJECT_ROOT)), "v1": str(V1_PATH.relative_to(PROJECT_ROOT))},
        "sanity": {
            "rows_in": len(labels), "rows_joined_v5": len(joined), "training_units": len(units),
            "parallel_docs": int((joined["lang_v5"] == "parallel").sum()),
            "nulls": {c: int(joined[c].isna().sum()) for c in
                      ("text", "label_topic", "n_keywords_self", "parent_keyword_pass", "lang_v5", "layer")},
            "parent_null_posts": int(joined.loc[joined["doc_type"] == "telegram_post",
                                                "parent_keyword_pass"].isna().sum()),
            "posts": int((joined["doc_type"] == "telegram_post").sum()),
            "stored_layer_ne_v5_layer": layer_mismatch,
            "stored_lang_ne_v5_lang": int((joined["language"] != joined["lang_v5"]).sum()),
        },
        "labels": {
            "by_source": {s: {"n": int((labels["label_source"] == s).sum()),
                              "on": int(labels.loc[labels["label_source"] == s, "on_topic"].sum())}
                          for s in LABEL_FILES},
            "on_by_confidence": {s: labels[(labels["label_source"] == s) & labels["on_topic"]]
                                 ["label_confidence"].value_counts().sort_index().to_dict()
                                 for s in LABEL_FILES},
            "by_lang_v5_layer_source": counts(joined, ["label_source", "actor_type", "lang_v5"]),
        },
        "frame_g": {
            "population_eligible_v1": len(incl), "population_pi_gt_0": len(frame_g_population(incl)),
            "gap_by_stratum": {k: int(v) for k, v in frame_g_gap(incl).items()},
            "strata": strata,
            "weights": {"min": round(float(wg.min()), 3), "max": round(float(wg.max()), 3),
                        "sum": round(float(wg.sum()), 3)},
            "kish_neff_by_layer": {lay: round(kish_neff(wg[gold["actor_type"] == lay]), 1)
                                   for lay in ("government", "blogger", "mass")},
            "kish_neff_all": round(kish_neff(wg), 1),
            "mc_check": mc_check_inclusion(incl, mc_runs) if mc_runs else None,
        },
        "frame_r": {
            "pool_10_280": {f"{a}|{b}": n for (a, b), n in RECALL_POOL_10_280.items()},
            "n_h": {f"{a}|{b}": int(n) for (a, b), n in Counter(zip(rec["actor_type"], rec["language"])).items()},
            "weight_by_cell": {f"{a}|{b}": round(float(w), 3) for (a, b), w in
                               wr.groupby([rec["actor_type"], rec["language"]]).first().items()},
            "gap": {f"{a}|{b}": n for (a, b), n in frame_r_gap(labels).items()},
            "kish_neff_by_layer": {lay: round(kish_neff(wr[rec["actor_type"] == lay]), 1)
                                   for lay in ("government", "blogger", "mass")},
            "kish_neff_all": round(kish_neff(wr), 1),
        },
        "folds": {"merges": merges, "cell_sizes": key.value_counts().to_dict(),
                  "cell_sizes_before_merge": raw_key.value_counts().to_dict(),
                  "merged_docs": {cell: labels.loc[raw_key == cell, ["doc_id_v3", "language", "label_topic"]]
                                  .to_dict("records") for cell in merges},
                  "table": fold_table, "group_violations": group_violations(units)},
        "features": {"allowed_inputs": list(ALLOWED_FEATURE_INPUTS),
                     "variants": ["with parent_keyword_pass", "without parent_keyword_pass"]},
        "model_config": MODEL_CONFIG,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Классификатор релевантности v0: подготовка")
    sub = parser.add_subparsers(dest="cmd", required=True)
    prep = sub.add_parser("prepare", help="сводка checkpoint 1 (без обучения)")
    prep.add_argument("--mc-runs", type=int, default=2000,
                      help="прогонов Монте-Карло для проверки π (0: без проверки)")
    prep.add_argument("--out", type=Path, default=SUMMARY_DIR / "checkpoint1_summary.json")
    return parser.parse_args(argv)


def to_jsonable(obj):
    """Ключи - строки, numpy-числа - обычные числа (для json). / JSON-ға келтіру."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def run_identity(repo: Path = PROJECT_ROOT) -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), "-c", "core.quotepath=off", *args], capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout

    tracked = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line]
    untracked = [line[3:] for line in git("status", "--porcelain", "--untracked-files=all").splitlines()
                 if line.startswith("??")]
    return {"git_commit": git("rev-parse", "HEAD").strip(), "git_dirty": bool(tracked),
            "dirty_paths": tracked, "untracked_paths": untracked,
            "code_clean": not any(p.startswith(("scripts/", "tests/")) for p in tracked + untracked)}


class StaleArtifact(RuntimeError):
    """Артефакт записан другим коммитом или незакоммиченным кодом - не переиспользуется."""


def artifact_is_current(recorded: dict | None, current: dict) -> bool:
    """
    Можно ли переиспользовать артефакт: записан коммитом HEAD (current) при чистом
    коде, и код чист сейчас. Нет run_identity (старый артефакт) - нельзя.
    """
    return (isinstance(recorded, dict) and recorded.get("git_commit") is not None
            and recorded.get("git_commit") == current.get("git_commit")
            and recorded.get("code_clean") is True and current.get("code_clean") is True)


def require_current(recorded: dict | None, what: str, recompute: str, *, current: dict | None = None) -> None:
    """Артефакт не текущий -> StaleArtifact с командой пересчёта. / Ескі артефакт - қате."""
    current = current if current is not None else run_identity()
    if not artifact_is_current(recorded, current):
        rec = recorded if isinstance(recorded, dict) else {}
        raise StaleArtifact(
            f"{what}: записан коммитом {str(rec.get('git_commit') or 'нет')[:7]} (код чист: {rec.get('code_clean')}), "
            f"HEAD {str(current.get('git_commit'))[:7]} (код чист: {current.get('code_clean')}) — "
            f"не переиспользуется; пересчитать: {recompute}")


def write_summary(summary: dict, out: Path) -> None:
    """Атомарная запись сводки JSON. Сводка без run_identity получает его в момент"""
    if "run_identity" not in summary:
        summary = {"run_identity": run_identity(), **summary}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_jsonable(summary), ensure_ascii=False, indent=1, default=str),
                   encoding="utf-8")
    tmp.replace(out)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.cmd == "prepare":
        # Выборщик пишет INFO на каждый прогон Монте-Карло - в CLI только WARNING и выше.
        logger.remove()
        logger.add(sys.stderr, level="WARNING", diagnose=False)
        write_summary(checkpoint1_summary(args.mc_runs), args.out)
        logger.warning("Сводка: {}", args.out)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
