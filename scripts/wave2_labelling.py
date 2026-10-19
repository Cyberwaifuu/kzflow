"""
Файл разметки волны 2 (контрольная точка C) и второй проход каппы.
Толқын 2 белгілеу файлы және каппаның екінші өтуі.

  venv\\Scripts\\python scripts\\wave2_labelling.py drift-summary
  venv\\Scripts\\python scripts\\wave2_labelling.py build --date-mode full
  venv\\Scripts\\python scripts\\wave2_labelling.py kappa-pass2 --coder <имя>
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

import annotation_helpers as H
import build_wave2_sample as bws
import config as cfg
import relevance_v0 as rv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOLD_PATH: Path = H.SAMPLE_PARQUET          # рабочий файл; правило дрейфа его не читает (load_gold)
RECHECK_DIR: Path = H.ANNOTATION_DIR / "recheck"
DRIFT_RULE_COMMIT = "6f37eab"
DRIFT_RULE_LISTS: dict[str, str] = {
    "adhoc_fixes.csv": "8418a24eb2f23ded27f152bbe6b4cf5942abfe021e68774c1aa21baa891d4a4d",
    "adhoc_gold_topics.csv": "e2404f962f98e3315fdb1b84771edd5e78f9f68c91f56722bd7159f646567af0",
    "adhoc_kapitalkz.csv": "d1e00f51fb6e57bf2a1ffadb72c4e88a25f3ff5e0c80b004945b7afb68dcc800",
    "adhoc_kapitalkz_fix.csv": "3162a6c066c7a9458c9e2133d015f3453cdaf87433a3745d7e40c8bacb74cde5",
    "recheck_v1.1_gold.csv": "10d7abeef949b45783bca92f9ce8f5f752ea5fe216b2300fc9f4b0b483f8ecd9",
    "recheck_v1.1_recall.csv": "60abe2bb046a06f9f72e4b3637e6444f90e4d63111cf284ac9b9e27650f8a126",
}
GOLD_COMMIT = "8edec17"                      # = wave2_kappa.GOLD_COMMIT
GOLD_GIT_PATH = "data/annotation/sample_for_labeling.parquet"
GOLD_SHA256 = "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86"   # = wave2_kappa.RECORDED["gold"]
GOLD_COLUMNS = ["doc_id", "doc_id_v3", "actor_type", "language", "text", "date", "word_count", "label_topic",
                "label_sentiment"]
V5_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5.parquet"
LABELLING_DIR: Path = bws.WAVE2_DIR / "labelling"
LABELLING_NAME = "wave2_for_labeling.parquet"
ITEMS_SEALED_NAME = "wave2_items.parquet"
DRIFT_SEALED_NAME = "wave2_drift.json"
PASS2_MAP_NAME = "wave2_kappa_pass2_{coder}_map.parquet"
DRIFT_SEED = 20261009
DRIFT_POSITION_SEED = 20261010
DRIFT_N_ON = 10
DRIFT_N_OFF = 10
ITEM_FORMAT = "W2-{:04d}"
ITEM_RE = re.compile(r"^W2-\d{4}$")
PASS2_FORMAT = "K2-{:03d}"
DATE_MODES: tuple[str, ...] = ("none", "month", "full")
DRIFT_SCHEME = ("sha256(utf-8(nonce_hex + '\\n' + '\\n'.join(lines))); "
                "drift lines = '<gold uuid>\\t<position>' sorted by position")

LABELLING_SCHEMA = pa.schema(
    [("doc_id", pa.string()), ("text", pa.string()), ("date", pa.string()), ("word_count", pa.int64()),
     ("is_comment", pa.bool_())]
    + [(c, H.LABEL_ARROW_TYPES[c]) for c in H.LABEL_COLS]
    + [(c, H.WAVE2_ARROW_TYPES[c]) for c in H.WAVE2_LABEL_COLS]
)
LABELLING_COLUMNS: list[str] = LABELLING_SCHEMA.names

# Правило «затронут» (docs/WAVE2_DECISIONS_2026-10-05.md)
HEAT_RE = re.compile(r"тэц|\bтэс\b|теплоснаб|теплосет|отоплен|котельн|жылу|жылыт", re.I)
GRID_RE = re.compile(r"кегок|kegoc|\bгэс\b|\bаэс\b|\bвиэ\b|возобновля|генерац|электросет|электростанц|энергосистем|"
                     r"энергоблок|электр желі|электр станс|энергия өндір", re.I)
FUEL_PROD_RE = re.compile(r"добыч|нефтедобыч|\bнпз\b|нефтеперераб|мұнай өндір|газ өндір|месторожд|кен орн|"
                          r"экспорт нефти|мұнай экспорт", re.I)
SPEECH_RE = re.compile(r"[«»“”„\"]|сказал|заявил|отметил|подчеркнул|сообщил|по словам|деді|атап өтті|мәлімдеді|"
                       r"айтты|сөзінше", re.I)
KZ_ANCHOR_RE = re.compile(r"казахстан|қазақстан|\bрк\b|\bқр\b|\bkz\b|тенге|теңге|астан|алмат|шымкент|караган|"
                          r"қарағанды|нацбанк|ұлттық банк|акимат|әкімдік|\bаким|\bәкім|мажилис|мәжіліс|сенат|токаев|"
                          r"тоқаев|еаэс|самрук|енпф|бжзқ|\bмрп\b|\bаек\b", re.I)
TOUCHED_COLUMNS: tuple[str, ...] = ("T1_list", "T2_rereview", "a_heat_tariffs", "b_no_kz_anchor",
                                    "c_grid_generation", "d_fuel_production", "e_gov_official_speech")


class PinnedInputError(RuntimeError):
    """Закреплённый вход правила недоступен или его SHA-256 не совпадает. / Бекітілген кіріс жоқ немесе басқа."""


def _git_blob(commit: str, path: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(PROJECT_ROOT), "cat-file", "blob", f"{commit}:{path}"], capture_output=True)
    if proc.returncode != 0:
        raise PinnedInputError(f"git не отдал {commit}:{path}")
    return proc.stdout


def rule_list_bytes(source: Path | None = None) -> dict[str, bytes]:
    """
    Шесть списков правила (DRIFT_RULE_LISTS): из git на DRIFT_RULE_COMMIT или, если задан source, из этого
    каталога (тесты). SHA-256 каждого = закреплённому; нет файла или другой хеш - PinnedInputError. Другие
    """
    out: dict[str, bytes] = {}
    for name, sha in DRIFT_RULE_LISTS.items():
        if source is None:
            raw = _git_blob(DRIFT_RULE_COMMIT, f"data/annotation/recheck/{name}")
        else:
            path = Path(source) / name
            if not path.is_file():
                raise PinnedInputError(f"нет списка правила {name}")
            raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise PinnedInputError(f"список правила {name}: SHA-256 ≠ закреплённому")
        out[name] = raw
    return out


def listed_gold_ids(source: Path | None = None) -> set[str]:
    """doc_id шести закреплённых списков правила (rule_list_bytes). / Бекітілген тізімдердегі doc_id."""
    ids: set[str] = set()
    for raw in rule_list_bytes(source).values():
        frame = pd.read_csv(io.BytesIO(raw), dtype=str)
        if "doc_id" in frame.columns:
            ids |= set(frame["doc_id"].dropna())
    return ids


def gold_topic(value) -> str | None:
    topics = H.parse_topics(value)
    return topics[0] if topics else None


def matches(texts, pattern: re.Pattern) -> np.ndarray:
    """Поиск шаблона модулем re. Не pandas .str.contains: со строками pyarrow (pandas 3)"""
    return np.array([bool(pattern.search(t)) for t in texts], dtype=bool)


def drift_touched(gold: pd.DataFrame, listed: set[str]) -> pd.DataFrame:
    """Критерии «затронут» по документам золотого набора (True - исключён из пула)."""
    topic = gold["label_topic"].map(gold_topic)
    on = (topic != "off_topic").to_numpy()
    text = gold["text"].fillna("").astype(str).tolist()
    gov = (gold["actor_type"] == "government").to_numpy()
    return pd.DataFrame({
        "T1_list": gold["doc_id"].isin(listed).to_numpy(),
        "T2_rereview": gold["doc_id_v3"].isin([d for d, _ in bws.REREVIEW]).to_numpy(),
        "a_heat_tariffs": matches(text, HEAT_RE) | (topic == "tariffs").to_numpy(),
        "b_no_kz_anchor": on & ~matches(text, KZ_ANCHOR_RE),
        "c_grid_generation": matches(text, GRID_RE),
        "d_fuel_production": matches(text, FUEL_PROD_RE) | (topic == "fuel").to_numpy(),
        "e_gov_official_speech": gov & on & matches(text, SPEECH_RE),
    }, index=gold.index)


def select_drift(gold: pd.DataFrame, touched: pd.DataFrame, seed: int = DRIFT_SEED,
                 n_on: int = DRIFT_N_ON, n_off: int = DRIFT_N_OFF) -> list[str]:
    """n_on on-topic и n_off off-topic из незатронутых, простой случайной выборкой по uuid."""
    pool = gold[~touched.any(axis=1).to_numpy()]
    on = (pool["label_topic"].map(gold_topic) != "off_topic").to_numpy()
    pool_on, pool_off = pool[on].sort_values("doc_id"), pool[~on].sort_values("doc_id")
    if len(pool_on) < n_on or len(pool_off) < n_off:
        raise ValueError(f"пул мал: on-topic {len(pool_on)} < {n_on} или off-topic {len(pool_off)} < {n_off}")
    rng = np.random.default_rng(seed)
    pick_on = pool_on.iloc[sorted(rng.choice(len(pool_on), n_on, replace=False))]
    pick_off = pool_off.iloc[sorted(rng.choice(len(pool_off), n_off, replace=False))]
    return pick_on["doc_id"].tolist() + pick_off["doc_id"].tolist()


def drift_summary(gold: pd.DataFrame, touched: pd.DataFrame, selected: list[str]) -> dict:
    """Только счётчики (без текстов и id): правило, пул, отобранные. / Тек санауыштар."""
    sel = gold[gold["doc_id"].isin(selected)]
    topic = sel["label_topic"].map(gold_topic)

    def counts(series) -> dict:
        return {str(k): int(v) for k, v in series.value_counts().items()}
    return {"criteria": {c: int(touched[c].sum()) for c in TOUCHED_COLUMNS},
            "touched": int(touched.any(axis=1).sum()), "pool": int((~touched.any(axis=1)).sum()),
            "selected": {"n": int(len(sel)), "layer": counts(sel["actor_type"]), "topic": counts(topic),
                         "sentiment": counts(sel["label_sentiment"]), "language": counts(sel["language"])}}


# Сборка файла разметки
def display_date(value, mode: str) -> str:
    """Дата для показа по календарю Астаны: none - пусто, month - гггг-мм, full - гггг-мм-дд."""
    if mode not in DATE_MODES:
        raise ValueError(f"date mode {mode!r}: допустимо {DATE_MODES}")
    if mode == "none" or value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
    day = cfg.local_day(ts.to_pydatetime())
    return day[:7] if mode == "month" else day


def spread_positions(n_total: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """По одной позиции в каждом из k блоков подряд последовательности длины n_total."""
    if k == 0:
        return np.zeros(0, dtype=np.int64)
    return np.array([rng.choice(b) for b in np.array_split(np.arange(n_total), k)], dtype=np.int64)


def build_items(key: pd.DataFrame, wave2_rows: pd.DataFrame, gold_rows: pd.DataFrame, drift_ids: list[str],
                date_mode: str, seed: int = DRIFT_POSITION_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(файл разметки, соответствие позиций). key - doc_id и order волны 2; wave2_rows -"""
    w = key.sort_values("order")[["doc_id"]].merge(wave2_rows, on="doc_id", how="left", validate="one_to_one")
    if w["text"].isna().any():
        raise ValueError(f"нет текста у {int(w['text'].isna().sum())} документов волны 2")
    g = gold_rows.set_index("doc_id").loc[drift_ids].reset_index()
    n = len(w) + len(g)
    rng = np.random.default_rng(seed)
    drift_pos = spread_positions(n, len(g), rng)
    drift_order = rng.permutation(len(g))
    kind = np.array(["wave2"] * n, dtype=object)
    kind[drift_pos] = "drift"
    rows: list[dict] = [{}] * n
    source: list[str] = [""] * n
    wave2_pos = np.flatnonzero(kind == "wave2")
    for p, r in zip(wave2_pos, w.itertuples(index=False)):
        rows[p] = {"text": r.text, "date": r.date, "word_count": int(r.word_count),
                   "is_comment": r.source == "telegram_comment"}
        source[p] = r.doc_id
    for p, i in zip(drift_pos, drift_order):
        r = g.iloc[int(i)]
        rows[p] = {"text": r["text"], "date": r["date"], "word_count": int(r["word_count"]),
                   "is_comment": str(r["doc_id_v3"]).startswith("tgcomment_")}
        source[p] = r["doc_id"]
    labelling = pd.DataFrame(rows)
    labelling.insert(0, "doc_id", [ITEM_FORMAT.format(p + 1) for p in range(n)])
    labelling["date"] = [display_date(v, date_mode) for v in labelling["date"]]
    for c in [*H.LABEL_COLS, *H.WAVE2_LABEL_COLS]:
        labelling[c] = None
    items = pd.DataFrame({"item_id": labelling["doc_id"], "position": np.arange(n), "kind": kind,
                          "source_id": source})
    return labelling[LABELLING_COLUMNS], items


def indistinguishable(labelling: pd.DataFrame, items: pd.DataFrame) -> list[str]:
    """Чем строки дрейфа отличимы от строк волны 2 в файле разметки (пусто - ничем):"""
    problems = []
    if list(labelling.columns) != LABELLING_COLUMNS:
        problems.append(f"колонки {list(labelling.columns)} ≠ {LABELLING_COLUMNS}")
    bad_id = [i for i in labelling["doc_id"].astype(str) if not ITEM_RE.match(i)]
    if bad_id:
        problems.append(f"id не в формате W2-NNNN: {len(bad_id)}")
    labels = [c for c in [*H.LABEL_COLS, *H.WAVE2_LABEL_COLS] if c in labelling.columns]
    filled = int(labelling[labels].map(lambda v: not H.is_missing(v)).to_numpy().sum()) if labels else 0
    if filled:
        problems.append(f"непустых меток: {filled}")
    drift = items["kind"].to_numpy() == "drift"
    for c in ("text", "date", "word_count", "is_comment"):
        if c in labelling.columns:
            types_d = {type(v).__name__ for v in labelling.loc[drift, c]}
            types_w = {type(v).__name__ for v in labelling.loc[~drift, c]}
            if types_d and types_w and not types_d <= types_w:
                problems.append(f"{c}: типы у дрейфа {sorted(types_d)} ≠ {sorted(types_w)}")
    return problems


def write_labelling(labelling: pd.DataFrame, path: Path) -> None:
    """Новый файл разметки с закреплённой схемой; существующий не перезаписывается."""
    if path.exists():
        raise SystemExit(f"{path} уже есть — файл разметки не перезаписывается")
    path.parent.mkdir(parents=True, exist_ok=True)
    bws.write_parquet_checked(labelling, path, LABELLING_SCHEMA)


def seal_drift(items: pd.DataFrame, out_dir: Path, nonce: str | None = None) -> dict:
    """
    Соответствие позиций и список дрейфа с позициями - в sealed/; SHA-256 списка -
    в pre-registration (только дописывается). / Дрейф тізімін мөрлеу.
    """
    prereg_path = out_dir / bws.PREREG_PATH.name
    prereg = json.loads(prereg_path.read_text(encoding="utf-8")) if prereg_path.exists() else {}
    if "drift" in prereg:
        raise SystemExit(f"{prereg_path.name}: дрейф уже зарегистрирован, повторно не регистрируется")
    drift = items[items["kind"] == "drift"].sort_values("position")
    lines = [f"{s}\t{p}" for s, p in zip(drift["source_id"], drift["position"])]
    nonce = nonce or os.urandom(32).hex()
    sha = bws.commitment(nonce, lines)
    sealed = out_dir / bws.SEALED_DIRNAME
    sealed.mkdir(parents=True, exist_ok=True)
    (sealed / DRIFT_SEALED_NAME).write_text(json.dumps({"nonce": nonce, "scheme": DRIFT_SCHEME, "lines": lines},
                                                       ensure_ascii=False, indent=2), encoding="utf-8")
    items.to_parquet(sealed / ITEMS_SEALED_NAME, index=False)
    prereg["drift"] = {"sha256": sha, "n": len(lines), "scheme": DRIFT_SCHEME,
                       "sealed_file": f"{bws.SEALED_DIRNAME}/{DRIFT_SEALED_NAME}",
                       "rule": "docs/WAVE2_DECISIONS_2026-10-05.md", "seeds": {"selection": DRIFT_SEED,
                                                                               "positions": DRIFT_POSITION_SEED}}
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    stored = json.loads((sealed / DRIFT_SEALED_NAME).read_text(encoding="utf-8"))
    if bws.commitment(stored["nonce"], stored["lines"]) != sha:
        raise RuntimeError("хэш запечатанного списка дрейфа не сходится")
    return prereg


def kappa_pass2(labelling: pd.DataFrame, items: pd.DataFrame, kappa_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Файл второго прохода каппы: только её документы, в том же относительном порядке,
    тот же вид, пустые метки, новые id K2-NNN (по id первого прохода метки не найти).
    """
    kap = items[(items["kind"] == "wave2") & items["source_id"].isin(set(kappa_ids))].sort_values("position")
    if len(kap) != len(set(kappa_ids)):
        raise ValueError(f"в файле разметки найдено {len(kap)} из {len(set(kappa_ids))} документов каппы")
    rows = labelling.set_index("doc_id").loc[kap["item_id"]].reset_index()
    rows["doc_id"] = [PASS2_FORMAT.format(i + 1) for i in range(len(rows))]
    for c in [*H.LABEL_COLS, *H.WAVE2_LABEL_COLS]:
        rows[c] = None
    mapping = pd.DataFrame({"pass2_id": rows["doc_id"], "item_id": kap["item_id"].to_numpy(),
                            "source_id": kap["source_id"].to_numpy()})
    return rows[LABELLING_COLUMNS], mapping


# Команды / Командалар
def load_gold() -> pd.DataFrame:
    """
    Золото правила дрейфа - blob GOLD_COMMIT (SHA-256 = GOLD_SHA256), не рабочий GOLD_PATH: перепроверка v1.3
    меняет рабочий файл, а дрейф считается против c25bb1e5... (решение записано). Нет версии или другой хеш -
    """
    raw = _git_blob(GOLD_COMMIT, GOLD_GIT_PATH)
    if hashlib.sha256(raw).hexdigest() != GOLD_SHA256:
        raise PinnedInputError("золото: SHA-256 blob ≠ закреплённому")
    return pd.read_parquet(io.BytesIO(raw), columns=GOLD_COLUMNS)


def run_build(date_mode: str, out_dir: Path, smoke: bool) -> int:
    """Собрать файл разметки и запечатать дрейф. Без --smoke - только чистый код."""
    identity = rv.run_identity()
    if smoke and out_dir.resolve() == bws.WAVE2_DIR.resolve():
        raise SystemExit("--smoke пишет только во временный каталог (--out-dir)")
    if not smoke and not identity["code_clean"]:
        raise SystemExit(f"код не закоммичен: {identity['dirty_paths'] + identity['untracked_paths']}")
    key = pd.read_parquet(bws.WAVE2_DIR / bws.SAMPLE_PATH.name, columns=["doc_id", "order"])
    wave2_rows = pq.read_table(V5_PATH, columns=["doc_id", "text", "date", "word_count", "source"],
                               filters=[("doc_id", "in", key["doc_id"].tolist())]).to_pandas()
    gold = load_gold()
    touched = drift_touched(gold, listed_gold_ids())
    drift_ids = select_drift(gold, touched)
    labelling, items = build_items(key, wave2_rows, gold, drift_ids, date_mode)
    problems = indistinguishable(labelling, items)
    if problems:
        raise RuntimeError(f"строки дрейфа отличимы: {problems}")
    write_labelling(labelling, out_dir / "labelling" / LABELLING_NAME)
    prereg = seal_drift(items, out_dir)
    logger.success("Файл разметки: {} строк, дата {}; дрейф запечатан (SHA-256 {}…)", len(labelling), date_mode,
                   prereg["drift"]["sha256"][:12])
    return 0


def run_pass2(coder: str, out_dir: Path) -> int:
    """Файл второго прохода каппы для разметчика coder. / Екінші өту файлы."""
    if not re.fullmatch(r"[a-z0-9_]+", coder):
        raise SystemExit("--coder: латиница в нижнем регистре, цифры, «_»")
    sealed = out_dir / bws.SEALED_DIRNAME
    labelling = pd.read_parquet(out_dir / "labelling" / LABELLING_NAME)
    items = pd.read_parquet(sealed / ITEMS_SEALED_NAME)
    kappa = json.loads((sealed / bws.KAPPA_SEALED_NAME).read_text(encoding="utf-8"))["doc_ids"]
    rows, mapping = kappa_pass2(labelling, items, kappa)
    write_labelling(rows, out_dir / "labelling" / f"wave2_kappa_pass2_{coder}.parquet")
    mapping.to_parquet(sealed / PASS2_MAP_NAME.format(coder=coder), index=False)
    logger.success("Второй проход каппы для {}: {} документов", coder, len(rows))
    return 0


# Заморозка меток основного разметчика
# Решение 2026-10-17: снимок меток волны 2 и журнала событий - после конца
# волны, до любой правки при перепроверке и до показа меток второго разметчика. Каппа и
FROZEN_DIRNAME = "frozen"
FROZEN_NAME = "wave2_for_labeling_frozen.parquet"
FROZEN_EVENTS_NAME = "wave2_for_labeling_frozen.events.jsonl"
FROZEN_RECORD_PATH: Path = bws.WAVE2_DIR / "wave2_frozen_labels.json"


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze_labels(labelling_path: Path = LABELLING_DIR / LABELLING_NAME,
                  events_path: Path = LABELLING_DIR / "wave2_for_labeling.events.jsonl",
                  frozen_dir: Path = LABELLING_DIR / FROZEN_DIRNAME, record_path: Path = FROZEN_RECORD_PATH) -> dict:
    """Снимок меток: копии файла разметки и журнала событий (один раз) и запись их SHA-256."""
    labels = pd.read_parquet(labelling_path, columns=["doc_id", "label_sentiment"])
    left = int(labels["label_sentiment"].isna().sum())
    if left or labels.empty:
        raise SystemExit(f"волна 2 не закончена (не размечено {left}) — снимок только после неё")
    if record_path.exists() or (frozen_dir / FROZEN_NAME).exists():
        raise SystemExit(f"{record_path.name}: снимок уже есть — пишется один раз")
    frozen_dir.mkdir(parents=True, exist_ok=True)
    (frozen_dir / FROZEN_NAME).write_bytes(labelling_path.read_bytes())
    (frozen_dir / FROZEN_EVENTS_NAME).write_bytes(events_path.read_bytes())
    record = {"rule": "docs/WAVE2_DECISIONS_2026-10-05.md (снимок меток для каппы и дрейфа)",
              "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
              "labels_file": FROZEN_NAME, "labels_sha256": _sha256(frozen_dir / FROZEN_NAME),
              "events_file": FROZEN_EVENTS_NAME, "events_sha256": _sha256(frozen_dir / FROZEN_EVENTS_NAME),
              "n_items": len(labels), "events_time": "Unix epoch seconds (time.time()), UTC"}
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def verify_frozen(frozen_dir: Path = LABELLING_DIR / FROZEN_DIRNAME, record_path: Path = FROZEN_RECORD_PATH) -> bool:
    """Снимок есть, и его копии совпадают с записанными SHA-256."""
    if not record_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    files = [(frozen_dir / record["labels_file"], record["labels_sha256"]),
             (frozen_dir / record["events_file"], record["events_sha256"])]
    return all(p.is_file() and _sha256(p) == sha for p, sha in files)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("drift-summary", help="правило дрейфа и состав отбора: только счётчики")
    b = sub.add_parser("build", help="собрать файл разметки волны 2 и запечатать дрейф")
    b.add_argument("--date-mode", choices=DATE_MODES, required=True)
    b.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
    b.add_argument("--smoke", action="store_true", help="незакоммиченный код, только временный --out-dir")
    k = sub.add_parser("kappa-pass2", help="файл второго прохода каппы")
    k.add_argument("--coder", required=True)
    k.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
    sub.add_parser("freeze", help="снимок меток волны 2 и журнала событий (после конца волны, один раз)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "drift-summary":
        gold = load_gold()
        touched = drift_touched(gold, listed_gold_ids())
        print(json.dumps(drift_summary(gold, touched, select_drift(gold, touched)), ensure_ascii=False, indent=2))
        return 0
    if args.command == "build":
        return run_build(args.date_mode, args.out_dir, args.smoke)
    if args.command == "freeze":
        print(json.dumps(freeze_labels(), ensure_ascii=False, indent=2))
        return 0
    return run_pass2(args.coder, args.out_dir)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
