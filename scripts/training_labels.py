from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from sklearn.model_selection import StratifiedGroupKFold

import build_wave2_sample as bws
import relevance_v0 as rv
import parquet_io as pio

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MANIFEST_PATH: Path = PROJECT_ROOT / "data" / "annotation" / "training_labels_manifest.json"
MANIFEST_VERSION = 1
KINDS: tuple[str, ...] = ("labels", "blind_wave2")
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
# Контракт результата: поля оценки должностного лица нет. / Нәтиже бағандары.
OUTPUT_COLUMNS: list[str] = [
    "label_source", "doc_id", "doc_id_v3", "actor_type", "language", "stratum_id", "text",
    "label_sentiment", "label_topic", "label_actor_confirmed", "labeled_by", "labeled_at",
    "label_confidence", "notes", "label_codeswitching", "on_topic", "design_pi", "design_weight",
]
# Выгрузка меток волны 2 в git (2026-10-21, вариант (A)): все позиции файла, id W2 и id v5 (у позиции
EXTRACT_SCHEMA = pa.schema([
    ("item_id", pa.string()), ("doc_id_v3", pa.string()), ("label_sentiment", pa.int64()),
    ("label_topic", pa.large_string()), ("label_confidence", pa.int64()),
    ("label_codeswitching", pa.large_string()), ("labeled_at", pa.large_string()),
])
EXTRACT_PATH: Path = PROJECT_ROOT / "data" / "annotation" / "wave2" / "wave2_training_labels_extract.parquet"


class LabelVersionError(ValueError):
    """Файл меток не той версии или не сходится с манифестом. / Белгі файлы манифеске сәйкес емес."""


# Проверка согласия v1.3 (2026-10-23): её метки - только для статистики согласия, не для обучения и выбора модели.
AGREEMENT_DIR_REL = "data/annotation/agreement_v13"
AGREEMENT_PREREG_NAME = "agreement_v13_preregistration.json"
AGREEMENT_IDS_NAME = "agreement_v13_doc_ids.txt"


def ids_sha256(text: str) -> str:
    """SHA-256 списка doc_id в каноническом виде (строка на id, LF): перевод строк копии на хеш не влияет."""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return hashlib.sha256("".join(f"{x}\n" for x in lines).encode("utf-8")).hexdigest()


def _in_agreement_dir(path) -> bool:
    return f"{AGREEMENT_DIR_REL}/" in str(path).replace("\\", "/").lower()


def agreement_doc_ids(root: Path = PROJECT_ROOT) -> set[str]:
    """doc_id выборки проверки согласия по записи; до жеребьёвки - пусто; список без записи или изменён - отказ."""
    folder = Path(root) / AGREEMENT_DIR_REL
    prereg = folder / AGREEMENT_PREREG_NAME
    sample = json.loads(prereg.read_text(encoding="utf-8")).get("sample") if prereg.is_file() else None
    if not sample:
        return set()
    ids_path = folder / AGREEMENT_IDS_NAME
    if not ids_path.is_file():
        raise LabelVersionError(f"проверка согласия: выборка записана, а списка {AGREEMENT_IDS_NAME} нет")
    text = ids_path.read_bytes().decode("utf-8")
    if ids_sha256(text) != sample.get("doc_ids_sha256"):
        raise LabelVersionError(f"проверка согласия: {AGREEMENT_IDS_NAME} ≠ записанному SHA-256")
    ids = {x.strip() for x in text.splitlines() if x.strip()}
    if len(ids) != sample.get("n"):
        raise LabelVersionError(f"проверка согласия: в списке {len(ids)} doc_id, в записи {sample.get('n')}")
    return ids


def refuse_agreement_labels(labels: pd.DataFrame, root: Path = PROJECT_ROOT) -> None:
    """Документ выборки проверки согласия среди меток для обучения - LabelVersionError (только счётчики)."""
    agreement = agreement_doc_ids(root)
    bad = labels["doc_id_v3"].astype(str).isin(agreement)
    if bad.any():
        raise LabelVersionError(f"документы проверки согласия v1.3 в метках для обучения: {int(bad.sum())} строк, "
                                f"файлы {sorted(labels.loc[bad, 'label_source'].unique())} — её метки только для "
                                f"статистики согласия")


def load_manifest(path: Path = MANIFEST_PATH) -> dict:
    """Манифест с проверкой структуры. / Манифест, құрылымы тексеріледі."""
    if not Path(path).is_file():
        raise LabelVersionError(f"нет манифеста {path}")
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("manifest_version") != MANIFEST_VERSION:
        raise LabelVersionError(f"манифест: версия {manifest.get('manifest_version')!r}, нужна {MANIFEST_VERSION}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise LabelVersionError("манифест: пустой список файлов")
    for key, entry in files.items():
        if entry.get("kind") not in KINDS:
            raise LabelVersionError(f"{key}: kind {entry.get('kind')!r} не из {KINDS}")
        if not entry.get("history"):
            raise LabelVersionError(f"{key}: нет истории перепроверок")
        if _in_agreement_dir(entry.get("path", "")):
            raise LabelVersionError(f"{key}: файл меток проверки согласия v1.3 — её метки только для статистики "
                                    f"согласия, не для обучения и выбора модели")
    return manifest


def _verify_sha(path: Path, expected: str, what: str) -> None:
    if not path.is_file():
        raise LabelVersionError(f"{what}: нет файла {path.name}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise LabelVersionError(f"{what}: SHA-256 {actual[:8]}… ≠ манифесту {expected[:8]}…")


def _check_types(path: Path, entry: dict, key: str) -> None:
    schema = pio.read_schema(path)
    wrong_types = {c: (str(schema.field(c).type) if c in schema.names else None)
                   for c, t in entry["label_arrow_types"].items()
                   if c not in schema.names or str(schema.field(c).type) != t}
    if wrong_types:
        raise LabelVersionError(f"{key}: Arrow-типы меток {wrong_types} ≠ манифесту")


def _read(path: Path, key: str) -> pd.DataFrame:
    try:
        return rv.read_labelled(path).to_pandas()
    except ValueError as exc:
        raise LabelVersionError(f"{key}: {exc}") from exc


def _plain(root: Path, key: str, entry: dict) -> pd.DataFrame:
    """Файл разметки gold / recall. / Белгілеу файлы."""
    path = root / entry["path"]
    _verify_sha(path, entry["sha256"], key)
    _check_types(path, entry, key)
    df = _read(path, key)
    return df.assign(label_codeswitching=None, design_pi=float("nan"), design_weight=float("nan"))


def _drift_item_ids(root: Path, key: str, entry: dict, items: pd.DataFrame) -> set[str]:
    """
    Позиции дрейфа по запечатанному списку: хеш = записанному, (позиция, документ) = карте,
    число = манифесту. Возвращает id W2 (наружу не печатаются).
    """
    drift = entry["drift"]
    sealed = json.loads((root / drift["path"]).read_text(encoding="utf-8"))
    commitment = bws.commitment(sealed["nonce"], sealed["lines"])
    if commitment != drift["commitment"]:
        raise LabelVersionError(f"{key}: запечатанный список дрейфа ≠ хешу pre-registration")
    listed = {(int(pos), uid) for uid, pos in (line.split("\t") for line in sealed["lines"])}
    mapped = items[items["kind"] == "drift"]
    in_map = {(int(p), str(s)) for p, s in zip(mapped["position"], mapped["source_id"])}
    if listed != in_map:
        raise LabelVersionError(f"{key}: позиции дрейфа в карте ≠ списку ({len(in_map)} и {len(listed)})")
    if len(listed) != drift["n_excluded"]:
        raise LabelVersionError(f"{key}: позиций дрейфа {len(listed)}, в манифесте {drift['n_excluded']}")
    return set(mapped["item_id"].astype(str))


def _extract_table(w2: pd.DataFrame, items: pd.DataFrame, known_v3: dict[str, str], key: str) -> pa.Table:
    """
    Строки выгрузки из файла волны 2 (все позиции, по id W2): id v5 - source_id карты, у позиции дрейфа -
    doc_id_v3 её документа золота (known_v3: doc_id -> doc_id_v3 файлов, загруженных раньше).
    """
    it = items.set_index("item_id")
    src = w2["doc_id"].map(it["source_id"]).astype(str)
    drift = (w2["doc_id"].map(it["kind"]) == "drift").to_numpy()
    v3 = src.where(~drift, src.map(known_v3))
    if v3.isna().any():
        raise LabelVersionError(f"{key}: документы дрейфа не найдены в файлах меток, загруженных раньше")
    frame = pd.DataFrame({"item_id": w2["doc_id"].astype(str).to_numpy(), "doc_id_v3": v3.to_numpy()})
    for col in EXTRACT_SCHEMA.names[2:]:
        frame[col] = w2[col].to_numpy()
    frame = frame.sort_values("item_id").reset_index(drop=True)
    return pa.Table.from_pandas(frame, schema=EXTRACT_SCHEMA, preserve_index=False)


def _check_extract(root: Path, key: str, entry: dict, w2: pd.DataFrame, items: pd.DataFrame,
                   known_v3: dict[str, str]) -> None:
    """Выгрузка в git: SHA-256, схема, строки и on-topic = манифесту; каждая позиция = файлу волны 2."""
    ex = entry.get("extract")
    if not ex:
        raise LabelVersionError(f"{key}: в манифесте нет выгрузки меток")
    path = root / ex["path"]
    _verify_sha(path, ex["sha256"], f"{key} (выгрузка)")
    committed = pio.read_table(path)
    if not committed.schema.equals(EXTRACT_SCHEMA):
        raise LabelVersionError(f"{key}: схема выгрузки ≠ EXTRACT_SCHEMA")
    rows = {r["item_id"]: r for r in committed.to_pylist()}
    try:
        n_on = sum(rv.parse_on_topic(r["label_topic"]) for r in rows.values())
    except ValueError as exc:
        raise LabelVersionError(f"{key} (выгрузка): {exc}") from exc
    if committed.num_rows != ex["rows"] or n_on != ex["on_topic"]:
        raise LabelVersionError(f"{key}: выгрузка {committed.num_rows} строк / {n_on} on-topic, "
                                f"в манифесте {ex['rows']} / {ex['on_topic']}")
    expected = {r["item_id"]: r for r in _extract_table(w2, items, known_v3, key).to_pylist()}
    mismatched = sum(rows.get(i) != r for i, r in expected.items()) + len(set(rows) - set(expected))
    if mismatched:
        raise LabelVersionError(f"{key}: выгрузка меток ≠ файлу волны 2: {mismatched} позиций")


def _wave2(root: Path, key: str, entry: dict, known_v3: dict[str, str]) -> pd.DataFrame:
    """Слепой файл волны 2: карта, сверка с выгрузкой, исключение дрейфа, слой и вес из выборки. / Толқын 2."""
    path = root / entry["path"]
    _verify_sha(path, entry["sha256"], key)
    _verify_sha(root / entry["items_map"]["path"], entry["items_map"]["sha256"], f"{key} (карта W2)")
    _verify_sha(root / entry["design"]["path"], entry["design"]["sha256"], f"{key} (выборка)")
    _check_types(path, entry, key)
    w2 = _read(path, key)
    items = pio.read_parquet(root / entry["items_map"]["path"])
    if len(w2) != len(items) or set(w2["doc_id"]) != set(items["item_id"]):
        raise LabelVersionError(f"{key}: строки файла ({len(w2)}) ≠ карте W2 ({len(items)})")
    drift_ids = _drift_item_ids(root, key, entry, items)
    _check_extract(root, key, entry, w2, items, known_v3)
    w2 = w2[~w2["doc_id"].isin(drift_ids)]
    w2 = w2.assign(doc_id_v3=w2["doc_id"].map(items.set_index("item_id")["source_id"]).astype(str))
    design = pio.read_parquet(root / entry["design"]["path"])
    if design["doc_id"].duplicated().any() or set(design["doc_id"]) != set(w2["doc_id_v3"]):
        raise LabelVersionError(f"{key}: документы выборки ({len(design)}) ≠ документам волны 2 ({len(w2)})")
    d = design.set_index("doc_id").reindex(w2["doc_id_v3"])
    layer = d["stratum"].str.split("|").str[0]
    if not layer.isin(LAYERS).all():
        raise LabelVersionError(f"{key}: слой страты вне {LAYERS}")
    return w2.assign(actor_type=layer.to_numpy(), language=None, stratum_id=d["stratum"].to_numpy(),
                     design_pi=d["pi"].to_numpy(dtype=float), design_weight=d["weight"].to_numpy(dtype=float))


def _check_counts(df: pd.DataFrame, entry: dict, key: str) -> None:
    n_on = int(df["on_topic"].sum())
    if len(df) != entry["rows"]:
        raise LabelVersionError(f"{key}: {len(df)} строк, в манифесте {entry['rows']}")
    if n_on != entry["on_topic"]:
        raise LabelVersionError(f"{key}: {n_on} on-topic, в манифесте {entry['on_topic']}")


def _finish(df: pd.DataFrame, key: str, entry: dict) -> pd.DataFrame:
    """label_source, on_topic, целые метки без пропусков, счётчики = манифесту."""
    df = df.copy()
    df["label_source"] = key
    missing = [c for c in OUTPUT_COLUMNS if c not in df.columns and c != "on_topic"]
    if missing:
        raise LabelVersionError(f"{key}: нет колонок {missing}")
    try:
        df["on_topic"] = df["label_topic"].map(rv.parse_on_topic).astype(bool)
    except ValueError as exc:
        raise LabelVersionError(f"{key}: {exc}") from exc
    for col in ("label_sentiment", "label_confidence"):
        n_missing = int(df[col].isna().sum())
        if n_missing:
            raise LabelVersionError(f"{key}: {n_missing} неразмеченных строк ({col} пуст)")
        df[col] = df[col].astype("int64")
    _check_counts(df, entry, key)
    return df[OUTPUT_COLUMNS]


def _v5_text(root: Path, manifest: dict, doc_ids: pd.Series) -> pd.Series:
    """text_v5 для doc_ids из корпуса, закреплённого в манифесте (SHA-256 и число строк файла). Нет"""
    v5 = manifest.get("v5")
    if not v5:
        raise LabelVersionError("манифест: нет записи о корпусе v5")
    path = root / v5["path"]
    _verify_sha(path, v5["sha256"], "v5")
    n_rows = pio.parquet_file(path).metadata.num_rows
    if n_rows != v5["rows"]:
        raise LabelVersionError(f"v5: {n_rows} строк, в манифесте {v5['rows']}")
    ids = pa.array(doc_ids.astype(str).tolist(), type=pio.read_schema(path).field("doc_id").type)
    found = pio.read_table(path, columns=["doc_id", "text"], filters=pc.field("doc_id").isin(ids)).to_pandas()
    if found["doc_id"].duplicated().any():
        raise LabelVersionError("v5: doc_id не уникален")
    text = doc_ids.astype(str).map(dict(zip(found["doc_id"], found["text"])))
    n_missing = int(text.map(lambda t: not isinstance(t, str)).sum())
    if n_missing:
        raise LabelVersionError(f"v5: нет документа или текста у {n_missing} строк")
    return text


def load_training_labels(manifest_path: Path = MANIFEST_PATH, *, root: Path = PROJECT_ROOT) -> pd.DataFrame:
    """Все файлы манифеста одной таблицей (колонки OUTPUT_COLUMNS, порядок файлов - манифеста)."""
    manifest = load_manifest(manifest_path)
    frames = []
    known_v3: dict[str, str] = {}
    for key, entry in manifest["files"].items():
        blind = entry["kind"] == "blind_wave2"
        df = _finish(_wave2(root, key, entry, known_v3) if blind else _plain(root, key, entry), key, entry)
        if not blind:
            known_v3.update(zip(df["doc_id"].astype(str), df["doc_id_v3"].astype(str)))
        frames.append(df)
    labels = pd.concat(frames, ignore_index=True)
    dup = labels["doc_id_v3"].duplicated(keep=False)
    if dup.any():
        raise LabelVersionError(f"doc_id_v3 повторяется: {int(dup.sum())} строк, файлы "
                                f"{sorted(labels.loc[dup, 'label_source'].unique())}")
    refuse_agreement_labels(labels, root)
    # Текст для обучения - text_v5 (2026-10-21); где у файла меток есть текст, он обязан совпасть.
    text_v5 = _v5_text(root, manifest, labels["doc_id_v3"])
    has_text = labels["text"].map(lambda t: isinstance(t, str))
    differs = has_text & (labels["text"].where(has_text, "") != text_v5)
    bad_text = int(differs.sum())
    if bad_text:
        raise LabelVersionError(f"текст файла меток ≠ text_v5: {bad_text} строк, файлы "
                                f"{sorted(labels.loc[differs, 'label_source'].unique())}")
    labels["text"] = text_v5.to_numpy()
    return labels


# Группы CV и фолды по всем файлам
# Малая ячейка «метка|источник|слой» сливается сначала с той же меткой другого источника (в этом
# порядке), затем с другой меткой того же источника. gold ↔ recall - как в relevance_v0.fold_strata.
MERGE_ORDER: dict[str, tuple[str, ...]] = {"gold": ("recall", "wave2"), "recall": ("gold", "wave2"),
                                           "wave2": ("gold", "recall")}


def near_dup_groups(labels: pd.DataFrame) -> pd.Series:
    ids = labels["doc_id_v3"].astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise ValueError("doc_id_v3 повторяется: группы не определены")
    sets = {d: bws.shingle_set(t) for d, t in zip(ids, labels["text"].tolist())}
    pairs = bws.near_duplicate_pairs(sets, sets.items())
    parent = {d: d for d in ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    members: dict[str, list[str]] = defaultdict(list)
    for d in ids:
        members[find(d)].append(d)
    name = {d: (f"neardup:{min(m)}" if len(m) > 1 else d) for m in members.values() for d in m}
    return pd.Series([name[d] for d in ids], index=labels.index, name="group", dtype=object)


def fold_strata(labels: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """
    Ключ стратификации «метка|источник|слой»; ячейка < relevance_v0.MIN_CELL сливается по MERGE_ORDER
    (наименьшая первой, при равенстве - по имени). Возвращает (ключ, {из: в}). / Стратификация кілті.
    """
    part = [labels["on_topic"].map({True: "on", False: "off"}).astype(object),
            labels["label_source"].astype(object), labels["actor_type"].astype(object)]
    key = part[0] + "|" + part[1] + "|" + part[2]
    merges: dict[str, str] = {}
    while True:
        sizes = key.value_counts()
        small = sizes[sizes < rv.MIN_CELL].sort_index().sort_values(kind="stable")
        if small.empty:
            return key, merges
        cell = small.index[0]
        label, source, layer = cell.split("|")
        other_label = "off" if label == "on" else "on"
        targets = [f"{label}|{s}|{layer}" for s in MERGE_ORDER[source]] + [f"{other_label}|{source}|{layer}"]
        target = next((t for t in targets if t in sizes.index), None)
        if target is None:
            raise ValueError(f"ячейке {cell} не с кем слиться в слое {layer}")
        merges[cell] = target
        key = key.where(key != cell, target)


def make_folds(labels: pd.DataFrame, n_splits: int = rv.N_FOLDS, seed: int = rv.FOLD_SEED) -> pd.Series:
    """
    Фолд каждой строки (индекс labels): StratifiedGroupKFold по fold_strata и near_dup_groups - ни одна
    группа почти-дубликатов не делится между фолдами; ни один документ не выбрасывается. / Әр жолдың фолды.
    """
    key, _ = fold_strata(labels)
    groups = near_dup_groups(labels)
    fold = np.full(len(labels), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(labels)), key, groups)):
        fold[test] = i
    return pd.Series(fold, index=labels.index, name="fold")


# Выгрузка меток волны 2
def build_wave2_extract(manifest_path: Path = MANIFEST_PATH, *, root: Path = PROJECT_ROOT) -> pa.Table:
    """
    Выгрузка из файла волны 2 манифеста (SHA-256 файла, карты и файлов меток сверяются; запись манифеста
    о самой выгрузке не читается). / Манифестегі толқын 2 файлынан үзінді.
    """
    if not Path(manifest_path).is_file():
        raise LabelVersionError(f"нет манифеста {manifest_path}")
    files = json.loads(Path(manifest_path).read_text(encoding="utf-8")).get("files") or {}
    blind = [(k, e) for k, e in files.items() if e.get("kind") == "blind_wave2"]
    if len(blind) != 1:
        raise LabelVersionError(f"манифест: файлов kind blind_wave2 {len(blind)}, нужен один")
    key, entry = blind[0]
    known_v3: dict[str, str] = {}
    for k, e in files.items():
        if e.get("kind") == "labels":
            _verify_sha(root / e["path"], e["sha256"], k)
            ids = pio.read_table(root / e["path"], columns=["doc_id", "doc_id_v3"]).to_pandas()
            known_v3.update(zip(ids["doc_id"].astype(str), ids["doc_id_v3"].astype(str)))
    path = root / entry["path"]
    _verify_sha(path, entry["sha256"], key)
    _verify_sha(root / entry["items_map"]["path"], entry["items_map"]["sha256"], f"{key} (карта W2)")
    return _extract_table(_read(path, key), pio.read_parquet(root / entry["items_map"]["path"]), known_v3, key)


def write_wave2_extract(out_path: Path = EXTRACT_PATH, manifest_path: Path = MANIFEST_PATH, *,
                        root: Path = PROJECT_ROOT) -> str:
    """Пишет выгрузку (файл уже есть - FileExistsError: выгрузка в git не перезаписывается). Схема файла"""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} уже есть")
    tbl = build_wave2_extract(manifest_path, root=root)
    tmp = out_path.with_name(out_path.name + ".tmp")
    pio.write_table(tbl, tmp)
    os.replace(tmp, out_path)
    if not pio.read_schema(out_path).equals(EXTRACT_SCHEMA):
        raise LabelVersionError(f"{out_path.name}: схема после записи ≠ EXTRACT_SCHEMA")
    return hashlib.sha256(out_path.read_bytes()).hexdigest()


if __name__ == "__main__":
    import argparse
    import sys

    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    parser = argparse.ArgumentParser(description="Метки для обучения: выгрузка меток волны 2")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="записать выгрузку меток волны 2 (без текста)")
    ex.add_argument("--out", type=Path, default=EXTRACT_PATH)
    args = parser.parse_args()
    digest = write_wave2_extract(args.out)
    t = pio.read_table(args.out)
    n_on = sum(rv.parse_on_topic(v) for v in t.column("label_topic").to_pylist())
    print(f"{args.out}: строк {t.num_rows}, on-topic {n_on}, SHA-256 {digest}")
