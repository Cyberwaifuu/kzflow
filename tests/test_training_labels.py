# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

import _untracked_data as ud  # noqa: E402
import parquet_io as pio  # noqa: E402

try:
    import training_labels as TL  # noqa: E402
except ImportError:
    TL = None

OWNER = "tests/test_training_labels.py"
SOURCE = PROJECT_ROOT / "scripts" / "training_labels.py"
FAILURES: list[str] = []
QUIET = False

# Контракт результата (переписан вручную): поля оценки должностного лица в нём нет.
OUTPUT_COLUMNS = ["label_source", "doc_id", "doc_id_v3", "actor_type", "language", "stratum_id", "text",
                  "label_sentiment", "label_topic", "label_actor_confirmed", "labeled_by", "labeled_at",
                  "label_confidence", "notes", "label_codeswitching", "on_topic", "design_pi", "design_weight"]
LABEL_TYPES = {"label_sentiment": "int64", "label_topic": "large_string", "label_actor_confirmed": "large_string",
               "labeled_by": "large_string", "labeled_at": "large_string", "label_confidence": "int64",
               "notes": "large_string"}
WAVE2_TYPES = {**LABEL_TYPES, "label_codeswitching": "large_string"}

# Записанные версии меток для обучения (WAVE2_DECISIONS, открытая задача 3, 2026-10-21) и счётчики
REAL = {
    "gold": {"path": "data/annotation/sample_for_labeling.parquet",
             "sha256": "de70b29c660d6eaa19c416569427b3e5b845fff8a0fd6e87f474f125e3aa93e3", "rows": 500, "on_topic": 247},
    "recall": {"path": "data/annotation/filter_rejected_sample_2026-09-10.parquet",
               "sha256": "f718ef347d8d203c60d5dbe619012cb0cc911566ed730d58c2d474a7aca163e0", "rows": 120, "on_topic": 20},
    "wave2": {"path": "data/annotation/wave2/labelling/backups/"
                      "wave2_for_labeling_v1.3_training_labels_20261021_named_benefit.parquet",
              "sha256": "b4809ed95aeb4d6618b39f847e17e3838c98a0f75ca4d1a46f358a5b29615490", "rows": 1482, "on_topic": 455},
}
REAL_DRIFT = {"commitment": "c89b3f2fc5eb5b19b9809448ab0ce195af55faf0b02e20d61e0648cf4c152160", "n_excluded": 20}
REAL_EXTRACT = {"path": "data/annotation/wave2/wave2_training_labels_extract.parquet", "rows": 1502, "on_topic": 466}
# Корпус v5 (docs/REBUILD.md, отчёт сборки data/filtered/all_documents_v5_report.json, коммит 5503119).
REAL_V5_PATH = "data/filtered/all_documents_v5.parquet"
REAL_V5_ROWS = 283093
REAL_V5_RUN_ID = "2026-10-01_042952_19a349"


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raises(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - тип проверяет вызывающий
        return exc
    return None


# Синтетические файлы (схемы - как у настоящих)
GOLD_SCHEMA = pa.schema([
    ("doc_id", pa.large_string()), ("doc_id_v3", pa.large_string()), ("actor_type", pa.large_string()),
    ("language", pa.large_string()), ("is_codeswitched", pa.bool_()), ("date", pa.large_string()),
    ("channel_or_portal", pa.large_string()), ("text", pa.large_string()), ("char_length", pa.int64()),
    ("word_count", pa.int64()), ("stratum_id", pa.large_string()), ("label_sentiment", pa.int64()),
    ("label_topic", pa.large_string()), ("label_actor_confirmed", pa.large_string()), ("labeled_by", pa.large_string()),
    ("labeled_at", pa.large_string()), ("label_confidence", pa.int64()), ("notes", pa.large_string())])
RECALL_SCHEMA = GOLD_SCHEMA.append(pa.field("sampled_reason", pa.large_string()))
WAVE2_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("text", pa.string()), ("date", pa.string()), ("word_count", pa.int64()),
    ("is_comment", pa.bool_()), ("label_sentiment", pa.int64()), ("label_topic", pa.large_string()),
    ("label_actor_confirmed", pa.large_string()), ("labeled_by", pa.large_string()), ("labeled_at", pa.large_string()),
    ("label_confidence", pa.int64()), ("notes", pa.large_string()), ("label_codeswitching", pa.large_string())])
ITEMS_SCHEMA = pa.schema([("item_id", pa.large_string()), ("position", pa.int64()), ("kind", pa.large_string()),
                          ("source_id", pa.large_string())])
SAMPLE_SCHEMA = pa.schema([("doc_id", pa.string()), ("stratum", pa.string()), ("N_h", pa.int64()), ("n_h", pa.int64()),
                           ("pi", pa.float64()), ("weight", pa.float64()), ("order", pa.int64())])
NONCE = "ab" * 32


def gold_rows() -> list[dict]:
    def row(uid, v3, actor, lang, topics, sent, conf, text):
        return {"doc_id": uid, "doc_id_v3": v3, "actor_type": actor, "language": lang, "is_codeswitched": False,
                "date": "2026-03-01", "channel_or_portal": "@ch", "text": text, "char_length": len(text),
                "word_count": len(text.split()), "stratum_id": f"{actor}_{lang}", "label_sentiment": sent,
                "label_topic": json.dumps(topics), "label_actor_confirmed": actor[:3], "labeled_by": "owner",
                "labeled_at": "2026-10-21T01:00:00", "label_confidence": conf, "notes": ""}
    return [row("g-0001", "tgpost_@gov:1", "government", "ru", ["inflation"], 1, 3, "Инфляция замедлилась"),
            row("g-0002", "tgpost_@mass:2", "mass", "kz", ["off_topic"], 0, 2, "Футбол"),
            row("g-0003", "tgcomment_@mass:3", "mass", "ru", ["wages", "other"], -1, 3, "Зарплаты не растут"),
            row("g-0004", "tgpost_@blog:4", "blogger", "ru", ["off_topic"], 0, 3, "Погода")]


def recall_rows() -> list[dict]:
    base = gold_rows()[:2]
    out = []
    for r, (uid, v3, topics, sent) in zip(base, (("r-1", "tgcomment_@mass:10", ["off_topic"], 0),
                                                 ("r-2", "tgpost_@gov:11", ["tariffs"], -1))):
        out.append({**r, "doc_id": uid, "doc_id_v3": v3, "label_topic": json.dumps(topics), "label_sentiment": sent,
                    "sampled_reason": "keyword_rejected"})
    return out


# W2-0003 - позиция дрейфа (документ золота g-0002); остальные - выборка волны 2.
ITEMS = [("W2-0001", 0, "wave2", "tgpost_@mass:20"), ("W2-0002", 1, "wave2", "tgcomment_@blog:21"),
         ("W2-0003", 2, "drift", "g-0002"), ("W2-0004", 3, "wave2", "tgpost_@gov:22"),
         ("W2-0005", 4, "wave2", "tgpost_@mass:23"), ("W2-0006", 5, "wave2", "tgcomment_@mass:24")]
WAVE2_LABELS = {"W2-0001": (["inflation"], -1, 3, None), "W2-0002": (["off_topic"], 0, 2, "no"),
                "W2-0003": (["currency"], 1, 3, None), "W2-0004": (["fuel"], 1, 2, None),
                "W2-0005": (["off_topic"], 0, 3, None), "W2-0006": (["wages"], -1, 1, "yes")}
SAMPLE = [("tgpost_@mass:20", "mass|rej|B0|other|normal", 1000, 10, 0.01, 100.0, 0),
          ("tgcomment_@blog:21", "blogger|pass|B4|other|normal", 500, 10, 0.02, 50.0, 1),
          ("tgpost_@gov:22", "government|rej|B2|kz|normal", 400, 10, 0.025, 40.0, 2),
          ("tgpost_@mass:23", "mass|pass|B1|other|normal", 2000, 10, 0.005, 200.0, 3),
          ("tgcomment_@mass:24", "mass|*|*|*|cs_scan", 300, 10, 1 / 30, 30.0, 4)]


def wave2_rows() -> list[dict]:
    # У W2-0005 текста в файле меток нет: текст для обучения - text_v5 (решение 2026-10-21).
    return [{"doc_id": i, "text": None if i == "W2-0005" else f"текст {i}", "date": "", "word_count": 2,
             "is_comment": src.startswith("tgcomment"),
             "label_sentiment": WAVE2_LABELS[i][1], "label_topic": json.dumps(WAVE2_LABELS[i][0]),
             "label_actor_confirmed": None, "labeled_by": "owner", "labeled_at": "2026-10-21T01:00:00",
             "label_confidence": WAVE2_LABELS[i][2], "notes": "", "label_codeswitching": WAVE2_LABELS[i][3]}
            for i, _, _, src in ITEMS]


def write_parquet(rows: list[dict], schema: pa.Schema, path: Path) -> None:
    pio.write_table(pa.Table.from_pylist(rows, schema=schema), path)


# Выгрузка меток волны 2 (решение 2026-10-21, вариант (A)): id W2, id v5, метки, labeled_at; без текста.
EXTRACT_SCHEMA = pa.schema([("item_id", pa.string()), ("doc_id_v3", pa.string()), ("label_sentiment", pa.int64()),
                            ("label_topic", pa.large_string()), ("label_confidence", pa.int64()),
                            ("label_codeswitching", pa.large_string()), ("labeled_at", pa.large_string())])
EXTRACT_V3 = {"W2-0001": "tgpost_@mass:20", "W2-0002": "tgcomment_@blog:21", "W2-0003": "tgpost_@mass:2",
              "W2-0004": "tgpost_@gov:22", "W2-0005": "tgpost_@mass:23", "W2-0006": "tgcomment_@mass:24"}


def extract_rows() -> list[dict]:
    return [{"item_id": i, "doc_id_v3": EXTRACT_V3[i], "label_sentiment": WAVE2_LABELS[i][1],
             "label_topic": json.dumps(WAVE2_LABELS[i][0]), "label_confidence": WAVE2_LABELS[i][2],
             "label_codeswitching": WAVE2_LABELS[i][3], "labeled_at": "2026-10-21T01:00:00"} for i, *_ in ITEMS]


V5_SCHEMA = pa.schema([("doc_id", pa.large_string()), ("text", pa.large_string())])


def v5_rows() -> list[dict]:
    """Корпус-образец: тексты всех документов меток (позиция дрейфа - это g-0002) и два лишних документа."""
    rows = [{"doc_id": r["doc_id_v3"], "text": r["text"]} for r in gold_rows() + recall_rows()]
    rows += [{"doc_id": EXTRACT_V3[i], "text": f"текст {i}"} for i, _, kind, _ in ITEMS if kind == "wave2"]
    return rows + [{"doc_id": "tgpost_@other:1", "text": "лишний"}, {"doc_id": "tgpost_@other:2", "text": "ещё"}]


def drift_commitment(lines: list[str]) -> str:
    return hashlib.sha256((NONCE + "\n" + "\n".join(lines)).encode("utf-8")).hexdigest()


def write_fixture(root: Path, *, drift_lines: list[str] | None = None) -> dict:
    """Пишет файлы и манифест в root; возвращает манифест (счётчики - литералы)."""
    root.mkdir(parents=True, exist_ok=True)
    write_parquet(gold_rows(), GOLD_SCHEMA, root / "gold.parquet")
    write_parquet(recall_rows(), RECALL_SCHEMA, root / "recall.parquet")
    write_parquet(wave2_rows(), WAVE2_SCHEMA, root / "w2.parquet")
    write_parquet([dict(zip(ITEMS_SCHEMA.names, r)) for r in ITEMS], ITEMS_SCHEMA, root / "items.parquet")
    write_parquet([dict(zip(SAMPLE_SCHEMA.names, r)) for r in SAMPLE], SAMPLE_SCHEMA, root / "sample.parquet")
    write_parquet(extract_rows(), EXTRACT_SCHEMA, root / "extract.parquet")
    write_parquet(v5_rows(), V5_SCHEMA, root / "v5.parquet")
    lines = ["g-0002\t2"] if drift_lines is None else drift_lines
    (root / "drift.json").write_text(json.dumps({"nonce": NONCE, "scheme": "test", "lines": lines}), encoding="utf-8")
    hist = [{"commit": "0000000", "codebook": "1.3", "what": "test"}]
    manifest = {"manifest_version": 1,
                "v5": {"path": "v5.parquet", "sha256": sha(root / "v5.parquet"), "rows": 13,
                       "rebuild": {"command": "test", "commit": "0000000"}},
                "files": {
        "gold": {"kind": "labels", "path": "gold.parquet", "sha256": sha(root / "gold.parquet"), "rows": 4, "on_topic": 2,
                 "label_arrow_types": LABEL_TYPES, "history": hist},
        "recall": {"kind": "labels", "path": "recall.parquet", "sha256": sha(root / "recall.parquet"), "rows": 2,
                   "on_topic": 1, "label_arrow_types": LABEL_TYPES, "history": hist},
        "wave2": {"kind": "blind_wave2", "path": "w2.parquet", "sha256": sha(root / "w2.parquet"), "rows": 5,
                  "on_topic": 3, "label_arrow_types": WAVE2_TYPES,
                  "items_map": {"path": "items.parquet", "sha256": sha(root / "items.parquet")},
                  "drift": {"path": "drift.json", "commitment": drift_commitment(["g-0002\t2"]), "n_excluded": 1},
                  "design": {"path": "sample.parquet", "sha256": sha(root / "sample.parquet")},
                  "extract": {"path": "extract.parquet", "sha256": sha(root / "extract.parquet"), "rows": 6, "on_topic": 4},
                  "history": hist}}}
    write_manifest(root, manifest)
    return manifest


def write_manifest(root: Path, manifest: dict) -> Path:
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load(mod, root: Path):
    return mod.load_training_labels(root / "manifest.json", root=root)


# Группы
def t1_synthetic(mod, base: Path) -> None:
    root = base / "t1"
    write_fixture(root)
    exc = raises(lambda: load(mod, root))
    check(exc is None, f"T1 синтетический манифест загружается{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    df = load(mod, root)
    check(len(df) == 11 and df["label_source"].value_counts().to_dict() == {"wave2": 5, "gold": 4, "recall": 2},
          "T1 строки по источникам: gold 4, recall 2, wave2 5 (позиция дрейфа исключена)")
    on = df.groupby("label_source")["on_topic"].sum().to_dict()
    check(on == {"gold": 2, "recall": 1, "wave2": 3}, f"T1 on-topic по источникам 2 / 1 / 3: {on}")
    w2 = df[df["label_source"] == "wave2"].set_index("doc_id")
    check(sorted(w2.index) == ["W2-0001", "W2-0002", "W2-0004", "W2-0005", "W2-0006"],
          "T1 волна 2: W2-0003 (дрейф) исключён, остальные пять на месте")
    check(w2["doc_id_v3"].to_dict() == {"W2-0001": "tgpost_@mass:20", "W2-0002": "tgcomment_@blog:21",
                                        "W2-0004": "tgpost_@gov:22", "W2-0005": "tgpost_@mass:23",
                                        "W2-0006": "tgcomment_@mass:24"}, "T1 волна 2: doc_id_v3 = source_id карты")
    check((df["doc_id"] == "g-0002").sum() == 1 and df.loc[df["doc_id"] == "g-0002", "label_source"].tolist() == ["gold"],
          "T1 документ дрейфа остаётся одной строкой — меткой золота")
    check(w2["actor_type"].to_dict() == {"W2-0001": "mass", "W2-0002": "blogger", "W2-0004": "government",
                                         "W2-0005": "mass", "W2-0006": "mass"}, "T1 слой волны 2 — из страты выборки")
    check(w2["design_weight"].to_dict() == {"W2-0001": 100.0, "W2-0002": 50.0, "W2-0004": 40.0, "W2-0005": 200.0,
                                            "W2-0006": 30.0} and abs(w2.at["W2-0004", "design_pi"] - 0.025) < 1e-12,
          "T1 вес и π дизайна волны 2 — из выборки")
    other = df[df["label_source"] != "wave2"]
    check(other["design_weight"].isna().all() and other["design_pi"].isna().all()
          and other["label_codeswitching"].isna().all(), "T1 у золота и отказов нет веса дизайна и code-switching")
    check(w2.at["W2-0006", "label_codeswitching"] == "yes" and w2.at["W2-0002", "label_codeswitching"] == "no",
          "T1 code-switching волны 2 перенесён")
    check(df.set_index("doc_id")["label_sentiment"].to_dict() == {
        "g-0001": 1, "g-0002": 0, "g-0003": -1, "g-0004": 0, "r-1": 0, "r-2": -1,
        "W2-0001": -1, "W2-0002": 0, "W2-0004": 1, "W2-0005": 0, "W2-0006": -1}, "T1 тональность каждой строки")
    check(str(df["label_sentiment"].dtype) == "int64" and str(df["label_confidence"].dtype) == "int64"
          and str(df["on_topic"].dtype) == "bool", "T1 типы: тональность и уверенность int64, on_topic bool")
    check(df["doc_id_v3"].is_unique, "T1 doc_id_v3 уникален")
    v5 = {r["doc_id"]: r["text"] for r in v5_rows()}
    check(df.set_index("doc_id_v3")["text"].to_dict() == {d: v5[d] for d in df["doc_id_v3"]},
          "T1 текст каждой строки — text_v5")
    check(w2.at["W2-0005", "text"] == "текст W2-0005", "T1 нет текста в файле меток → text_v5 (W2-0005)")


def refusal_cases(base: Path) -> list[tuple[str, str, Path]]:
    """(название, файл в сообщении, корень) - каждый корень ломает ровно одну вещь."""
    cases = []

    def case(name: str, key: str, edit) -> None:
        root = base / f"t2_{len(cases):02d}"
        manifest = write_fixture(root)
        edit(root, manifest)
        write_manifest(root, manifest)
        cases.append((name, key, root))

    def flip(h: str) -> str:
        return ("0" if h[0] != "0" else "1") + h[1:]

    case("чужой SHA-256 файла меток", "gold", lambda r, m: m["files"]["gold"].update(sha256=flip(m["files"]["gold"]["sha256"])))
    case("чужой SHA-256 карты", "wave2",
         lambda r, m: m["files"]["wave2"]["items_map"].update(sha256=flip(m["files"]["wave2"]["items_map"]["sha256"])))
    case("чужой SHA-256 выборки", "wave2",
         lambda r, m: m["files"]["wave2"]["design"].update(sha256=flip(m["files"]["wave2"]["design"]["sha256"])))
    case("неверное число строк", "gold", lambda r, m: m["files"]["gold"].update(rows=5))
    case("неверное on-topic", "wave2", lambda r, m: m["files"]["wave2"].update(on_topic=2))
    case("хеш дрейфа ≠ записанному", "wave2",
         lambda r, m: m["files"]["wave2"]["drift"].update(commitment=flip(m["files"]["wave2"]["drift"]["commitment"])))
    case("число исключённых ≠ манифесту", "wave2", lambda r, m: m["files"]["wave2"]["drift"].update(n_excluded=2))

    def retype(r, m):
        t = pio.read_table(r / "gold.parquet")
        i = t.schema.get_field_index("label_confidence")
        pio.write_table(t.set_column(i, pa.field("label_confidence", pa.float64()), t.column(i).cast(pa.float64())),
                       r / "gold.parquet")
        m["files"]["gold"]["sha256"] = sha(r / "gold.parquet")
    case("не тот Arrow-тип метки", "gold", retype)

    def drift_position(r, m):
        lines = ["g-0002\t3"]
        (r / "drift.json").write_text(json.dumps({"nonce": NONCE, "scheme": "test", "lines": lines}), encoding="utf-8")
        m["files"]["wave2"]["drift"]["commitment"] = drift_commitment(lines)
    case("позиция дрейфа ≠ карте", "wave2", drift_position)

    def drift_doc(r, m):
        lines = ["g-0009\t2"]
        (r / "drift.json").write_text(json.dumps({"nonce": NONCE, "scheme": "test", "lines": lines}), encoding="utf-8")
        m["files"]["wave2"]["drift"]["commitment"] = drift_commitment(lines)
    case("документ дрейфа ≠ карте", "wave2", drift_doc)

    def sample_missing(r, m):
        write_parquet([dict(zip(SAMPLE_SCHEMA.names, s)) for s in SAMPLE[:-1]], SAMPLE_SCHEMA, r / "sample.parquet")
        m["files"]["wave2"]["design"]["sha256"] = sha(r / "sample.parquet")
    case("документ волны 2 без строки в выборке", "wave2", sample_missing)

    def w2_missing_row(r, m):
        write_parquet(wave2_rows()[:-1], WAVE2_SCHEMA, r / "w2.parquet")
        m["files"]["wave2"]["sha256"] = sha(r / "w2.parquet")
    case("строки файла волны 2 ≠ карте", "wave2", w2_missing_row)

    def duplicate(r, m):
        rows = recall_rows()
        rows[0]["doc_id_v3"] = "tgpost_@gov:1"
        write_parquet(rows, RECALL_SCHEMA, r / "recall.parquet")
        m["files"]["recall"]["sha256"] = sha(r / "recall.parquet")
    case("doc_id_v3 в двух файлах", "recall", duplicate)

    def unlabelled(r, m):
        rows = gold_rows()
        rows[1]["label_sentiment"] = None
        write_parquet(rows, GOLD_SCHEMA, r / "gold.parquet")
        m["files"]["gold"]["sha256"] = sha(r / "gold.parquet")
    case("неразмеченная строка", "gold", unlabelled)

    def no_key(r, m):
        pio.write_table(pio.read_table(r / "gold.parquet").drop_columns(["doc_id_v3"]), r / "gold.parquet")
        m["files"]["gold"]["sha256"] = sha(r / "gold.parquet")
    case("файл меток без колонки doc_id_v3", "gold", no_key)

    def extract_edit(change, **counts):
        def edit(r, m):
            rows = extract_rows()
            change(rows)
            write_parquet(rows, EXTRACT_SCHEMA, r / "extract.parquet")
            m["files"]["wave2"]["extract"].update(sha256=sha(r / "extract.parquet"), **counts)
        return edit
    case("выгрузка: другая тональность", "wave2", extract_edit(lambda rows: rows[4].update(label_sentiment=1)))
    case("выгрузка: другой labeled_at", "wave2", extract_edit(lambda rows: rows[0].update(labeled_at="2026-10-21T02:00:00")))
    case("выгрузка: нет строки (счётчики манифеста подогнаны)", "wave2",
         extract_edit(lambda rows: rows.pop(), rows=5, on_topic=3))
    case("выгрузка: у позиции дрейфа не id v5 документа золота", "wave2",
         extract_edit(lambda rows: rows[2].update(doc_id_v3="g-0002")))
    case("чужой SHA-256 выгрузки", "wave2",
         lambda r, m: m["files"]["wave2"]["extract"].update(sha256=flip(m["files"]["wave2"]["extract"]["sha256"])))
    case("выгрузка: on-topic ≠ манифесту", "wave2", lambda r, m: m["files"]["wave2"]["extract"].update(on_topic=3))
    case("нет выгрузки в манифесте", "wave2", lambda r, m: m["files"]["wave2"].pop("extract"))

    def v5_edit(change):
        def edit(r, m):
            rows = v5_rows()
            change(rows)
            write_parquet(rows, V5_SCHEMA, r / "v5.parquet")
            m["v5"].update(sha256=sha(r / "v5.parquet"), rows=len(rows))
        return edit
    case("чужой SHA-256 v5", "v5", lambda r, m: m["v5"].update(sha256=flip(m["v5"]["sha256"])))
    case("число строк v5 ≠ манифесту", "v5", lambda r, m: m["v5"].update(rows=14))
    case("в v5 нет документа", "v5", v5_edit(lambda rows: rows.pop(next(i for i, x in enumerate(rows)
                                                                        if x["doc_id"] == "tgpost_@gov:22"))))
    case("пустой text_v5", "v5", v5_edit(lambda rows: rows[4].update(text=None)))
    case("text_v5 ≠ тексту файла меток", "gold", v5_edit(lambda rows: rows[0].update(text="Инфляция ускорилась")))
    case("нет записи о v5 в манифесте", "v5", lambda r, m: m.pop("v5"))
    return cases


def t2_refusals(mod, base: Path) -> None:
    for name, key, root in refusal_cases(base):
        exc = raises(lambda r=root: load(mod, r))
        ok = exc is not None and isinstance(exc, mod.LabelVersionError) and key in str(exc)
        check(ok, f"T2 отказ: {name} → LabelVersionError с «{key}»"
                  + ("" if ok else f" (получено {type(exc).__name__ if exc else 'без ошибки'}: {exc})"))


def t3_official(mod, base: Path) -> None:
    root = base / "t3"
    write_fixture(root)
    (root / "w2_queue.official.json").write_text(json.dumps({"W2-0002": "+1", "W2-0005": "-1"}), encoding="utf-8")
    exc = raises(lambda: load(mod, root))
    if exc is not None:
        check(False, f"T3 загрузка ({type(exc).__name__}: {exc})")
        return
    raw = load(mod, root)
    check(list(raw.columns) == OUTPUT_COLUMNS, f"T3 колонки результата — ровно контракт (без поля оценки): {list(raw.columns)}")
    df = raw.set_index("doc_id")
    check(df.at["W2-0002", "label_sentiment"] == 0 and df.at["W2-0005", "label_sentiment"] == 0,
          "T3 файл .official.json не меняет тональность (цель — оценка автора)")


def t4_extract(mod, base: Path) -> None:
    root = base / "t4"
    m = write_fixture(root)
    m["files"]["wave2"].pop("extract")                        # сборщик выгрузки манифестную выгрузку не читает
    write_manifest(root, m)
    exc = raises(lambda: mod.build_wave2_extract(root / "manifest.json", root=root))
    check(exc is None, f"T4 выгрузка собирается{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    tbl = mod.build_wave2_extract(root / "manifest.json", root=root)
    check(tbl.schema.equals(EXTRACT_SCHEMA), f"T4 Arrow-схема выгрузки = литералу (без текста): {tbl.schema}")
    check(tbl.to_pylist() == extract_rows(), "T4 строки выгрузки = литералу: все 6 позиций, у дрейфа — id v5 золота")
    out = root / "out" / "extract.parquet"
    out.parent.mkdir()
    mod.write_wave2_extract(out, root / "manifest.json", root=root)
    check(pio.read_schema(out).equals(EXTRACT_SCHEMA) and pio.read_table(out).to_pylist() == extract_rows(),
          "T4 записанный файл: схема и строки = литералу")
    check(isinstance(raises(lambda: mod.write_wave2_extract(out, root / "manifest.json", root=root)), FileExistsError),
          "T4 повторная запись поверх файла — отказ")


def d1_degenerate(mod, base: Path) -> None:
    root = base / "d1_missing"
    write_fixture(root)
    (root / "gold.parquet").unlink()
    exc = raises(lambda: load(mod, root))
    check(isinstance(exc, mod.LabelVersionError) and "gold" in str(exc), "D1 нет файла меток → LabelVersionError")
    exc = raises(lambda: mod.load_training_labels(base / "nope" / "manifest.json", root=base / "nope"))
    check(isinstance(exc, mod.LabelVersionError), "D1 нет манифеста → LabelVersionError")
    root = base / "d1_empty"
    m = write_fixture(root)
    m["files"] = {}
    write_manifest(root, m)
    check(isinstance(raises(lambda: load(mod, root)), mod.LabelVersionError), "D1 пустой список файлов → LabelVersionError")
    root = base / "d1_one"
    m = write_fixture(root)
    write_parquet(gold_rows()[:1], GOLD_SCHEMA, root / "gold.parquet")
    m["files"] = {"gold": {**m["files"]["gold"], "sha256": sha(root / "gold.parquet"), "rows": 1, "on_topic": 1}}
    write_manifest(root, m)
    exc = raises(lambda: load(mod, root))
    check(exc is None and len(load(mod, root)) == 1, f"D1 файл из одной строки загружается ({exc})")


# Шаг 3: группы CV и фолды по трём файлам
# a~b 0.819 (граница: >= 0.8, < 0.9); d~e 0.853, e~f 0.859, d~f 0.733 (цепочка); c - ни с кем.
_RATE = "Национальный банк сохранил базовую ставку на уровне шестнадцати процентов годовых до конца квартала"
_TARIFF = "Тарифы на электроэнергию в Караганде повысят с первого января на восемь процентов для всех потребителей"
TXT = {"a": _RATE, "b": _RATE + " сообщает пресс-служба",
       "c": "Погода в Астане завтра будет солнечной и безветренной без осадков",
       "d": _TARIFF, "e": _TARIFF + " города и области", "f": _TARIFF + " города и области сообщили в акимате"}


def group_frame() -> pd.DataFrame:
    rows = [("gold", "tgpost_@gov:1", TXT["a"]), ("gold", "tgpost_@mass:2", TXT["c"]),
            ("recall", "tgcomment_@mass:10", TXT["d"]), ("wave2", "tgpost_@mass:20", TXT["b"]),
            ("wave2", "tgcomment_@blog:21", TXT["e"]), ("wave2", "tgpost_@gov:22", TXT["f"]),
            ("wave2", "tgpost_@mass:23", "Совсем другой текст про погоду и футбол без экономики"),
            ("wave2", "tgcomment_@mass:24", ""), ("wave2", "tgpost_@x:25", None)]
    return pd.DataFrame(rows, columns=["label_source", "doc_id_v3", "text"], index=range(100, 109))


GROUPS_WANT = {"tgpost_@gov:1": "neardup:tgpost_@gov:1", "tgpost_@mass:20": "neardup:tgpost_@gov:1",
               "tgcomment_@mass:10": "neardup:tgcomment_@blog:21", "tgcomment_@blog:21": "neardup:tgcomment_@blog:21",
               "tgpost_@gov:22": "neardup:tgcomment_@blog:21", "tgpost_@mass:2": "tgpost_@mass:2",
               "tgpost_@mass:23": "tgpost_@mass:23", "tgcomment_@mass:24": "tgcomment_@mass:24",
               "tgpost_@x:25": "tgpost_@x:25"}


def g1_groups(mod, base: Path) -> None:
    df = group_frame()
    exc = raises(lambda: mod.near_dup_groups(df))
    check(exc is None, f"G1 группы считаются{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    g = mod.near_dup_groups(df)
    check(list(g.index) == list(df.index), "G1 индекс групп = индексу таблицы")
    got = dict(zip(df["doc_id_v3"], g))
    check(got == GROUPS_WANT, f"G1 группы = литералу: пара через файлы (J 0.819), цепочка d~e~f при d≁f, "
                              f"остальные — сами по себе ({got if got != GROUPS_WANT else 'ok'})")
    check(mod.near_dup_groups(df.iloc[0:0]).empty, "G1 пустая таблица → пустые группы")
    dup = pd.concat([df.iloc[:1], df.iloc[:1]])
    check(isinstance(raises(lambda: mod.near_dup_groups(dup)), ValueError), "G1 повтор doc_id_v3 → ValueError")


def fold_frame() -> pd.DataFrame:
    """3 источника x 3 слоя x on/off по 12 строк + 30 групп по 3 одинаковых текста (случайный hex)."""
    rows = []
    for s in ("gold", "recall", "wave2"):
        for layer in ("government", "blogger", "mass"):
            for on in (True, False):
                for i in range(12):
                    rows.append({"label_source": s, "actor_type": layer, "on_topic": on,
                                 "doc_id_v3": f"{s}:{layer}:{on}:{i}",
                                 "text": hashlib.sha256(f"single {s} {layer} {on} {i}".encode()).hexdigest()})
    dup_groups = {}
    for g in range(30):
        s, layer, on = ("gold", "recall", "wave2")[g % 3], ("government", "blogger", "mass")[(g // 3) % 3], g % 2 == 0
        text = hashlib.sha256(f"group {g}".encode()).hexdigest() * 2
        for k in range(3):
            d = f"dup{g}:{k}"
            dup_groups[d] = g
            rows.append({"label_source": s, "actor_type": layer, "on_topic": on, "doc_id_v3": d, "text": text})
    df = pd.DataFrame(rows)
    df.attrs["dup_groups"] = dup_groups
    return df


def g2_folds(mod, base: Path) -> None:
    df = fold_frame()
    exc = raises(lambda: mod.make_folds(df))
    check(exc is None, f"G2 фолды строятся{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    fold = mod.make_folds(df)
    check(list(fold.index) == list(df.index) and set(fold) == {0, 1, 2, 3, 4}, "G2 фолд у каждой строки, 0–4")
    dup = df["doc_id_v3"].map(df.attrs["dup_groups"])
    split = int(pd.DataFrame({"g": dup, "f": fold}).dropna().groupby("g")["f"].nunique().gt(1).sum())
    check(split == 0, f"G2 ни одна из 30 групп одинаковых текстов не разрезана между фолдами (разрезано {split})")
    check(fold.equals(mod.make_folds(df)), "G2 повтор с тем же seed — те же фолды")


def strata_frame(cells: dict[str, int]) -> pd.DataFrame:
    rows = []
    for cell, n in cells.items():
        label, s, layer = cell.split("|")
        rows += [{"label_source": s, "actor_type": layer, "on_topic": label == "on", "doc_id_v3": f"{cell}:{i}",
                  "text": ""} for i in range(n)]
    return pd.DataFrame(rows, columns=["label_source", "actor_type", "on_topic", "doc_id_v3", "text"])


def g3_strata(mod, base: Path) -> None:
    cells = {"on|wave2|blogger": 2, "on|recall|blogger": 6, "on|gold|blogger": 7, "on|recall|mass": 3,
             "on|gold|mass": 10, "on|wave2|mass": 10, "off|gold|government": 4, "on|gold|government": 8,
             "off|gold|mass": 10, "off|wave2|blogger": 9}
    exc = raises(lambda: mod.fold_strata(strata_frame(cells)))
    check(exc is None, f"G3 страты считаются{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    key, merges = mod.fold_strata(strata_frame(cells))
    want = {"on|wave2|blogger": "on|gold|blogger", "on|recall|mass": "on|gold|mass",
            "off|gold|government": "on|gold|government"}
    check(merges == want, f"G3 слияния малых ячеек: та же метка другого источника (порядок gold, recall, wave2), "
                          f"затем другая метка того же источника: {merges}")
    check(key.value_counts().min() >= 5, "G3 после слияний ячеек меньше 5 нет")
    lone = strata_frame({"on|gold|government": 3, "off|gold|mass": 10})
    check(isinstance(raises(lambda: mod.fold_strata(lone)), ValueError), "G3 малой ячейке не с кем слиться → ValueError")
    key0, merges0 = mod.fold_strata(strata_frame({}))
    check(key0.empty and merges0 == {}, "G3 пустая таблица → пустой ключ, слияний нет")


# Две группы золота (pre-check I; = relevance_v0.NEAR_DUP_GROUPS), переписаны вручную.
GOLD_NEAR_DUP = [{"tgpost_@aqorda_resmi:32621", "tgpost_@tv24kz_rus:25635"},
                 {"tgcomment_@manualanomics:1717", "tgcomment_@manualanomics:1862", "tgcomment_@manualanomics:1972"}]


def r3_real_groups(mod) -> None:
    if not (ud.requires("wave2:training_labels", OWNER, "R3", check) and ud.requires("v5", OWNER, "R3", check)):
        return
    df = mod.load_training_labels()
    g = mod.near_dup_groups(df)
    multi = g[g.duplicated(keep=False)]
    comp = df.loc[multi.index].groupby(multi)["label_source"].agg(lambda s: "+".join(sorted(set(s))))
    sizes = multi.value_counts()
    by = {k: (int((comp == k).sum()), int(sizes[comp[comp == k].index].sum())) for k in sorted(set(comp))}
    check(by == {"gold": (2, 5), "wave2": (10, 29)},
          f"R3 группы почти-дубликатов: внутри волны 2 10 / 29, внутри золота 2 / 5, между файлами 0 "
          f"(запись 2026-10-20): {by}")
    gold_sets = [set(df.loc[multi.index[multi == k], "doc_id_v3"]) for k in comp[comp == "gold"].index]
    check(sorted(map(sorted, gold_sets)) == sorted(map(sorted, GOLD_NEAR_DUP)), "R3 группы золота = NEAR_DUP_GROUPS")
    key, merges = mod.fold_strata(df)
    check(merges == {"on|recall|mass": "on|gold|mass"}, f"R3 слияния ячеек: только on|recall|mass (3) → on|gold|mass: {merges}")
    fold = mod.make_folds(df)
    split = int(pd.DataFrame({"g": g, "f": fold}).groupby("g")["f"].nunique().gt(1).sum())
    check(split == 0 and set(fold) == {0, 1, 2, 3, 4}, f"R3 ни одна группа не разрезана (разрезано {split}); фолды 0–4")
    sizes_f = fold.value_counts()
    check(sizes_f.min() >= 0.15 * len(df) and sizes_f.max() <= 0.25 * len(df),
          f"R3 ни один фолд не вырожден (15–25 % строк): {sizes_f.sort_index().to_dict()}")


def r4_real_parallel(mod) -> None:
    if not (ud.requires("wave2:training_labels", OWNER, "R4", check) and ud.requires("v5", OWNER, "R4", check)):
        return
    import relevance_v0 as rv
    df = mod.load_training_labels()
    joined = rv.join_v5(df).assign(fold=mod.make_folds(df).values, group=mod.near_dup_groups(df).values)
    units = rv.expand_parallel(joined)
    n_par = int((joined["lang_v5"] == "parallel").sum())
    check(n_par > 0 and len(units) == len(joined) + n_par, f"R4 половины parallel: документов {n_par}, единиц {len(units)}")
    check(rv.group_violations(units) == [], "R4 ни группа, ни документ (обе половины) не разрезаны между фолдами")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, check=True).stdout.decode("utf-8")


def r1_real_git(mod) -> None:
    path = mod.MANIFEST_PATH
    check(path.is_file(), f"R1 манифест есть: {path.relative_to(PROJECT_ROOT).as_posix()}")
    if not path.is_file():
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    files = manifest["files"]
    check(sorted(files) == ["gold", "recall", "wave2"], "R1 в манифесте gold, recall, wave2")
    v5 = manifest.get("v5", {})
    rebuild = v5.get("rebuild", {})
    check(v5.get("path") == "data/filtered/all_documents_v5.parquet" and v5.get("rows") == REAL_V5_ROWS
          and "filter_and_annotate.py --output data/filtered/all_documents_v5.parquet" in rebuild.get("command", ""),
          "R1 v5: путь, 283 093 строки, команда пересборки")
    report = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show",
                             f"{rebuild.get('commit')}:data/filtered/all_documents_v5_report.json"], capture_output=True)
    run_id = json.loads(report.stdout.decode("utf-8"))["run_identity"]["run_id"] if report.returncode == 0 else None
    check(run_id == REAL_V5_RUN_ID, f"R1 v5: отчёт сборки в коммите пересборки — прогон {REAL_V5_RUN_ID} ({run_id})")
    for key, want in REAL.items():
        e = files.get(key, {})
        check({k: e.get(k) for k in want} == want, f"R1 {key}: путь, SHA-256, строки, on-topic = записанным")
    drift = files.get("wave2", {}).get("drift", {})
    check({k: drift.get(k) for k in REAL_DRIFT} == REAL_DRIFT, "R1 дрейф: хеш pre-registration и 20 исключённых")
    ex = files.get("wave2", {}).get("extract", {})
    check({k: ex.get(k) for k in REAL_EXTRACT} == REAL_EXTRACT, "R1 выгрузка волны 2: путь, 1 502 строки, on-topic 466")
    ex_path = PROJECT_ROOT / REAL_EXTRACT["path"]
    tracked = subprocess.run(["git", "-C", str(PROJECT_ROOT), "ls-files", "--error-unmatch", REAL_EXTRACT["path"]],
                             capture_output=True).returncode == 0
    check(tracked and ex_path.is_file() and sha(ex_path) == ex.get("sha256"), "R1 выгрузка в git, SHA-256 = манифесту")
    check(ex_path.is_file() and pio.read_schema(ex_path).equals(EXTRACT_SCHEMA), "R1 схема выгрузки = литералу (без текста)")
    for key in ("gold", "recall"):
        e = files[key]
        check(sha(PROJECT_ROOT / e["path"]) == REAL[key]["sha256"], f"R1 {key}: SHA-256 рабочего файла = манифесту")
        hist = [git("rev-parse", h["commit"]).strip() for h in e["history"]]
        log = git("log", "--format=%H", "--reverse", "--", e["path"]).split()
        check(hist == log, f"R1 {key}: история = git log файла ({len(hist)} против {len(log)})")
        blob = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"{hist[-1]}:{e['path']}"],
                              capture_output=True, check=True).stdout
        check(hashlib.sha256(blob).hexdigest() == e["sha256"], f"R1 {key}: блоб последнего коммита истории = SHA-256")
    for key, e in files.items():
        check(e["history"][-1].get("codebook") == "1.3", f"R1 {key}: последняя запись истории — кодбук 1.3")
        check(all(git("cat-file", "-t", h["commit"]).strip() == "commit" for h in e["history"]),
              f"R1 {key}: каждый коммит истории есть в git")


def r2_real_full(mod) -> None:
    if not (ud.requires("wave2:training_labels", OWNER, "R2", check) and ud.requires("v5", OWNER, "R2", check)):
        return
    v5_entry = json.loads(mod.MANIFEST_PATH.read_text(encoding="utf-8")).get("v5", {})
    check(sha(PROJECT_ROOT / REAL_V5_PATH) == v5_entry.get("sha256"), "R2 SHA-256 рабочего v5 = манифесту")
    exc = raises(mod.load_training_labels)
    check(exc is None, f"R2 настоящий манифест загружается{'' if exc is None else f' ({type(exc).__name__}: {exc})'}")
    if exc is not None:
        return
    df = mod.load_training_labels()
    by = df["label_source"].value_counts().to_dict()
    on = df.groupby("label_source")["on_topic"].sum().to_dict()
    check(by == {"wave2": 1482, "gold": 500, "recall": 120}, f"R2 строки: {by}")
    check(on == {"gold": 247, "recall": 20, "wave2": 455}, f"R2 on-topic: {on}")
    items = pio.read_parquet(PROJECT_ROOT / "data/annotation/wave2/sealed/wave2_items.parquet")
    drift_ids = set(items.loc[items["kind"] == "drift", "item_id"])
    check(len(drift_ids) == 20 and int(df["doc_id"].isin(drift_ids).sum()) == 0,
          "R2 ни одной позиции дрейфа (счётчик, без id)")
    check(df["doc_id_v3"].is_unique and df["actor_type"].isin(["government", "blogger", "mass"]).all(),
          "R2 doc_id_v3 уникален; слой у каждой строки")
    w2 = df["label_source"] == "wave2"
    check(df.loc[w2, "design_weight"].notna().all() and df.loc[~w2, "design_weight"].isna().all(),
          "R2 вес дизайна — у всех строк волны 2 и только у них")
    copy_path = PROJECT_ROOT / REAL["wave2"]["path"]
    check(not os.access(copy_path, os.W_OK), "R2 копия волны 2 только для чтения")
    last = json.loads(mod.MANIFEST_PATH.read_text(encoding="utf-8"))["files"]["wave2"]["history"][-1]["commit"]
    check(REAL["wave2"]["sha256"] in git("show", f"{last}:docs/WAVE2_DECISIONS_2026-10-05.md"),
          "R2 запись последнего коммита истории волны 2 содержит её SHA-256")


# Мутанты
MUTANTS = [("снята проверка SHA-256", "    if actual != expected:", "    if False:", "T"),
           ("снято исключение дрейфа", "    w2 = w2[~w2[\"doc_id\"].isin(drift_ids)]", "    w2 = w2", "T"),
           ("снята проверка on-topic", "    if n_on != entry[\"on_topic\"]:", "    if False:", "T"),
           ("снята проверка хеша дрейфа", "    if commitment != drift[\"commitment\"]:", "    if False:", "T"),
           ("снята проверка типов", "    if wrong_types:", "    if False:", "T"),
           ("снята сверка выгрузки с копией", "    if mismatched:", "    if False:", "T"),
           ("снята сверка text_v5 с текстом файла меток", "    if bad_text:", "    if False:", "T"),
           ("пары почти-дубликатов не объединяются", "    for a, b, _, _ in pairs:", "    for a, b, _, _ in []:", "G"),
           ("порог Jaccard 0.9 вместо 0.8", "pairs = bws.near_duplicate_pairs(sets, sets.items())",
            "pairs = bws.near_duplicate_pairs(sets, sets.items(), __import__('fractions').Fraction(9, 10))", "G"),
           ("группы не переданы в разбиение", "splitter.split(np.zeros(len(labels)), key, groups)",
            "splitter.split(np.zeros(len(labels)), key, labels[\"doc_id_v3\"])", "G"),
           ("порядок источников при слиянии изменён", "\"wave2\": (\"gold\", \"recall\")",
            "\"wave2\": (\"recall\", \"gold\")", "G")]


def load_module(text: str, name: str, base: Path):
    path = base / f"{name}.py"
    path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def n1_mutants(base: Path) -> None:
    global FAILURES, QUIET
    src = SOURCE.read_text(encoding="utf-8")
    groups = {"T": (t1_synthetic, t2_refusals), "G": (g1_groups, g2_folds, g3_strata)}
    for i, (name, anchor, repl, which) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            mod = load_module(src.replace(anchor, repl), f"training_labels_mut{i}", base)
            mbase = base / f"n1_{i}"
            for fn in groups[which]:
                fn(mod, mbase)
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман группами {'/'.join(f.__name__.split('_')[0].upper() for f in groups[which])}")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    base = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="training_labels_"))
    print("=" * 78)
    print("training_labels: манифест версий меток, волна 2, исключение дрейфа")
    print("=" * 78)
    check(TL is not None, "scripts/training_labels.py импортируется")
    if TL is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    for title, fn in (("T1 синтетические файлы", lambda: t1_synthetic(TL, base)),
                      ("T2 отказы", lambda: t2_refusals(TL, base)),
                      ("T3 поле оценки должностного лица не читается", lambda: t3_official(TL, base)),
                      ("T4 выгрузка меток волны 2", lambda: t4_extract(TL, base)),
                      ("D1 вырожденный ввод", lambda: d1_degenerate(TL, base)),
                      ("G1 группы почти-дубликатов", lambda: g1_groups(TL, base)),
                      ("G2 фолды не режут группы", lambda: g2_folds(TL, base)),
                      ("G3 страты фолдов: слияние малых ячеек", lambda: g3_strata(TL, base)),
                      ("R1 настоящий манифест: файлы из git", lambda: r1_real_git(TL)),
                      ("R2 настоящий манифест целиком", lambda: r2_real_full(TL)),
                      ("R3 настоящие группы и фолды", lambda: r3_real_groups(TL)),
                      ("R4 настоящие половины parallel", lambda: r4_real_parallel(TL)),
                      ("N1 мутанты", lambda: n1_mutants(base))):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_training_labels(tmp_path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
