# -*- coding: utf-8 -*-
from __future__ import annotations

import contextlib
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
import parquet_io as pio  # noqa: E402

PINNED: dict[str, tuple[str, str, str]] = {   # источник -> (коммит, путь, SHA-256 blob)
    "gold": ("8edec17", "data/annotation/sample_for_labeling.parquet",
             "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86"),
    "recall": ("7bd83f9", "data/annotation/filter_rejected_sample_2026-09-10.parquet",
               "ae5415578e1cc7ca3ce3d117f0c8de3614af07cdddb447c7e273e4858598de62"),
}


def blob(source: str) -> bytes:
    commit, path, sha = PINNED[source]
    proc = subprocess.run(["git", "-C", str(PROJECT_ROOT), "cat-file", "blob", f"{commit}:{path}"], capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"метки {source}: git не отдал {commit}:{path}")
    if hashlib.sha256(proc.stdout).hexdigest() != sha:
        raise RuntimeError(f"метки {source}: SHA-256 blob {commit} ≠ закреплённому")
    return proc.stdout


@contextlib.contextmanager
def pinned_label_files():
    """{источник: путь} - закреплённые файлы меток во временном каталоге (имена как в data/annotation/)."""
    with tempfile.TemporaryDirectory(prefix="pinned_labels_") as tmp:
        files = {}
        for source, (_commit, path, _sha) in PINNED.items():
            files[source] = Path(tmp) / Path(path).name
            files[source].write_bytes(blob(source))
        yield files


def load_labels(**kwargs):
    """relevance_v0.load_labels на закреплённых файлах (ожидания 620 / 233 - по умолчанию загрузчика)."""
    import relevance_v0 as rv
    with pinned_label_files() as files:
        return rv.load_labels(files, **kwargs)


@contextlib.contextmanager
def tampered_live_gold():
    """
    Отрицательный контроль: копия закреплённого золота, где один on-topic документ (первый по doc_id) стал off_topic,
    схема та же - как будто рабочий файл изменён перепроверкой. Путь к копии.
    """
    import io

    import pyarrow as pa
    raw = blob("gold")
    table = pio.read_table(raw)
    df = table.to_pandas()
    on = df.index[df["label_topic"].map(lambda v: "off_topic" not in json.loads(v))]
    first = min(on, key=lambda i: df.at[i, "doc_id"])
    df.loc[first, "label_topic"] = '["off_topic"]'
    with tempfile.TemporaryDirectory(prefix="tampered_gold_") as tmp:
        path = Path(tmp) / "sample_for_labeling.parquet"
        pio.write_table(pa.Table.from_pandas(df, schema=table.schema, preserve_index=False), path)
        yield path
