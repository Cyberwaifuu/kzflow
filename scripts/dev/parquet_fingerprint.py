from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "parquet_fingerprints.json"
TIMEOUT_S = 600
# имя -> (путь, имя данных в реестре tests/_untracked_data.py или None - файл в git)
FILES: dict[str, tuple[str, str | None]] = {
    "v5": ("data/filtered/all_documents_v5.parquet", "v5"),
    "v5_scored_v1": ("data/filtered/all_documents_v5_scored_v1.parquet", "integrity:inputs"),
    "coordinated_v5": ("data/filtered/coordinated_v5.parquet", "coordinated_v5"),
    "labels:gold": ("data/annotation/sample_for_labeling.parquet", None),
    "labels:recall": ("data/annotation/filter_rejected_sample_2026-09-10.parquet", None),
    "labels:wave2": ("data/annotation/wave2/labelling/backups/"
                     "wave2_for_labeling_v1.3_training_labels_20261021_named_benefit.parquet", "wave2:training_labels"),
    "labels:wave2_items": ("data/annotation/wave2/sealed/wave2_items.parquet", "wave2:sealed"),
    "labels:wave2_design": ("data/annotation/wave2/wave2_sample.parquet", None),
    "labels:wave2_extract": ("data/annotation/wave2/wave2_training_labels_extract.parquet", None),
}


def _plain(value):
    if isinstance(value, np.ndarray):
        return [_plain(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and value != value:
        return "__nan__"
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).hex()
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


def _series_digest(series: pd.Series) -> str:
    h = hashlib.sha256(str(series.dtype).encode("utf-8"))
    try:
        h.update(pd.util.hash_pandas_object(series, index=False, categorize=False).to_numpy().tobytes())
    except (TypeError, ValueError):  # ячейки - списки, массивы или словари
        for value in series:
            h.update(json.dumps(_plain(value), ensure_ascii=False, sort_keys=True).encode("utf-8"))
            h.update(b"\0")
    return h.hexdigest()


def fingerprint(frame: pd.DataFrame, schema: pa.Schema) -> dict:
    """Отпечаток таблицы pandas и схемы Arrow: порядок колонок, dtype и значения, индекс, метаданные схемы."""
    meta = sorted((schema.metadata or {}).items())
    index = pd.Series(frame.index)
    return {"rows": int(len(frame)),
            "columns": [[str(c), str(frame[c].dtype), _series_digest(frame[c])] for c in frame.columns],
            "index": [type(frame.index).__name__, str(frame.index.dtype), _series_digest(index)],
            "schema": hashlib.sha256(schema.to_string(show_schema_metadata=False).encode("utf-8")).hexdigest(),
            "schema_metadata": hashlib.sha256(repr(meta).encode("utf-8")).hexdigest()}


def one(rel: str, out: str) -> None:
    path = ROOT / rel
    schema = pq.read_schema(path)
    plain = pd.read_parquet(path)
    rec = {"rows": int(len(plain)), "read_parquet": fingerprint(plain, schema),
           "read_table": fingerprint(pq.read_table(path).to_pandas(), schema)}
    Path(out).write_text(json.dumps(rec), encoding="utf-8")


def record() -> None:
    files = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, (rel, requires) in FILES.items():
            part = Path(tmp) / "part.json"
            part.unlink(missing_ok=True)
            proc = subprocess.Popen([sys.executable, __file__, "one", rel, str(part)], cwd=ROOT)
            try:
                proc.wait(TIMEOUT_S)
            except subprocess.TimeoutExpired:
                print(f"{name}: процесс не вышел за {TIMEOUT_S} с, снят", flush=True)
                proc.kill()
                proc.wait()
            if not part.is_file():
                raise SystemExit(f"{name}: отпечаток не записан (код {proc.returncode})")
            rec = json.loads(part.read_text(encoding="utf-8"))
            files[name] = {"path": rel, "requires": requires, "sha256": hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(),
                           **rec}
            print(f"{name}: {rec['rows']} строк", flush=True)
    OUT.write_text(json.dumps({"made_by": "scripts/dev/parquet_fingerprint.py record", "pandas": pd.__version__,
                               "pyarrow": pa.__version__, "files": files}, ensure_ascii=False, indent=1) + "\n",
                   encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    if sys.argv[1:2] == ["record"]:
        record()
    elif sys.argv[1:2] == ["one"]:
        one(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("record")
