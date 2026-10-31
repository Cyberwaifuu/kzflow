from __future__ import annotations

import os
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.fs as pfs
import pyarrow.parquet as pq

LOCAL = pfs.LocalFileSystem()
_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_TRUNC


def _local_path(path) -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(f"нужен локальный путь, получено {type(path).__name__}")
    return os.fspath(path)


def _source(source) -> tuple:
    """(источник, файловая система) для pyarrow; файловый объект Python и None - TypeError."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return pa.BufferReader(source), None
    return _local_path(source), LOCAL


def read_parquet(source, *args, **kwargs) -> pd.DataFrame:
    """pd.read_parquet для пути или байтов."""
    src, fs = _source(source)
    return pd.read_parquet(src, *args, filesystem=fs, **kwargs)


def read_table(source, *args, **kwargs) -> pa.Table:
    """pq.read_table для пути или байтов."""
    src, fs = _source(source)
    return pq.read_table(src, *args, filesystem=fs, **kwargs)


def parquet_file(path, *args, **kwargs) -> pq.ParquetFile:
    """pq.ParquetFile для пути."""
    return pq.ParquetFile(_local_path(path), *args, filesystem=LOCAL, **kwargs)


def read_schema(path, *args, **kwargs) -> pa.Schema:
    """pq.read_schema для пути."""
    return pq.read_schema(_local_path(path), *args, filesystem=LOCAL, **kwargs)


def read_metadata(path, *args, **kwargs):
    """pq.read_metadata для пути."""
    return pq.read_metadata(_local_path(path), *args, filesystem=LOCAL, **kwargs)


def _announce_write(path: str) -> None:
    # Запись идёт мимо open в Python: хук аудита стража тестов (tests/conftest.py) должен её видеть.
    sys.audit("open", path, "wb", _WRITE_FLAGS)


def to_parquet(frame: pd.DataFrame, path, *args, **kwargs) -> None:
    """DataFrame.to_parquet для пути."""
    target = _local_path(path)
    _announce_write(target)
    frame.to_parquet(target, *args, filesystem=LOCAL, **kwargs)


def write_table(table: pa.Table, path, *args, **kwargs) -> None:
    """pq.write_table для пути."""
    target = _local_path(path)
    _announce_write(target)
    pq.write_table(table, target, *args, filesystem=LOCAL, **kwargs)
