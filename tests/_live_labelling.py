# -*- coding: utf-8 -*-
from __future__ import annotations

import fnmatch

LIVE_LABELLING: tuple[str, ...] = (
    "logs/annotation_session_*.log",                                  # журнал сессии
    "data/annotation/filter_rejected_sample_*.parquet",               # сама выборка (atomic_save)
    "data/annotation/.filter_rejected_sample_*.tmp",                  # её temp-файл до os.replace
    "data/annotation/filter_rejected_sample_*.parquet.unreadable_*",  # копия нечитаемой при слиянии
    "data/annotation/backups/filter_rejected_sample_*_before_session_*.parquet",  # резерв сессии
)


def is_live_labelling(rel_posix: str) -> bool:
    """rel_posix - путь от корня проекта через «/». / Жоба түбірінен «/» арқылы."""
    return any(fnmatch.fnmatch(rel_posix, pattern) for pattern in LIVE_LABELLING)
