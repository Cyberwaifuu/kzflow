# -*- coding: utf-8 -*-
from __future__ import annotations

import fnmatch

LIVE_LABELLING: tuple[str, ...] = (
    "logs/annotation_session_*.log",                                  # журнал сессии
    "data/annotation/filter_rejected_sample_*.parquet",               # сама выборка (atomic_save)
    "data/annotation/.filter_rejected_sample_*.tmp",                  # её temp-файл до os.replace
    "data/annotation/filter_rejected_sample_*.parquet.unreadable_*",  # копия нечитаемой при слиянии
    "data/annotation/backups/filter_rejected_sample_*_before_session_*.parquet",  # резерв сессии
    # Режим списка (--order-file): прогресс перепроверки пишет живая сессия.
    "data/annotation/recheck/*.progress.json",                        # прогресс списка
    "data/annotation/recheck/.*.progress.json.*.tmp",                 # его temp до os.replace
    "data/annotation/wave2/recheck/*.progress.json",                  # прогресс перепроверки волны 2
    "data/annotation/wave2/recheck/.*.progress.json.*.tmp",           # его temp до os.replace
    "data/annotation/wave2/recheck/*.official.json",                  # оценки чиновника (--official-field)
    "data/annotation/wave2/recheck/.*.official.json.*.tmp",           # их temp до os.replace
    # Волна 2 (слепой файл, scripts/wave2_labelling.py): файл, temp, резервы, журнал событий.
    "data/annotation/wave2/labelling/*.parquet",                      # файл разметки (atomic_save)
    "data/annotation/wave2/labelling/.*.tmp",                         # его temp до os.replace
    "data/annotation/wave2/labelling/*.parquet.unreadable_*",         # копия нечитаемого при слиянии
    "data/annotation/wave2/labelling/backups/*_before_session_*.parquet",  # резерв сессии
    "data/annotation/wave2/labelling/*.events.jsonl",                 # журнал событий сессии
    "data/annotation/wave2/cs_glossary.csv",                          # глоссарий code-switching (вручную)
    "data/annotation/agreement_v13/labelling/*.parquet",              # файл разметки (atomic_save)
    "data/annotation/agreement_v13/labelling/.*.tmp",                 # его temp до os.replace
    "data/annotation/agreement_v13/labelling/*.parquet.unreadable_*", # копия нечитаемого при слиянии
    "data/annotation/agreement_v13/labelling/backups/*_before_session_*.parquet",  # резерв сессии
    "data/annotation/agreement_v13/labelling/*.events.jsonl",         # журнал событий сессии
    "data/annotation/agreement_v13/calibration/*.parquet",            # файл калибровки автора
    "data/annotation/agreement_v13/calibration/.*.tmp",               # его temp до os.replace
    "data/annotation/agreement_v13/calibration/backups/*_before_session_*.parquet",  # резерв сессии
    "data/annotation/agreement_v13/calibration/*.events.jsonl",       # журнал событий калибровки
)


def is_live_labelling(rel_posix: str) -> bool:
    """rel_posix - путь от корня проекта через «/». / Жоба түбірінен «/» арқылы."""
    return any(fnmatch.fnmatch(rel_posix, pattern) for pattern in LIVE_LABELLING)
