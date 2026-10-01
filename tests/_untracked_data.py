# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_VAR = "SP_FULL_RUN"
MARKS: tuple[str, ...] = ("PASS", "FAIL", "NOT RUN")
NOT_RUN = "NOT RUN"
# Метка - в начале строки после пробелов: "  [PASS] ...". Так печатает check() всех
# файлов tests/; "[PASS]" в середине строки - не метка.
_MARK_RE = re.compile(r"^[ \t]*\[(PASS|FAIL|NOT RUN)\][ \t]", re.MULTILINE)
_NOT_RUN_RE = re.compile(r"^[ \t]*(\[NOT RUN\][ \t].*)$", re.MULTILINE)


@dataclass(frozen=True)
class Requirement:
    """Данные не из git: где лежат, как проверить наличие, как пересобрать."""
    where: str
    present: Callable[[], bool]
    rebuild: str


def resolve(req: Requirement) -> Path:
    """Путь данных от корня проекта (абсолютный where - как есть). / Деректер жолы."""
    return PROJECT_ROOT / req.where


def _file(rel: str, rebuild: str) -> Requirement:
    return Requirement(rel, lambda: (PROJECT_ROOT / rel).is_file(), rebuild)


# Тізілім: атау -> деректер.
UNTRACKED: dict[str, Requirement] = {
    "v5": _file("data/filtered/all_documents_v5.parquet",
                "venv\\Scripts\\python scripts\\filter_and_annotate.py "
                "--output data/filtered/all_documents_v5.parquet"),
}


def full_run() -> bool:
    """True - полный локальный прогон (SP_FULL_RUN=1). / Толық жергілікті жүргізу."""
    value = os.environ.get(ENV_VAR)
    if value is None or value == "":
        return False
    if value == "1":
        return True
    raise ValueError(f"{ENV_VAR}={value!r}: допустимо только 1 или не задана")


def requires(name: str, owner: str, groups: str, check: Callable[[bool, str], None]) -> bool:
    """Можно ли запускать группы проверок groups файла author, которым нужны данные name."""
    req = UNTRACKED[name]
    full = full_run()
    if req.present():
        return True
    message = f"{owner} {groups}: needs {req.where} (not in git); rebuild: {req.rebuild}"
    if full:
        check(False, message)
    else:
        print(f"  [{NOT_RUN}] {message}")
    return False


def read_untracked_parquet(name: str, columns, filters=None) -> pd.DataFrame:
    """
    Parquet из реестра - только явно названные колонки (v5 целиком не помещается в
    свободную память). / Тек аталған бағандар оқылады.
    """
    if not columns:
        raise ValueError(f"{name}: нужен явный список колонок")
    return pq.read_table(resolve(UNTRACKED[name]), columns=list(columns), filters=filters).to_pandas()


def tally(text: str) -> dict[str, int]:
    """Число строк-меток PASS, FAIL, NOT RUN - каждая отдельно. / Белгілер саны."""
    counts = dict.fromkeys(MARKS, 0)
    for m in _MARK_RE.finditer(text):
        counts[m.group(1)] += 1
    return counts


def summary_line(counts: dict[str, int]) -> str:
    """"PASS n, FAIL n, NOT RUN n". / Жиынтық жолы."""
    return ", ".join(f"{mark} {counts[mark]}" for mark in MARKS)


def not_run_lines(text: str) -> list[str]:
    """Строки [NOT RUN] без отступа, по порядку. / [NOT RUN] жолдары."""
    return [m.group(1).rstrip() for m in _NOT_RUN_RE.finditer(text)]
