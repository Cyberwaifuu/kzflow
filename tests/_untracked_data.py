# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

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


def _hf(repo: str, revision: str, files: tuple[str, ...], download: str) -> Requirement:
    """Файлы модели в кэше Hugging Face (без сети: только проверка кэша)."""
    def present() -> bool:
        from huggingface_hub import try_to_load_from_cache
        return all(isinstance(try_to_load_from_cache(repo, f, revision=revision), str) for f in files)
    return Requirement(f"HF cache {repo}@{revision[:8]} ({', '.join(files)})", present,
                       f'venv\\Scripts\\python -c "{download}"')


# Ревизии моделей.
_LABSE = ("sentence-transformers/LaBSE", "836121a0533e5664b21c7aacc5d22951f2b8b25b")
_E5_BASE = ("intfloat/multilingual-e5-base", "d128750597153bb5987e10b1c3493a34e5a4502a")
_E5_SMALL = ("intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3")
_XLMR = ("FacebookAI/xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089")
_TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json")
_ST_FILES = ("modules.json", "sentence_bert_config.json", "model.safetensors")


def _st_download(repo: str, rev: str) -> str:
    return (f"from sentence_transformers import SentenceTransformer as S; "
            f"S('{repo}', revision='{rev}')")


# Реестр: имя -> данные. Пути и команды пересборки - дословно в docs/REBUILD.md (проверяет test_untracked_data).
# Тізілім: атау -> деректер.
UNTRACKED: dict[str, Requirement] = {
    "v5": _file("data/filtered/all_documents_v5.parquet",
                "venv\\Scripts\\python scripts\\filter_and_annotate.py "
                "--output data/filtered/all_documents_v5.parquet"),
    # Скоринг v0 (~ 2.5 ч): блок команд - docs/RELEVANCE_CLASSIFIER_V0_2026-10-01.md §C3.
    "v5_scored": _file("data/filtered/all_documents_v5_scored.parquet",
                       "venv\\Scripts\\python scripts\\relevance_score.py train, затем score, "
                       "finalize, verify (блок команд §C3 RELEVANCE_CLASSIFIER_V0)"),
    "coordinated_v5": _file("data/filtered/coordinated_v5.parquet",
                            "venv\\Scripts\\python scripts\\coordination_flag.py"),
    "hf:labse-tokenizer": _hf(*_LABSE, _TOKENIZER_FILES, _st_download(*_LABSE)),
    "hf:e5-base-tokenizer": _hf(*_E5_BASE, _TOKENIZER_FILES, _st_download(*_E5_BASE)),
    "hf:e5-small-tokenizer": _hf(*_E5_SMALL, _TOKENIZER_FILES, _st_download(*_E5_SMALL)),
    "hf:e5-small": _hf(*_E5_SMALL, _TOKENIZER_FILES + _ST_FILES, _st_download(*_E5_SMALL)),
    "hf:xlmr-tokenizer": _hf(*_XLMR, ("config.json", "tokenizer.json"),
                             f"from transformers import AutoTokenizer as T; "
                             f"T.from_pretrained('{_XLMR[0]}', revision='{_XLMR[1]}')"),
    "hf:xlmr-weights": _hf(*_XLMR, ("model.safetensors",),
                           f"from huggingface_hub import hf_hub_download as d; "
                           f"d('{_XLMR[0]}', 'model.safetensors', revision='{_XLMR[1]}')"),
    # Пакет каппы волны 2 (sealed/ в .gitignore): манифест, карта K2 и её копия до замены.
    "wave2:sealed": Requirement(
        "data/annotation/wave2/sealed",
        lambda: all((PROJECT_ROOT / "data/annotation/wave2/sealed" / f).is_file() for f in (
            "coder2_package_manifest.json", "wave2_kappa_pass2_coder2_map.parquet",
            "backups/wave2_kappa_pass2_coder2_map_before_replacement_20261018_063348.parquet")),
        "не пересобирается из git: собран coder2_package.py kappa 2026-10-18 "
        "(docs/WAVE2_DECISIONS_2026-10-05.md, шаг 4); восстановить из резервной копии проекта"),
    # Входы каппы и дрейфа: sealed/, снимок меток (labelling/frozen/ в .gitignore), ровно один экспорт
    # второго разметчика в coder2_returns/ (в .gitignore: в имени файла - имя человека).
    "wave2:kappa_inputs": Requirement(
        "data/annotation/wave2 (sealed/, labelling/frozen/, coder2_returns/)",
        lambda: all((PROJECT_ROOT / "data/annotation/wave2" / f).is_file() for f in (
            "sealed/coder2_package_manifest.json", "sealed/wave2_kappa_pass2_coder2_map.parquet",
            "sealed/wave2_kappa.json", "sealed/wave2_drift.json", "sealed/coder2_package/K2_labelling_tool.html",
            "labelling/frozen/wave2_for_labeling_frozen.parquet",
            "labelling/frozen/wave2_for_labeling_frozen.events.jsonl"))
        and len([p for p in (PROJECT_ROOT / "data/annotation/wave2/coder2_returns").glob("*.json")
                 if p.name != "kappa_coder2_import.json"]) == 1,
        "не пересобирается из git: sealed/ и снимок — шаги 1 и 4 docs/WAVE2_DECISIONS_2026-10-05.md; "
        "экспорт второго разметчика — из его письма; восстановить из резервной копии проекта"),
    # список дрейфа (sealed/ в .gitignore): data/annotation/training_labels_manifest.json.
    "wave2:training_labels": Requirement(
        "data/annotation/wave2 (labelling/backups/, sealed/)",
        lambda: all((PROJECT_ROOT / "data/annotation/wave2" / f).is_file() for f in (
            "labelling/backups/wave2_for_labeling_v1.3_training_labels_20261021_named_benefit.parquet",
            "sealed/wave2_items.parquet", "sealed/wave2_drift.json")),
        "не пересобирается из git: копия — запись «§3.6 named-benefit queues closed», sealed/ — шаг 3 "
        "docs/WAVE2_DECISIONS_2026-10-05.md; восстановить из резервной копии проекта"),
    # v5 и v5 с оценками relevance_v1.
    "integrity:inputs": Requirement(
        "data/integrity_manifest.json (9 files)",
        lambda: all((PROJECT_ROOT / rel).is_file() for rel in json.loads(
            (PROJECT_ROOT / "data/integrity_manifest.json").read_text(encoding="utf-8"))["files"]),
        "не пересобирается из git: пакет и снимки — записи docs/WAVE2_DECISIONS_2026-10-05.md; v5 и v5 с оценками "
        "relevance_v1 — команды выше; восстановить из резервной копии проекта"),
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
    # Лениво: conftest копирует этот файл во временные проекты без scripts/.
    if str(PROJECT_ROOT / "scripts") not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    import parquet_io as pio

    return pio.read_table(resolve(UNTRACKED[name]), columns=list(columns), filters=filters).to_pandas()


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
