"""
Проверка согласия по кодбуку v1.3: выборка, предрегистрация, файл основного разметчика, пакет второго разметчика,
заморозка, импорт и расчёт (docs/WAVE2_DECISIONS_2026-10-05.md, «Agreement check under v1.3», 2026-10-23).
Кодбук v1.3 бойынша келісім тексерісі.
  venv\\Scripts\\python scripts\\agreement_v13.py calibration-check          калибровка: v5, размеченные, языки
  venv\\Scripts\\python scripts\\agreement_v13.py calibration-labelling      файл калибровки для автора
  venv\\Scripts\\python scripts\\agreement_v13.py draw                       выборка и предрегистрация
  venv\\Scripts\\python scripts\\agreement_v13.py labelling                  слепой файл основного разметчика (сокращённая форма)
  venv\\Scripts\\python scripts\\agreement_v13.py html --what codebook|sheet --out <файл.html>
  venv\\Scripts\\python scripts\\agreement_v13.py package --codebook-pdf <PDF> --sheet-pdf <PDF> --calibration-pdf <PDF>
  venv\\Scripts\\python scripts\\agreement_v13.py freeze                     снимок меток основного разметчика (SHA-256)
  venv\\Scripts\\python scripts\\agreement_v13.py import --export <файл.json>
  venv\\Scripts\\python scripts\\agreement_v13.py compute
"""
from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import math
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from loguru import logger

import annotation_helpers as H
import build_wave2_sample as bws
import coder2_package as cp
import relevance_v0 as rv
import training_labels as TL
import wave2_kappa as wk
import wave2_labelling as wl
from utils import atomic_write_json

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
AGREE_DIR: Path = PROJECT_ROOT / TL.AGREEMENT_DIR_REL
PREREG_NAME = TL.AGREEMENT_PREREG_NAME
IDS_NAME = TL.AGREEMENT_IDS_NAME
SEALED_DIRNAME = "sealed"
KEY_SEALED_NAME = "agreement_v13_key.parquet"
COMMIT_SEALED_NAME = "agreement_v13_commitment.json"
REPORT_SEALED_NAME = "agreement_v13_draw_report.json"
LABELLING_DIRNAME = "labelling"
LABELLING_NAME = "agreement_v13_for_labeling.parquet"
FROZEN_DIRNAME = "frozen"
FROZEN_NAME = "agreement_v13_for_labeling_frozen.parquet"
FROZEN_EVENTS_NAME = "agreement_v13_for_labeling_frozen.events.jsonl"
FROZEN_RECORD_NAME = "agreement_v13_frozen_labels.json"
PACKAGE_DIRNAME = "package"
PAGE_NAME = "AG_labelling_tool.html"
PACKAGE_MANIFEST_NAME = "agreement_v13_package_manifest.json"
RETURNS_DIRNAME = "coder2_returns"
IMPORT_NAME = "agreement_v13_coder2.parquet"
CALIB_DIRNAME = "calibration"
CALIB_LABELLING_NAME = "calibration_v13_for_labeling.parquet"
CALIB_MAP_NAME = "calibration_v13_map.json"
RESULTS_PATH: Path = PROJECT_ROOT / "logs" / "agreement_v13" / "agreement_kappa.json"
SCORED_V1_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored_v1.parquet"
SCORED_KEY = b"relevance_v1"
TEMPLATE_PATH: Path = Path(__file__).resolve().parent / "agreement_tool.html"

# Решение 2026-10-23
N_TOTAL = 300
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
BANDS: tuple[str, ...] = ("P0", "P1", "P2", "P3")            # снизу вверх: < 0.05, < порога, < 0.5, >= 0.5
BAND_ALLOCATION: dict[str, int] = {"P3": 70, "P2": 20, "P1": 5, "P0": 5}   # на слой
P_LOW, P_HIGH = 0.05, 0.5
DRAW_SEED = 20261023
ORDER_SEED = 20261024
BOOT_SEED = 20261025
BOOT_B = 2000
CALIB_ORDER_SEED = 20261026
ITEM_FORMAT = "AG-{:03d}"
ITEM_RE = re.compile(r"^AG-\d{3}$")
ASTANA = timezone(timedelta(hours=5))
DEADLINE = datetime(2026, 10, 29, 0, 0, tzinfo=ASTANA)       # сохранение строго раньше - «к 28.10 23:59»
MIN_PREFIX = 200
CODEBOOK_COMMIT = "50e9b59"
CODEBOOK_GIT_PATH = "docs/annotation_guidelines.md"
SHEET_PATH: Path = PROJECT_ROOT / "docs" / "AGREEMENT_V13_CLARIFICATIONS.md"
USE_RESTRICTION = ("labels of this check are used only for agreement statistics, never for training or model "
                   "selection (training_labels refuses the files and the doc_ids)")
COMMIT_SCHEME = "sha256(utf-8(nonce_hex + '\\n' + '\\n'.join(lines))); lines = '<item_id>\\t<doc_id>' in order"
TOOL_VERSION = "agreement-tool 1.0"
PACKAGE_ID = "agreement-v13-AG"
TITLE = "Проверка согласия v1.3 — разметка AG"
EXPORT_FORMAT_VERSION = 2
REL_CATS: tuple[str, ...] = tuple(H.RELEVANCE_VALUES)
CALIBRATION: dict[str, int] = {
    "tgpost_@KZgovernment:24734": 1,          # гос. отчёт, kz, цифры и голый счёт; «жұмыспен қамту» -> 0
    "tgpost_@qazaqstantv:55329": 2,           # гос. отчёт, kz, «сәтті жүзеге асты» и польза -> +1
    "tgpost_@qazaqstantv:56136": 3,           # гос. канал цитирует похвалу Президента -> 0
    "tgpost_@samrukkazynaofficial:9050": 4,   # благотворительный марафон фонда: сумма и польза группе -> +1
    "tgcomment_@atamekenbusiness:573837": 5,  # комментарий о ценах на лекарства, страна не названа, сарказм -> -1
    "tgpost_@tv24kz_kaz:52959": 6,            # мировая цена золота без Казахстана -> off_topic
    "tgpost_@bessimptomno:33627": 7,          # штраф физлицу -> off_topic
    "tgpost_@ulysmedia:24042": 8,             # история: гонорары писателей в советское время -> off_topic
    "tgpost_@kapitalkz:14812": 9,             # сделка казахстанской компании без оценки -> 0
    "tgpost_@baidildinovoil:2668": 10,        # блогер: «долго, дорого и неэффективно» -> -1
}
# Сюжеты калибровки (Python re, без учёта регистра): группа срабатывает, если найдены все её основы.
CALIB_STORY_STEMS: dict[str, tuple[tuple[str, ...], ...]] = {
    "tgpost_@KZgovernment:24734": ((r"228 мың", r"жұмыспен қамт"), (r"228 тыс", r"занятост|трудоустр")),
    "tgpost_@qazaqstantv:55329": ((r"мақта", r"86 млрд"), (r"хлоп", r"86 млрд")),
    "tgpost_@qazaqstantv:56136": ((r"нетто-экспорт",), (r"EGDI", r"24")),
    "tgpost_@samrukkazynaofficial:9050": ((r"марафон", r"250 млн"), (r"charity samruk marathon",)),
    "tgcomment_@atamekenbusiness:573837": ((r"оптовая цена выше новой предельной",),),
    "tgpost_@tv24kz_kaz:52959": ((r"4\s?960",), (r"98 доллар", r"күміс|серебр")),
    "tgpost_@bessimptomno:33627": ((r"шампанск", r"байтерек"),),
    "tgpost_@ulysmedia:24042": ((r"әуезов|ауэзов", r"қаламақы|гонорар"), (r"мамашұлы|мамашулы",)),
    "tgpost_@kapitalkz:14812": ((r"алтыналмас|altynalmas", r"муталип|мұталіп|mutalip"),),
    "tgpost_@baidildinovoil:2668": ((r"нефтегазохими|мұнай-газ химия", r"полноценн|толыққанды"),),
}
DOC_ID_RE = re.compile(r"^tg(post|comment)_@")
LEAK_KEYS: frozenset[str] = frozenset({"doc_id", "item_id", "order", "band", "p_on_topic", "by_document"})

LABELLING_SCHEMA = pa.schema(list(wl.LABELLING_SCHEMA) + [(c, H.AGREEMENT_ARROW_TYPES[c]) for c in H.AGREEMENT_LABEL_COLS])
LABELLING_COLUMNS: list[str] = LABELLING_SCHEMA.names
KEY_SCHEMA = pa.schema([
    ("item_id", pa.string()), ("doc_id", pa.string()), ("order", pa.int64()), ("stratum", pa.string()),
    ("actor_type", pa.string()), ("band", pa.string()), ("p_on_topic", pa.float32()), ("source", pa.string()),
    ("language", pa.string()), ("word_count", pa.int64()), ("N_h", pa.int64()), ("n_h", pa.int64()),
    ("pi", pa.float64()), ("weight", pa.float64()),
])


# 1. Страты и рамка / Страталар мен жиын
def allocation() -> dict[str, int]:
    """Страта «слой|полоса» -> n. / Страта -> n."""
    return {f"{layer}|{band}": BAND_ALLOCATION[band] for layer in LAYERS for band in ("P3", "P2", "P1", "P0")}


def band_cuts(threshold: float) -> tuple[float, float, float]:
    """Границы P0|P1|P2|P3: 0.05, порог v1, 0.5; порог вне (0.05, 0.5) - ошибка дизайна."""
    t = float(threshold)
    if not P_LOW < t < P_HIGH:
        raise ValueError(f"порог v1 {t}: нужен строго между {P_LOW} и {P_HIGH}")
    return P_LOW, t, P_HIGH


def bands(p, threshold: float) -> np.ndarray:
    """Имя полосы каждого p (интервалы [a, b), сравнение во float32); NaN - ошибка."""
    cuts = np.asarray(band_cuts(threshold), dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    if np.isnan(p).any():
        raise ValueError(f"p_on_topic: {int(np.isnan(p).sum())} пустых значений")
    return np.array(BANDS, dtype=object)[np.searchsorted(cuts, p, side="right")]


def story_mask(texts: list, stems: dict) -> np.ndarray:
    """Документ - из сюжета калибровки: в тексте есть все основы хотя бы одной группы."""
    groups = [[re.compile(s, re.IGNORECASE) for s in g] for gs in stems.values() for g in gs]
    return np.array([isinstance(t, str) and any(all(r.search(t) for r in g) for g in groups) for t in texts],
                    dtype=bool)


@dataclass
class Frame:
    """Рамка (doc_id, слой, полоса, страта, p, источник, язык, длина), счётчики, исключённые doc_id."""
    frame: pd.DataFrame
    counts: dict
    excluded: set
    story_by_doc: dict


def build_frame(docs: pd.DataFrame, labelled_ids: set, calib_ids: set, threshold: float,
                stems: dict | None = None) -> Frame:
    """Рамка проверки согласия из документов v5 со скорингом v1. Исключения по порядку: без текста; размеченные"""
    stems = CALIB_STORY_STEMS if stems is None else stems
    base = docs.reset_index(drop=True)
    if not base["doc_id"].is_unique:
        raise ValueError("doc_id не уникальны")
    unknown = sorted(set(base["actor_type"]) - set(LAYERS))
    if unknown:
        raise ValueError(f"слои вне {LAYERS}: {unknown}")
    missing = sorted(set(calib_ids) - set(base["doc_id"]))
    if missing:
        raise ValueError(f"документов калибровки нет в корпусе: {len(missing)}")
    has_text = base["text"].map(lambda t: isinstance(t, str) and t.strip() != "").to_numpy()
    labelled = (base["in_training"].astype(bool) | base["doc_id"].isin(labelled_ids)).to_numpy()
    excluded_calib = calib_ids & set(base["doc_id"])
    calib = base["doc_id"].isin(excluded_calib).to_numpy()
    ref_mask = (labelled | calib) & has_text
    ref = {d: bws.shingle_set(t) for d, t in zip(base.loc[ref_mask, "doc_id"], base.loc[ref_mask, "text"])}
    rest_mask = has_text & ~labelled & ~calib
    sizes = [len(a) for a in ref.values() if a]
    lo = math.floor(min(sizes) * bws.NEAR_DUP_JACCARD) if sizes else 0

    def candidates():
        # Короче lo шинглов - заведомо J < 4/5 (как build_wave2_sample.build_design).
        for d, t in zip(base.loc[rest_mask, "doc_id"], base.loc[rest_mask, "text"]):
            if len(bws.fa.normalize_for_hash(t)) - bws.SHINGLE_LEN + 1 >= lo:
                yield d, bws.shingle_set(t)
    pairs = bws.near_duplicate_pairs(ref, candidates()) if ref else []
    near = base["doc_id"].isin({p[0] for p in pairs}).to_numpy() & rest_mask
    story = story_mask(base["text"].tolist(), stems)
    story = story & rest_mask & ~near
    keep = rest_mask & ~near & ~story
    frame = base.loc[keep, ["doc_id", "actor_type", "p_on_topic", "source", "language", "word_count"]].copy()
    frame["band"] = bands(frame["p_on_topic"].to_numpy(), threshold)
    frame["stratum"] = frame["actor_type"] + "|" + frame["band"]
    texts = base["text"].tolist()
    story_by_doc = {d: int(story_mask([t for t, s in zip(texts, story) if s], {d: g}).sum()) for d, g in stems.items()}
    counts = {"rows": int(len(base)), "no_text": int((~has_text).sum()), "labelled": int((labelled & has_text).sum()),
              "calibration": int((calib & has_text & ~labelled).sum()), "near_duplicate_pairs": len(pairs),
              "near_duplicates": int(near.sum()), "story_overlap": int(story.sum()), "frame": int(keep.sum())}
    return Frame(frame.reset_index(drop=True), counts, set(base.loc[~keep, "doc_id"]), story_by_doc)


# 2. Выборка и порядок
def draw_units(frame: pd.DataFrame, alloc: dict[str, int], seed: int = DRAW_SEED) -> pd.DataFrame:
    """Простая случайная выборка n_h без возвращения в каждой страте; π = n_h/N_h, вес 1/π."""
    N = frame["stratum"].value_counts().to_dict()
    short = {h: (n, N.get(h, 0)) for h, n in alloc.items() if N.get(h, 0) < n}
    if short:
        raise ValueError(f"в страте меньше документов, чем нужно (n, N_h): {short}")
    extra = sorted(set(N) - set(alloc))
    if extra:
        raise ValueError(f"страты без размещения: {extra}")
    parts = []
    for h in sorted(alloc):
        g = frame[frame["stratum"] == h].sort_values("doc_id")
        rng = bws.stratum_rng(seed, h)
        pick = sorted(rng.choice(len(g), size=alloc[h], replace=False).tolist())
        parts.append(g.iloc[pick].assign(N_h=len(g), n_h=alloc[h]))
    units = pd.concat(parts, ignore_index=True)
    units["pi"] = units["n_h"] / units["N_h"]
    units["weight"] = units["N_h"] / units["n_h"]
    return units.sort_values("doc_id").reset_index(drop=True)


def assign_order(units: pd.DataFrame, seed: int = ORDER_SEED) -> pd.DataFrame:
    """Одна случайная перестановка (документы по doc_id); id AG-001... в порядке разметки."""
    u = units.sort_values("doc_id").reset_index(drop=True)
    u["order"] = np.random.default_rng(seed).permutation(len(u)).astype(np.int64)
    u = u.sort_values("order").reset_index(drop=True)
    u.insert(0, "item_id", [ITEM_FORMAT.format(i + 1) for i in u["order"]])
    return u


def verify_draw(key: pd.DataFrame, frame: pd.DataFrame, alloc: dict[str, int], excluded: set) -> list[dict]:
    """Проверки выборки до записи; провал любой - выборка не пишется. / Тексерістер."""
    checks = []

    def add(name: str, ok: bool, detail=None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
    realised = key["stratum"].value_counts().to_dict()
    N = frame["stratum"].value_counts()
    add("rows", len(key) == sum(alloc.values()), {"rows": len(key), "planned": sum(alloc.values())})
    add("doc_id_unique", key["doc_id"].is_unique)
    add("in_frame", bool(key["doc_id"].isin(frame["doc_id"]).all()))
    add("excluded_not_in_sample", not key["doc_id"].isin(excluded).any(), {"excluded_ids": len(excluded)})
    add("n_h_per_stratum", realised == alloc, {h: [realised.get(h, 0), n] for h, n in alloc.items()
                                               if realised.get(h, 0) != n})
    pi = key["stratum"].map(lambda h: alloc.get(h, 0) / N.get(h, np.nan)).to_numpy(dtype=float)
    add("pi_from_frame", bool(np.allclose(key["pi"].to_numpy(dtype=float), pi)))
    add("weight_inverse_pi", bool(np.allclose(key["weight"].to_numpy(dtype=float) * key["pi"].to_numpy(dtype=float), 1)))
    add("order_is_permutation", sorted(key["order"].tolist()) == list(range(len(key))))
    add("item_ids_in_order", list(key["item_id"]) == [ITEM_FORMAT.format(o + 1) for o in key["order"]]
        and key["order"].is_monotonic_increasing)
    return checks


# 3. Запечатывание
def commitment_lines(key: pd.DataFrame) -> list[str]:
    k = key.sort_values("order")
    return [f"{a}\t{b}" for a, b in zip(k["item_id"], k["doc_id"])]


def ids_text(doc_ids) -> str:
    """Список doc_id для git: по одному в строке, отсортирован, LF (хеш - по этому тексту, TL.ids_sha256)."""
    return "".join(f"{d}\n" for d in sorted(doc_ids))


def rules_record() -> dict:
    """Правила, записанные до разметки. / Белгілеуге дейін жазылған ережелер."""
    return {
        "record": "docs/WAVE2_DECISIONS_2026-10-05.md, «Agreement check under v1.3: pre-registration»",
        "n": N_TOTAL, "allocation": allocation(),
        "bands": f"P0 < {P_LOW} <= P1 < threshold_p_on_topic(v1) <= P2 < {P_HIGH} <= P3 (float32)",
        "deadline": DEADLINE.isoformat(),
        "deadline_rule": "an item counts for an annotator if it is saved and its last save is before the deadline "
                         "(2026-10-28 23:59 Astana time inclusive)",
        "min_prefix": MIN_PREFIX,
        "fallback": "if not all 300 are labelled by both annotators by the deadline, kappa is computed on the longest "
                    "common prefix of the package order, provided it has at least 200 documents; otherwise no kappa "
                    "is computed under this pre-registration",
        "no_additions": "no documents are added after any kappa is computed",
        "use": USE_RESTRICTION, "codebook_commit": CODEBOOK_COMMIT,
        "seeds": {"draw": DRAW_SEED, "package_order": ORDER_SEED, "bootstrap": BOOT_SEED,
                  "calibration_order": CALIB_ORDER_SEED},
        "statistics": "relevance kappa and Gwet AC1 (all documents of the population); sentiment kappa and linear "
                      "weighted kappa on documents both annotators labelled economic; four-class kappa {-1, 0, +1, "
                      "off_topic}; percent agreement; prevalence per annotator; unweighted on the sample, layer mix "
                      "reported; 95 % percentile bootstrap, documents resampled, subsets recomputed, undefined "
                      f"resamples counted and excluded, B = {BOOT_B}",
        "decision": "point estimates: kappa >= 0.6 accepted; < 0.6 review the disagreements and revise the codebook "
                    "as a new recorded version",
    }


def public_leaks(out_dir: Path) -> list[str]:
    """Что из запечатанного видно в файлах для git: поля документов в записи, лишнее в списке doc_id."""
    problems = []
    prereg_path = out_dir / PREREG_NAME
    if prereg_path.is_file():
        rec = json.loads(prereg_path.read_text(encoding="utf-8"))

        def walk(o, where: str):
            if isinstance(o, dict):
                for k, v in o.items():
                    if k in LEAK_KEYS:
                        problems.append(f"{PREREG_NAME}: поле «{k}» ({where})")
                    walk(v, f"{where}.{k}")
            elif isinstance(o, list):
                for v in o:
                    walk(v, where)
            elif isinstance(o, str) and DOC_ID_RE.match(o):
                problems.append(f"{PREREG_NAME}: doc_id в записи ({where})")
        walk(rec, "")
    ids_path = out_dir / IDS_NAME
    if ids_path.is_file():
        lines = ids_path.read_text(encoding="utf-8").splitlines()
        if lines != sorted(lines) or any(not DOC_ID_RE.match(x) or "\t" in x or " " in x for x in lines):
            problems.append(f"{IDS_NAME}: не только отсортированные doc_id")
    return problems


def seal_draw(key: pd.DataFrame, report: dict, out_dir: Path, nonce: str | None = None) -> dict:
    """Запечатать выборку: полный ключ, соль и отчёт - в sealed/; список doc_id и запись - для git. Запись"""
    prereg_path = out_dir / PREREG_NAME
    prereg = json.loads(prereg_path.read_text(encoding="utf-8")) if prereg_path.exists() else {}
    if "sample" in prereg:
        raise SystemExit(f"{PREREG_NAME}: выборка уже зарегистрирована, повторно не регистрируется")
    sealed = out_dir / SEALED_DIRNAME
    sealed.mkdir(parents=True, exist_ok=True)
    lines = commitment_lines(key)
    nonce = nonce or os.urandom(32).hex()
    sha = bws.commitment(nonce, lines)
    bws.write_parquet_checked(key.sort_values("order"), sealed / KEY_SEALED_NAME, KEY_SCHEMA)
    atomic_write_json({"nonce": nonce, "scheme": COMMIT_SCHEME, "sha256": sha, "n": len(lines)},
                      sealed / COMMIT_SEALED_NAME)
    atomic_write_json(report, sealed / REPORT_SEALED_NAME, default=bws.fa._json_default)
    text = ids_text(key["doc_id"])
    (out_dir / IDS_NAME).write_bytes(text.encode("utf-8"))
    strata = (key.groupby("stratum").agg(N_h=("N_h", "first"), n_h=("n_h", "first"), pi=("pi", "first"))
              .reset_index().to_dict("records"))
    ident = report.get("run_identity", {})
    prereg["rules"] = rules_record()
    prereg["sample"] = {"commitment_sha256": sha, "scheme": COMMIT_SCHEME, "n": int(len(key)),
                        "doc_ids_file": IDS_NAME, "doc_ids_sha256": TL.ids_sha256(text),
                        "sealed_key": f"{SEALED_DIRNAME}/{KEY_SEALED_NAME}",
                        "sealed_key_sha256": cp.file_sha256(sealed / KEY_SEALED_NAME),
                        "strata": [{"stratum": r["stratum"], "N_h": int(r["N_h"]), "n_h": int(r["n_h"]),
                                    "pi": float(r["pi"])} for r in strata],
                        "counts": report.get("counts"), "scored": report.get("scored"),
                        "fixed_by": {"draw_commit": ident.get("git_commit"), "draw_seed": DRAW_SEED,
                                     "order_seed": ORDER_SEED}}
    atomic_write_json(prereg, prereg_path, default=bws.fa._json_default)
    stored = json.loads((sealed / COMMIT_SEALED_NAME).read_text(encoding="utf-8"))
    back = pd.read_parquet(sealed / KEY_SEALED_NAME)
    if bws.commitment(stored["nonce"], commitment_lines(back)) != sha:
        raise RuntimeError("хеш запечатанного ключа не сходится")
    leaks = public_leaks(out_dir)
    if leaks:
        raise RuntimeError(f"утечка запечатанного в файлы для git: {leaks}")
    return prereg


def verify_sealed_key(out_dir: Path = AGREE_DIR) -> pd.DataFrame:
    """Ключ из sealed/, если его хеш с солью = записанному. / Мөрленген кілт."""
    prereg = json.loads((out_dir / PREREG_NAME).read_text(encoding="utf-8"))
    stored = json.loads((out_dir / SEALED_DIRNAME / COMMIT_SEALED_NAME).read_text(encoding="utf-8"))
    key = pd.read_parquet(out_dir / SEALED_DIRNAME / KEY_SEALED_NAME)
    if bws.commitment(stored["nonce"], commitment_lines(key)) != prereg["sample"]["commitment_sha256"]:
        raise SystemExit("ключ в sealed/ не совпадает с записанным хешем")
    return key.sort_values("order").reset_index(drop=True)


def append_record(out_dir: Path, section: str, value: dict) -> dict:
    """Дописать раздел записи один раз. / Жазбаға бөлім қосу."""
    path = out_dir / PREREG_NAME
    prereg = json.loads(path.read_text(encoding="utf-8"))
    if section in prereg:
        raise SystemExit(f"{PREREG_NAME}: раздел «{section}» уже записан")
    prereg[section] = value
    atomic_write_json(prereg, path, default=bws.fa._json_default)
    leaks = public_leaks(out_dir)
    if leaks:
        raise RuntimeError(f"утечка запечатанного в файлы для git: {leaks}")
    return prereg


# 4. Файл автора и пакет
def build_labelling(key: pd.DataFrame, rows: pd.DataFrame, date_mode: str = "full") -> pd.DataFrame:
    """
    Слепой файл сокращённой формы в порядке пакета: id позиции, текст, дата (день Астаны), длина, комментарий
    ли; метки пусты. rows - doc_id, text, date, word_count, source из v5.
    """
    k = key.sort_values("order")[["item_id", "doc_id"]].merge(rows, on="doc_id", how="left", validate="one_to_one")
    if k["text"].map(lambda t: not isinstance(t, str) or not t.strip()).any():
        raise ValueError("нет текста у части документов")
    lab = pd.DataFrame({"doc_id": k["item_id"].astype(str), "text": k["text"].astype(str),
                        "date": [wl.display_date(v, date_mode) for v in k["date"]],
                        "word_count": k["word_count"].astype("int64"),
                        "is_comment": k["source"].eq("telegram_comment")})
    for c in [*H.LABEL_COLS, *H.WAVE2_LABEL_COLS, *H.AGREEMENT_LABEL_COLS]:
        lab[c] = None
    return lab[LABELLING_COLUMNS]


def write_labelling(labelling: pd.DataFrame, path: Path) -> None:
    """Новый файл разметки с закреплённой схемой; существующий не перезаписывается."""
    if path.exists():
        raise SystemExit(f"{path} уже есть — файл разметки не перезаписывается")
    path.parent.mkdir(parents=True, exist_ok=True)
    bws.write_parquet_checked(labelling, path, LABELLING_SCHEMA)


def package_items(labelling: pd.DataFrame) -> list[dict]:
    """Документы пакета: только ITEM_KEYS, тексты и даты ровно как в файле основного разметчика."""
    return cp.package_items(labelling[["doc_id", "text", "date", "word_count", "is_comment"]])


def hotkey_actions(mapping: dict[str, str]) -> dict[str, list]:
    """Клавиша -> кнопка сокращённой формы -> [поле, значение]; Enter - [save, None]."""
    out: dict[str, list] = {}
    for key, button in mapping.items():
        if button == "nav_save":
            out[key] = ["save", None]
            continue
        m = re.fullmatch(r"btn_w_(sentiment|relevance)_(.+)", button)
        if not m:
            raise ValueError(f"клавиша {key!r}: неизвестная кнопка {button!r}")
        out[key] = [m.group(1), int(m.group(2)) if m.group(1) == "sentiment" else m.group(2)]
    return out


def tool_config() -> dict:
    """Конфигурация страницы; page_sha256 - 64 нуля до вписывания самохеша."""
    hotkeys = hotkey_actions(H.REDUCED_HOTKEYS)
    return {"kind": "agreement", "tool_version": TOOL_VERSION, "package_id": PACKAGE_ID, "title": TITLE,
            "codebook_version": "1.3", "codebook_commit": CODEBOOK_COMMIT, "export_format": cp.EXPORT_FORMAT,
            "export_format_version": EXPORT_FORMAT_VERSION, "relevance_order": list(H.RELEVANCE_VALUES),
            "relevance_labels": dict(H.RELEVANCE_LABELS_RU), "sentiment_order": list(cp.SENT_LABELS),
            "sentiment_labels": {str(k): v for k, v in cp.SENT_LABELS.items()}, "save_label": cp.SAVE_LABEL,
            "hotkeys": hotkeys, "hotkey_codes": cp.physical_codes(hotkeys), "remind_every": cp.REMIND_EVERY,
            "page_sha256": cp.PAGE_SHA_ZERO}


def render_page(items: list[dict]) -> str:
    """Самодостаточный HTML страницы второго разметчика с вписанным самохешем. Одна сборка - одни байты."""
    if not items:
        raise ValueError("пустой пакет")
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids) or not all(ITEM_RE.match(i) for i in ids):
        raise ValueError("id пакета: повтор или не AG-NNN")
    template = TEMPLATE_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    values = {"TITLE": html_lib.escape(TITLE), "CONFIG": cp.data_block(tool_config()), "ITEMS": cp.data_block(items)}
    for name in values:
        if template.count(f"__{name}__") != 1:
            raise ValueError(f"шаблон: метка __{name}__ должна встречаться ровно один раз")
    page = re.sub(r"__(TITLE|CONFIG|ITEMS)__", lambda m: values[m.group(1)], template)
    return cp.embed_page_sha256(page)


# 5. Заморозка и популяция каппы
def freeze_labels(labelling_path: Path, events_path: Path, frozen_dir: Path, record_path: Path) -> dict:
    """Снимок меток основного разметчика (один раз): копии файла и журнала, их SHA-256. Неполная разметка допускается."""
    if record_path.exists() or (frozen_dir / FROZEN_NAME).exists():
        raise SystemExit(f"{record_path.name}: снимок уже есть — пишется один раз")
    if not events_path.is_file():
        raise SystemExit(f"{events_path.name}: нет журнала событий — замораживать нечего")
    labels = pd.read_parquet(labelling_path, columns=["doc_id", "label_sentiment", "label_relevance"])
    frozen_dir.mkdir(parents=True, exist_ok=True)
    (frozen_dir / FROZEN_NAME).write_bytes(labelling_path.read_bytes())
    (frozen_dir / FROZEN_EVENTS_NAME).write_bytes(events_path.read_bytes())
    record = {"rule": "docs/WAVE2_DECISIONS_2026-10-05.md, «Agreement check under v1.3: pre-registration»",
              "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
              "labels_file": FROZEN_NAME, "labels_sha256": cp.file_sha256(frozen_dir / FROZEN_NAME),
              "events_file": FROZEN_EVENTS_NAME, "events_sha256": cp.file_sha256(frozen_dir / FROZEN_EVENTS_NAME),
              "n_items": int(len(labels)), "n_labelled": int(labels["label_sentiment"].notna().sum()),
              "events_time": "Unix epoch seconds (time.time()), UTC"}
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return record


def verify_frozen(frozen_dir: Path, record_path: Path) -> bool:
    """Снимок есть, и его копии совпадают с записанными SHA-256."""
    if not record_path.is_file():
        return False
    record = json.loads(record_path.read_text(encoding="utf-8"))
    files = [(frozen_dir / record["labels_file"], record["labels_sha256"]),
             (frozen_dir / record["events_file"], record["events_sha256"])]
    return all(p.is_file() and cp.file_sha256(p) == sha for p, sha in files)


def last_saves_owner(event_lines) -> dict[str, float]:
    """Последнее сохранение позиции в журнале интерфейса (Unix-секунды, UTC)."""
    last: dict[str, float] = {}
    for line in event_lines:
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("event") == "save":
            last[e["item"]] = max(last.get(e["item"], float("-inf")), float(e["t"]))
    return last


def last_saves_coder(imported: pd.DataFrame) -> dict[str, float | None]:
    """Последнее сохранение позиции в импорте второго разметчика (ISO со смещением -> Unix-секунды)."""
    out: dict[str, float | None] = {}
    for d, saved, t in zip(imported["doc_id"], imported["saved"], imported["last_saved_at"]):
        out[str(d)] = datetime.fromisoformat(t).timestamp() if bool(saved) and isinstance(t, str) else None
    return out


def done_by_deadline(last_save: dict, deadline: datetime = DEADLINE) -> set[str]:
    """Позиции, сохранённые разметчиком, последнее сохранение - раньше срока."""
    return {i for i, ts in last_save.items() if ts is not None and ts < deadline.timestamp()}


def prefix_population(order_ids: list[str], owner_done: set, coder_done: set, min_n: int = MIN_PREFIX) -> dict:
    """Самый длинный общий префикс порядка, размеченный обоими к сроку; определена, если все или >= min_n."""
    n = 0
    for i in order_ids:
        if i in owner_done and i in coder_done:
            n += 1
        else:
            break
    complete = n == len(order_ids)
    defined = complete or n >= min_n
    return {"n": n, "complete": complete, "defined": defined, "ids": list(order_ids[:n])}


# 6. Статистики / Статистикалар
def stat_pairs(f: pd.DataFrame) -> dict[str, tuple[list, list, tuple, str]]:
    """Значения основного разметчика и второго разметчика, категории и вид каждой статистики (на своём подмножестве)."""
    o_on = (f["o_rel"] == "economic").to_numpy()
    c_on = (f["c_rel"] == "economic").to_numpy()
    both = o_on & c_on
    so, sc = [int(v) for v in f["o_sent"]], [int(v) for v in f["c_sent"]]
    s_o = [v for v, m in zip(so, both) if m]
    s_c = [v for v, m in zip(sc, both) if m]
    four_o = [str(s) if on else "off_topic" for s, on in zip(so, o_on)]
    four_c = [str(s) if on else "off_topic" for s, on in zip(sc, c_on)]
    rel_o, rel_c = list(f["o_rel"]), list(f["c_rel"])
    return {"relevance": (rel_o, rel_c, REL_CATS, "kappa"), "relevance_ac1": (rel_o, rel_c, REL_CATS, "ac1"),
            "sentiment": (s_o, s_c, wk.SENT_CATS, "kappa"), "sentiment_linear": (s_o, s_c, wk.SENT_CATS, "linear"),
            "four_class": (four_o, four_c, wk.FOUR_CATS, "kappa")}


def _estimate(a: list, b: list, cats: tuple, kind: str) -> float | None:
    if kind == "ac1":
        return wk.gwet_ac1(a, b, cats)
    return wk.cohen_kappa(a, b, cats, weights="linear" if kind == "linear" else None)


def kappa_table(f: pd.DataFrame) -> dict[str, dict]:
    """Оценка, n, % согласия и доли категорий у каждого разметчика по каждой статистике."""
    out = {}
    for name, (a, b, cats, kind) in stat_pairs(f).items():
        out[name] = {"kind": kind, "estimate": _estimate(a, b, cats, kind), "n": len(a),
                     "agreement": wk.agreement(a, b),
                     "prevalence": {"owner": {str(c): v for c, v in wk._props(a, cats).items()} if a else {},
                                    "coder2": {str(c): v for c, v in wk._props(b, cats).items()} if b else {}}}
    return out


def bootstrap(f: pd.DataFrame, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict[str, dict]:
    """Перцентильный бутстрэп: документы с возвращением, подмножества пересчитываются; неопределённые - счёт."""
    rng = np.random.default_rng(seed)
    n = len(f)
    draws: dict[str, list[float]] = {}
    undefined: dict[str, int] = {}
    for _ in range(B):
        g = f.iloc[rng.integers(0, n, size=n)]
        for name, (a, b, cats, kind) in stat_pairs(g).items():
            v = _estimate(a, b, cats, kind)
            draws.setdefault(name, [])
            undefined.setdefault(name, 0)
            if v is None:
                undefined[name] += 1
            else:
                draws[name].append(v)
    out = {}
    for name, vals in draws.items():
        lo, hi = (np.quantile(vals, [0.025, 0.975]) if vals else (None, None))
        out[name] = {"lo": None if lo is None else float(lo), "hi": None if hi is None else float(hi),
                     "undefined": undefined[name], "defined": len(vals)}
    return out


def kappa_report(f: pd.DataFrame, B: int = BOOT_B, seed: int = BOOT_SEED) -> dict:
    """Таблица статистик с интервалами и состав слоёв популяции (только агрегаты)."""
    tab = kappa_table(f)
    boot = bootstrap(f, B, seed) if len(f) else {}
    for name, row in tab.items():
        b = boot.get(name, {})
        row["ci"] = [b.get("lo"), b.get("hi")]
        row["undefined_resamples"] = b.get("undefined")
    return {"n_population": int(len(f)), "statistics": tab, "bootstrap": {"B": B, "seed": seed},
            "layers": {str(k): int(v) for k, v in f["layer"].value_counts().sort_index().items()}}


# 7. Калибровка / Калибрлеу
def calibration_check(v5_path: Path = rv.V5_PATH) -> dict:
    """Документы калибровки на настоящих данных: есть в v5, вне размеченных и их почти-копий, языки (счётчики)."""
    ids = list(CALIBRATION)
    v5 = pq.read_table(v5_path, columns=["doc_id", "text", "language"], filters=[("doc_id", "in", ids)]).to_pandas()
    labels = TL.load_training_labels()
    lab_sh = {d: bws.shingle_set(t) for d, t in zip(labels["doc_id_v3"].astype(str), labels["text"])}
    pairs = bws.near_duplicate_pairs(lab_sh, [(d, bws.shingle_set(t)) for d, t in zip(v5["doc_id"], v5["text"])])
    return {"in_v5": int(len(v5)), "labelled": len(set(ids) & set(labels["doc_id_v3"].astype(str))),
            "near_duplicates_of_labelled": len({p[0] for p in pairs}), "kz": int((v5["language"] == "kz").sum()),
            "by_language": v5["language"].value_counts().to_dict()}


def calibration_key(seed: int = CALIB_ORDER_SEED) -> pd.DataFrame:
    """Позиции C-01...C-10 в случайном порядке (номер случая по позиции не угадывается)."""
    ids = sorted(CALIBRATION)
    order = np.random.default_rng(seed).permutation(len(ids))
    key = pd.DataFrame({"doc_id": ids, "order": order}).sort_values("order").reset_index(drop=True)
    key.insert(0, "item_id", [f"C-{i + 1:02d}" for i in key["order"]])
    return key


# 8. Команды / Командалар
def scored_metadata(path: Path) -> dict:
    md = pq.read_schema(path).metadata or {}
    if SCORED_KEY not in md:
        raise SystemExit(f"{path}: нет метаданных {SCORED_KEY.decode()} (скоринг v1 не выполнен?)")
    meta = json.loads(md[SCORED_KEY])
    if meta.get("stage") != "final":
        raise SystemExit(f"{path}: stage {meta.get('stage')!r}, нужен final")
    return meta


def v5_rows(doc_ids: list[str]) -> pd.DataFrame:
    return pq.read_table(rv.V5_PATH, columns=["doc_id", "text", "date", "word_count", "source"],
                         filters=[("doc_id", "in", list(doc_ids))]).to_pandas()


def require_clean(identity: dict) -> None:
    if not identity["code_clean"]:
        raise SystemExit(f"код не закоммичен: {identity['dirty_paths'] + identity['untracked_paths']}")


def run_draw(scored: Path, out_dir: Path) -> int:
    """Выборка, проверки, запечатывание. Только чистый код и только если выборки ещё нет."""
    identity = rv.run_identity()
    require_clean(identity)
    existing = [p.name for p in (out_dir / PREREG_NAME, out_dir / IDS_NAME, out_dir / SEALED_DIRNAME / KEY_SEALED_NAME)
                if p.exists() and (p.name != PREREG_NAME or "sample" in json.loads(p.read_text(encoding="utf-8")))]
    if existing:
        raise SystemExit(f"выборка уже есть, не перезаписывается: {existing}")
    meta = scored_metadata(scored)
    threshold = float(meta["threshold_p_on_topic"])
    docs = pq.read_table(scored, columns=["doc_id", "actor_type", "p_on_topic", "in_training", "text", "source",
                                          "language", "word_count"]).to_pandas()
    labels = TL.load_training_labels()
    labelled = set(labels["doc_id_v3"].astype(str))
    in_training = set(docs.loc[docs["in_training"].astype(bool), "doc_id"])
    fr = build_frame(docs, labelled, set(CALIBRATION), threshold)
    alloc = allocation()
    key = assign_order(draw_units(fr.frame, alloc, DRAW_SEED), ORDER_SEED)
    checks = verify_draw(key, fr.frame, alloc, fr.excluded)
    if not all(c["ok"] for c in checks):
        for c in checks:
            if not c["ok"]:
                logger.error("Проверка не пройдена: {} {}", c["check"], c["detail"])
        return 1
    N = fr.frame["stratum"].value_counts().to_dict()
    report = {"run_identity": identity, "counts": fr.counts, "story_by_calibration_doc": fr.story_by_doc,
              "labelled_ids": {"training_labels": len(labelled), "in_training_v1": len(in_training),
                               "in_training_not_in_labels": len(in_training - labelled),
                               "labels_not_in_training": len(labelled - in_training)},
              "scored": {"path": scored.relative_to(PROJECT_ROOT).as_posix() if scored.is_relative_to(PROJECT_ROOT)
                         else str(scored), "commit": meta.get("commit"), "model_sha256": meta.get("model_sha256"),
                         "threshold_p_on_topic": threshold, "file_sha256": cp.file_sha256(scored)},
              "band_cuts": list(band_cuts(threshold)), "frame_by_stratum": {h: int(N.get(h, 0)) for h in sorted(alloc)},
              "checks": checks,
              "sanity": {"rows": int(len(key)), "by_layer": key["actor_type"].value_counts().to_dict(),
                         "by_layer_band": key["stratum"].value_counts().sort_index().to_dict(),
                         "by_layer_language": {f"{a}|{b}": int(v) for (a, b), v in
                                               key.groupby(["actor_type", "language"]).size().items()},
                         "comments": int((key["source"] == "telegram_comment").sum()),
                         "nulls": {c: int(key[c].isna().sum()) for c in ("doc_id", "pi", "language", "word_count")}}}
    seal_draw(key, report, out_dir)
    print(json.dumps({"frame": fr.counts["frame"], "excluded": {k: v for k, v in fr.counts.items()
                                                                if k not in ("rows", "frame")},
                      "sample": len(key), "by_layer": report["sanity"]["by_layer"],
                      "by_layer_language": report["sanity"]["by_layer_language"]}, ensure_ascii=False, indent=2))
    return 0


def run_labelling(out_dir: Path) -> int:
    """Слепой файл основного разметчика (сокращённая форма) из запечатанного ключа; SHA-256 - в запись."""
    key = verify_sealed_key(out_dir)
    path = out_dir / LABELLING_DIRNAME / LABELLING_NAME
    lab = build_labelling(key, v5_rows(key["doc_id"].tolist()))
    write_labelling(lab, path)
    append_record(out_dir, "labelling", {"file": f"{LABELLING_DIRNAME}/{LABELLING_NAME}",
                                         "sha256_empty": cp.file_sha256(path), "rows": int(len(lab)),
                                         "date_mode": "full", "comments": int(lab["is_comment"].sum())})
    print(json.dumps({"labelling_rows": len(lab), "comments": int(lab["is_comment"].sum())}, ensure_ascii=False))
    return 0


def codebook_at_commit() -> str:
    proc = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"{CODEBOOK_COMMIT}:{CODEBOOK_GIT_PATH}"],
                          capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(f"git не отдал кодбук {CODEBOOK_COMMIT}:{CODEBOOK_GIT_PATH}")
    return proc.stdout.decode("utf-8")


def doc_html(md_text: str, title: str) -> str:
    """Markdown -> HTML для печати в PDF тем же рендерером и стилем, что кодбук (coder2_package.guidelines_html)."""
    if not cp.raw_html_free(md_text):
        raise SystemExit("в markdown сырой HTML: markdown-it уберёт его из PDF")
    from markdown_it import MarkdownIt
    body = MarkdownIt("commonmark").enable("table").render(md_text)
    return ("<!doctype html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<title>{html_lib.escape(title)}</title>\n<style>" + cp.GUIDELINES_CSS + "</style>\n</head>\n<body>\n"
            + body + "</body>\n</html>\n")


def run_html(what: str, out: Path) -> int:
    """HTML для печати в PDF: кодбук v1.3 из git (50e9b59) или лист уточнений."""
    md = codebook_at_commit() if what == "codebook" else SHEET_PATH.read_text(encoding="utf-8")
    if what == "codebook" and cp.codebook_version(md) != "1.3":
        raise SystemExit("кодбук не v1.3")
    page = cp.guidelines_html(md) if what == "codebook" else doc_html(md, "Лист уточнений к кодбуку v1.3")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(page.encode("utf-8"))
    print(json.dumps({"html": str(out), "sha256": cp.file_sha256(out)}, ensure_ascii=False))
    return 0


def run_package(out_dir: Path, pdfs: dict[str, Path]) -> int:
    """Страница второго разметчика и три PDF в sealed/package/; хеши - в запись (один раз)."""
    identity = rv.run_identity()
    require_clean(identity)
    key = verify_sealed_key(out_dir)
    lab = build_labelling(key, v5_rows(key["doc_id"].tolist()))
    owner_path = out_dir / LABELLING_DIRNAME / LABELLING_NAME
    if owner_path.is_file():
        shown = ["doc_id", "text", "date", "word_count", "is_comment"]
        if pd.read_parquet(owner_path, columns=shown).to_dict("list") != lab[shown].to_dict("list"):
            raise SystemExit("документы пакета ≠ файлу владельца (тексты, даты, порядок)")
    items = package_items(lab)
    page = render_page(items)
    folder = out_dir / SEALED_DIRNAME / PACKAGE_DIRNAME
    folder.mkdir(parents=True, exist_ok=True)
    status = {PAGE_NAME: cp.write_once(page, folder / PAGE_NAME)}
    names = {"codebook": "annotation_guidelines_v1.3.pdf", "sheet": "clarifications_v1.3.pdf",
             "calibration": "calibration_v1.3.pdf"}
    shas = {}
    for what, src in pdfs.items():
        if not src.is_file() or src.suffix.lower() != ".pdf":
            raise SystemExit(f"{src}: нет PDF ({what})")
        status[names[what]] = cp.write_once(src.read_bytes(), folder / names[what])
        shas[names[what]] = cp.file_sha256(folder / names[what])
    emb, comp = cp.page_self_sha256(page)
    block = cp.extract_block(page, "items")
    record = {"page": PAGE_NAME, "page_sha256": emb, "page_file_sha256": cp.file_sha256(folder / PAGE_NAME),
              "items_sha256": cp.block_sha256(block), "tool_version": TOOL_VERSION, "package_id": PACKAGE_ID,
              "n_items": len(items), "pdfs": shas, "built_at_commit": identity["git_commit"]}
    if emb != comp:
        raise RuntimeError("самохеш страницы не сходится после сборки")
    atomic_write_json(record, folder / PACKAGE_MANIFEST_NAME)
    append_record(out_dir, "package", record)
    print(json.dumps({"status": status, "page_sha256": emb[:16], "items_sha256": record["items_sha256"][:16]},
                     ensure_ascii=False, indent=2))
    return 0


def run_freeze(out_dir: Path) -> int:
    lab_dir = out_dir / LABELLING_DIRNAME
    rec = freeze_labels(lab_dir / LABELLING_NAME, lab_dir / (Path(LABELLING_NAME).stem + ".events.jsonl"),
                        lab_dir / FROZEN_DIRNAME, out_dir / FROZEN_RECORD_NAME)
    print(json.dumps({k: rec[k] for k in ("frozen_at", "n_items", "n_labelled")}, ensure_ascii=False))
    return 0


def frozen_ok(out_dir: Path = AGREE_DIR) -> bool:
    return verify_frozen(out_dir / LABELLING_DIRNAME / FROZEN_DIRNAME, out_dir / FROZEN_RECORD_NAME)


def run_import(export: Path, out_dir: Path) -> int:
    """Импорт экспорта второго разметчика: снимок автора, самохеш и файл страницы - по записи."""
    import coder2_import as cimp      # лениво: импорт не нужен остальным командам
    prereg = json.loads((out_dir / PREREG_NAME).read_text(encoding="utf-8"))
    pkg = prereg.get("package")
    if not pkg:
        raise SystemExit("пакет не записан: импортировать не во что")
    page = out_dir / SEALED_DIRNAME / PACKAGE_DIRNAME / PAGE_NAME
    if cp.file_sha256(page) != pkg["page_file_sha256"]:
        raise SystemExit("файл страницы пакета ≠ записанному")
    report = cimp.run_import_agreement(export, page, out_dir / RETURNS_DIRNAME / IMPORT_NAME, pkg["page_sha256"],
                                       lambda: frozen_ok(out_dir))
    print(json.dumps({k: report[k] for k in ("rows_in", "rows_out", "saved", "relevance", "sentiment")},
                     ensure_ascii=False, indent=2))
    return 0


def run_compute(out_dir: Path, out_path: Path = RESULTS_PATH, B: int = BOOT_B) -> dict:
    """Популяция по сроку и префиксу, статистики по предрегистрации; в файл и на экран - только агрегаты."""
    if not frozen_ok(out_dir):
        raise SystemExit("метки владельца не заморожены или снимок изменён")
    key = verify_sealed_key(out_dir)
    rec = json.loads((out_dir / FROZEN_RECORD_NAME).read_text(encoding="utf-8"))
    fdir = out_dir / LABELLING_DIRNAME / FROZEN_DIRNAME
    owner = pd.read_parquet(fdir / rec["labels_file"])
    events = (fdir / rec["events_file"]).read_text(encoding="utf-8").splitlines()
    coder = pd.read_parquet(out_dir / RETURNS_DIRNAME / IMPORT_NAME)
    order_ids = key["item_id"].tolist()
    if list(owner["doc_id"]) != order_ids or list(coder["doc_id"]) != order_ids:
        raise SystemExit("позиции снимка или импорта не совпадают с порядком пакета")
    pop = prefix_population(order_ids, done_by_deadline(last_saves_owner(events)),
                            done_by_deadline(last_saves_coder(coder)))
    out = {"run_identity": rv.run_identity(), "deadline": DEADLINE.isoformat(), "min_prefix": MIN_PREFIX,
           "population": {k: pop[k] for k in ("n", "complete", "defined")}}
    if pop["defined"]:
        n = pop["n"]
        empty = int(owner[["label_relevance", "label_sentiment"]].iloc[:n].isna().any(axis=1).sum()
                    + coder[["label_relevance", "label_sentiment"]].iloc[:n].isna().any(axis=1).sum())
        if empty:
            raise SystemExit(f"в популяции есть позиции без меток: {empty}")
        f = pd.DataFrame({"o_rel": owner["label_relevance"].iloc[:n].to_numpy(),
                          "c_rel": coder["label_relevance"].iloc[:n].to_numpy(),
                          "o_sent": owner["label_sentiment"].iloc[:n].astype(int).to_numpy(),
                          "c_sent": coder["label_sentiment"].iloc[:n].astype(int).to_numpy(),
                          "layer": key["actor_type"].iloc[:n].to_numpy()})
        out["kappa"] = kappa_report(f, B, BOOT_SEED)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, out_path, default=bws.fa._json_default)
    return out


def run_calibration_labelling(out_dir: Path) -> int:
    """Слепой файл калибровки для автора (сокращённая форма, C-01...C-10 в случайном порядке)."""
    key = calibration_key()
    folder = out_dir / CALIB_DIRNAME
    lab = build_labelling(key, v5_rows(key["doc_id"].tolist()))
    write_labelling(lab, folder / CALIB_LABELLING_NAME)
    atomic_write_json({"seed": CALIB_ORDER_SEED, "items": [{"item_id": i, "doc_id": d, "case": CALIBRATION[d]}
                                                          for i, d in zip(key["item_id"], key["doc_id"])]},
                      folder / CALIB_MAP_NAME)
    print(json.dumps({"calibration_rows": len(lab), "kz_note": "languages: calibration-check"}, ensure_ascii=False))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("calibration-check", help="калибровка на настоящих данных: только счётчики")
    c = sub.add_parser("calibration-labelling", help="файл калибровки для владельца")
    c.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    d = sub.add_parser("draw", help="выборка и предрегистрация; только чистый код, без перезаписи")
    d.add_argument("--scored", type=Path, default=SCORED_V1_PATH)
    d.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    lb = sub.add_parser("labelling", help="слепой файл владельца")
    lb.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    h = sub.add_parser("html", help="HTML для печати в PDF")
    h.add_argument("--what", choices=("codebook", "sheet"), required=True)
    h.add_argument("--out", type=Path, required=True)
    pk = sub.add_parser("package", help="пакет второго разметчика")
    pk.add_argument("--codebook-pdf", type=Path, required=True)
    pk.add_argument("--sheet-pdf", type=Path, required=True)
    pk.add_argument("--calibration-pdf", type=Path, required=True)
    pk.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    fz = sub.add_parser("freeze", help="снимок меток владельца")
    fz.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    im = sub.add_parser("import", help="импорт экспорта второго разметчика")
    im.add_argument("--export", type=Path, required=True)
    im.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    cm = sub.add_parser("compute", help="каппа по предрегистрации")
    cm.add_argument("--out-dir", type=Path, default=AGREE_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "calibration-check":
        print(json.dumps(calibration_check(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "calibration-labelling":
        return run_calibration_labelling(args.out_dir)
    if args.command == "draw":
        return run_draw(args.scored, args.out_dir)
    if args.command == "labelling":
        return run_labelling(args.out_dir)
    if args.command == "html":
        return run_html(args.what, args.out)
    if args.command == "package":
        return run_package(args.out_dir, {"codebook": args.codebook_pdf, "sheet": args.sheet_pdf,
                                          "calibration": args.calibration_pdf})
    if args.command == "freeze":
        return run_freeze(args.out_dir)
    if args.command == "import":
        return run_import(args.export, args.out_dir)
    if args.command == "compute":
        out = run_compute(args.out_dir)
        print(json.dumps({"population": out["population"],
                          "estimates": {k: v["estimate"] for k, v in out.get("kappa", {}).get("statistics", {}).items()}},
                         ensure_ascii=False, indent=2))
        return 0
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
