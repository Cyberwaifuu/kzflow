"""
Пакет второго разметчика для каппы (волна 2): офлайн-HTML K2-001...K2-100, калибровочный
HTML T-01...T-10 и HTML кодбука для PDF.
Екінші белгілеушінің пакеті: каппа, калибрлеу, кодбук.
  venv\\Scripts\\python scripts\\coder2_package.py guidelines --out <файл.html>
  venv\\Scripts\\python scripts\\coder2_package.py kappa --guidelines-pdf <PDF> [--replace]
  venv\\Scripts\\python scripts\\coder2_package.py calibration --guidelines-pdf <PDF> [--replace]
  venv\\Scripts\\python scripts\\coder2_package.py calibration-draw [--skip W2-NNNN:причина] [--uncovered N:причина]
  venv\\Scripts\\python scripts\\coder2_package.py calibration-redraw --keep W2-NNNN:договорённость ... [--n 5]
  venv\\Scripts\\python scripts\\coder2_package.py calibration-overlap
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_lib
import io
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import annotation_helpers as H
import build_wave2_sample as bws
import relevance_v0 as rv
import wave2_labelling as wl
from utils import atomic_write_json
import parquet_io as pio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH: Path = Path(__file__).resolve().parent / "coder2_tool.html"
GUIDELINES_MD: Path = PROJECT_ROOT / "docs" / "annotation_guidelines.md"
GLOSSARY_PATH: Path = bws.WAVE2_DIR / "cs_glossary.csv"
GLOSSARY_COLUMNS: tuple[str, ...] = ("word", "decision", "reason")
TOOL_VERSION = "coder2-tool 1.2"
REMIND_EVERY = 25           # кодбук §7: перерыв после каждых 25 документов
ITEM_ID_RE = re.compile(r"W2-\d{4}")
EXPORT_FORMAT = "sp-coder-labels"
EXPORT_FORMAT_VERSION = 1
KINDS: tuple[str, ...] = ("kappa", "calibration")
PACKAGE_IDS: dict[str, str] = {"kappa": "wave2-kappa-K2", "calibration": "wave2-calibration-T"}
TITLES: dict[str, str] = {"kappa": "Разметка K2 — второй разметчик", "calibration": "Калибровка T — совместное обучение"}
ITEM_KEYS: tuple[str, ...] = ("id", "text", "date", "word_count", "is_comment")
CALIB_ITEM_KEYS: tuple[str, ...] = (*ITEM_KEYS, "kind", "context")
PACKAGE_DIRNAME = "coder2_package"
KAPPA_HTML_NAME = "K2_labelling_tool.html"
KAPPA_MANIFEST_NAME = "coder2_package_manifest.json"
PASS2_CODER = "coder2"
CALIB_DIRNAME = "coder2_calibration"
CALIB_HTML_NAME = "T_calibration_tool.html"
CALIB_MANIFEST_NAME = "coder2_calibration_manifest.json"
OWNED_FILE_RE = re.compile(r"^(?:[^/\\]+\.html|annotation_guidelines_v[0-9.]+\.pdf)$")
CALIB_FORMAT = "T-{:02d}"
CALIB_SEED = 20261011
CALIB_N_ON = 5
CALIB_N_OFF = 5
SMI_RECORDED = 5            # пять «СМИ»-текстов золота
MAP_SCHEMA = pa.schema([("pass2_id", pa.string()), ("item_id", pa.string()), ("source_id", pa.string())])

# Копии констант annotation_ui.py: модуль при импорте запускает Streamlit. Равенство
# исходнику проверяет tests/test_coder2_package.py (P4).
SENT_LABELS = {1: "⊕ Позитив (+1)", 0: "○ Нейтрал (0)", -1: "⊖ Негатив (−1)"}
CONF_LABELS = {1: "1 — low", 2: "2 — med", 3: "3 — high"}
CS_LABELS = {"yes": "Да — есть code-switching", "no": "Нет code-switching"}
SAVE_LABEL = "Сохранить и далее →"
PRESET_LABELS = {"A": "[0] off_topic · тон 0 · уверенность 3",
                 "B": "[9] off_topic · тон 0 · уверенность 2"}
PRESET_CAPTION = "Пресет off_topic (только заполняет форму; сохранить — Enter):"

# R2 проверки v1.1 (scratch r1.py сессии 2026-09-29): жалоба на ошибку СМИ, не gov.
# «СМИ»-пятёрка - тексты, где из R2 срабатывает только сми\b: под RE2 их не было.
R2_PATTERN = re.compile(r"опечат|ошиб|исправьте|неправильн|неверн|перепута|қате|журналист|редакц|админ|сми\b|"
                        r"typo|mistake|error", re.I)
R2_WITHOUT_SMI = re.compile(r"опечат|ошиб|исправьте|неправильн|неверн|перепута|қате|журналист|редакц|админ|"
                            r"typo|mistake|error", re.I)

# Примеры кодбука для калибровки: текст дословно из docs/annotation_guidelines.md (с v1.2).
# В пуле калибровки нет +1 и нет on-topic документов government, поэтому они даны здесь.
CODEBOOK_EXAMPLES: tuple[dict, ...] = (
    {"id": "EX-1", "text": 'Министр: "Новый закон даст 2000 рабочих мест"',
     "context": "Пример кодбука (не документ корпуса). В кавычках — прямая речь должностного лица (министр). "
                "Канал в слепой разметке не виден; в канале госоргана правило (e) применит постобработка.",
     "sentiment": 0, "topics": None, "topic_note": "Тема для этого примера в кодбуке не задана.",
     "section": "§3.3 (v1.2.3), §2.1",
     "explanation": "Автор поста своей оценки не добавляет → 0. Оценочная речь министра, явно приписанная ему "
                    "(названа польза — «даст 2000 рабочих мест»), → в примечании OFFICIAL_QUOTE:+1; в канале "
                    "госоргана постобработка даст +1. Депутаты, эксперты, частные и иностранные лица тегом не "
                    "отмечаются."},
    {"id": "EX-2", "text": "Правительство поручило построить завод",
     "context": "Пример кодбука (не документ корпуса). Пост в канале госоргана: поручение.",
     "sentiment": 0, "topics": None, "topic_note": "Тема для этого примера в кодбуке не задана.",
     "section": "§2.1, §3.6",
     "explanation": "Голое поручение или план, о котором просто сообщается, → 0. Если в тексте названа польза "
                    "(«…это даст 2000 рабочих мест») → +1."},
    {"id": "EX-3", "text": "Базалық мөлшерлемені төмендету дұрыс шешім",
     "context": "Пример кодбука (не документ корпуса). Текст на казахском.",
     "sentiment": 1, "topics": ["policy_rate"],
     "topic_note": "Тема — по таблице §4 (policy_rate — базовая ставка Нацбанка); в самом примере кодбука "
                   "тема не указана.",
     "section": "§2.1, §4",
     "explanation": "«Дұрыс шешім» (правильное решение) — одобрение меры → +1."},
)

# Неприемлемый контент и замена в каппе (правило автора 2026-10-16)
# Словарь зафиксирован до первого прогона и дословно записан в WAVE2_DECISIONS
# (раздел «Unsuitable content»): S = (MINOR и SEXUAL) или CSA; V = VIOLENCE. Тексты
UNSUITABLE_MINOR = re.compile(r"\b(реб[её]н\w*|дет(и|ей|ям|ьми|ях|ск\w*)|малолет\w*|несовершеннолет\w*|школьни\w*|"
                              r"подрост\w*|девоч\w*|мальчик\w*|малыш\w*|бала(лар\w*|ны|ға|сы|ның|мен)?|сәби\w*|"
                              r"оқушы\w*|жасөспірім\w*|кәмелетке)\b", re.I)
UNSUITABLE_SEXUAL = re.compile(r"\b(секс\w*|сексуал\w*|интим\w*|эрот\w*|порн\w*|изнасил\w*|насилов\w*|растл\w*|"
                               r"домогат\w*|похот\w*|голая|голые|голую|обнаж\w*|трах\w*|жыныстық|зорла\w*|"
                               r"педофил\w*)\b", re.I)
UNSUITABLE_CSA = re.compile(r"\b(педофил\w*|растлен\w*|растлил\w*|детск\w*\s+порн\w*)\b", re.I)
UNSUITABLE_VIOLENCE = re.compile(r"\b(убить|убейте|убей|убивать\s+(их|всех|таких)|расстрел\w*|повесить|перевешать|"
                                 r"вешать\s+(их|всех)|сжечь|сожгите|зарезать|перерезать|казнить|казнь|на\s+вилы|"
                                 r"гильотин\w*|замочить|уничтожить\s+(их|всех)|"
                                 r"смерть\s+(им|всем|предателям|чиновникам)|өлтір\w*|атып\s+таста\w*|"
                                 r"асып\s+таста\w*|ату\s+керек|асу\s+керек)\b", re.I)
UNSUITABLE_TAG = "#неприемлемо"
REPLACE_SEED = 20261016
REPLACEMENTS_SEALED_NAME = "wave2_kappa_replacements.json"


def unsuitable(texts: list[str], notes: list[str] | None = None) -> np.ndarray:
    """Словарь S или V (модуль re) или тег автора #неприемлемо в примечаниях."""
    texts = ["" if H.is_missing(t) else str(t) for t in texts]
    s = (wl.matches(texts, UNSUITABLE_MINOR) & wl.matches(texts, UNSUITABLE_SEXUAL)) | wl.matches(texts, UNSUITABLE_CSA)
    flags = s | wl.matches(texts, UNSUITABLE_VIOLENCE)
    if notes is not None:
        flags |= np.array([not H.is_missing(n) and UNSUITABLE_TAG in str(n) for n in notes], dtype=bool)
    return flags


def norm_text(text) -> str:
    """Текст для сравнения дублей: без регистра и лишних пробелов."""
    return " ".join(("" if H.is_missing(text) else str(text)).casefold().split())


def block_of(order: np.ndarray, k: int) -> np.ndarray:
    """Номер блока каппы по позиции в последовательности (как build_wave2_sample.labelling_order)."""
    bounds = [b[-1] for b in np.array_split(np.arange(len(order)), k)]
    return np.searchsorted(bounds, order)


def replace_unsuitable(key: pd.DataFrame, kappa_ids: list[str], flagged: set[str], drift_ids: set[str],
                       calib_ids: set[str], texts: dict[str, str], seed: int = REPLACE_SEED
                       ) -> tuple[list[str], list[tuple[str, str]]]:
    """Замена отмеченных документов каппы (правило автора 2026-10-16). Документы"""
    key = key.sort_values("doc_id").reset_index(drop=True)
    order = dict(zip(key["doc_id"], key["order"]))
    blocks = dict(zip(key["doc_id"], block_of(key["order"].to_numpy(), len(kappa_ids))))
    missing = [d for d in kappa_ids if d not in order]
    if missing:
        raise ValueError(f"документов каппы нет в выборке волны 2: {len(missing)}")
    current = list(kappa_ids)
    rng = np.random.default_rng(seed)
    pairs: list[tuple[str, str]] = []
    for old in sorted((d for d in kappa_ids if d in flagged), key=lambda d: order[d]):
        others = {norm_text(texts.get(d)) for d in current if d != old}
        cands = key.loc[[blocks[d] == blocks[old] for d in key["doc_id"]], "doc_id"].tolist()
        pick = next((c for c in (cands[i] for i in rng.permutation(len(cands)))
                     if c not in current and c not in flagged and c not in drift_ids and c not in calib_ids
                     and norm_text(texts.get(c)) not in others), None)
        if pick is None:
            raise ValueError(f"в блоке {blocks[old]} нет документа для замены")
        current[current.index(old)] = pick
        pairs.append((old, pick))
    return current, pairs


# Калибровка из волны 2 (правило автора 2026-10-16)
CALIB_W2_SEED = 20261016
CALIB_W2_RANDOM = 5
POST_WAVE_RECHECK: tuple[str, ...] = ("W2-0005", "W2-0007", "W2-0008", "W2-0018", "W2-0038", "W2-0045", "W2-0070",
                                      "W2-0073", "W2-0128", "W2-0166", "W2-0236", "W2-0484", "W2-0509", "W2-0551")
DIGEST_LINE = re.compile(r"^\s*([•▪▫◾◽➖➡▶🔹🔸🔺🔻📌📍✅❗️⚡️*–—-]|\d{1,2}[.)])", re.M)
CALIB_AGREEMENTS: dict[str, dict] = {
    "4": {"what": "отчёт власти (§3.6)", "comment": False,
          "pattern": re.compile(r"\b(стабильн\w*|без\s+сбоев|положительн\w*\s+динамик\w*|успешн\w*|рекордн\w*|"
                                r"рабочих\s+мест|жұмыс\s+орн\w*|тұрақты|табысты)\b", re.I)},
    "5": {"what": "косвенная оценка действия власти (§2.1)", "comment": True, "nonzero": True,
          "pattern": re.compile(r"\b(власт\w*|правительств\w*|акимат\w*|аким\w*|министр\w*|закон\w*|депутат\w*|"
                                r"үкімет\w*|әкім\w*|билік\w*|заң\w*)\b", re.I)},
    "8": {"what": "транспорт и инфраструктура (§3.10)",
          "pattern": re.compile(r"\b(рейс\w*|маршрут\w*|авиа\w*|аэропорт\w*|железнодорож\w*|вокзал\w*|трасс\w*|"
                                r"автобус\w*|поезд\w*|ұшақ\w*|теміржол\w*|әуежай\w*)\b", re.I)},
    "9": {"what": "преступления и коррупция (§3.10)",
          "pattern": re.compile(r"\b(хищени\w*|коррупц\w*|взятк\w*|мошенни\w*|пирамид\w*|контрабанд\w*|ущерб\w*|"
                                r"распил\w*|тендер\w*|сыбайлас\w*|алаяқ\w*)\b", re.I)},
    "12": {"what": "дайджест (§3.10)", "min_lines": 3,
           "pattern": re.compile(r"\b(главное\s+за|дайджест\w*|коротко\s+о\s+главном|итоги\s+(дня|недели)|"
                                 r"негізгі\s+жаңалық\w*)\b", re.I)},
}


def agreement_candidates(pool: pd.DataFrame, spec: dict) -> np.ndarray:
    """Кандидаты договорённости: шаблон текста (для дайджеста - или >= min_lines пунктов) и фильтры."""
    texts = ["" if H.is_missing(t) else str(t) for t in pool["text"]]
    hit = wl.matches(texts, spec["pattern"])
    if "min_lines" in spec:
        hit |= np.array([len(DIGEST_LINE.findall(t)) >= spec["min_lines"] for t in texts], dtype=bool)
    if "comment" in spec:
        hit &= pool["is_comment"].astype(bool).to_numpy() == spec["comment"]
    if spec.get("nonzero"):
        hit &= (pool["label_sentiment"].astype("Int64") != 0).fillna(False).to_numpy(dtype=bool)
    return hit


def wave2_calibration_pool(labelling: pd.DataFrame, items: pd.DataFrame, kappa_ids: set[str]) -> pd.DataFrame:
    """Пул калибровки из волны 2 (строки файла разметки); исключения - в шапке раздела."""
    kind = items.set_index("item_id")["kind"]
    source = items.set_index("item_id")["source_id"]
    lab = labelling[labelling["label_sentiment"].notna()].copy()
    lab["source_id"] = lab["doc_id"].map(source)
    kappa_texts = {norm_text(t) for t in labelling.loc[labelling["doc_id"].map(source).isin(kappa_ids), "text"]}
    keep = ((lab["doc_id"].map(kind) == "wave2") & ~lab["source_id"].isin(kappa_ids)
            & ~unsuitable(lab["text"].tolist(), lab["notes"].tolist())
            & ~lab["doc_id"].isin(POST_WAVE_RECHECK) & (lab["label_confidence"].astype("Int64") != 1).fillna(True)
            & ~lab["text"].map(norm_text).isin(kappa_texts))
    return lab[keep.to_numpy(dtype=bool)].sort_values("doc_id").reset_index(drop=True)


def select_wave2_calibration(pool: pd.DataFrame, skip: set[str] = frozenset(), seed: int = CALIB_W2_SEED,
                             n_random: int = CALIB_W2_RANDOM, uncovered: set[str] = frozenset()
                             ) -> list[tuple[str, str]]:
    """[(договорённость или «random», W2-id)] в порядке показа. По каждой договорённости -"""
    unknown = set(uncovered) - set(CALIB_AGREEMENTS)
    if unknown:
        raise ValueError(f"нет таких договорённостей: {sorted(unknown)}")
    rng = np.random.default_rng(seed)
    chosen: list[tuple[str, str]] = []
    taken: set[str] = set()
    for name, spec in CALIB_AGREEMENTS.items():
        cands = pool.loc[agreement_candidates(pool, spec), "doc_id"].tolist()
        perm = rng.permutation(len(cands))
        if name in uncovered:
            continue
        pick = next((cands[i] for i in perm if cands[i] not in skip | taken), None)
        if pick is None:
            raise ValueError(f"договорённость {name}: в пуле нет кандидата")
        chosen.append((name, pick))
        taken.add(pick)
    n_random += len(uncovered)
    rest = pool["doc_id"].tolist()
    picks = [rest[i] for i in rng.permutation(len(rest)) if rest[i] not in skip | taken][:n_random]
    if len(picks) < n_random:
        raise ValueError(f"пул мал: случайных {len(picks)} < {n_random}")
    chosen += [("random", p) for p in picks]
    return [chosen[i] for i in rng.permutation(len(chosen))]


CALIB_REDRAW_SEED = 20261017

_RESERVOIR = r"су\s+қойма\w*|водохранилищ\w*"
CALIB_OVERLAP: dict[str, list[list[str]]] = {
    "W2-0358": [], "W2-0585": [], "W2-0420": [],
    "W2-0710": [[r"есимхан\w*"], [r"жанабыл\w*"], [r"суюншал\w*|сүйіншәл\w*"]],
    "W2-0338": [[r"қызылағаш\w*|кызылагаш\w*"], [r"албарбөгет\w*|албарбогет\w*"], [r"қарақуыс\w*|каракуыс\w*"],
                [r"андас\w*\W*3"], [r"найман\w*", r"су\s+арна\w*|канал\w*"],
                [r"қонаев\w*\s+су\s+арна\w*|конаев\w*\s+канал\w*|канал\w*\s+(им\w*\.?\s+)?(д\.\s*)?конаев\w*"],
                [r"биопруд\w*"], [r"\btalsim\b"], [r"қазсушар\w*|казсушар\w*|казводхоз\w*"],
                [r"мөлдір\s+бұлақ\w*|молдир\s+булак\w*"], [r"болашақтың\s+қайнар\w*"],
                [r"бәйдібек\w*|байдибек\w*", _RESERVOIR], [r"ақтөбе\w*|актобе\w*|актюбин\w*", _RESERVOIR],
                [r"\bшар\s+су\s+қойма\w*|шарск\w*\s+водохранилищ\w*"], [r"киров\w*", _RESERVOIR],
                [r"қапшағай\w*|капшагай\w*", _RESERVOIR], [r"жабай\w*", r"тоған\w*|пруд\w*|водохранилищ\w*"]],
    "W2-0246": [[r"\blrt\b|\bлрт\b|легкорельс\w*", r"алмат\w*"]],
    "W2-0706": [[r"\bбакал(а|у|ом|е|ды|дың|ға|мен)?\b"], [r"aster\s*auto|астер\s*авто"]],
    "W2-0122": [[r"\bасар\w*"]],
    "W2-0615": [[r"\bкаэс\b|казахстанск\w*\s+атомн\w*\s+электрическ\w*\s+станц\w*|"
                 r"қазақстан\w*\s+атом\w*\s+электр\w*\s+станс\w*"]],
    "W2-0343": [[r"нурбол\w*"]],
}


def overlap_count(texts: list, groups: list[list[str]]) -> int:
    """Сколько текстов пересекаются с документом: все шаблоны одной из групп (модуль re)."""
    if not groups or not texts:
        return 0
    clean = ["" if H.is_missing(t) else str(t) for t in texts]
    hit = np.zeros(len(clean), dtype=bool)
    for group in groups:
        both = np.ones(len(clean), dtype=bool)
        for pattern in group:
            both &= wl.matches(clean, re.compile(pattern, re.I))
        hit |= both
    return int(hit.sum())


def on_topic_mask(frame: pd.DataFrame) -> np.ndarray:
    """On-topic по метке основного разметчика: off_topic нет среди тем."""
    return np.array(["off_topic" not in H.parse_topics(v) for v in frame["label_topic"]], dtype=bool)


def redraw_on_topic(pool: pd.DataFrame, keep: dict[str, str], n: int, seed: int = CALIB_REDRAW_SEED
                    ) -> list[tuple[str, str]]:
    outside = [d for d in keep if d not in set(pool["doc_id"])]
    if outside:
        raise ValueError(f"оставленные документы не из пула: {len(outside)}")
    cands = pool.loc[on_topic_mask(pool) & ~pool["doc_id"].isin(keep).to_numpy(), "doc_id"].tolist()
    if len(cands) < n:
        raise ValueError(f"on-topic в пуле {len(cands)} < {n}")
    rng = np.random.default_rng(seed)
    picks = [cands[i] for i in sorted(rng.choice(len(cands), n, replace=False))]
    chosen = [(a, d) for d, a in keep.items()] + [("random-on-topic", d) for d in picks]
    return [chosen[i] for i in rng.permutation(len(chosen))]


def check_wave2_calibration(selected: list[str], labelling: pd.DataFrame, items: pd.DataFrame,
                            kappa_ids: set[str]) -> None:
    """Проверка после отбора - заново по каждому списку, не по пулу. Нарушение - только счётчики."""
    rows = labelling.set_index("doc_id").loc[selected]
    meta = items.set_index("item_id").loc[selected]
    kappa_texts = {norm_text(t) for t in labelling.loc[labelling["doc_id"].map(
        items.set_index("item_id")["source_id"]).isin(kappa_ids), "text"]}
    counts = {"каппа": int(meta["source_id"].isin(kappa_ids).sum()), "дрейф": int((meta["kind"] != "wave2").sum()),
              "не размечен": int(rows["label_sentiment"].isna().sum()),
              "перепроверка": int(pd.Index(selected).isin(POST_WAVE_RECHECK).sum()),
              "уверенность 1": int((rows["label_confidence"].astype("Int64") == 1).fillna(False).sum()),
              "неприемлемый": int(unsuitable(rows["text"].tolist(), rows["notes"].tolist()).sum()),
              "дубль текста каппы": int(rows["text"].map(norm_text).isin(kappa_texts).sum()),
              "повторы": len(selected) - len(set(selected))}
    bad = {k: v for k, v in counts.items() if v}
    if bad:
        raise RuntimeError(f"калибровка задевает исключённые документы: {bad}")


# Кодбук и глоссарий
def codebook_version(md_text: str | None = None) -> str:
    """Версия кодбука из строки «**Версия:** X» docs/annotation_guidelines.md."""
    text = GUIDELINES_MD.read_text(encoding="utf-8") if md_text is None else md_text
    m = re.search(r"^\*\*Версия:\*\*\s*([0-9][0-9.]*[0-9])\s*$", text, flags=re.MULTILINE)
    if not m:
        raise ValueError("в кодбуке нет строки «**Версия:** X»")
    return m.group(1)


def guidelines_pdf_name(version: str) -> str:
    return f"annotation_guidelines_v{version}.pdf"


def free_of_item_ids(text: str) -> bool:
    """В тексте нет W2-id: PDF кодбука уходит в пакет каппы, второй разметчик W2-id не видит."""
    return ITEM_ID_RE.search(text) is None


@dataclass(frozen=True)
class GlossarySnapshot:
    """Снимок глоссария: строки (GLOSSARY_COLUMNS), канонический CSV, его SHA-256."""
    rows: list[dict]
    text: str
    sha256: str
    source_sha256: str
    n: int


def glossary_snapshot(path: Path = GLOSSARY_PATH) -> GlossarySnapshot:
    """
    Замороженный снимок cs_glossary.csv: только GLOSSARY_COLUMNS, порядок файла, без
    пустых строк. Хэш - по каноническому CSV (UTF-8, LF), поэтому first_item и
    """
    if not path.is_file():
        raise ValueError(f"{path}: нет файла глоссария")
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    missing = [c for c in GLOSSARY_COLUMNS if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(f"{path.name}: нет колонок {missing}")
    rows = [{c: (r.get(c) or "").strip() for c in GLOSSARY_COLUMNS} for r in reader]
    rows = [r for r in rows if any(r.values())]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(GLOSSARY_COLUMNS)
    writer.writerows([[r[c] for c in GLOSSARY_COLUMNS] for r in rows])
    text = out.getvalue()
    return GlossarySnapshot(rows=rows, text=text, sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                            source_sha256=hashlib.sha256(raw).hexdigest(), n=len(rows))


# Конфигурация и блоки данных
def hotkey_actions(mapping: dict[str, str]) -> dict[str, list]:
    """Клавиши слепого режима (клавиша -> ключ кнопки) -> клавиша -> [поле, значение];"""
    fields = {"sentiment": "sentiment", "confidence": "confidence", "cs": "codeswitching"}
    out: dict[str, list] = {}
    for key, button in mapping.items():
        if button == "nav_save":
            out[key] = ["save", None]
            continue
        preset = re.fullmatch(r"btn_preset_(.+)", button)
        if preset:
            if preset.group(1) not in H.BLIND_PRESETS:
                raise ValueError(f"клавиша {key!r}: нет пресета {preset.group(1)!r}")
            out[key] = ["preset", preset.group(1)]
            continue
        m = re.fullmatch(r"btn_w_(sentiment|confidence|cs)_(.+)", button)
        if not m:
            raise ValueError(f"клавиша {key!r}: неизвестная кнопка {button!r}")
        field = fields[m.group(1)]
        out[key] = [field, m.group(2) if field == "codeswitching" else int(m.group(2))]
    return out


def physical_codes(keys) -> dict[str, str]:
    """
    Физическая клавиша (KeyboardEvent.code) -> клавиша интерфейса: цифра d - Digit<d> и
    Numpad<d>, латинская буква x - Key<X>, enter - Enter и NumpadEnter. По коду клавиши
    """
    out: dict[str, str] = {}
    for key in keys:
        if re.fullmatch(r"[0-9]", key):
            out[f"Digit{key}"] = key
            out[f"Numpad{key}"] = key
        elif re.fullmatch(r"[a-z]", key):
            out[f"Key{key.upper()}"] = key
        elif key == "enter":
            out["Enter"] = key
            out["NumpadEnter"] = key
        else:
            raise ValueError(f"клавиша {key!r}: нет физического кода (ожидается цифра, латинская буква или enter)")
    return out


def tool_config(kind: str) -> dict:
    """Конфигурация инструмента, встроенная в HTML. / HTML-ге енгізілген баптау."""
    if kind not in KINDS:
        raise ValueError(f"вид пакета {kind!r}: допустимо {KINDS}")
    hotkeys = hotkey_actions({**H.BLIND_HOTKEYS, **H.BLIND_PRESET_HOTKEYS})
    return {"kind": kind, "tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS[kind], "title": TITLES[kind],
            "codebook_version": codebook_version(),
            "export_format": EXPORT_FORMAT, "export_format_version": EXPORT_FORMAT_VERSION,
            "topics": list(H.TOPICS), "topic_labels": dict(H.TOPIC_LABELS_RU),
            "sentiment_order": list(SENT_LABELS), "sentiment_labels": {str(k): v for k, v in SENT_LABELS.items()},
            "confidence_order": list(CONF_LABELS), "confidence_labels": {str(k): v for k, v in CONF_LABELS.items()},
            "cs_labels": dict(CS_LABELS), "save_label": SAVE_LABEL,
            "presets": json.loads(json.dumps(H.BLIND_PRESETS)), "preset_labels": dict(PRESET_LABELS),
            "preset_caption": PRESET_CAPTION, "hotkeys": hotkeys, "hotkey_codes": physical_codes(hotkeys),
            "remind_every": REMIND_EVERY}


def data_block(obj) -> str:
    """
    JSON для <script type="application/json">: компактный, «<» -> \\u003c (никакой
    «</script>» или «<!--» в тексте не закроет блок); CR и NUL json экранирует сам.
    """
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def block_sha256(block: str) -> str:
    """Хэш пакета: SHA-256 UTF-8 байтов блока документов (так же считает HTML)."""
    return hashlib.sha256(block.encode("utf-8")).hexdigest()


def extract_block(page: str, name: str) -> str:
    """Текст блока <script type="application/json" id=name>; ровно один, иначе ValueError."""
    found = re.findall(r'<script type="application/json" id="' + re.escape(name) + r'">(.*?)</script>', page,
                       flags=re.DOTALL)
    if len(found) != 1:
        raise ValueError(f"блок {name!r}: найдено {len(found)}, нужен ровно один")
    return found[0]


# Самохеш страницы (открытая задача 4): поле page_sha256 конфигурации = SHA-256 файла, где в этом поле 64 нуля.
PAGE_SHA_RE = re.compile(r'"page_sha256":"([0-9a-f]{64})"')
PAGE_SHA_ZERO = "0" * 64


def _page_slot(page: str) -> re.Match:
    found = list(PAGE_SHA_RE.finditer(page))
    if len(found) != 1:
        raise ValueError(f"страница: поле page_sha256 найдено {len(found)} раз, нужно ровно одно")
    return found[0]


def embed_page_sha256(page: str) -> str:
    """Вписать самохеш в поле page_sha256 (в нём должны стоять 64 нуля). / Беттің өзіндік хэші."""
    m = _page_slot(page)
    if m.group(1) != PAGE_SHA_ZERO:
        raise ValueError("страница: в поле page_sha256 уже не нули")
    sha = hashlib.sha256(page.encode("utf-8")).hexdigest()
    return page[:m.start(1)] + sha + page[m.end(1):]


def page_self_sha256(page: str) -> tuple[str, str]:
    """(вписанный самохеш, SHA-256 той же страницы с нулями в поле); равны - страница не менялась."""
    m = _page_slot(page)
    zeroed = page[:m.start(1)] + PAGE_SHA_ZERO + page[m.end(1):]
    return m.group(1), hashlib.sha256(zeroed.encode("utf-8")).hexdigest()


def package_items(rows: pd.DataFrame) -> list[dict]:
    """Строки второго прохода (doc_id = K2-NNN) -> документы пакета: только ITEM_KEYS."""
    out = []
    for row in rows.to_dict("records"):
        if H.is_missing(row.get("text")) or not str(row["text"]).strip():
            raise ValueError(f"{row.get('doc_id')}: нет текста")
        full = {**row, "id": str(row["doc_id"]), "text": str(row["text"]),
                "date": "" if H.is_missing(row.get("date")) else str(row["date"]),
                "word_count": int(row["word_count"]), "is_comment": bool(row["is_comment"])}
        out.append({k: full[k] for k in ITEM_KEYS})
    return out


def render_html(kind: str, items: list[dict], answers: dict | None = None, glossary: list[dict] | None = None) -> str:
    """
    Самодостаточный HTML инструмента: шаблон + конфигурация + документы (+ ответы
    калибровки, + снимок глоссария; без них блок - null).
    """
    if kind not in KINDS:
        raise ValueError(f"вид пакета {kind!r}: допустимо {KINDS}")
    if not items:
        raise ValueError("пустой пакет")
    ids = [it["id"] for it in items]
    if len(set(ids)) != len(ids):
        raise ValueError("повтор id в пакете")
    if kind == "kappa" and answers is not None:
        raise ValueError("у пакета каппы ответов нет")
    if kind == "calibration" and (answers is None or set(answers) != set(ids)):
        raise ValueError("калибровка: ответ нужен для каждого документа")
    template = TEMPLATE_PATH.read_text(encoding="utf-8").replace("\r\n", "\n")
    values = {"TITLE": html_lib.escape(TITLES[kind]), "CONFIG": data_block(tool_config(kind)),
              "ITEMS": data_block(items), "ANSWERS": data_block(answers), "GLOSSARY": data_block(glossary)}
    for name in values:
        if template.count(f"__{name}__") != 1:
            raise ValueError(f"шаблон: метка __{name}__ должна встречаться ровно один раз")
    # Одна подстановка за проход: текст документа с «__ANSWERS__» не подменяется.
    return re.sub(r"__(TITLE|CONFIG|ITEMS|ANSWERS|GLOSSARY)__", lambda m: values[m.group(1)], template)


def write_once(content: str | bytes, path: Path, replace: bool = False) -> str:
    """Записать файл пакета. Тот же контент - «unchanged»; другой - отказ, а с replace -"""
    data = content.encode("utf-8") if isinstance(content, str) else content
    status = "written"
    if path.exists():
        if path.read_bytes() == data:
            return "unchanged"
        if not replace:
            raise SystemExit(f"{path}: уже есть другой файл — пакет перезаписывается только с --replace")
        status = "replaced"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return status


def prepare_folder(folder: Path, keep: set[str], replace: bool) -> list[str]:
    """
    Папка пакета перед записью: файлы сборки (HTML, PDF кодбука), которых нет в keep, -
    отказ, а с replace - удаляются (устаревший PDF); чужие файлы - отказ всегда.
    """
    if not folder.is_dir():
        return []
    present = sorted(p.name for p in folder.iterdir())
    foreign = [n for n in present if n not in keep and not OWNED_FILE_RE.match(n)]
    if foreign:
        raise SystemExit(f"{folder}: чужие файлы {foreign} — папку пакета разберите вручную")
    stale = [n for n in present if n not in keep]
    if stale and not replace:
        raise SystemExit(f"{folder}: устаревшие файлы {stale} — пересборка только с --replace")
    for name in stale:
        (folder / name).unlink()
    return stale


def verify_commitment(sealed: dict, key: str, registered: str) -> bool:
    """Запечатанный список (с солью) сходится с SHA-256 из pre-registration."""
    return bws.commitment(sealed["nonce"], list(sealed[key])) == registered


# Каппа / Каппа
def kappa_rows(labelling: pd.DataFrame, items: pd.DataFrame, kappa_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Строки K2-NNN и соответствие K2 -> W2 -> документ (wave2_labelling.kappa_pass2)."""
    return wl.kappa_pass2(labelling, items, kappa_ids)


# Калибровка / Калибрлеу
def smi_only(frame: pd.DataFrame) -> np.ndarray:
    """«СМИ»-тексты аудита RE2: не gov, из шаблона R2 срабатывает только сми\\b (модуль re)."""
    text = frame["text"].fillna("").astype(str).tolist()
    nongov = (frame["actor_type"] != "government").to_numpy(dtype=bool)
    return nongov & wl.matches(text, R2_PATTERN) & ~wl.matches(text, R2_WITHOUT_SMI)


def calibration_flags(gold: pd.DataFrame, drift_ids: set[str], listed: set[str]) -> pd.DataFrame:
    """Признаки исключения из пула калибровки (True - исключён). / Шығару белгілері."""
    flags = pd.DataFrame({"drift": gold["doc_id"].isin(set(drift_ids)).to_numpy(), "smi_only": smi_only(gold)},
                         index=gold.index)
    return pd.concat([flags, wl.drift_touched(gold, set(listed))], axis=1)


def select_calibration(gold: pd.DataFrame, flags: pd.DataFrame, seed: int = CALIB_SEED,
                       n_on: int = CALIB_N_ON, n_off: int = CALIB_N_OFF) -> list[str]:
    """
    n_on on-topic и n_off off-topic из пула простой случайной выборкой по uuid; порядок
    показа - перестановка тем же генератором. Пул бос емес болса - таңдау.
    """
    pool = gold[~flags.any(axis=1).to_numpy()]
    on = (pool["label_topic"].map(wl.gold_topic) != "off_topic").to_numpy()
    pool_on, pool_off = pool[on].sort_values("doc_id"), pool[~on].sort_values("doc_id")
    if len(pool_on) < n_on or len(pool_off) < n_off:
        raise ValueError(f"пул мал: on-topic {len(pool_on)} < {n_on} или off-topic {len(pool_off)} < {n_off}")
    rng = np.random.default_rng(seed)
    chosen = (pool_on["doc_id"].iloc[sorted(rng.choice(len(pool_on), n_on, replace=False))].tolist()
              + pool_off["doc_id"].iloc[sorted(rng.choice(len(pool_off), n_off, replace=False))].tolist())
    return [chosen[i] for i in rng.permutation(len(chosen))]


def checked_calibration(gold: pd.DataFrame, drift_ids: set[str], listed: set[str], kappa_ids: set[str],
                        seed: int = CALIB_SEED, n_on: int = CALIB_N_ON, n_off: int = CALIB_N_OFF) -> list[str]:
    """Отбор и проверка после него - не по флагам отбора, а заново по каждому списку."""
    selected = select_calibration(gold, calibration_flags(gold, drift_ids, listed), seed, n_on, n_off)
    sel = gold.set_index("doc_id").loc[selected].reset_index()
    rereview = {d for d, _ in bws.REREVIEW}
    touched = wl.drift_touched(sel, set(listed)).drop(columns=["T1_list", "T2_rereview"])
    counts = {"дрейф": int(sel["doc_id"].isin(set(drift_ids)).sum()),
              "списки v1.1": int(sel["doc_id"].isin(set(listed)).sum()),
              "re-review": int(sel["doc_id_v3"].isin(rereview).sum()),
              "«СМИ»": int(smi_only(sel).sum()), "(a)–(e)": int(touched.any(axis=1).sum()),
              "каппа": int(sel["doc_id_v3"].isin(set(kappa_ids)).sum()),
              "повторы": len(selected) - len(set(selected))}
    bad = {k: v for k, v in counts.items() if v}
    if bad:
        raise RuntimeError(f"калибровка задевает исключённые документы: {bad}")
    return selected


def calibration_payload(gold: pd.DataFrame, selected: list[str]) -> tuple[list[dict], dict]:
    """Документы калибровки (примеры кодбука, затем T-01...) и ответы к ним."""
    items: list[dict] = []
    answers: dict[str, dict] = {}
    for e in CODEBOOK_EXAMPLES:
        items.append({"id": e["id"], "text": e["text"], "date": "", "word_count": len(e["text"].split()),
                      "is_comment": False, "kind": "example", "context": e["context"]})
        answers[e["id"]] = {"source": "codebook", "sentiment": e["sentiment"], "topics": e["topics"],
                            "topic_note": e["topic_note"], "section": e["section"], "explanation": e["explanation"]}
    g = gold.set_index("doc_id")
    for i, uuid in enumerate(selected):
        r = g.loc[uuid]
        if H.is_missing(r["text"]):
            raise ValueError(f"{CALIB_FORMAT.format(i + 1)}: нет текста")
        tid = CALIB_FORMAT.format(i + 1)
        items.append({"id": tid, "text": str(r["text"]), "date": wl.display_date(r["date"], "full"),
                      "word_count": int(r["word_count"]), "is_comment": str(r["doc_id_v3"]).startswith("tgcomment_"),
                      "kind": "gold", "context": ""})
        answers[tid] = {"source": "gold", "sentiment": int(r["label_sentiment"]),
                        "topics": H.parse_topics(r["label_topic"]), "topic_note": "", "section": "",
                        "explanation": ""}
    return items, answers


CALIB_ANSWERS_NAME = "coder2_calibration_answers.json"
TAGS_RE = re.compile(r"#ирония|#неприемлемо|OFFICIAL_QUOTE:[+\-−]1")


def notes_tags(notes) -> set[str]:
    """Теги кодбука в примечаниях: #ирония, #неприемлемо, OFFICIAL_QUOTE:±1 (минус любой)."""
    return {t.replace("−", "-") for t in TAGS_RE.findall("" if H.is_missing(notes) else str(notes))}


def answers_mismatch(labelling: pd.DataFrame, answers: dict) -> list[str]:
    """W2-id, где ответ калибровки расходится с текущей меткой основного разметчика (поля и теги)."""
    rows = labelling.set_index("doc_id")
    out = []
    for item, a in answers.items():
        r = rows.loc[item]
        cs = None if H.is_missing(r["label_codeswitching"]) else str(r["label_codeswitching"])
        same = (not H.is_missing(r["label_sentiment"]) and int(r["label_sentiment"]) == a["sentiment"]
                and sorted(H.parse_topics(r["label_topic"])) == sorted(a["topics"])
                and not H.is_missing(r["label_confidence"]) and int(r["label_confidence"]) == a["confidence"]
                and cs == a["codeswitching"] and notes_tags(r["notes"]) == ({a["tag"]} if a["tag"] else set()))
        if not same:
            out.append(item)
    return out


def wave2_calibration_payload(labelling: pd.DataFrame, selected: list[dict], answers: dict
                              ) -> tuple[list[dict], dict]:
    """
    Документы калибровки волны 2: примеры кодбука, затем T-NN в порядке слотов записи
    отбора; текст, дата и длина - из файла разметки, как в слепом интерфейсе. Ответ -
    """
    items, out = calibration_payload(pd.DataFrame(columns=["doc_id"]), [])
    rows = labelling.set_index("doc_id")
    for s in selected:
        a = answers.get(s["item_id"])
        if a is None:
            raise ValueError(f"{s['slot']}: нет ответа для документа калибровки")
        r = rows.loc[s["item_id"]]
        if H.is_missing(r["text"]) or not str(r["text"]).strip():
            raise ValueError(f"{s['slot']}: нет текста")
        items.append({"id": s["slot"], "text": str(r["text"]), "date": "" if H.is_missing(r["date"]) else str(r["date"]),
                      "word_count": int(r["word_count"]), "is_comment": bool(r["is_comment"]), "kind": "doc",
                      "context": ""})
        out[s["slot"]] = {"source": "codebook_doc", "sentiment": a["sentiment"], "topics": list(a["topics"]),
                          "confidence": a["confidence"], "codeswitching": a["codeswitching"], "tag": a["tag"],
                          "topic_note": "", "section": a["section"], "explanation": a["explanation"]}
    return items, out


# Кодбук для PDF
GUIDELINES_CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt; line-height: 1.45; color: #111;
       max-width: 180mm; margin: 0 auto; }
h1 { font-size: 17pt; } h2 { font-size: 13.5pt; margin-top: 1.4em; } h3 { font-size: 11.5pt; }
h1, h2, h3 { page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 0.6em 0; page-break-inside: auto; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #999; padding: 3px 6px; vertical-align: top; text-align: left; }
th { background: #eee; }
blockquote { margin: 0.6em 0; padding: 0.2em 0.9em; border-left: 3px solid #999; color: #333; }
code { font-family: Consolas, monospace; font-size: 9.5pt; background: #f2f2f2; padding: 0 2px; }
hr { border: 0; border-top: 1px solid #bbb; }
"""


RAW_HTML_RE = re.compile(r"<[A-Za-zА-Яа-яЁё/!]")


def raw_html_free(md_text: str) -> bool:
    """В markdown нет сырого HTML: markdown-it пропускает его как тег, и текст пропадает из PDF."""
    return RAW_HTML_RE.search(md_text) is None


def guidelines_html(md_text: str) -> str:
    """docs/annotation_guidelines.md -> HTML для печати в PDF (markdown-it-py, таблицы)."""
    from markdown_it import MarkdownIt
    body = MarkdownIt("commonmark").enable("table").render(md_text)
    return ("<!doctype html>\n<html lang=\"ru\">\n<head>\n<meta charset=\"utf-8\">\n"
            f"<title>Annotation Guidelines v{codebook_version(md_text)}</title>\n<style>" + GUIDELINES_CSS + "</style>\n</head>\n<body>\n"
            + body + "</body>\n</html>\n")


# Команды / Командалар
def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_sealed(out_dir: Path, name: str, key: str, registered_key: str) -> dict:
    """Запечатанный список, сверенный с pre-registration; не сходится - отказ."""
    prereg = json.loads((out_dir / bws.PREREG_PATH.name).read_text(encoding="utf-8"))
    sealed = json.loads((out_dir / bws.SEALED_DIRNAME / name).read_text(encoding="utf-8"))
    if not verify_commitment(sealed, key, prereg[registered_key]["sha256"]):
        raise SystemExit(f"{name}: хэш не сходится с {bws.PREREG_PATH.name} — список не тот, что зарегистрирован")
    return sealed


def copy_pdf(pdf: Path, target_dir: Path, replace: bool) -> tuple[str, str]:
    """
    PDF кодбука в папку пакета; имя обязано совпасть с версией кодбука
    (annotation_guidelines_v<версия>.pdf). Возвращает (имя, SHA-256) для манифеста.
    """
    name = guidelines_pdf_name(codebook_version())
    if not pdf.is_file():
        raise SystemExit(f"{pdf}: нет файла PDF")
    if pdf.name != name:
        raise SystemExit(f"{pdf.name}: ожидается {name} — PDF другой версии кодбука")
    write_once(pdf.read_bytes(), target_dir / name, replace=replace)
    return name, file_sha256(target_dir / name)


def write_map(mapping: pd.DataFrame, path: Path) -> None:
    """Соответствие K2 -> W2 -> документ в sealed/: один раз; повтор - только тот же."""
    if path.exists():
        if not pio.read_parquet(path).equals(mapping.reset_index(drop=True)):
            raise SystemExit(f"{path.name}: уже есть другое соответствие K2")
        return
    bws.write_parquet_checked(mapping.reset_index(drop=True), path, MAP_SCHEMA)


def shown_path(path: Path) -> str:
    """Путь для вывода: от корня проекта, а вне проекта (--out-dir в другом месте) - полный."""
    resolved = path.resolve()
    root = PROJECT_ROOT.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(resolved)


def report_checks(checks: dict[str, bool]) -> None:
    for name, ok in checks.items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    failed = [n for n, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(f"проверки сборки не пройдены: {failed}")


def write_package(page: str, folder: Path, html_name: str, pdf: Path, replace: bool) -> dict:
    """HTML и PDF в папку пакета (после проверок сборки); что было и что стало - в манифест."""
    pdf_name = guidelines_pdf_name(codebook_version())
    if not pdf.is_file() or pdf.name != pdf_name:
        raise SystemExit(f"{pdf}: нужен существующий {pdf_name} — папка пакета не тронута")
    html_path = folder / html_name
    previous = file_sha256(html_path) if html_path.is_file() else None
    removed = prepare_folder(folder, {html_name, pdf_name}, replace)
    status = write_once(page, html_path, replace=replace)
    pdf_name, pdf_sha = copy_pdf(pdf, folder, replace)
    return {"html_path": html_path, "html_status": status, "html_sha256": file_sha256(html_path),
            "previous_html_sha256": previous if status == "replaced" else None, "removed_files": removed,
            "guidelines_pdf": pdf_name, "guidelines_pdf_sha256": pdf_sha}


CALIB_DRAW_NAME = "coder2_calibration_draw.json"


def calibration_item_ids(out_dir: Path) -> list[str]:
    """W2-id документов калибровки из записи отбора; без неё - отказ (калибровка собирается первой)."""
    path = out_dir / CALIB_DRAW_NAME
    if not path.is_file():
        raise SystemExit(f"{path.name}: нет записи отбора калибровки — сначала calibration-draw")
    return [s["item_id"] for s in json.loads(path.read_text(encoding="utf-8"))["selected"]]


def kappa_with_replacements(out_dir: Path, kappa: dict, labelling: pd.DataFrame, items: pd.DataFrame
                            ) -> tuple[list[str], list[tuple[str, str]], dict]:
    """Список каппы после правила замены и независимая проверка каждой замены (счётчики)."""
    key = pio.read_parquet(out_dir / bws.SAMPLE_PATH.name, columns=["doc_id", "order"])
    w2 = items[items["kind"] == "wave2"]
    lab = labelling.set_index("doc_id").loc[w2["item_id"]]
    flags = unsuitable(lab["text"].tolist(), lab["notes"].tolist())
    flagged = set(w2["source_id"].to_numpy()[flags])
    texts = dict(zip(w2["source_id"], lab["text"]))
    drift = set(items.loc[items["kind"] != "wave2", "source_id"])
    calib = set(items.set_index("item_id").loc[calibration_item_ids(out_dir), "source_id"])
    final, pairs = replace_unsuitable(key, list(kappa["doc_ids"]), flagged, drift, calib, texts)
    blocks = dict(zip(key.sort_values("doc_id")["doc_id"],
                      block_of(key.sort_values("doc_id")["order"].to_numpy(), len(final))))
    new = [p[1] for p in pairs]
    others = {p[1]: {norm_text(texts[d]) for d in final if d != p[1]} for p in pairs}
    checks = {f"замены: {len(pairs)}; остальной список = зарегистрированному":
                  len(final) == len(kappa["doc_ids"]) and set(final) - set(new) == set(kappa["doc_ids"]) - {p[0] for p in pairs},
              "каждая замена — из блока заменённого, не отмечена, не дрейф, не калибровка, не дубль текста каппы":
                  all(blocks[a] == blocks[b] and b not in flagged and b not in drift and b not in calib
                      and norm_text(texts[b]) not in others[b] for a, b in pairs),
              "в итоговом списке нет отмеченных документов": not set(final) & flagged}
    return final, pairs, checks


def run_kappa(out_dir: Path, pdf: Path, replace: bool, glossary_path: Path = GLOSSARY_PATH) -> int:
    """Пакет каппы в sealed/coder2_package/ со снимком глоссария. Печатает только счётчики."""
    sealed_dir = out_dir / bws.SEALED_DIRNAME
    prereg = json.loads((out_dir / bws.PREREG_PATH.name).read_text(encoding="utf-8"))
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pio.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pio.read_parquet(sealed_dir / wl.ITEMS_SEALED_NAME)
    glossary = glossary_snapshot(glossary_path)
    snapshot_at = datetime.now().astimezone().isoformat(timespec="seconds")
    final_ids, pairs, replace_checks = kappa_with_replacements(out_dir, kappa, labelling, items)
    rows, mapping = kappa_rows(labelling, items, final_ids)
    pkg = package_items(rows)
    page = render_html("kappa", pkg, glossary=glossary.rows)
    block = extract_block(page, "items")
    pos = items.set_index("item_id").loc[mapping["item_id"], "position"].to_numpy()
    first = labelling.set_index("doc_id").loc[mapping["item_id"]]
    lang = pio.read_table(wl.V5_PATH, columns=["doc_id", "language", "source"],
                         filters=[("doc_id", "in", mapping["source_id"].tolist())]).to_pandas().set_index("doc_id")
    lang = lang.loc[mapping["source_id"]]
    is_comment = np.array([it["is_comment"] for it in pkg])
    checks = {
        f"документов каппы n = {prereg['kappa']['n']}": len(pkg) == prereg["kappa"]["n"] == 100,
        **replace_checks,
        "id K2-001…K2-100 подряд": [it["id"] for it in pkg] == [wl.PASS2_FORMAT.format(i) for i in range(1, 101)],
        "порядок = относительному порядку разметки волны 2": bool((np.diff(pos) > 0).all()),
        "текст, дата, длина = файлу разметки": (
            [it["text"] for it in pkg] == first["text"].tolist() and [it["date"] for it in pkg] == first["date"].tolist()
            and [it["word_count"] for it in pkg] == first["word_count"].astype(int).tolist()),
        "в документах только ключи ITEM_KEYS": all(tuple(it) == ITEM_KEYS for it in pkg),
        "в HTML нет W2-id (в том числе из first_item глоссария)": free_of_item_ids(page),
        "в кодбуке (из него PDF пакета) нет W2-id": free_of_item_ids(GUIDELINES_MD.read_text(encoding="utf-8")),
        "в HTML нет корпусных doc_id каппы": not any(s in page for s in mapping["source_id"]),
        "блок документов извлекается без потерь": json.loads(block) == pkg,
        f"блок глоссария = снимку ({glossary.n} строк)": json.loads(extract_block(page, "glossary")) == glossary.rows,
        "комментарий по файлу разметки = по v5": bool((is_comment == (lang["source"] == "telegram_comment")
                                                        .to_numpy()).all()),
    }
    report_checks(checks)
    written = write_package(page, sealed_dir / PACKAGE_DIRNAME, KAPPA_HTML_NAME, pdf, replace)
    write_map(mapping, sealed_dir / wl.PASS2_MAP_NAME.format(coder=PASS2_CODER))
    final_sha = bws.commitment(kappa["nonce"], sorted(final_ids))
    atomic_write_json({"rule": "docs/WAVE2_DECISIONS_2026-10-05.md (замена неприемлемых документов каппы)",
                       "seed": REPLACE_SEED, "pairs": [list(p) for p in pairs], "final_sha256": final_sha,
                       "scheme": kappa.get("scheme")}, sealed_dir / REPLACEMENTS_SEALED_NAME)
    counts = {"language": {str(k): int(v) for k, v in lang["language"].value_counts().items()},
              "comments": int(is_comment.sum()), "posts": int((~is_comment).sum())}
    html_path = written.pop("html_path")
    atomic_write_json({"tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS["kappa"],
                       "package_sha256": block_sha256(block), "html_file": html_path.name, **written, "n": len(pkg),
                       "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity(), "kappa_registration_sha256": prereg["kappa"]["sha256"],
                       "replacements": {"n": len(pairs), "seed": REPLACE_SEED, "final_sha256": final_sha,
                                        "sealed_file": REPLACEMENTS_SEALED_NAME},
                       "pass2_map": wl.PASS2_MAP_NAME.format(coder=PASS2_CODER),
                       "codebook_version": codebook_version(), "guidelines_md_sha256": file_sha256(GUIDELINES_MD),
                       "glossary": {"snapshot_at": snapshot_at, "source": glossary_path.name, "rows": glossary.n,
                                    "columns": list(GLOSSARY_COLUMNS), "sha256": glossary.sha256,
                                    "source_sha256": glossary.source_sha256},
                       "counts": counts, "checks": checks}, sealed_dir / KAPPA_MANIFEST_NAME)
    print(json.dumps({"html": f"{shown_path(html_path)} ({written['html_status']})",
                      "pdf": written["guidelines_pdf"], "removed": written["removed_files"],
                      "replaced_unsuitable": len(pairs),
                      "glossary_rows": glossary.n, "glossary_sha256": glossary.sha256[:16] + "…",
                      "package_sha256": block_sha256(block)[:16] + "…", **counts}, ensure_ascii=False, indent=2))
    return 0


def parse_skips(values: list[str]) -> dict[str, str]:
    """«W2-0123:причина» -> {W2-0123: причина}; причина обязательна."""
    out = {}
    for v in values:
        item, _, reason = v.partition(":")
        if not re.fullmatch(r"W2-\d{4}", item.strip()) or not reason.strip():
            raise SystemExit(f"--skip {v!r}: ожидается W2-NNNN:причина")
        out[item.strip()] = reason.strip()
    return out


def parse_uncovered(values: list[str]) -> dict[str, str]:
    """«12:причина» -> {12: причина}; договорённость из CALIB_AGREEMENTS, причина обязательна."""
    out = {}
    for v in values:
        name, _, reason = v.partition(":")
        if name.strip() not in CALIB_AGREEMENTS or not reason.strip():
            raise SystemExit(f"--uncovered {v!r}: ожидается <{'|'.join(CALIB_AGREEMENTS)}>:причина")
        out[name.strip()] = reason.strip()
    return out


def run_calibration_draw(out_dir: Path, skips: dict[str, str], uncovered: dict[str, str] | None = None) -> int:
    """
    Отбор калибровки из волны 2 для проверки автором: печатает выбранные документы с
    метками основного разметчика и пишет запись отбора (W2-id, договорённость, пропуски с причинами).
    """
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pio.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pio.read_parquet(out_dir / bws.SEALED_DIRNAME / wl.ITEMS_SEALED_NAME)
    uncovered = uncovered or {}
    pool = wave2_calibration_pool(labelling, items, set(kappa["doc_ids"]))
    chosen = select_wave2_calibration(pool, set(skips), uncovered=set(uncovered))
    selected = [c[1] for c in chosen]
    check_wave2_calibration(selected, labelling, items, set(kappa["doc_ids"]))
    atomic_write_json({"rule": "docs/WAVE2_DECISIONS_2026-10-05.md (калибровка из волны 2)", "seed": CALIB_W2_SEED,
                       "selected": [{"slot": CALIB_FORMAT.format(i + 1), "agreement": a, "item_id": d}
                                    for i, (a, d) in enumerate(chosen)],
                       "skipped": [{"item_id": k, "reason": v} for k, v in skips.items()],
                       "uncovered": [{"agreement": k, "reason": v} for k, v in uncovered.items()],
                       "drawn_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity()}, out_dir / CALIB_DRAW_NAME)
    rows = labelling.set_index("doc_id")
    for i, (a, d) in enumerate(chosen):
        r = rows.loc[d]
        what = CALIB_AGREEMENTS[a]["what"] if a in CALIB_AGREEMENTS else "случайный"
        print(f"\n=== {CALIB_FORMAT.format(i + 1)} · {d} · договорённость {a}: {what}")
        print(f"метки: тональность {r['label_sentiment']}, темы {r['label_topic']}, уверенность {r['label_confidence']}, "
              f"code-switching {r['label_codeswitching']}, комментарий {bool(r['is_comment'])}, слов {r['word_count']}")
        print(str(r["text"]))
    return 0


def parse_keep(values: list[str]) -> dict[str, str]:
    """«W2-0420:2» -> {W2-0420: «2»}: оставленный документ и договорённость, которую он показывает."""
    out = {}
    for v in values:
        item, _, agreement = v.partition(":")
        if not re.fullmatch(r"W2-\d{4}", item.strip()) or not agreement.strip():
            raise SystemExit(f"--keep {v!r}: ожидается W2-NNNN:договорённость")
        out[item.strip()] = agreement.strip()
    return out


def run_calibration_redraw(out_dir: Path, keep: dict[str, str], n: int, seed: int) -> int:
    """Оставить выбранные документы и перетянуть n случайных слотов из on-topic пула;"""
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pio.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pio.read_parquet(out_dir / bws.SEALED_DIRNAME / wl.ITEMS_SEALED_NAME)
    pool = wave2_calibration_pool(labelling, items, set(kappa["doc_ids"]))
    chosen = redraw_on_topic(pool, keep, n, seed)
    check_wave2_calibration([d for _, d in chosen], labelling, items, set(kappa["doc_ids"]))
    record = out_dir / CALIB_DRAW_NAME
    previous = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else None
    atomic_write_json({"rule": "docs/WAVE2_DECISIONS_2026-10-05.md (калибровка из волны 2, перебор on-topic)",
                       "seed": seed, "selected": [{"slot": CALIB_FORMAT.format(i + 1), "agreement": a, "item_id": d}
                                                  for i, (a, d) in enumerate(chosen)],
                       "kept": [{"item_id": d, "agreement": a} for d, a in keep.items()], "n_redrawn": n,
                       "drawn_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity(), "previous": previous}, record)
    rows = labelling.set_index("doc_id")
    for i, (a, d) in enumerate(chosen):
        print(f"{CALIB_FORMAT.format(i + 1)} · {d} · {a}")
    for i, (a, d) in enumerate(chosen):
        if a != "random-on-topic":
            continue
        r = rows.loc[d]
        print(f"\n=== {CALIB_FORMAT.format(i + 1)} · {d} · новый on-topic")
        print(f"метки: тональность {r['label_sentiment']}, темы {r['label_topic']}, уверенность {r['label_confidence']}, "
              f"code-switching {r['label_codeswitching']}, комментарий {bool(r['is_comment'])}, слов {r['word_count']}")
        print(str(r["text"]))
    return 0


def run_calibration_overlap(out_dir: Path) -> int:
    """Пересечение сюжетов каждого документа калибровки с текстами каппы: только счётчики по слотам."""
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pio.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pio.read_parquet(out_dir / bws.SEALED_DIRNAME / wl.ITEMS_SEALED_NAME)
    rows, _ = kappa_rows(labelling, items, kappa["doc_ids"])
    texts = rows["text"].tolist()
    own = labelling.set_index("doc_id")["text"]
    for s in json.loads((out_dir / CALIB_DRAW_NAME).read_text(encoding="utf-8"))["selected"]:
        groups = CALIB_OVERLAP.get(s["item_id"])
        if groups is None:
            raise SystemExit(f"{s['slot']}: для документа не записаны основы (CALIB_OVERLAP)")
        # Положительный контроль: основы документа обязаны найти его собственный текст.
        self_hit = "нет основ" if not groups else ("да" if overlap_count([own[s["item_id"]]], groups) == 1 else "НЕТ")
        print(f"{s['slot']} · {s['item_id']} · {s['agreement']}: пересечений с каппой {overlap_count(texts, groups)}; "
              f"основы находят свой текст: {self_hit}")
    return 0


def run_calibration(out_dir: Path, pdf: Path, replace: bool) -> int:
    """
    Калибровочный HTML в wave2/coder2_calibration/ из волны 2 (запись отбора + ответы,
    решения 2026-10-16/17; без снимка глоссария); манифест рядом. Прежняя
    """
    kappa = read_sealed(out_dir, bws.KAPPA_SEALED_NAME, "doc_ids", "kappa")
    labelling = pio.read_parquet(out_dir / "labelling" / wl.LABELLING_NAME)
    items = pio.read_parquet(out_dir / bws.SEALED_DIRNAME / wl.ITEMS_SEALED_NAME)
    draw_path, answers_path = out_dir / CALIB_DRAW_NAME, out_dir / CALIB_ANSWERS_NAME
    draw = json.loads(draw_path.read_text(encoding="utf-8"))
    answers = json.loads(answers_path.read_text(encoding="utf-8"))["answers"]
    selected = draw["selected"]
    ids = [s["item_id"] for s in selected]
    check_wave2_calibration(ids, labelling, items, set(kappa["doc_ids"]))       # отказ - только счётчики
    rows, _ = kappa_rows(labelling, items, kappa["doc_ids"])
    overlaps = {d: overlap_count(rows["text"].tolist(), CALIB_OVERLAP[d]) for d in ids if d in CALIB_OVERLAP}
    cal_items, cal_answers = wave2_calibration_payload(labelling, selected, answers)
    page = render_html("calibration", cal_items, cal_answers)
    source = items.set_index("item_id").loc[ids, "source_id"].tolist()
    lab = labelling.set_index("doc_id").loc[ids]
    checks = {"10 документов, T-01…T-10 по слотам записи отбора":
                  [s["slot"] for s in selected] == [CALIB_FORMAT.format(i) for i in range(1, 11)] and len(set(ids)) == 10,
              "ответ = текущей метке владельца (поля и теги)": not answers_mismatch(labelling, {d: answers[d] for d in ids}),
              "основы пересечения записаны для каждого документа": set(overlaps) == set(ids),
              "пересечений сюжетов с каппой: 0": not any(overlaps.values()),
              "в HTML нет W2-id": free_of_item_ids(page),
              "в HTML нет корпусных doc_id": not any(s in page for s in source),
              "в кодбуке (из него PDF калибровки) нет W2-id": free_of_item_ids(GUIDELINES_MD.read_text(encoding="utf-8"))}
    report_checks(checks)
    written = write_package(page, out_dir / CALIB_DIRNAME, CALIB_HTML_NAME, pdf, replace)
    html_path = written.pop("html_path")
    on = on_topic_mask(lab)
    summary = {"selected": len(ids), "on_topic": int(on.sum()), "comments": int(lab["is_comment"].astype(bool).sum()),
               "roles": {str(k): int(v) for k, v in pd.Series([s["agreement"] for s in selected]).value_counts().items()},
               "codebook_examples": len(CODEBOOK_EXAMPLES)}
    atomic_write_json({"tool_version": TOOL_VERSION, "package_id": PACKAGE_IDS["calibration"],
                       "package_sha256": block_sha256(extract_block(page, "items")), "html_file": html_path.name,
                       **written, "rule": "docs/WAVE2_DECISIONS_2026-10-05.md (калибровка из волны 2)",
                       "draw_file": draw_path.name, "draw_sha256": file_sha256(draw_path),
                       "answers_file": answers_path.name, "answers_sha256": file_sha256(answers_path),
                       "selected_wave2_items_in_T_order": ids,
                       "built_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                       "run_identity": rv.run_identity(), "codebook_version": codebook_version(),
                       "summary": summary, "checks": checks}, out_dir / CALIB_MANIFEST_NAME)
    print(json.dumps({"html": f"{shown_path(html_path)} ({written['html_status']})",
                      "pdf": written["guidelines_pdf"], "removed": written["removed_files"], **summary},
                     ensure_ascii=False, indent=2))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("guidelines", help="HTML кодбука для печати в PDF")
    g.add_argument("--out", type=Path, required=True)
    for name, help_text in (("kappa", "пакет каппы в sealed/coder2_package/"),
                            ("calibration", "калибровочный HTML в wave2/coder2_calibration/")):
        c = sub.add_parser(name, help=help_text)
        c.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
        c.add_argument("--guidelines-pdf", type=Path, required=True,
                       help="annotation_guidelines_v<версия кодбука>.pdf")
        c.add_argument("--replace", action="store_true",
                       help="заменить записанный пакет другим содержимым и удалить устаревший PDF")
        if name == "kappa":
            c.add_argument("--glossary", type=Path, default=GLOSSARY_PATH, help="cs_glossary.csv для снимка")
    d = sub.add_parser("calibration-draw", help="отбор калибровки из волны 2 для проверки владельцем")
    d.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
    d.add_argument("--skip", action="append", default=[], help="W2-NNNN:причина, кандидат не иллюстрирует правило")
    d.add_argument("--uncovered", action="append", default=[],
                   help="N:причина, в пуле нет документа для договорённости N; её слот, случайный")
    r = sub.add_parser("calibration-redraw", help="оставить выбранные и перетянуть случайные слоты из on-topic пула")
    r.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
    r.add_argument("--keep", action="append", required=True, help="W2-NNNN:договорённость, оставить")
    r.add_argument("--n", type=int, default=CALIB_W2_RANDOM)
    r.add_argument("--seed", type=int, default=CALIB_REDRAW_SEED)
    o = sub.add_parser("calibration-overlap", help="пересечение сюжетов калибровки с каппой: счётчики по слотам")
    o.add_argument("--out-dir", type=Path, default=bws.WAVE2_DIR)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "guidelines":
        md_text = GUIDELINES_MD.read_text(encoding="utf-8")
        if not raw_html_free(md_text):
            raise SystemExit("в кодбуке сырой HTML (например, «<id>»): в PDF он пропадёт, уберите угловые скобки")
        write_once(guidelines_html(md_text), args.out)
        print(args.out)
        return 0
    if args.command == "kappa":
        return run_kappa(args.out_dir, args.guidelines_pdf, args.replace, args.glossary)
    if args.command == "calibration-draw":
        return run_calibration_draw(args.out_dir, parse_skips(args.skip), parse_uncovered(args.uncovered))
    if args.command == "calibration-redraw":
        return run_calibration_redraw(args.out_dir, parse_keep(args.keep), args.n, args.seed)
    if args.command == "calibration-overlap":
        return run_calibration_overlap(args.out_dir)
    return run_calibration(args.out_dir, args.guidelines_pdf, args.replace)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
