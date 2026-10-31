"""
Выборка волны 2 разметки из v5 - дизайн (контрольная точка A: ничего не извлекается).
Толқын 2 белгілеу іріктемесі - дизайн (A нүктесі: ештеңе алынбайды).

  venv\\Scripts\\python scripts\\build_wave2_sample.py design
  venv\\Scripts\\python scripts\\build_wave2_sample.py draw
  venv\\Scripts\\python scripts\\build_wave2_sample.py seal
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Iterable, NamedTuple

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

import codeswitch_scan as css
import filter_and_annotate as fa
import relevance_v0 as rv
import parquet_io as pio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCORED_PATH: Path = PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_scored.parquet"
SOURCES_PATH: Path = PROJECT_ROOT / "data" / "sources.json"
DESIGN_PATH: Path = PROJECT_ROOT / "logs" / "wave2" / "design.json"

NEAR_DUP_JACCARD = Fraction(4, 5)
SHINGLE_LEN = 5
BAND_NAMES: tuple[str, ...] = ("B0", "B1", "B2", "B3", "B4")
SHORT_MAX_WORDS = 9            # < 10 слов
LONG_MIN_WORDS = 281           # > 280 слов
KZ_FLOOR = Fraction(1, 3)
CS_SCAN_STRATUM = "mass|*|*|*|cs_scan"
CS_DETECTOR_STRATUM = "mass|*|*|*|cs_detector"
CS_CAP = 2                     # не больше 2 документов с одного user_hash (страты code-switching)
CAP_ALWAYS: frozenset[str] = frozenset({CS_SCAN_STRATUM})
CAP_BY_RULE: frozenset[str] = frozenset({CS_DETECTOR_STRATUM})
CHANNEL_STRATUM_CHANNELS: tuple[str, ...] = ("@baidildinovoil", "@financeview")
MC_RUNS = 20000
MC_SEED = 20261005
LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
SEPTEMBER_ADDED = "2026-09-09"
READ_COLUMNS: tuple[str, ...] = ("doc_id", "source", "actor_type", "channel_or_portal", "language", "word_count",
                                 "keyword_pass", "p_on_topic", "in_training", "is_codeswitched", "text",
                                 "raw_metadata")
# Пункт 9: сравнение вариантов (добавка по Нейману в keyword-rejected B0-B2 слоя mass
# против масштаба всего дизайна) при двух плановых долях в B0.
ITEM9_EXTRA = 150
ITEM9_B0_RATES: tuple[float, ...] = (0.0135, 0.005)
ITEM9_SCALE = Fraction(3, 2)
# Принято автором 2026-10-05: база + 150 по Нейману при доле B0 = 0.0135 (из 0/36),
# B1-B2 - наблюдаемые доли. Добавка закреплена числами; design сверяет её с neyman_add.
ITEM9_ADOPTED_B0_RATE = 0.0135
ITEM9_EXTRA_BY_STRATUM: dict[str, int] = {
    "mass|rej|B0|kz|normal": 1, "mass|rej|B0|other|normal": 34,
    "mass|rej|B1|kz|normal": 2, "mass|rej|B1|other|normal": 18,
    "mass|rej|B2|kz|normal": 1, "mass|rej|B2|other|normal": 12,
    "mass|rej|B0|kz|short": 7, "mass|rej|B0|other|short": 40,
    "mass|rej|B1-2|kz|short": 8, "mass|rej|B1-2|other|short": 27,
}

# Извлечение (контрольная точка B)
WAVE2_DIR: Path = PROJECT_ROOT / "data" / "annotation" / "wave2"
SAMPLE_PATH: Path = WAVE2_DIR / "wave2_sample.parquet"
SAMPLING_REPORT_PATH: Path = WAVE2_DIR / "wave2_sampling_report.json"
REREVIEW_PATH: Path = WAVE2_DIR / "wave2_rereview_list.csv"
# Слепота разметки (решение 2026-10-05): членство в каппе (и позже - в
# проверке дрейфа) не попадает в git в читаемом виде до конца разметки. Полный ключ,
SEALED_DIRNAME = "sealed"
FULL_SAMPLE_NAME = "wave2_sample_full.parquet"
FULL_REPORT_NAME = "wave2_sampling_report_full.json"
KAPPA_SEALED_NAME = "wave2_kappa.json"
PREREG_PATH: Path = WAVE2_DIR / "wave2_preregistration.json"
COMMIT_SCHEME = "sha256(utf-8(nonce_hex + '\\n' + '\\n'.join(lines))); kappa lines = sorted doc_id"
DRAW_SEED = 20261006           # выбор внутри страт (свой поток на страту)
KAPPA_SEED = 20261007          # подвыборка каппы
ORDER_SEED = 20261008          # порядок разметки
KAPPA_N = 100
# Золотые документы, возможно ошибочно размеченные off_topic (RELEVANCE_CLASSIFIER_V0,
# заметки к волне 2): отдельный список на пересмотр, не в подвыборку каппы.
REREVIEW: tuple[tuple[str, str], ...] = (
    ("tgcomment_@atamekenbusiness_qaz:298749", "QR payments across banks; possibly mislabelled off_topic"),
    ("tgcomment_@tengenomika:26574", "evaluation of state programmes by the Accounts Committee; possibly mislabelled off_topic"),
)

# Предложение для контрольной точки A (решает автор). Ячейка = страта без языка.
# А нүктесіне ұсыныс; шешімді иесі қабылдайды.
_NORMAL = {  # слой -> keyword_pass -> n по полосам B0..B4
    "mass": {"rej": (50, 35, 45, 45, 35), "pass": (35, 35, 50, 40, 35)},
    "blogger": {"rej": (25, 30, 35, 35, 35), "pass": (20, 20, 25, 25, 30)},
    "government": {"rej": (25, 30, 35, 30, 30), "pass": (15, 15, 20, 20, 30)},
}
ALLOCATION: dict[str, int] = {
    **{f"{layer}|{kp}|{band}|normal": n
       for layer, by_kp in _NORMAL.items() for kp, ns in by_kp.items() for band, n in zip(BAND_NAMES, ns)},
    "mass|rej|B0|short": 40, "mass|rej|B1-2|short": 30, "mass|rej|above|short": 25,
    "mass|pass|B0|short": 25, "mass|pass|B1-2|short": 30, "mass|pass|above|short": 20,
    "government|*|below|short": 8, "government|*|above|short": 8,
    "blogger|*|below|short": 8, "blogger|*|above|short": 8,
    "blogger|rej|below|long": 10, "blogger|rej|above|long": 10,
    "blogger|pass|below|long": 10, "blogger|pass|above|long": 15,
    "government|rej|below|long": 8, "government|rej|above|long": 8,
    "government|pass|below|long": 8, "government|pass|above|long": 12,
    "mass|*|*|long": 8,
    "mass|*|*|cs_scan": 60,
    "mass|*|*|cs_detector": 40,
    "blogger|*|*|ch@baidildinovoil": 3,
    "blogger|*|*|ch@financeview": 3,
}

# Медианное время разметки по длине, с: золотой набор, первая разметка
# < 10 и > 280 слов
LABEL_SECONDS: tuple[tuple[int, int], ...] = ((10, 20), (20, 25), (50, 30), (100, 32), (200, 35), (281, 36))
LABEL_SECONDS_LONG = 45


# 1. Почти-копии
def shingle_set(text) -> frozenset[str]:
    """Символьные 5-граммы нормализованного текста; короче 5 - сам текст; пусто - пусто."""
    t = fa.normalize_for_hash(text) if isinstance(text, str) else ""
    if len(t) < SHINGLE_LEN:
        return frozenset({t}) if t else frozenset()
    return frozenset(t[i:i + SHINGLE_LEN] for i in range(len(t) - SHINGLE_LEN + 1))


def prefix_length(size: int, t: Fraction = NEAR_DUP_JACCARD) -> int:
    """Длина префикса для порога Jaccard t: size - ⌈t*size⌉ + 1 (целочисленно)."""
    if size <= 0:
        return 0
    return size - (t.numerator * size + t.denominator - 1) // t.denominator + 1


def _jaccard_at_least(inter: int, union: int, t: Fraction) -> bool:
    return union > 0 and t.denominator * inter >= t.numerator * union


def near_duplicate_pairs(labelled: dict[str, frozenset], frame: Iterable[tuple[str, frozenset]],
                         t: Fraction = NEAR_DUP_JACCARD) -> list[tuple[str, str, int, int]]:
    """Все пары (документ рамки, размеченный, |A∩B|, |A∪B|) с J >= t. Точно: префиксный"""
    labelled = {k: v for k, v in labelled.items() if v}
    if not labelled:
        return []
    freq = Counter(s for a in labelled.values() for s in a)

    def key(s: str) -> tuple[int, str]:
        return freq.get(s, 0), s

    index: dict[str, list[str]] = defaultdict(list)
    for lab, a in labelled.items():
        for s in sorted(a, key=key)[:prefix_length(len(a), t)]:
            index[s].append(lab)
    vocab = freq.keys()
    pairs: list[tuple[str, str, int, int]] = []
    for doc_id, b in frame:
        if not b:
            continue
        p = prefix_length(len(b), t)
        known = [s for s in b if s in vocab]
        n_unknown = len(b) - len(known)       # частота 0 - эти шинглы идут первыми
        if n_unknown >= p:
            continue
        cands: set[str] = set()
        for s in sorted(known, key=key)[:p - n_unknown]:
            cands.update(index.get(s, ()))
        for lab in cands:
            a = labelled[lab]
            if t.numerator * max(len(a), len(b)) > t.denominator * min(len(a), len(b)):
                continue                      # J <= min/max < t
            inter = len(a & b)
            union = len(a) + len(b) - inter
            if _jaccard_at_least(inter, union, t):
                pairs.append((doc_id, lab, inter, union))
    return sorted(pairs)


# 2. Страты / Страталар
def band_cuts(threshold: float) -> tuple[float, float, float, float]:
    """Границы B0|B1|B2|B3|B4: sigmoid(t-2), sigmoid(t-1), порог, sigmoid(t+1)."""
    t = math.log(threshold / (1 - threshold))

    def sig(x: float) -> float:
        return 1 / (1 + math.exp(-x))
    return sig(t - 2), sig(t - 1), threshold, sig(t + 1)


def bands(p, cuts) -> np.ndarray:
    """Номер полосы 0..4; интервалы [a, b), сравнение во float32. / Жолақ нөмірі."""
    return np.searchsorted(np.asarray(cuts, dtype=np.float32), np.asarray(p, dtype=np.float32), side="right")


def channel_stratum(handle: str) -> str:
    """Страта постов одного канала. / Бір арна посттарының стратасы."""
    return f"blogger|*|*|*|ch{handle}"


def stratum_keys(df: pd.DataFrame, cs_ids: set[str], cuts) -> list[str]:
    """Ключ страты «слой|keyword_pass|полоса|язык|длина» («*» - не делится). Порядок"""
    if df.empty:
        return []
    unknown = sorted(set(df["actor_type"]) - set(LAYERS))
    if unknown:
        raise ValueError(f"неизвестные слои {unknown}")
    band_idx = bands(df["p_on_topic"].to_numpy(), cuts)
    switched = df["is_codeswitched"].astype("boolean").fillna(False).astype(bool)
    keys = []
    for layer, source, kp, b, words, lang, sw, channel, doc_id in zip(
            df["actor_type"], df["source"], df["keyword_pass"], band_idx, df["word_count"], df["language"],
            switched, df["channel_or_portal"], df["doc_id"]):
        comment = layer == "mass" and source == "telegram_comment"
        if comment and doc_id in cs_ids:
            keys.append(CS_SCAN_STRATUM)
            continue
        if comment and (lang == "mixed" or sw):
            keys.append(CS_DETECTOR_STRATUM)
            continue
        if layer == "blogger" and channel in CHANNEL_STRATUM_CHANNELS:
            keys.append(channel_stratum(channel))
            continue
        kp_s = "pass" if kp else "rej"
        band = BAND_NAMES[int(b)]
        side = "above" if b >= 3 else "below"
        lang_s = "kz" if lang == "kz" else "other"
        if words <= SHORT_MAX_WORDS:
            if layer == "mass":
                group = "B0" if b == 0 else ("B1-2" if b <= 2 else "above")
                keys.append(f"mass|{kp_s}|{group}|{lang_s}|short")
            else:
                keys.append(f"{layer}|*|{side}|*|short")
        elif words >= LONG_MIN_WORDS:
            keys.append("mass|*|*|*|long" if layer == "mass" else f"{layer}|{kp_s}|{side}|*|long")
        else:
            keys.append(f"{layer}|{kp_s}|{band}|{lang_s}|normal")
    return keys


def cell_of(stratum: str) -> str:
    """Ячейка размещения = страта без поля языка. / Орналастыру ұяшығы."""
    parts = stratum.split("|")
    return "|".join(parts[:3] + parts[4:])


def check_allocation(n_by: dict[str, int], N: dict[str, int]) -> None:
    """У каждой страты 1 <= n_h <= N_h; иначе ValueError. / Әр стратада 1 <= n_h <= N_h."""
    empty = sorted(h for h, n in n_by.items() if n < 1)
    over = sorted(h for h, n in n_by.items() if n > N[h])
    if empty or over:
        raise ValueError(f"n_h = 0 (слить страты): {empty}; n_h > N_h: {over}")


def _round_half_up(x: Fraction) -> int:
    return math.floor(x + Fraction(1, 2))


def allocate(N: dict[str, int], allocation: dict[str, int], kz_floor: Fraction = KZ_FLOOR) -> dict[str, int]:
    """n_h по стратам из n по ячейкам; язык - пол kz_floor для kz. Ячейка без страт и"""
    by_cell: dict[str, list[str]] = defaultdict(list)
    for h in N:
        by_cell[cell_of(h)].append(h)
    orphans = sorted(h for h in N if cell_of(h) not in allocation)
    empty_cells = sorted(c for c in allocation if c not in by_cell)
    if orphans or empty_cells:
        raise KeyError(f"страты без ячейки: {orphans}; ячейки без страт: {empty_cells}")
    n_by: dict[str, int] = {}
    for cell, n in allocation.items():
        members = by_cell[cell]
        langs = {h.split("|")[3]: h for h in members}
        if set(langs) <= {"kz", "other"} and len(members) <= 2 and "*" not in langs:
            kz, other = langs.get("kz"), langs.get("other")
            n_kz_pop = N[kz] if kz else 0
            n_ot_pop = N[other] if other else 0
            share = Fraction(n_kz_pop, n_kz_pop + n_ot_pop)
            n_kz = min(n_kz_pop, max(math.ceil(n * kz_floor), _round_half_up(n * share)))
            n_ot = min(n_ot_pop, n - n_kz)
            n_kz = min(n_kz_pop, n - n_ot)    # остаток - в kz, если остальных мало
            if kz:
                n_by[kz] = n_kz
            if other:
                n_by[other] = n_ot
        elif len(members) == 1:
            n_by[members[0]] = min(N[members[0]], n)
        else:
            raise ValueError(f"ячейка {cell}: непонятный набор страт {members}")
    check_allocation(n_by, N)
    return n_by


def add_extra(n_by: dict[str, int], extra: dict[str, int], N: dict[str, int]) -> dict[str, int]:
    """n_h + закреплённая добавка; страта добавки, которой нет в рамке, - KeyError."""
    unknown = sorted(set(extra) - set(n_by))
    if unknown:
        raise KeyError(f"добавка для страт вне рамки: {unknown}")
    out = {h: n + extra.get(h, 0) for h, n in n_by.items()}
    check_allocation(out, N)
    return out


def neyman_add(N: dict[str, int], S: dict[str, float], extra: int) -> dict[str, int]:
    """
    Добавка extra по стратам пропорционально N_h*S_h; остаток - наибольшим дробным
    частям, при равенстве - по ключу. / N_h*S_h пропорциясында қосымша.
    """
    keys = sorted(N)
    if extra == 0:
        return {h: 0 for h in keys}
    w = {h: N[h] * S[h] for h in keys}
    total = sum(w.values())
    if extra < 0 or total <= 0:
        raise ValueError(f"добавка {extra}, сумма весов {total}")
    raw = {h: extra * w[h] / total for h in keys}
    out = {h: math.floor(raw[h]) for h in keys}
    for h in sorted(keys, key=lambda k: (-(raw[k] - out[k]), k))[:extra - sum(out.values())]:
        out[h] += 1
    return out


# 2a. Лимит на аккаунт: выбор и π методом Монте-Карло
def cap_applies(n_h: int, top1_share: float, cap: int = CS_CAP) -> bool:
    """
    Правило лимита для CAP_BY_RULE: верхний аккаунт без лимита дал бы в среднем cap
    документов или больше (n_h x его доля >= cap). / Шек ережесі.
    """
    return bool(n_h * top1_share >= cap)


def account_codes(accounts) -> np.ndarray:
    """Аккаунт -> целый код; нет аккаунта (None, NaN, "") -> -1. / Аккаунт коды."""
    seen: dict[str, int] = {}
    return np.array([seen.setdefault(a, len(seen)) if isinstance(a, str) and a else -1 for a in accounts],
                    dtype=np.int64)


def capped_draw(codes: np.ndarray, n: int, cap: int, rng: np.random.Generator) -> list[int]:
    """
    Процедура выбора: случайный порядок документов; документ берётся, если у его
    аккаунта меньше cap взятых (без аккаунта - всегда); стоп на n.
    """
    taken: dict[int, int] = {}
    out: list[int] = []
    for i in rng.permutation(len(codes)):
        a = int(codes[i])
        if a >= 0:
            k = taken.get(a, 0)
            if k >= cap:
                continue
            taken[a] = k + 1
        out.append(int(i))
        if len(out) == n:
            break
    return out


class MCInclusion(NamedTuple):
    pi: np.ndarray        # π каждого документа (порядок входа)
    se: np.ndarray        # ошибка Монте-Карло π
    runs: int
    seed: int
    by_size: dict         # размер аккаунта (1 - не больше cap или без аккаунта) -> {docs, pi, se}


def mc_inclusion(accounts, n: int, cap: int = CS_CAP, *, runs: int = MC_RUNS, seed: int = MC_SEED) -> MCInclusion:
    """π процедуры capped_draw методом Монте-Карло. π документа зависит только от размера"""
    codes = account_codes(accounts)
    sizes = Counter(int(c) for c in codes if c >= 0)
    size_of = np.array([sizes[int(c)] if c >= 0 and sizes[int(c)] > cap else 1 for c in codes], dtype=np.int64)
    pool = sum(min(m, cap) for m in sizes.values()) + int((codes < 0).sum())
    if not 0 < n <= pool:
        raise ValueError(f"n = {n}, пул при лимите {cap} = {pool}")
    groups = np.unique(size_of)
    gidx = np.searchsorted(groups, size_of)
    members = np.bincount(gidx, minlength=len(groups)).astype(float)
    rng = np.random.default_rng(seed)
    per_run = np.zeros((runs, len(groups)))
    for r in range(runs):
        pick = capped_draw(codes, n, cap, rng)
        if len(pick) != n:
            raise RuntimeError(f"прогон {r}: выбрано {len(pick)} из {n}")
        per_run[r] = np.bincount(gidx[pick], minlength=len(groups)) / members
    pi_g = per_run.mean(axis=0)
    se_g = per_run.std(axis=0, ddof=1) / math.sqrt(runs) if runs > 1 else np.zeros(len(groups))
    by_size = {int(s): {"docs": int(m), "pi": float(p), "se": float(e)}
               for s, m, p, e in zip(groups, members, pi_g, se_g)}
    return MCInclusion(pi_g[gidx], se_g[gidx], runs, seed, by_size)


# 3. Плановые оценки
def label_seconds(words) -> np.ndarray:
    """Медианное время разметки по длине (LABEL_SECONDS). / Белгілеу уақыты."""
    w = np.asarray(words, dtype=float)
    out = np.full(w.shape, float(LABEL_SECONDS_LONG))
    for upper, sec in reversed(LABEL_SECONDS):
        out[w < upper] = sec
    return out


def expected_rates(cuts) -> dict:
    """
    Ожидаемая доля on-topic по полосам для keyword-rejected: наблюдаемая в выборке
    recall (out-of-fold, после Platt), (k + ½)/(n + 1) - без нулей. keyword-passed -
    """
    import relevance_cv as rcv
    oof = rcv.read_oof(rv.SUMMARY_DIR / "oof_m3_e5-small.json")
    units, _frames = rcv.build_units()
    dp = rcv.doc_predictions(units, oof["configs"]["m3|e5-small|long=b|kw=self+parent"]["result"], "ru")
    dp = dp.assign(band=[BAND_NAMES[int(b)] for b in bands(dp["score_cal"].to_numpy(), cuts)])
    out = {}
    for src in ("recall", "gold"):
        d = dp[dp["label_source"] == src]
        out[src] = {b: {"on_topic": int(d.loc[d["band"] == b, "on_topic"].sum()),
                        "n": int((d["band"] == b).sum())} for b in BAND_NAMES}
    out["rejected_rate"] = {b: (c["on_topic"] + 0.5) / (c["n"] + 1) for b, c in out["recall"].items()}
    return out


def plan_metrics(frame: pd.DataFrame, n_by: dict[str, int], threshold: float) -> dict:
    """
    Плановые precision и recall v0 по слоям с ±1.96*SE (стратифицированная SRS, домены
    «выше/ниже порога», ожидаемые доли frame['e']). Только для выбора размеров.
    """
    above = frame["p_on_topic"].to_numpy(dtype=np.float32) >= np.float32(threshold)
    f = frame.assign(_above=above, _ea=np.where(above, frame["e"], 0.0), _eb=np.where(above, 0.0, frame["e"]))
    st = f.groupby("stratum").agg(N=("doc_id", "size"), layer=("actor_type", "first"),
                                  mA=("_ea", "mean"), mM=("_eb", "mean"), e=("e", "mean"))
    st["n"] = pd.Series(n_by)
    st["fpc"] = 1 - st["n"] / st["N"]
    for d in ("A", "M"):
        mu = st[f"m{d}"]
        st[d] = st["N"] * mu
        st[f"V{d}"] = st["N"] ** 2 * st["fpc"] * mu * (1 - mu) / st["n"]
    n_above = f.groupby("actor_type")["_above"].sum()
    out = {}
    for layer in (*LAYERS, "all"):
        s = st if layer == "all" else st[st["layer"] == layer]
        na = int(n_above.sum() if layer == "all" else n_above[layer])
        A, M, VA, VM = s["A"].sum(), s["M"].sum(), s["VA"].sum(), s["VM"].sum()
        se_r = math.sqrt(M ** 2 * VA + A ** 2 * VM) / (A + M) ** 2
        out[layer] = {"n": int(s["n"].sum()), "expected_on_topic_in_sample": round(float((s["n"] * s["e"]).sum()), 1),
                      "N_above": na, "precision": round(A / na, 3), "precision_ci_half": round(1.96 * math.sqrt(VA) / na, 3),
                      "recall": round(A / (A + M), 3), "recall_ci_half": round(1.96 * se_r, 3),
                      "on_topic_above": round(A), "on_topic_below": round(M)}
    return out


def item9_targets(strata) -> list[str]:
    """Страты пункта 9: mass, keyword-rejected, B0-B2 (normal) и B0, B1-2 (short)."""
    out = []
    for h in strata:
        layer, kp, band, _lang, length = h.split("|")
        if layer == "mass" and kp == "rej" and ((length == "normal" and band in ("B0", "B1", "B2"))
                                                or (length == "short" and band in ("B0", "B1-2"))):
            out.append(h)
    return sorted(out)


def item9_neyman(f: pd.DataFrame, n_by: dict[str, int], b0_rate: float, extra: int) -> tuple[pd.DataFrame, dict]:
    """
    Рамка с долей b0_rate в keyword-rejected B0 слоя mass и добавка extra по Нейману
    (N_h*√(e_h(1-e_h))) в стратах item9_targets. / Нейман бойынша қосымша.
    """
    g = f.assign(e=np.where(f["stratum"].str.startswith("mass|rej|B0|"), b0_rate, f["e"]))
    N = g.groupby("stratum").size()
    e_h = g.groupby("stratum")["e"].mean()
    targets = item9_targets(n_by)
    return g, neyman_add({h: int(N[h]) for h in targets}, {h: math.sqrt(e_h[h] * (1 - e_h[h])) for h in targets}, extra)


def item9_adopted(f: pd.DataFrame, n_base: dict[str, int]) -> dict:
    """
    Закреплённая добавка ITEM9_EXTRA_BY_STRATUM против пересчёта neyman_add при принятой
    доле B0: расхождение видно в отчёте (matches = false). / Бекітілген қосымша тексерісі.
    """
    _g, recomputed = item9_neyman(f, n_base, ITEM9_ADOPTED_B0_RATE, sum(ITEM9_EXTRA_BY_STRATUM.values()))
    return {"b0_rate": ITEM9_ADOPTED_B0_RATE, "pinned": dict(ITEM9_EXTRA_BY_STRATUM), "recomputed": recomputed,
            "matches": recomputed == ITEM9_EXTRA_BY_STRATUM}


def mass_recall_options(f: pd.DataFrame, n_by: dict[str, int], threshold: float, b0_rate: float,
                        extra: int = ITEM9_EXTRA, scale: Fraction = ITEM9_SCALE) -> dict:
    g, add = item9_neyman(f, n_by, b0_rate, extra)
    N = g.groupby("stratum").size()
    sec = g.groupby("stratum")["sec"].mean()
    options = {"base": dict(n_by),
               f"base + {extra} Neyman": {h: n_by[h] + add.get(h, 0) for h in n_by},
               f"design x {float(scale)}": {h: min(int(N[h]), _round_half_up(n_by[h] * scale)) for h in n_by}}
    out = {"b0_rate": b0_rate, "extra_by_stratum": add, "options": {}}
    for name, nb in options.items():
        check_allocation(nb, {h: int(N[h]) for h in nb})
        m = plan_metrics(g, nb, threshold)["mass"]
        out["options"][name] = {"n_total": int(sum(nb.values())),
                                "hours": round(float(sum(nb[h] * sec[h] for h in nb)) / 3600, 1),
                                "mass_n": m["n"], "mass_recall": m["recall"], "mass_recall_ci_half": m["recall_ci_half"],
                                "mass_precision_ci_half": m["precision_ci_half"],
                                "mass_on_topic_below": m["on_topic_below"]}
    return out


def concentration(frame: pd.DataFrame, n_by: dict[str, int]) -> dict:
    """
    Концентрация аккаунтов в стратах комментариев mass: аккаунты, доля верхнего и 10
    верхних, ожидаемое число документов верхнего аккаунта в выборке.
    """
    out = {}
    m = frame[(frame["actor_type"] == "mass") & (frame["source"] == "telegram_comment")]
    for h, g in m.groupby("stratum"):
        vc = g["user_hash"].value_counts()
        out[h] = {"N_h": int(len(g)), "n_h": int(n_by[h]), "accounts": int(vc.size),
                  "user_hash_missing": int(g["user_hash"].isna().sum()),
                  "top1_share": round(float(vc.iloc[0] / len(g)), 4) if vc.size else 0.0,
                  "top10_share": round(float(vc.head(10).sum() / len(g)), 4) if vc.size else 0.0,
                  "expected_top1_docs_in_sample": round(float(n_by[h] * vc.iloc[0] / len(g)), 2) if vc.size else 0.0}
        if h in CAP_ALWAYS | CAP_BY_RULE:
            out[h].update(top1_top5_top10_docs=[int(vc.head(k).sum()) for k in (1, 5, 10)],
                          pool_at_cap={str(c): int(vc.clip(upper=c).sum() + g["user_hash"].isna().sum())
                                       for c in (1, 2, 3)})
    return out


def september_channels(path: Path = SOURCES_PATH) -> list[str]:
    """Каналы, добавленные 2026-09-09 (data/sources.json). / Қыркүйекте қосылған арналар."""
    found: list[str] = []

    def walk(o) -> None:
        if isinstance(o, dict):
            if o.get("added") == SEPTEMBER_ADDED and o.get("handle"):
                found.append(o["handle"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(json.loads(path.read_text(encoding="utf-8")))
    return sorted(found)


def expected_by(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    N и ожидаемое число в выборке Σ π_i по группам (колонка pi рамки; в стратах с
    лимитом - π Монте-Карло). frame может быть подмножеством. / Күтілетін сан.
    """
    g = frame.groupby(cols)
    return pd.DataFrame({"N": g.size(), "expected_n": g["pi"].sum().round(1)})


# 4. Дизайн / Дизайн
@dataclass
class Design:
    frame: pd.DataFrame
    strata: pd.DataFrame
    near_duplicates: list[tuple[str, str, int, int]]
    counts: dict
    labelled_shingles: dict[str, frozenset]
    texts: dict[str, str]
    cs_ids: set[str]
    cuts: tuple[float, float, float, float]
    threshold: float
    metadata: dict = field(default_factory=dict)
    capped: dict[str, bool] = field(default_factory=dict)
    cap_rule: dict[str, dict] = field(default_factory=dict)
    mc: dict[str, MCInclusion] = field(default_factory=dict)


def scoring_metadata(path: Path) -> dict:
    md = pio.read_schema(path).metadata or {}
    if b"relevance_v0" not in md:
        raise ValueError(f"{path}: нет метаданных relevance_v0")
    return json.loads(md[b"relevance_v0"])


def build_design(scored_path: Path = SCORED_PATH) -> Design:
    """Рамка, почти-копии, страты, размещение. Ничего не пишет. / Ештеңе жазбайды."""
    md = scoring_metadata(scored_path)
    threshold = float(md["threshold_p_on_topic"])
    cuts = band_cuts(threshold)
    df = pio.read_parquet(scored_path, columns=list(READ_COLUMNS))
    n_rows = len(df)
    if not df["doc_id"].is_unique:
        raise ValueError("doc_id не уникальны")
    labelled = df[df["in_training"]]
    labelled_sh = {d: shingle_set(t) for d, t in zip(labelled["doc_id"], labelled["text"])}
    rest = df[~df["in_training"]]
    texts = dict(zip(rest["doc_id"], rest["text"]))
    lo = math.floor(min(len(a) for a in labelled_sh.values() if a) * NEAR_DUP_JACCARD)

    def frame_sets():
        # Шинглов не больше, чем символов - 4: короче lo - заведомо J < 4/5, не считаем.
        # Сверху не отсекаем: у повторяющегося текста разных шинглов меньше длины.
        for d, t in texts.items():
            n_chars = len(fa.normalize_for_hash(t)) if isinstance(t, str) else 0
            if n_chars - SHINGLE_LEN + 1 >= lo:
                yield d, shingle_set(t)
    pairs = near_duplicate_pairs(labelled_sh, frame_sets())
    nd_ids = {p[0] for p in pairs}
    logger.info("Почти-копии размеченных: {} пар, {} документов", len(pairs), len(nd_ids))

    scan_in = df[list(css.INPUT_COLUMNS)]
    res = css.scan_corpus(scan_in)
    cs_ids = set(res.loc[res["flag"] & (res["actor_type"] == "mass") & (res["source"] == "telegram_comment"),
                         "doc_id"])
    frame = df[~df["in_training"] & ~df["doc_id"].isin(nd_ids)].drop(columns=["text"]).copy()
    frame["stratum"] = stratum_keys(frame, cs_ids, cuts)
    is_comment = frame["source"] == "telegram_comment"
    frame["user_hash"] = None
    frame.loc[is_comment, "user_hash"] = frame.loc[is_comment, "raw_metadata"].map(css.user_hash_of)
    frame = frame.drop(columns=["raw_metadata"]).reset_index(drop=True)
    frame["band"] = [BAND_NAMES[int(b)] for b in bands(frame["p_on_topic"].to_numpy(), cuts)]
    N = frame["stratum"].value_counts().to_dict()
    n_base = allocate(N, ALLOCATION)
    n_by = add_extra(n_base, ITEM9_EXTRA_BY_STRATUM, N)
    strata = pd.DataFrame({"stratum": sorted(N)})
    strata["N_h"] = strata["stratum"].map(N).astype(int)
    strata["n_base"] = strata["stratum"].map(n_base).astype(int)
    strata["n_h"] = strata["stratum"].map(n_by).astype(int)
    strata["pi"] = strata["n_h"] / strata["N_h"]
    frame["pi"] = frame["stratum"].map(dict(zip(strata["stratum"], strata["pi"])))
    frame["pi_se"] = 0.0
    capped, cap_rule, mc = {}, {}, {}
    for h in sorted(CAP_ALWAYS | CAP_BY_RULE):
        idx = frame.index[frame["stratum"] == h]
        vc = frame.loc[idx, "user_hash"].value_counts()
        share = float(vc.iloc[0] / len(idx)) if vc.size else 0.0
        cap_rule[h] = {"n_h": int(n_by[h]), "N_h": int(len(idx)), "top1_docs": int(vc.iloc[0]) if vc.size else 0,
                       "top1_share": round(share, 4), "n_h_x_top1_share": round(n_by[h] * share, 2),
                       "rule": f"n_h × top1 share ≥ {CS_CAP}", "by_rule": cap_applies(n_by[h], share)}
        capped[h] = True if h in CAP_ALWAYS else cap_applies(n_by[h], share)
        if capped[h]:
            mc[h] = mc_inclusion(frame.loc[idx, "user_hash"].tolist(), n_by[h], CS_CAP)
            frame.loc[idx, "pi"] = mc[h].pi
            frame.loc[idx, "pi_se"] = mc[h].se
    counts = {"v5_rows": n_rows, "in_training": int(df["in_training"].sum()),
              "near_duplicate_pairs": len(pairs), "near_duplicate_docs": len(nd_ids),
              "frame": int(len(frame)), "cs_flagged_mass_comments_v5": len(cs_ids),
              "cs_flagged_excluded": len(cs_ids - set(frame["doc_id"]))}
    return Design(frame, strata, pairs, counts, labelled_sh, texts, cs_ids, cuts, threshold, md, capped, cap_rule, mc)


def design_report(d: Design) -> dict:
    """Сводка дизайна (счётчики, без текстов и user_hash). / Дизайн жиынтығы."""
    f = d.frame
    rates = expected_rates(d.cuts)
    band_idx = bands(f["p_on_topic"].to_numpy(), d.cuts)
    rej_rate = np.array([rates["rejected_rate"][b] for b in BAND_NAMES])
    f = f.assign(e=np.where(f["keyword_pass"], f["p_on_topic"].astype(float), rej_rate[band_idx]),
                 sec=label_seconds(f["word_count"]))
    n_by = dict(zip(d.strata["stratum"], d.strata["n_h"]))
    n_base = dict(zip(d.strata["stratum"], d.strata["n_base"]))
    st = d.strata.set_index("stratum")
    agg = f.assign(pe=f["pi"] * f["e"], psec=f["pi"] * f["sec"]).groupby("stratum").agg(
        e=("e", "mean"), sec=("sec", "mean"), kz=("language", lambda s: int((s == "kz").sum())),
        expected_on_topic=("pe", "sum"), expected_seconds=("psec", "sum"))
    st = st.join(agg)
    sept = september_channels()
    by_channel = expected_by(f, ["channel_or_portal", "actor_type"]).reset_index()
    gov_kz = f[(f["actor_type"] == "government") & (f["language"] == "kz")]
    return {
        "run_identity": rv.run_identity(),
        "scored": {"path": str(SCORED_PATH.relative_to(PROJECT_ROOT)), "commit": d.metadata.get("commit"),
                   "v5_sha256": d.metadata.get("v5_sha256"), "threshold_p_on_topic": d.threshold},
        "band_cuts": [round(c, 6) for c in d.cuts],
        "counts": d.counts,
        "near_duplicates": [{"doc_id": a, "labelled": b, "jaccard": round(i / u, 4)} for a, b, i, u in d.near_duplicates],
        "sanity": {"frame_by_layer": f["actor_type"].value_counts().to_dict(),
                   "frame_by_layer_language": {f"{k[0]}|{k[1]}": int(v) for k, v in
                                               f.groupby(["actor_type", "language"]).size().items()},
                   "nulls": {c: int(f[c].isna().sum()) for c in ("p_on_topic", "word_count", "language", "keyword_pass")},
                   "expected_sample_by_layer_language": {f"{k[0]}|{k[1]}": float(v) for k, v in
                                                         expected_by(f, ["actor_type", "language"])["expected_n"].items()}},
        "expected_rates": rates,
        "strata": [{"stratum": h, "N_h": int(r.N_h), "n_h": int(r.n_h), "pi": round(float(r.pi), 6),
                    "kz_in_N": int(r.kz), "expected_rate": round(float(r.e), 4),
                    "expected_on_topic": round(float(r.expected_on_topic), 1), "mean_seconds": round(float(r.sec), 1)}
                   for h, r in st.iterrows()],
        "total": {"n": int(st["n_h"].sum()), "strata": int(len(st)),
                  "expected_on_topic": round(float(st["expected_on_topic"].sum()), 1),
                  "labelling_hours": round(float(st["expected_seconds"].sum() / 3600), 1),
                  "pi_min": float(st["pi"].min()), "pi_max": float(st["pi"].max())},
        "plan_metrics": plan_metrics(f, n_by, d.threshold),
        "capped": {h: {"capped": d.capped[h], **d.cap_rule[h]} for h in d.cap_rule},
        "monte_carlo": {h: {"runs": r.runs, "seed": r.seed, "pi_min": float(r.pi.min()), "pi_max": float(r.pi.max()),
                            "se_max": float(r.se.max()), "sum_pi": float(r.pi.sum()), "by_account_size": r.by_size}
                        for h, r in d.mc.items()},
        "channel_strata": {h: {"N_h": int(r.N_h), "n_h": int(r.n_h), "pi": float(r.pi)}
                           for h, r in st.iterrows() if "|ch@" in h},
        "item9": [mass_recall_options(f, n_base, d.threshold, rate) for rate in ITEM9_B0_RATES],
        "item9_adopted": item9_adopted(f, n_base),
        "concentration": concentration(f, n_by),
        "september_channels": {c: {f"{r.actor_type}": {"N": int(r.N), "expected_n": float(r.expected_n)}
                                   for r in by_channel[by_channel["channel_or_portal"] == c].itertuples()}
                               for c in sept},
        "government_kz_by_channel": {str(k): float(v) for k, v in
                                     expected_by(gov_kz, ["channel_or_portal"])["expected_n"].items()},
        "government_kz_by_channel_N": gov_kz["channel_or_portal"].value_counts().to_dict(),
    }


# 5. Извлечение выборки (контрольная точка B)
SAMPLE_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("stratum", pa.string()), ("actor_type", pa.string()), ("source", pa.string()),
    ("channel_or_portal", pa.string()), ("keyword_pass", pa.bool_()), ("band", pa.string()),
    ("language", pa.string()), ("word_count", pa.int64()), ("N_h", pa.int64()), ("n_h", pa.int64()),
    ("pi", pa.float64()), ("pi_se", pa.float64()), ("weight", pa.float64()), ("kappa", pa.bool_()),
    ("kappa_pi", pa.float64()), ("order", pa.int64()),
])


def stratum_rng(seed: int, stratum: str) -> np.random.Generator:
    """Свой поток случайных чисел на страту: выбор не зависит от порядка страт."""
    return np.random.default_rng([seed, zlib.crc32(stratum.encode("utf-8"))])


def draw_units(frame: pd.DataFrame, n_by: dict[str, int], capped: dict[str, bool], seed: int = DRAW_SEED) -> pd.DataFrame:
    """
    Простая случайная выборка n_h без возвращения в каждой страте (документы по doc_id,
    поток stratum_rng); в страте с лимитом - capped_draw. π и её ошибка - из рамки.
    """
    parts = []
    for h, g in frame.groupby("stratum", sort=True):
        g = g.sort_values("doc_id")
        rng = stratum_rng(seed, h)
        if capped.get(h):
            pick = sorted(capped_draw(account_codes(g["user_hash"].tolist()), n_by[h], CS_CAP, rng))
        else:
            pick = sorted(rng.choice(len(g), size=n_by[h], replace=False).tolist())
        parts.append(g.iloc[pick].assign(N_h=len(g), n_h=n_by[h]))
    units = pd.concat(parts, ignore_index=True) if parts else frame.iloc[0:0].assign(N_h=0, n_h=0)
    units["weight"] = 1.0 / units["pi"]
    return units.sort_values("doc_id").reset_index(drop=True)


def kappa_subsample(units: pd.DataFrame, k: int = KAPPA_N, seed: int = KAPPA_SEED) -> np.ndarray:
    """
    k документов простой случайной выборкой из выборки волны 2 (по doc_id); π каппы =
    π_i * k / n. Документы списка на пересмотр в неё не попадают (их нет в рамке).
    """
    order = np.argsort(units["doc_id"].to_numpy(), kind="stable")
    chosen = np.zeros(len(units), dtype=bool)
    chosen[order[np.random.default_rng(seed).choice(len(units), size=min(k, len(units)), replace=False)]] = True
    return chosen


def labelling_order(kappa: np.ndarray, seed: int = ORDER_SEED) -> np.ndarray:
    """Позиция каждого документа в одной случайной последовательности разметки. Документы"""
    n = len(kappa)
    rng = np.random.default_rng(seed)
    pos = np.empty(n, dtype=np.int64)
    kappa_idx = rng.permutation(np.flatnonzero(kappa))
    blocks = np.array_split(np.arange(n), len(kappa_idx)) if len(kappa_idx) else []
    kappa_pos = np.array([rng.choice(b) for b in blocks], dtype=np.int64)
    pos[kappa_idx] = kappa_pos
    pos[np.flatnonzero(~kappa)] = rng.permutation(np.setdiff1d(np.arange(n), kappa_pos))
    return pos


def kappa_blocks_ok(order: np.ndarray, kappa: np.ndarray) -> bool:
    """В каждом из k блоков последовательности ровно один документ каппы."""
    k = int(kappa.sum())
    if k == 0:
        return True
    in_block = np.zeros(k, dtype=int)
    bounds = [b[-1] for b in np.array_split(np.arange(len(order)), k)]
    for p in order[kappa]:
        in_block[int(np.searchsorted(bounds, p))] += 1
    return bool((in_block == 1).all())


def verify_draw(units: pd.DataFrame, frame: pd.DataFrame, n_by: dict[str, int], capped: dict[str, bool],
                excluded: set[str]) -> list[dict]:
    """Проверки выборки до записи; провал любой - выборка не пишется."""
    checks = []

    def add(name: str, ok: bool, detail=None) -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    realised = units["stratum"].value_counts().to_dict()
    add("rows", len(units) == sum(n_by.values()), {"rows": len(units), "planned": sum(n_by.values())})
    add("doc_id_unique", units["doc_id"].is_unique)
    add("in_frame", units["doc_id"].isin(frame["doc_id"]).all())
    add("labelled_and_near_duplicates_excluded", not units["doc_id"].isin(excluded).any(),
        {"excluded_ids": len(excluded)})
    add("n_h_per_stratum", all(realised.get(h, 0) == n for h, n in n_by.items()),
        {h: [realised.get(h, 0), n] for h, n in n_by.items() if realised.get(h, 0) != n})
    add("frame_pi_positive", bool((frame["pi"] > 0).all() and (frame["pi"] <= 1).all()),
        {"min": float(frame["pi"].min()), "max": float(frame["pi"].max())})
    pi_frame = frame.set_index("doc_id")["pi"]
    add("sample_pi_from_frame", bool(np.allclose(units["pi"].to_numpy(), pi_frame.reindex(units["doc_id"]).to_numpy())))
    for h, c in capped.items():
        if c:
            top = units.loc[units["stratum"] == h, "user_hash"].value_counts()
            add(f"cap:{h}", int(top.max() if top.size else 0) <= CS_CAP, {"max_docs_one_account": int(top.max() if top.size else 0)})
    kap = units["kappa"].to_numpy(dtype=bool)
    add("kappa_size", int(kap.sum()) == min(KAPPA_N, len(units)), {"kappa": int(kap.sum())})
    add("kappa_pi", bool(np.allclose(units.loc[kap, "kappa_pi"], units.loc[kap, "pi"] * kap.sum() / len(units))))
    add("rereview_not_in_sample", not units["doc_id"].isin([d for d, _ in REREVIEW]).any())
    order = units["order"].to_numpy()
    add("order_is_permutation", bool(np.array_equal(np.sort(order), np.arange(len(units)))))
    add("kappa_spread_one_per_block", kappa_blocks_ok(order, kap))
    return checks


def write_parquet_checked(df: pd.DataFrame, path: Path, schema: pa.Schema) -> None:
    """Атомарная запись с закреплённой схемой и её проверкой после записи (правило 3)."""
    table = pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)
    tmp = path.with_suffix(".tmp.parquet")
    pio.write_table(table, tmp)
    written = pio.read_schema(tmp)
    if not written.remove_metadata().equals(schema):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"{path.name}: схема после записи {written} ≠ {schema}")
    tmp.replace(path)


def length_class(words) -> np.ndarray:
    w = np.asarray(words)
    return np.where(w <= SHORT_MAX_WORDS, "short", np.where(w >= LONG_MIN_WORDS, "long", "normal"))


def rereview_rows(scored_path: Path) -> list[dict]:
    """Список на пересмотр: оба документа - в золоте и размечены (in_training)."""
    gold = pio.read_parquet(PROJECT_ROOT / "data" / "annotation" / "sample_for_labeling.parquet",
                           columns=["doc_id", "doc_id_v3"])
    trained = set(pio.read_table(scored_path, columns=["doc_id", "in_training"],
                                filters=[("in_training", "==", True)]).column("doc_id").to_pylist())
    rows = []
    for doc_id, reason in REREVIEW:
        hit = gold[gold["doc_id_v3"] == doc_id]
        if len(hit) != 1 or doc_id not in trained:
            raise ValueError(f"{doc_id}: в золоте {len(hit)} раз, in_training {doc_id in trained}")
        rows.append({"doc_id_v3": doc_id, "gold_doc_id": hit["doc_id"].iloc[0], "reason": reason})
    return rows


def draw_report(d: Design, units: pd.DataFrame, checks: list[dict], seeds: dict, identity: dict, smoke: bool) -> dict:
    """Отчёт выборки: без текстов и без user_hash. / Іріктеме есебі."""
    f = d.frame
    realised = units["stratum"].value_counts()
    kap = units["kappa"].to_numpy(dtype=bool)
    dec = np.floor(units.loc[kap, "order"].to_numpy() * 10 / len(units)).astype(int)
    lay_lang = units.groupby(["actor_type", "language"]).size()
    sept = september_channels()
    gov_kz = units[(units["actor_type"] == "government") & (units["language"] == "kz")]

    def by(frame: pd.DataFrame, cols: list[str]) -> dict:
        return {"|".join(map(str, k)) if isinstance(k, tuple) else str(k): int(v)
                for k, v in frame.groupby(cols).size().items()}
    return {
        "smoke": smoke, "seeds": {**seeds, "monte_carlo": MC_SEED}, "run_identity": identity,
        "scored": {"path": str(SCORED_PATH.relative_to(PROJECT_ROOT)), "commit": d.metadata.get("commit"),
                   "v5_sha256": d.metadata.get("v5_sha256"), "threshold_p_on_topic": d.threshold},
        "band_cuts": [round(c, 6) for c in d.cuts], "counts": d.counts,
        "strata": [{"stratum": r.stratum, "N_h": int(r.N_h), "n_base": int(r.n_base), "n_h": int(r.n_h),
                    "realised": int(realised.get(r.stratum, 0)), "pi_nominal": float(r.pi),
                    "pi_min": float(f.loc[f["stratum"] == r.stratum, "pi"].min()),
                    "pi_max": float(f.loc[f["stratum"] == r.stratum, "pi"].max())} for r in d.strata.itertuples()],
        "pi": {"frame_min": float(f["pi"].min()), "frame_max": float(f["pi"].max()),
               "sample_min": float(units["pi"].min()), "sample_max": float(units["pi"].max())},
        "capped": {h: {"capped": d.capped[h], **d.cap_rule[h],
                       "realised_top_account_docs": int(units.loc[units["stratum"] == h, "user_hash"].value_counts().max())}
                   for h in d.cap_rule},
        "monte_carlo": {h: {"runs": r.runs, "seed": r.seed, "pi_min": float(r.pi.min()), "pi_max": float(r.pi.max()),
                            "se_max": float(r.se.max())} for h, r in d.mc.items()},
        "kappa": {"n": int(kap.sum()), "pi_min": float(units.loc[kap, "kappa_pi"].min()),
                  "pi_max": float(units.loc[kap, "kappa_pi"].max()),
                  "by_decile_of_sequence": np.bincount(dec, minlength=10).tolist(),
                  "by_layer": units.loc[kap, "actor_type"].value_counts().to_dict()},
        "rereview": rereview_rows(SCORED_PATH),
        "sanity": {"rows": int(len(units)), "by_layer": units["actor_type"].value_counts().to_dict(),
                   "by_layer_language": {f"{a}|{b}": int(v) for (a, b), v in lay_lang.items()},
                   "by_layer_keyword_pass_band": by(units, ["actor_type", "keyword_pass", "band"]),
                   "by_length": pd.Series(length_class(units["word_count"])).value_counts().to_dict(),
                   "nulls": {c: int(units[c].isna().sum()) for c in ("doc_id", "pi", "language", "word_count")}},
        "september_channels_realised": {c: int((units["channel_or_portal"] == c).sum()) for c in sept},
        "government_kz_by_channel_realised": gov_kz["channel_or_portal"].value_counts().to_dict(),
        "checks": checks,
    }


# Ключ выборки в git: только то, что нужно для воспроизводимости оценок и порядка.
PUBLIC_SAMPLE_SCHEMA = pa.schema([
    ("doc_id", pa.string()), ("stratum", pa.string()), ("N_h", pa.int64()), ("n_h", pa.int64()),
    ("pi", pa.float64()), ("weight", pa.float64()), ("order", pa.int64()),
])
PUBLIC_KAPPA_KEYS: frozenset[str] = frozenset({"n", "selection", "spread_one_per_block", "membership"})


def commitment(nonce: str, lines: list[str]) -> str:
    """SHA-256 соли и строк (COMMIT_SCHEME). / Тұз бен жолдардың SHA-256."""
    return hashlib.sha256((nonce + "\n" + "\n".join(lines)).encode("utf-8")).hexdigest()


def public_report(full: dict, kappa_sha: str) -> dict:
    """Отчёт для git: блок каппы - только размер, правило отбора и ссылка на хэш."""
    out = {k: v for k, v in full.items() if k != "kappa"}
    spread = next((c["ok"] for c in full.get("checks", []) if c["check"] == "kappa_spread_one_per_block"), None)
    out["kappa"] = {"n": full["kappa"]["n"],
                    "selection": "simple random sample of the wave-2 sample (KAPPA_SEED in code)",
                    "spread_one_per_block": spread,
                    "membership": f"sealed; SHA-256 {kappa_sha} in {PREREG_PATH.name}"}
    return out


def public_leaks(out_dir: Path) -> list[str]:
    """
    Что из закрытого видно в файлах для git: колонки ключа сверх публичных, лишние
    поля блока каппы, membership-поля где-либо в отчёте. Пусто - утечек нет.
    """
    problems = []
    key = out_dir / SAMPLE_PATH.name
    if key.exists():
        names = pio.read_schema(key).names
        if names != PUBLIC_SAMPLE_SCHEMA.names:
            problems.append(f"{key.name}: колонки {names} ≠ {PUBLIC_SAMPLE_SCHEMA.names}")
    rep = out_dir / SAMPLING_REPORT_PATH.name
    if rep.exists():
        report = json.loads(rep.read_text(encoding="utf-8"))
        extra = set(report.get("kappa", {})) - PUBLIC_KAPPA_KEYS
        if extra:
            problems.append(f"{rep.name}: в блоке kappa лишние поля {sorted(extra)}")

        def keys(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    yield k
                    yield from keys(v)
            elif isinstance(o, list):
                for v in o:
                    yield from keys(v)
        for word in sorted(set(keys(report)) & {"kappa_pi", "by_decile_of_sequence", "kappa_members", "drift"}):
            problems.append(f"{rep.name}: есть поле «{word}»")
    return problems


def seal_outputs(full_key: pd.DataFrame, full_report: dict, out_dir: Path, nonce: str | None = None) -> dict:
    """
    Из полного ключа и отчёта: запечатанный список каппы (sealed/), ключ и отчёт для
    git, pre-registration с SHA-256. Pre-registration пишется один раз и только
    """
    sealed = out_dir / SEALED_DIRNAME
    prereg_path = out_dir / PREREG_PATH.name
    prereg = json.loads(prereg_path.read_text(encoding="utf-8")) if prereg_path.exists() else {}
    if "kappa" in prereg:
        raise SystemExit(f"{prereg_path.name}: каппа уже зарегистрирована, повторно не регистрируется")
    kappa_ids = sorted(full_key.loc[full_key["kappa"].astype(bool), "doc_id"].tolist())
    nonce = nonce or os.urandom(32).hex()
    sha = commitment(nonce, kappa_ids)
    sealed.mkdir(parents=True, exist_ok=True)
    (sealed / KAPPA_SEALED_NAME).write_text(json.dumps(
        {"nonce": nonce, "scheme": COMMIT_SCHEME, "doc_ids": kappa_ids,
         "kappa_pi": dict(zip(full_key.loc[full_key["kappa"].astype(bool), "doc_id"],
                              full_key.loc[full_key["kappa"].astype(bool), "kappa_pi"]))},
        ensure_ascii=False, indent=2, default=fa._json_default), encoding="utf-8")
    write_parquet_checked(full_key, out_dir / SAMPLE_PATH.name, PUBLIC_SAMPLE_SCHEMA)
    (out_dir / SAMPLING_REPORT_PATH.name).write_text(json.dumps(
        public_report(full_report, sha), ensure_ascii=False, indent=2, default=fa._json_default), encoding="utf-8")
    ident = full_report.get("run_identity", {})
    prereg["kappa"] = {"sha256": sha, "n": len(kappa_ids), "scheme": COMMIT_SCHEME,
                       "sealed_file": f"{SEALED_DIRNAME}/{KAPPA_SEALED_NAME}",
                       "fixed_by": {"draw_commit": ident.get("git_commit"), "kappa_seed": full_report.get("seeds", {}).get("kappa")}}
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    stored = json.loads((sealed / KAPPA_SEALED_NAME).read_text(encoding="utf-8"))
    if commitment(stored["nonce"], stored["doc_ids"]) != sha:
        raise RuntimeError("хэш запечатанного списка каппы не сходится")
    leaks = public_leaks(out_dir)
    if leaks:
        raise RuntimeError(f"утечка закрытого в файлы для git: {leaks}")
    return prereg


def run_seal(out_dir: Path) -> int:
    """Запечатать уже извлечённую выборку: полный ключ и отчёт - в sealed/. / Мөрлеу."""
    sealed = out_dir / SEALED_DIRNAME
    full_key = pio.read_parquet(sealed / FULL_SAMPLE_NAME)
    full_report = json.loads((sealed / FULL_REPORT_NAME).read_text(encoding="utf-8"))
    public = out_dir / SAMPLE_PATH.name
    if public.exists():
        old = pio.read_parquet(public)
        cols = PUBLIC_SAMPLE_SCHEMA.names
        if not old[cols].equals(full_key[cols]):
            raise SystemExit(f"{public.name} не совпадает с полным ключом по публичным колонкам — не перезаписывается")
    prereg = seal_outputs(full_key, full_report, out_dir)
    logger.success("Запечатано: каппа {} документов, SHA-256 {}…; файлы для git без членства", prereg["kappa"]["n"],
                   prereg["kappa"]["sha256"][:12])
    return 0


def run_draw(scored: Path, out_dir: Path, smoke: bool) -> int:
    """Извлечь выборку, проверить, записать ключ выборки, отчёт и список на пересмотр."""
    identity = rv.run_identity()
    shift = 1000 if smoke else 0
    seeds = {"draw": DRAW_SEED + shift, "kappa": KAPPA_SEED + shift, "order": ORDER_SEED + shift}
    if smoke and out_dir.resolve() == WAVE2_DIR.resolve():
        raise SystemExit("--smoke пишет только во временный каталог (--out-dir), не в data/annotation/wave2")
    if not smoke and not identity["code_clean"]:
        raise SystemExit(f"код не закоммичен: {identity['dirty_paths'] + identity['untracked_paths']}")
    sealed = out_dir / SEALED_DIRNAME
    paths = {k: out_dir / p.name for k, p in
             (("sample", SAMPLE_PATH), ("report", SAMPLING_REPORT_PATH), ("rereview", REREVIEW_PATH),
              ("prereg", PREREG_PATH))}
    paths.update(full_sample=sealed / FULL_SAMPLE_NAME, full_report=sealed / FULL_REPORT_NAME)
    existing = [str(p) for p in paths.values() if p.exists()]
    if existing:
        raise SystemExit(f"файлы уже есть, выборка не перезаписывается: {existing}")
    d = build_design(scored)
    n_by = dict(zip(d.strata["stratum"], d.strata["n_h"]))
    units = draw_units(d.frame, n_by, d.capped, seeds["draw"])
    kap = kappa_subsample(units, KAPPA_N, seeds["kappa"])
    units["kappa"] = kap
    units["kappa_pi"] = np.where(kap, units["pi"] * kap.sum() / len(units), np.nan)
    units["order"] = labelling_order(kap, seeds["order"])
    excluded = set(d.labelled_shingles) | {p[0] for p in d.near_duplicates}
    checks = verify_draw(units, d.frame, n_by, d.capped, excluded)
    failed = [c for c in checks if not c["ok"]]
    if failed:
        for c in failed:
            logger.error("Проверка не пройдена: {} {}", c["check"], c["detail"])
        return 1
    report = draw_report(d, units, checks, seeds, identity, smoke)
    sealed.mkdir(parents=True, exist_ok=True)
    write_parquet_checked(units, paths["full_sample"], SAMPLE_SCHEMA)
    pd.DataFrame(report["rereview"]).to_csv(paths["rereview"], index=False, encoding="utf-8")
    paths["full_report"].write_text(json.dumps(report, ensure_ascii=False, indent=2, default=fa._json_default),
                                    encoding="utf-8")
    seal_outputs(units, report, out_dir)
    logger.success("Выборка {} документов → {}; проверок {} пройдено; каппа запечатана", len(units), out_dir,
                   len(checks))
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("design", help="дизайн без извлечения выборки (контрольная точка A)")
    d.add_argument("--scored", type=Path, default=SCORED_PATH)
    d.add_argument("--out", type=Path, default=DESIGN_PATH)
    w = sub.add_parser("draw", help="извлечь выборку (контрольная точка B); только чистый код, без перезаписи")
    w.add_argument("--scored", type=Path, default=SCORED_PATH)
    w.add_argument("--out-dir", type=Path, default=WAVE2_DIR)
    s = sub.add_parser("seal", help="запечатать извлечённую выборку: полный ключ и отчёт, в sealed/")
    s.add_argument("--out-dir", type=Path, default=WAVE2_DIR)
    w.add_argument("--smoke", action="store_true",
                   help="пробный прогон: другие seed, незакоммиченный код разрешён, только во временный --out-dir")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "design":
        design = build_design(args.scored)
        report = design_report(design)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=fa._json_default), encoding="utf-8")
        tmp.replace(args.out)
        logger.success("Дизайн → {} (страт {}, n {}, часов {})", args.out, report["total"]["strata"],
                       report["total"]["n"], report["total"]["labelling_hours"])
    elif args.command == "draw":
        return run_draw(args.scored, args.out_dir, args.smoke)
    elif args.command == "seal":
        return run_seal(args.out_dir)
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
