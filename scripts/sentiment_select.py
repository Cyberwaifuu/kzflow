"""
Отбор модели тональности - правило, зафиксированное в коде до любого результата CV.
Применяется кодом; результат не переопределяется. Дизайн:
docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md.
Тональдылық моделін таңдау ережесі - CV нәтижесіне дейін бекітілген.

  1. Цель документа - S = P(+1) - P(-1) из скорректированных вероятностей
     (веса классов сняты, температура подобрана внутри обучающего фолда). Главный
     критерий - out-of-fold MSE(S, y), y ∈ {-1, 0, +1}, без весов, по всем размеченным
     on-topic документам (меньше - лучше). S - ожидание метки; MSE - правильное
     правило оценки ожидания и учитывает и калибровку, и различение.
  2. Допуск к выбору (стражи, все обязательны): G0 - MSE(S) ниже, чем у константы
     «средняя метка обучающего фолда»: верхняя граница парного CI разности < 0;
     G1 - полнота +1 и полнота -1 (решение - argmax вероятностей модели, обученной
     с весами классов, до коррекции) не ниже RECALL_MIN; G2 - в каждой ячейке рамка
     выборки x слой (рамки G2_FRAMES: золотой набор и волна 2) средняя ошибка S - y
     (calibration-in-the-large) с весами дизайна этой рамки по модулю не больше
     CITL_TOL или её CI содержит 0; значение без весов - рядом, не решает.
  3. Победитель - допущенная модель с наименьшим MSE(S). Допущенная модель, у которой
     нижняя граница парного бутстрэп-CI разности MSE(модель) - MSE(победитель) <= 0
     (те же документы, группы тянутся целиком, страты - метка x источник),
     неотличима от него. Из победителя и неотличимых выбирается самая дешёвая и
     простая: меньше часов скоринга v5, затем порядок SIMPLICITY.
  4. Ни одна модель не прошла G1/G2: из прошедших G0 выбирается модель с наименьшим
     MSE(S), выбор помечается флагом для решения (fallback). Ни одна не
     прошла G0 - выбора нет, решение.
Отчётные (не влияют на выбор): macro-F1, полнота и точность по классам, многоклассовый
Brier, наклон калибровки S, CITL по языку, сравнение Transformer vs LSTM (ИПР) -
парные CI разностей MSE(S) и macro-F1 дообученного трансформера и BiLSTM.
Цифры выбранной модели оптимистичны: она выбрана из нескольких по тем же данным.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import relevance_cv as rcv

LABELS: tuple[int, ...] = (-1, 0, 1)
RECALL_MIN: float = 0.50
CITL_TOL: float = 0.05
# Рамки выборки, в которых G2 считается с весами дизайна (решение 2026-10-11).
G2_FRAMES: tuple[str, ...] = ("gold", "wave2")
REQUIRED: frozenset[str] = frozenset({"y", "fold", "group", "stratum", "layer", "frame", "w"})
B: int = rcv.BOOTSTRAP_B
SEED: int = rcv.SEED
SIMPLICITY: tuple[str, ...] = ("tfidf_lr", "e5_lr", "bilstm", "mbert_ft", "xlmr_ft")
TRANSFORMER_VS_LSTM: tuple[tuple[str, str], ...] = (("mbert_ft", "bilstm"), ("xlmr_ft", "bilstm"))


@dataclass
class Candidate:
    """OOF-вероятности, выровненные с docs: p - скорректированные (для S), p_dec - для решения."""
    name: str
    p: np.ndarray
    p_dec: np.ndarray
    cost_hours: float

    def key(self) -> tuple:
        rank = SIMPLICITY.index(self.name) if self.name in SIMPLICITY else len(SIMPLICITY)
        return (self.cost_hours, rank)


# 1. Метрики / Метрикалар
def s_score(p: np.ndarray) -> np.ndarray:
    """S = P(+1) - P(-1); столбцы в порядке LABELS. / S балы."""
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(LABELS):
        raise ValueError(f"вероятности формы {p.shape}, нужно [n, {len(LABELS)}]")
    return p[:, LABELS.index(1)] - p[:, LABELS.index(-1)]


def check_probs(p: np.ndarray, name: str) -> None:
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] != len(LABELS) or not np.isfinite(p).all() or (p < 0).any() \
            or np.abs(p.sum(axis=1) - 1).max() > 1e-6:
        raise ValueError(f"{name}: не распределения вероятностей по {len(LABELS)} классам")


def mse_s(y, s) -> float:
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    return float(np.mean((s - y) ** 2)) if len(y) else np.nan


def decision(p_dec: np.ndarray) -> np.ndarray:
    """Метка решения: argmax (ничья - меньший индекс столбца). / Шешім белгісі."""
    return np.asarray(LABELS)[np.argmax(np.asarray(p_dec, dtype=float), axis=1)]


def class_recall(y, pred, label: int) -> float:
    y, pred = np.asarray(y), np.asarray(pred)
    m = y == label
    return float((pred[m] == label).mean()) if m.any() else np.nan


def class_metrics(y, pred) -> dict:
    """Полнота, точность, F1 по классам и macro-F1. / Класс метрикалары."""
    y, pred = np.asarray(y), np.asarray(pred)
    out, f1s = {}, []
    for c in LABELS:
        tp = int(((pred == c) & (y == c)).sum())
        rec = tp / (y == c).sum() if (y == c).any() else np.nan
        prec = tp / (pred == c).sum() if (pred == c).any() else np.nan
        f1 = 2 * rec * prec / (rec + prec) if rec == rec and prec == prec and (rec + prec) > 0 else 0.0
        out[str(c)] = {"recall": rec, "precision": prec, "f1": f1, "n": int((y == c).sum())}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    return out


def brier_multi(y, p) -> float:
    y = np.asarray(y)
    onehot = np.stack([(y == c).astype(float) for c in LABELS], axis=1)
    return float(np.mean(((np.asarray(p, dtype=float) - onehot) ** 2).sum(axis=1)))


def citl(y, s) -> float:
    """Средняя ошибка S - y (calibration-in-the-large). / Орташа қате."""
    y, s = np.asarray(y, dtype=float), np.asarray(s, dtype=float)
    return float(np.mean(s - y)) if len(y) else np.nan


def calibration_slope(y, s) -> float:
    """Наклон МНК регрессии y на S; 1 - идеально. / Калибрлеу көлбеуі."""
    s, y = np.asarray(s, dtype=float), np.asarray(y, dtype=float)
    v = np.var(s)
    return float(np.cov(s, y, bias=True)[0, 1] / v) if len(s) > 1 and v > 0 else np.nan


def prior_baseline(docs: pd.DataFrame) -> np.ndarray:
    """S константы: средняя метка документов других фолдов (OOF). / Тұрақты негізгі сызық."""
    y = docs["y"].to_numpy(dtype=float)
    fold = docs["fold"].to_numpy()
    out = np.empty(len(docs))
    for f in np.unique(fold):
        out[fold == f] = y[fold != f].mean() if (fold != f).any() else 0.0
    return out


def _ci(stats: np.ndarray) -> tuple[float, float]:
    s = np.asarray(stats, dtype=float)
    s = s[~np.isnan(s)]
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def paired_diff_ci(docs: pd.DataFrame, fn, *, b: int = B, seed: int = SEED) -> tuple[float, float]:
    """CI fn(idx) на парных бутстрэп-выборках: группы целиком внутри страт. / Жұптасқан CI."""
    return _ci(rcv.bootstrap_stats(docs, fn, B=b, seed=seed, strata_col="stratum", group_col="group"))


# 2. Правило / Ереже
def guards(c: Candidate, docs: pd.DataFrame, base: np.ndarray, *, b: int, seed: int) -> dict:
    y = docs["y"].to_numpy()
    s = s_score(c.p)
    pred = decision(c.p_dec)
    lo, hi = paired_diff_ci(docs, lambda i: mse_s(y[i], s[i]) - mse_s(y[i], base[i]), b=b, seed=seed)
    g0 = {"ok": hi < 0, "diff": mse_s(y, s) - mse_s(y, base), "ci": [lo, hi]}
    rec = {str(k): class_recall(y, pred, k) for k in (1, -1)}
    g1 = {"ok": all(v == v and v >= RECALL_MIN for v in rec.values()), "recall": rec, "min": RECALL_MIN}
    g2 = citl_guard(s, docs, b=b, seed=seed)
    return {"G0_skill": g0, "G1_recall": g1, "G2_citl": g2, "eligible": g0["ok"] and g1["ok"] and g2["ok"]}


def wmean(v, w) -> float:
    v, w = np.asarray(v, dtype=float), np.asarray(w, dtype=float)
    return float((w * v).sum() / w.sum()) if len(v) and w.sum() > 0 else np.nan


def citl_guard(s: np.ndarray, docs: pd.DataFrame, *, b: int, seed: int) -> dict:
    """
    G2: в каждой ячейке рамка (G2_FRAMES) x слой - CITL с весами дизайна рамки (w) и
    его CI; без весов - рядом. Ячейка проходит, если |CITL| <= CITL_TOL или CI
    """
    err = np.asarray(s, dtype=float) - docs["y"].to_numpy(dtype=float)
    w = docs["w"].to_numpy(dtype=float)
    frame, layer = docs["frame"].to_numpy(), docs["layer"].to_numpy()
    cells = {}
    for fr in G2_FRAMES:
        for lay in sorted(set(layer[frame == fr].tolist())):
            m = (frame == fr) & (layer == lay)
            sub = docs[m].reset_index(drop=True)
            e, ww = err[m], w[m]
            lo, hi = paired_diff_ci(sub, lambda i: wmean(e[i], ww[i]), b=b, seed=seed)
            ulo, uhi = paired_diff_ci(sub, lambda i: float(e[i].mean()), b=b, seed=seed)
            v = wmean(e, ww)
            cells[f"{fr}|{lay}"] = {"n": int(m.sum()), "citl_weighted": v, "ci_weighted": [lo, hi],
                                    "citl_unweighted": float(e.mean()), "ci_unweighted": [ulo, uhi],
                                    "ok": abs(v) <= CITL_TOL or lo <= 0 <= hi}
    other = {f"{fr}|{lay}": {"n": int(((frame == fr) & (layer == lay)).sum()),
                             "citl_unweighted": float(err[(frame == fr) & (layer == lay)].mean())}
             for fr in sorted(set(frame.tolist()) - set(G2_FRAMES)) for lay in sorted(set(layer[frame == fr].tolist()))}
    return {"ok": bool(cells) and all(c["ok"] for c in cells.values()), "cells": cells, "tol": CITL_TOL,
            "frames": list(G2_FRAMES), "other_frames_unweighted": other}


def report_row(c: Candidate, docs: pd.DataFrame) -> dict:
    y = docs["y"].to_numpy()
    s = s_score(c.p)
    lang = docs["language"].to_numpy() if "language" in docs else np.array(["all"] * len(docs))
    return {"name": c.name, "mse_s": mse_s(y, s), "brier_multi": brier_multi(y, c.p),
            "calibration_slope": calibration_slope(y, s), "citl": citl(y, s),
            "citl_by_language": {lg: citl(y[lang == lg], s[lang == lg]) for lg in sorted(set(lang.tolist()))},
            "decision": class_metrics(y, decision(c.p_dec)), "cost_hours": c.cost_hours}


def select(cands: list[Candidate], docs: pd.DataFrame, *, b: int = B, seed: int = SEED) -> dict:
    if not cands:
        raise ValueError("нет кандидатов")
    if len({c.name for c in cands}) != len(cands):
        raise ValueError("имена кандидатов повторяются")
    if not REQUIRED <= set(docs.columns):
        raise ValueError(f"в docs нет колонок {sorted(REQUIRED - set(docs.columns))}")
    if not set(docs["y"].unique()) <= set(LABELS):
        raise ValueError("метки вне {−1, 0, +1}")
    docs = docs.reset_index(drop=True)
    in_g2 = docs["frame"].isin(G2_FRAMES).to_numpy()
    w = docs["w"].to_numpy(dtype=float)
    if not (np.isfinite(w[in_g2]).all() and (w[in_g2] > 0).all()):
        raise ValueError(f"веса дизайна рамок {G2_FRAMES} должны быть конечны и > 0")
    for c in cands:
        check_probs(c.p, c.name)
        check_probs(c.p_dec, c.name)
        if len(c.p) != len(docs) or len(c.p_dec) != len(docs):
            raise ValueError(f"{c.name}: строк {len(c.p)} ≠ документов {len(docs)}")
    y = docs["y"].to_numpy()
    base = prior_baseline(docs)
    g = {c.name: guards(c, docs, base, b=b, seed=seed) for c in cands}
    mse = {c.name: mse_s(y, s_score(c.p)) for c in cands}
    eligible = [c for c in cands if g[c.name]["eligible"]]
    out = {"rule": __doc__.split("\n\n")[1].strip() if __doc__ else "", "B": b, "seed": seed,
           "baseline_mse_s": mse_s(y, base), "guards": g, "candidates": [report_row(c, docs) for c in cands],
           "eligible": [c.name for c in eligible],
           "transformer_vs_lstm": transformer_vs_lstm(cands, docs, b=b, seed=seed)}
    if not eligible:
        g0_pass = [c for c in cands if g[c.name]["G0_skill"]["ok"]]
        if not g0_pass:
            return {**out, "winner": None, "indistinguishable": {}, "selected": None, "fallback": False,
                    "flag": "no candidate passed G0 — no selection, owner decides"}
        best = sorted(g0_pass, key=lambda c: (mse[c.name], c.key()))[0]
        return {**out, "winner": best.name, "indistinguishable": {}, "selected": best.name, "fallback": True,
                "flag": "no candidate passed G1/G2; selected by the primary metric among models passing G0 — "
                        "owner's decision"}
    winner = sorted(eligible, key=lambda c: (mse[c.name], c.key()))[0]
    s_w = s_score(winner.p)
    indist = {}
    for c in eligible:
        if c is winner:
            continue
        s_c = s_score(c.p)
        lo, hi = paired_diff_ci(docs, lambda i: mse_s(y[i], s_c[i]) - mse_s(y[i], s_w[i]), b=b, seed=seed)
        if lo <= 0:
            indist[c.name] = [lo, hi]
    pool = [winner] + [c for c in eligible if c.name in indist]
    selected = min(pool, key=lambda c: c.key())
    out.update(winner=winner.name, indistinguishable=indist, selected=selected.name, fallback=False, flag=None)
    return out


def transformer_vs_lstm(cands: list[Candidate], docs: pd.DataFrame, *, b: int = B, seed: int = SEED) -> dict:
    """Парные CI: MSE(S) и macro-F1 трансформера минус BiLSTM (ИПР; на выбор не влияет)."""
    by = {c.name: c for c in cands}
    y = docs["y"].to_numpy()
    out = {}
    for t, lstm in TRANSFORMER_VS_LSTM:
        if t not in by or lstm not in by:
            continue
        st, sl = s_score(by[t].p), s_score(by[lstm].p)
        dt, dl = decision(by[t].p_dec), decision(by[lstm].p_dec)
        out[f"{t}-{lstm}"] = {
            "mse_s_diff_ci": list(paired_diff_ci(docs, lambda i: mse_s(y[i], st[i]) - mse_s(y[i], sl[i]), b=b, seed=seed)),
            "macro_f1_diff_ci": list(paired_diff_ci(
                docs, lambda i: class_metrics(y[i], dt[i])["macro_f1"] - class_metrics(y[i], dl[i])["macro_f1"],
                b=b, seed=seed))}
    return out
