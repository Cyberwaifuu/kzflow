from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.model_selection import StratifiedGroupKFold

import relevance_v0 as rv

LABELS: tuple[int, ...] = (-1, 0, 1)
N_FOLDS, FOLD_SEED, MIN_CELL = rv.N_FOLDS, rv.FOLD_SEED, rv.MIN_CELL
# Малая ячейка: та же метка другого источника того же слоя (в этом порядке), иначе нейтральная метка (§2).
MERGE_ORDER: dict[str, tuple[str, ...]] = {"gold": ("recall", "wave2"), "recall": ("gold", "wave2"),
                                           "wave2": ("gold", "recall")}
T_BOUNDS: tuple[float, float] = (0.05, 20.0)


def label_index(y) -> np.ndarray:
    """-1, 0, +1 -> 0, 1, 2 (порядок столбцов вероятностей)."""
    return np.searchsorted(np.asarray(LABELS), np.asarray(y, dtype=int))


def sentiment_strata(docs: pd.DataFrame) -> tuple[pd.Series, dict[str, str]]:
    """Ключ «метка|источник|слой» со слиянием ячеек < MIN_CELL (наименьшая первой). / Страталар."""
    key = (docs["y"].astype(int).astype(str).astype(object) + "|" + docs["label_source"].astype(object) + "|"
           + docs["actor_type"].astype(object))
    merges: dict[str, str] = {}
    while True:
        sizes = key.value_counts()
        small = sizes[sizes < MIN_CELL].sort_index().sort_values(kind="stable")
        if small.empty:
            return key, merges
        cell = small.index[0]
        y, source, layer = cell.split("|")
        targets = [f"{y}|{s}|{layer}" for s in MERGE_ORDER[source]] + [f"0|{source}|{layer}"]
        target = next((t for t in targets if t in sizes.index and t != cell), None)
        if target is None:
            raise ValueError(f"ячейке {cell} не с кем слиться в слое {layer}")
        merges[cell] = target
        key = key.where(key != cell, target)


def sentiment_folds(docs: pd.DataFrame, n_splits: int = N_FOLDS, seed: int = FOLD_SEED) -> pd.Series:
    """Внешние фолды документов: StratifiedGroupKFold по sentiment_strata и группам. / Сыртқы фолдтар."""
    key, _ = sentiment_strata(docs)
    fold = np.full(len(docs), -1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(splitter.split(np.zeros(len(docs)), key, docs["group"].astype(str))):
        fold[test] = i
    return pd.Series(fold, index=docs.index, name="fold")


def uncorrect(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Снятие весов классов: p_c ∝ q_c / w_c, нормировка (§4, шаг 1). / Класс салмақтарын алу."""
    q, w = np.asarray(q, dtype=float), np.asarray(w, dtype=float)
    p = q / w
    return p / p.sum(axis=1, keepdims=True)


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    """softmax(log p / T) (§4, шаг 2). / Температура."""
    z = np.log(np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)) / t
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(p: np.ndarray, y_idx: np.ndarray) -> float:
    """T по минимуму log-loss на внутреннем OOF или валидационной части. / Температураны бағалау."""
    y_idx = np.asarray(y_idx, dtype=int)

    def nll(t: float) -> float:
        return float(-np.log(apply_temperature(p, t)[np.arange(len(y_idx)), y_idx] + 1e-12).mean())
    return float(minimize_scalar(nll, bounds=T_BOUNDS, method="bounded").x)


def doc_level(units: pd.DataFrame, unit_p: np.ndarray, doc_ids) -> np.ndarray:
    """Вероятности документа: у parallel - ru-половина, иначе своя единица; в порядке doc_ids (§2)."""
    units = units.reset_index(drop=True)
    pick = units[units["half"] != "kz"]
    pos = pd.Series(pick.index, index=pick["doc_id_v3"].astype(str))
    if pos.index.duplicated().any():
        raise ValueError("у документа больше одной единицы для S")
    return np.asarray(unit_p)[pos.reindex([str(d) for d in doc_ids]).to_numpy()]


def select_docs(docs: pd.DataFrame, folds: pd.Series, frames: dict[str, pd.Series]) -> pd.DataFrame:
    """
    Таблица для sentiment_select: y, fold, group, stratum (метка x источник), layer, frame (источник), w -
    вес рамки G у gold, вес дизайна у wave2, пусто у recall (в G2 не входит), language. / Ереже кестесі.
    """
    src = docs["label_source"].astype(str)
    w = pd.Series(np.nan, index=docs.index)
    g = src == "gold"
    w[g] = docs.loc[g, "doc_id_v3"].map(frames["G"]).to_numpy(dtype=float)
    wv = src == "wave2"
    w[wv] = docs.loc[wv, "design_weight"].to_numpy(dtype=float)
    return pd.DataFrame({"doc_id_v3": docs["doc_id_v3"].to_numpy(), "y": docs["y"].astype(int).to_numpy(),
                         "fold": np.asarray(folds), "group": docs["group"].astype(str).to_numpy(),
                         "stratum": (docs["y"].astype(int).astype(str) + "|" + src).to_numpy(),
                         "layer": docs["actor_type"].to_numpy(), "frame": src.to_numpy(), "w": w.to_numpy(),
                         "language": docs["lang_v5"].to_numpy() if "lang_v5" in docs else None})
