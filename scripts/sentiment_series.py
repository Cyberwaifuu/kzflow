from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import config as cfg

LAYERS: tuple[str, ...] = ("government", "blogger", "mass")
SERIES_NAMES: dict[str, str] = {"government": "S_gov", "blogger": "S_blog", "mass": "S_mass"}
CARRY_LAYERS: tuple[str, ...] = ("government",)
START: str = cfg.ANALYSIS_START_LOCAL_DAY
END: str = cfg.ANALYSIS_END_LOCAL_DAY
# Три госоргана (не госТВ) слоя government - решение 2026-10-11.
GOV_BODIES: tuple[str, ...] = ("@aqorda_resmi", "@KZgovernment", "@nationalbankkz")
# Ряд «только русский»: parallel входит - его S по русской половине (решение 2026-10-11).
RU_ONLY_LANGS: tuple[str, ...] = ("ru", "parallel")
NEWS_HOST: str = "news"
REQUIRED: tuple[str, ...] = ("doc_id", "actor_type", "local_day", "language", "channel_or_portal", "p_on_topic", "S")
V0_CALIBRATION: str = "v0_single_map_platt"
META_KEYS: tuple[bytes, ...] = (b"relevance_v1", b"relevance_final", b"relevance_v0")


# 1. Происхождение p_on_topic
def relevance_meta(path: Path) -> dict:
    """Метаданные оценок релевантности из parquet; ключ v0 помечается stage = "v0"."""
    md = pq.read_schema(path).metadata or {}
    for key in META_KEYS:
        if key in md:
            meta = json.loads(md[key])
            return {**meta, "stage": "v0"} if key == b"relevance_v0" else meta
    return {}


def relevance_provenance(meta: dict | None) -> None:
    """
    Отказ, если оценки - не финального классификатора: нет метаданных, калибровка
    v0, использование «ranking only» или stage ≠ "final". / v0 бағалары - тыйым.
    """
    meta = meta or {}
    if not meta:
        raise ValueError("нет метаданных оценок релевантности: происхождение p_on_topic не доказано")
    if meta.get("calibration") == V0_CALIBRATION or str(meta.get("usage", "")).startswith("ranking only"):
        raise ValueError("p_on_topic v0: только для ранжирования, не веса рядов (решение 2026-10-02)")
    if meta.get("stage") != "final":
        raise ValueError(f"оценки стадии {meta.get('stage')!r}, нужна 'final'")


# 2. Ряды
def check_docs(docs: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in docs.columns]
    if missing:
        raise ValueError(f"нет колонок {missing}")
    if docs["doc_id"].duplicated().any():
        raise ValueError(f"дубли doc_id: {int(docs['doc_id'].duplicated().sum())}")
    bad_layer = sorted(set(docs["actor_type"].dropna().unique()) - set(LAYERS))
    if bad_layer or docs["actor_type"].isna().any():
        raise ValueError(f"слои вне {LAYERS}: {bad_layer or 'null'}")
    p, s = docs["p_on_topic"].to_numpy(dtype=float), docs["S"].to_numpy(dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p_on_topic вне [0, 1] или пустые")
    if not np.isfinite(s).all() or (s < -1).any() or (s > 1).any():
        raise ValueError("S вне [−1, 1] или пустые")
    days = pd.to_datetime(docs["local_day"], format="%Y-%m-%d", errors="coerce")
    if days.isna().any():
        raise ValueError(f"local_day не дата: {int(days.isna().sum())}")


def period_index(freq: str, start: str = START, end: str = END) -> pd.PeriodIndex:
    """Все периоды окна: сутки или недели пн-вс (W-SUN). / Терезенің барлық кезеңдері."""
    if freq not in ("D", "W-SUN"):
        raise ValueError(f"частота {freq}: только D или W-SUN")
    return pd.period_range(pd.Period(start, "D").asfreq(freq), pd.Period(end, "D").asfreq(freq), freq=freq)


def layer_series(docs: pd.DataFrame, weights: np.ndarray, *, freq: str = "D", start: str = START,
                 end: str = END) -> pd.DataFrame:
    """
    По слоям: S (взвешенное среднее), n_docs, sum_w за каждый период окна; период без
    веса - S пусто. Документы вне окна - ошибка. / Қабаттар бойынша қатар.
    """
    idx = period_index(freq, start, end)
    day = pd.PeriodIndex(pd.to_datetime(docs["local_day"], format="%Y-%m-%d"), freq="D")
    if len(day) and (day.min() < pd.Period(start, "D") or day.max() > pd.Period(end, "D")):
        raise ValueError("документы вне окна анализа")
    df = pd.DataFrame({"layer": docs["actor_type"].to_numpy(), "period": day.asfreq(freq),
                       "w": np.asarray(weights, dtype=float), "ws": np.asarray(weights, dtype=float) * docs["S"].to_numpy(dtype=float)})
    out = pd.DataFrame(index=idx)
    for lay in LAYERS:
        g = df[df["layer"] == lay].groupby("period").agg(sum_w=("w", "sum"), sum_ws=("ws", "sum"), n_docs=("w", "size"))
        g = g.reindex(idx)
        name = SERIES_NAMES[lay]
        out[name] = np.where(g["sum_w"].fillna(0) > 0, g["sum_ws"] / g["sum_w"].where(g["sum_w"] > 0), np.nan)
        out[f"{name}_n_docs"] = g["n_docs"].fillna(0).astype(int)
        out[f"{name}_sum_w"] = g["sum_w"].fillna(0.0)
    return out


def carry_forward(frame: pd.DataFrame, layers: tuple[str, ...] = CARRY_LAYERS) -> pd.DataFrame:
    """Пустые периоды слоёв layers <- последнее непустое значение; флаг <ряд>_carried."""
    out = frame.copy()
    for lay in layers:
        name = SERIES_NAMES[lay]
        empty = out[name].isna()
        out[name] = out[name].ffill()
        out[f"{name}_carried"] = empty & out[name].notna()
    return out


def weights_of(docs: pd.DataFrame, threshold: float | None) -> np.ndarray:
    """Вес документа: p_on_topic или (жёсткий порог) 1 при p >= threshold. / Салмақ."""
    p = docs["p_on_topic"].to_numpy(dtype=float)
    return p if threshold is None else (p >= threshold).astype(float)


def series(docs: pd.DataFrame, *, threshold: float | None = None, freq: str = "D") -> pd.DataFrame:
    """Три ряда (+ счётчики) с переносом S_gov. / Үш қатар."""
    return carry_forward(layer_series(docs, weights_of(docs, threshold), freq=freq))


def news_channels(sources_path: Path = cfg.SOURCES_PATH) -> set[str]:
    """Новостные каналы mass-уровня из sources.json (их посты - news_source, вне корпуса)."""
    src = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    return {c["handle"] for c in src["actor_categories"]["mass"][cfg.MASS_NEWS_SECTION]}


def host_map_from_posts(docs: pd.DataFrame, news: set[str]) -> dict[str, str]:
    """
    Хост-канал комментариев -> слой его постов в корпусе; новостной канал (news) без
    постов в корпусе -> "news". Хост без постов и не новостной в карту не попадает
    """
    posts = docs[docs["actor_type"] != "mass"]
    by = posts.groupby("channel_or_portal")["actor_type"].agg(lambda s: "|".join(sorted(set(s))))
    both = sorted(set(by.index) & set(news))
    if both:
        raise ValueError(f"новостные каналы с постами в корпусе: {both}")
    out = {}
    for h in sorted(docs.loc[docs["actor_type"] == "mass", "channel_or_portal"].unique()):
        if h in by.index:
            out[h] = by[h]
        elif h in news:
            out[h] = NEWS_HOST
    return out


def build_all(docs: pd.DataFrame, meta: dict, *, threshold: float, host_map: dict[str, str] | None = None,
              news: set[str] | None = None, coordinated_col: str = "coordinated",
              gov_bodies: tuple[str, ...] = GOV_BODIES) -> dict[str, pd.DataFrame]:
    """Основные ряды и все варианты робастности. meta - метаданные оценок релевантности"""
    relevance_provenance(meta)
    check_docs(docs)
    if not 0 <= threshold <= 1:
        raise ValueError(f"порог {threshold} вне [0, 1]")
    if coordinated_col not in docs.columns:
        raise ValueError(f"нет колонки {coordinated_col} — вариант no_coordinated не строится молча")
    main = series(docs)
    out = {"main": main, "hard_threshold": series(docs, threshold=threshold),
           "ru_only": series(docs[docs["language"].isin(RU_ONLY_LANGS)]), "weekly": series(docs, freq="W-SUN")}
    gov3 = docs[(docs["actor_type"] != "government") | docs["channel_or_portal"].isin(gov_bodies)]
    out["gov_three_bodies"] = series(gov3)
    coord = docs[coordinated_col].fillna(False).astype(bool)
    if (coord & (docs["actor_type"] != "mass")).any():
        raise ValueError("флаг скоординированности у не-комментариев")
    out["no_coordinated"] = series(docs[~coord])
    hosts = host_map if host_map is not None else host_map_from_posts(docs, news_channels() if news is None else news)
    mass = docs["actor_type"] == "mass"
    unmapped = sorted(set(docs.loc[mass, "channel_or_portal"]) - set(hosts))
    if unmapped:
        raise ValueError(f"хост-каналы без группы: {unmapped[:5]}")
    for group in sorted(set(hosts.values())):
        keep = ~mass | docs["channel_or_portal"].map(hosts).eq(group)
        out[f"host:{group}"] = series(docs[keep])
    return out


def sanity(docs: pd.DataFrame, built: dict[str, pd.DataFrame]) -> dict:
    """Счётчики для сводки: строки, слои, языки, пустые и перенесённые периоды."""
    out = {"rows_in": len(docs), "by_layer": docs["actor_type"].value_counts().to_dict(),
           "by_language": docs["language"].value_counts().to_dict(),
           "null_p": int(docs["p_on_topic"].isna().sum()), "null_S": int(docs["S"].isna().sum()), "variants": {}}
    for name, f in built.items():
        out["variants"][name] = {
            "periods": len(f),
            **{f"{s}_empty": int((f[f'{s}_n_docs'] == 0).sum()) for s in SERIES_NAMES.values()},
            **{f"{s}_missing_after_carry": int(f[s].isna().sum()) for s in SERIES_NAMES.values()},
            "S_gov_carried": int(f["S_gov_carried"].sum())}
    return out
