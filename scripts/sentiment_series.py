from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

import config as cfg
import integrity_manifest as im
import parquet_io as pio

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
# §11 «Robustness variants», п. 2 (автор 2026-10-21): маркеры постов благотворительности и CSR, слой government.
CHARITY_MARKERS: re.Pattern = re.compile(r"благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust",
                                         re.IGNORECASE)
DECONV_PREFIX: str = "deconvolution:"
GAP_TOL: float = 1e-12
REQUIRED: tuple[str, ...] = ("doc_id", "actor_type", "local_day", "language", "channel_or_portal", "p_on_topic", "S")
V0_CALIBRATION: str = "v0_single_map_platt"
V1_KEY: bytes = b"relevance_v1"
ALPHA_KEY: bytes = b"relevance_v1_alpha"
ALPHA_CALIBRATION: str = "v1_layer_logit_intercept"
META_KEYS: tuple[bytes, ...] = (V1_KEY, ALPHA_KEY, b"relevance_final", b"relevance_v0")
P_OFF: float = 0.05         # ряд off-topic: документы с p < P_OFF (как P_OFF сетки; запись 2026-11-03)
GAP_MIN: float = 1e-9       # a - b не больше - период деконволюции вырожден, значение пусто (0/0 не определено)
GAP_FLOOR: float = 0.15     # вариант: a - b ниже порога - как пустой период, перенос (запись 2026-11-01, сетка chain_amend)


# 1. Происхождение p_on_topic
def relevance_meta(path: Path) -> dict:
    """
    Метаданные оценок релевантности из parquet и их ключ (metadata_key); ключ v0 помечается
    stage = "v0"; больше одного ключа оценок в файле - ValueError (смесь не принимается).
    """
    md = pio.read_schema(path).metadata or {}
    found = [k for k in META_KEYS if k in md]
    if len(found) > 1:
        raise ValueError(f"{Path(path).name}: несколько ключей оценок {[k.decode() for k in found]} — смесь не принимается")
    if not found:
        return {}
    meta = {**json.loads(md[found[0]]), "metadata_key": found[0].decode()}
    return {**meta, "stage": "v0"} if found[0] == b"relevance_v0" else meta


def is_alpha(meta: dict | None) -> bool:
    return (meta or {}).get("calibration") == ALPHA_CALIBRATION


def relevance_provenance(meta: dict | None) -> None:
    meta = meta or {}
    if not meta:
        raise ValueError("нет метаданных оценок релевантности: происхождение p_on_topic не доказано")
    if meta.get("calibration") == V0_CALIBRATION or str(meta.get("usage", "")).startswith("ranking only"):
        raise ValueError("p_on_topic v0: только для ранжирования, не веса рядов (решение 2026-10-02)")
    if meta.get("stage") != "final":
        raise ValueError(f"оценки стадии {meta.get('stage')!r}, нужна 'final'")
    if is_alpha(meta) != (meta.get("metadata_key") == ALPHA_KEY.decode()):
        raise ValueError("оценки α: только под ключом relevance_v1_alpha, и под ним: только оценки α")
    if is_alpha(meta):
        for field in ("alpha", "threshold_p_on_topic_by_layer"):
            v = meta.get(field) or {}
            if set(v) != set(LAYERS) or not all(np.isfinite(float(x)) for x in v.values()):
                raise ValueError(f"оценки α: {field} не для всех слоёв {LAYERS}")


def alpha_map(p, alpha):
    """p′ = σ(logit p + α); монотонно, поэтому порог t переходит в σ(logit t + α) с тем же отбором."""
    p = np.asarray(p, dtype=float)
    return 1.0 / (1.0 + np.exp(-(np.log(p / (1.0 - p)) + alpha)))


def write_alpha_scores(src: Path, out: Path, alpha: dict[str, float]) -> dict:
    """
    Оценки варианта α из файла v1 -> новый файл только под ALPHA_KEY (doc_id, actor_type, p_on_topic
    float64), источник не меняется. Отказ: out = src или уже есть; α не для всех слоёв; в источнике
    """
    src, out = Path(src), Path(out)
    if out.resolve() == src.resolve() or out.exists():
        raise ValueError(f"{out.name}: запись поверх источника или существующего файла запрещена")
    if set(alpha) != set(LAYERS) or not all(np.isfinite(float(v)) for v in alpha.values()):
        raise ValueError(f"α нужны для всех слоёв {LAYERS}: {alpha}")
    meta_src = relevance_meta(src)
    if meta_src.get("metadata_key") != V1_KEY.decode():
        raise ValueError(f"{src.name}: источник α — только оценки под ключом {V1_KEY.decode()}")
    relevance_provenance(meta_src)
    tab = pio.read_table(src, columns=["doc_id", "actor_type", "p_on_topic"])
    layer = tab.column("actor_type").to_pandas()
    p = tab.column("p_on_topic").to_numpy().astype(float)
    a = layer.map({k: float(v) for k, v in alpha.items()}).to_numpy(dtype=float)
    if np.isnan(a).any() or not ((p > 0) & (p < 1)).all():
        raise ValueError("слой вне LAYERS или p вне (0, 1): logit не определён")
    t = float(meta_src["threshold_p_on_topic"])
    meta = {"stage": "final", "calibration": ALPHA_CALIBRATION, "source_key": V1_KEY.decode(),
            "usage": "robustness variant of the series weights: per-layer logit-intercept shift (WAVE2_DECISIONS, 6649ac8)",
            "source_file": src.name, "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
            "alpha": {k: float(alpha[k]) for k in LAYERS}, "threshold_p_on_topic": t,
            "threshold_p_on_topic_by_layer": {k: float(alpha_map(t, float(alpha[k]))) for k in LAYERS}}
    table = pa.table({"doc_id": tab.column("doc_id"), "actor_type": tab.column("actor_type"),
                      "p_on_topic": pa.array(alpha_map(p, a), pa.float64())})
    table = table.replace_schema_metadata({ALPHA_KEY: json.dumps(meta).encode()})
    tmp = out.with_name(out.name + ".tmp")
    pio.write_table(table, tmp)
    if not pio.read_schema(tmp).remove_metadata().equals(table.schema.remove_metadata()):
        tmp.unlink()
        raise ValueError("схема записанного файла α ≠ ожидаемой")
    os.replace(tmp, out)
    return meta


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


def floor_variant(frame: pd.DataFrame, floor: float = GAP_FLOOR) -> pd.DataFrame:
    """
    Вариант порога: слой-день любого слоя с a - b < floor пуст и переносится, как apply_floor сетки; флаг
    <ряд>_below_floor. Первый период остаётся: переносить нечего. Вход - deconvolution_series. / Шекті нұсқа.
    """
    out = frame.copy()
    for lay in LAYERS:
        name = SERIES_NAMES[lay]
        below = out[f"{name}_a_minus_b"] < floor
        below.iloc[0] = False
        out[f"{name}_below_floor"] = below
        out.loc[below, name] = np.nan
    return carry_forward(out, layers=LAYERS)


def weights_of(docs: pd.DataFrame, threshold: float | dict | None) -> np.ndarray:
    """Вес документа: p_on_topic или (жёсткий порог, общий или по слоям) 1 при p >= порога. / Салмақ."""
    p = docs["p_on_topic"].to_numpy(dtype=float)
    if threshold is None:
        return p
    t = docs["actor_type"].map(threshold).to_numpy(dtype=float) if isinstance(threshold, dict) else threshold
    return (p >= t).astype(float)


def deconvolution(key: np.ndarray, p: np.ndarray, s: np.ndarray, size: int) -> dict[str, np.ndarray]:
    """
    Оценщик сетки цепочки (doc_series_mood, 95f6f91) - те же операции в том же порядке: по ключу
    слоя-периода ((1 - b)*R_p - (1 - a)*R_{1-p}) / (a - b), a = Σp²/Σp, b = Σp(1 - p)/Σ(1 - p);
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        sp, sp2 = np.bincount(key, p, size), np.bincount(key, p * p, size)
        s1 = np.bincount(key, 1 - p, size)
        a = sp2 / sp
        b = (sp - sp2) / s1
        r_p = np.bincount(key, p * s, size) / sp
        r_1 = np.bincount(key, (1 - p) * s, size) / s1
        deconv = ((1 - b) * r_p - (1 - a) * r_1) / (a - b)
    return {"deconv": deconv, "a": a, "b": b, "sum_p": sp}


def deconvolution_series(docs: pd.DataFrame, *, freq: str = "D", start: str = START, end: str = END) -> pd.DataFrame:
    """
    По слоям: деконволюция (S), n_docs, sum_w = Σp, a, b, a - b и флаг вырожденности (есть документы, а
    значение не конечно или a - b <= GAP_MIN) за каждый период окна. Период с a - b <= GAP_MIN (один документ,
    """
    idx = period_index(freq, start, end)
    day = pd.PeriodIndex(pd.to_datetime(docs["local_day"], format="%Y-%m-%d"), freq="D")
    if len(day) and (day.min() < pd.Period(start, "D") or day.max() > pd.Period(end, "D")):
        raise ValueError("документы вне окна анализа")
    n_per = len(idx)
    lay = docs["actor_type"].map({k: i for i, k in enumerate(LAYERS)}).to_numpy()
    key = (lay * n_per + idx.get_indexer(day.asfreq(freq))).astype(np.int64)
    r = deconvolution(key, docs["p_on_topic"].to_numpy(dtype=float), docs["S"].to_numpy(dtype=float), 3 * n_per)
    n = np.bincount(key, minlength=3 * n_per)
    gap = r["a"] - r["b"]
    out = pd.DataFrame(index=idx)
    for i, k in enumerate(LAYERS):
        sl, name = slice(i * n_per, (i + 1) * n_per), SERIES_NAMES[k]
        out[name] = np.where(gap[sl] > GAP_MIN, r["deconv"][sl], np.nan)
        out[f"{name}_n_docs"] = n[sl].astype(int)
        out[f"{name}_sum_w"] = r["sum_p"][sl]
        out[f"{name}_a"], out[f"{name}_b"], out[f"{name}_a_minus_b"] = r["a"][sl], r["b"][sl], gap[sl]
        out[f"{name}_degenerate"] = (n[sl] > 0) & (~np.isfinite(r["deconv"][sl]) | ~(gap[sl] > GAP_MIN))
    return out


def off_topic_series(docs: pd.DataFrame) -> pd.DataFrame:
    keep = docs["p_on_topic"].to_numpy(dtype=float) < P_OFF
    return carry_forward(layer_series(docs[keep], np.ones(int(keep.sum()))))


def channel_weights(docs: pd.DataFrame) -> np.ndarray:
    cnt = docs.groupby(["actor_type", "local_day", "channel_or_portal"], sort=False)["actor_type"].transform("size").to_numpy()
    return 1.0 / cnt


def within_channel_S(docs: pd.DataFrame) -> np.ndarray:
    lay = docs["actor_type"].map({k: i for i, k in enumerate(LAYERS)}).to_numpy().astype(np.int64)
    ch = pd.factorize(docs["channel_or_portal"])[0]
    s = docs["S"].to_numpy(dtype=float)
    _, ix = np.unique(lay * (int(ch.max()) + 1) + ch, return_inverse=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        chan_mean = np.bincount(ix, s) / np.bincount(ix)
        lay_mean = (np.bincount(lay, s, 3) / np.bincount(lay, minlength=3))[lay]
    return s - chan_mean[ix] + lay_mean


def deconvolution_weighted(key: np.ndarray, p: np.ndarray, s: np.ndarray, w: np.ndarray, size: int) -> dict[str, np.ndarray]:
    """deconvolution с весами документов w - формула deconv сетки с w; при w = 1 те же числа, что deconvolution."""
    with np.errstate(invalid="ignore", divide="ignore"):
        sp, sp2 = np.bincount(key, w * p, size), np.bincount(key, w * p * p, size)
        s1 = np.bincount(key, w * (1 - p), size)
        a, b = sp2 / sp, (sp - sp2) / s1
        r_p = np.bincount(key, w * p * s, size) / sp
        r_1 = np.bincount(key, w * (1 - p) * s, size) / s1
        deconv = ((1 - b) * r_p - (1 - a) * r_1) / (a - b)
    return {"deconv": deconv, "a": a, "b": b, "sum_p": sp}


def deconvolution_series_weighted(docs: pd.DataFrame, w: np.ndarray, *, freq: str = "D", start: str = START, end: str = END) -> pd.DataFrame:
    idx = period_index(freq, start, end)
    day = pd.PeriodIndex(pd.to_datetime(docs["local_day"], format="%Y-%m-%d"), freq="D")
    if len(day) and (day.min() < pd.Period(start, "D") or day.max() > pd.Period(end, "D")):
        raise ValueError("документы вне окна анализа")
    n_per = len(idx)
    lay = docs["actor_type"].map({k: i for i, k in enumerate(LAYERS)}).to_numpy()
    key = (lay * n_per + idx.get_indexer(day.asfreq(freq))).astype(np.int64)
    r = deconvolution_weighted(key, docs["p_on_topic"].to_numpy(dtype=float), docs["S"].to_numpy(dtype=float), np.asarray(w, dtype=float), 3 * n_per)
    n = np.bincount(key, minlength=3 * n_per)
    gap = r["a"] - r["b"]
    out = pd.DataFrame(index=idx)
    for i, k in enumerate(LAYERS):
        sl, name, vals = slice(i * n_per, (i + 1) * n_per), SERIES_NAMES[k], r["deconv"][i * n_per:(i + 1) * n_per]
        ok = gap[sl] > GAP_MIN
        out[name] = np.where(ok, vals, np.nan)
        out[f"{name}_n_docs"] = n[sl].astype(int)
        out[f"{name}_sum_w"] = r["sum_p"][sl]
        out[f"{name}_a"], out[f"{name}_b"], out[f"{name}_a_minus_b"] = r["a"][sl], r["b"][sl], gap[sl]
        out[f"{name}_degenerate"] = (n[sl] > 0) & (~np.isfinite(vals) | ~ok)
    return out


def series(docs: pd.DataFrame, *, threshold: float | dict | None = None, freq: str = "D") -> pd.DataFrame:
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


def charity_posts(docs: pd.DataFrame) -> np.ndarray:
    """Пост слоя government с маркером CHARITY_MARKERS в тексте; пустой текст - нет. / Қайырымдылық посттары."""
    hit = docs["text"].map(lambda t: isinstance(t, str) and CHARITY_MARKERS.search(t) is not None).astype(bool)
    return ((docs["actor_type"] == "government") & hit).to_numpy()


def build_all(docs: pd.DataFrame, meta: dict, *, threshold: float | dict, host_map: dict[str, str] | None = None,
              news: set[str] | None = None, coordinated_col: str = "coordinated", charity_col: str = "charity",
              gov_bodies: tuple[str, ...] = GOV_BODIES) -> dict[str, pd.DataFrame]:
    """Основные ряды и все варианты робастности. meta - метаданные оценок релевантности"""
    relevance_provenance(meta)
    check_docs(docs)
    if is_alpha(meta) and threshold != meta["threshold_p_on_topic_by_layer"]:
        raise ValueError("оценки α: жёсткий порог, пороги по слоям из их метаданных (те же документы, что без α)")
    if not is_alpha(meta) and isinstance(threshold, dict):
        raise ValueError("пороги по слоям: только для оценок α")
    if not all(0 <= t <= 1 for t in (threshold.values() if isinstance(threshold, dict) else [threshold])):
        raise ValueError(f"порог {threshold} вне [0, 1]")
    if coordinated_col not in docs.columns:
        raise ValueError(f"нет колонки {coordinated_col} — вариант no_coordinated не строится молча")
    if charity_col not in docs.columns:
        raise ValueError(f"нет колонки {charity_col} — вариант no_charity не строится молча")
    charity = docs[charity_col].fillna(False).astype(bool)
    if (charity & (docs["actor_type"] != "government")).any():
        raise ValueError("флаг благотворительности не у слоя government")
    coord = docs[coordinated_col].fillna(False).astype(bool)
    if (coord & (docs["actor_type"] != "mass")).any():
        raise ValueError("флаг скоординированности у не-комментариев")
    hosts = host_map if host_map is not None else host_map_from_posts(docs, news_channels() if news is None else news)
    mass = docs["actor_type"] == "mass"
    unmapped = sorted(set(docs.loc[mass, "channel_or_portal"]) - set(hosts))
    if unmapped:
        raise ValueError(f"хост-каналы без группы: {unmapped[:5]}")
    masks = subset_masks(docs, hosts=hosts, gov_bodies=gov_bodies, coordinated_col=coordinated_col, charity_col=charity_col)
    out = {"main": series(docs), "hard_threshold": series(docs, threshold=threshold),
           "ru_only": series(docs[masks["ru_only"]]), "weekly": series(docs, freq="W-SUN"),
           "off_topic": off_topic_series(docs), "deconvolution": carry_forward(deconvolution_series(docs))}
    out.update({f"{DECONV_PREFIX}floor": floor_variant(deconvolution_series(docs)), f"{DECONV_PREFIX}equal_weights": carry_forward(deconvolution_series_weighted(docs, channel_weights(docs))), f"{DECONV_PREFIX}channel_fe": carry_forward(deconvolution_series(docs.assign(S=within_channel_S(docs))))})
    for name, keep in masks.items():
        if name != "ru_only":
            out[name] = series(docs[keep])
    # Решение 2026-10-29 ((iii)+(ii)): деконволюция каждого подмножества - вход теста цепочки варианта.
    for name, keep in masks.items():
        out[f"{DECONV_PREFIX}{name}"] = carry_forward(deconvolution_series(docs[keep]))
    return out


def subset_masks(docs: pd.DataFrame, *, hosts: dict[str, str], gov_bodies: tuple[str, ...] = GOV_BODIES,
                 coordinated_col: str = "coordinated", charity_col: str = "charity") -> dict[str, np.ndarray]:
    """Маски вариантов-подмножеств в порядке строк docs - одно определение для build_all и сетки подмножеств:"""
    mass = docs["actor_type"] == "mass"
    out = {"ru_only": docs["language"].isin(RU_ONLY_LANGS),
           "gov_three_bodies": (docs["actor_type"] != "government") | docs["channel_or_portal"].isin(gov_bodies),
           "no_coordinated": ~docs[coordinated_col].fillna(False).astype(bool),
           "no_charity": ~docs[charity_col].fillna(False).astype(bool)}
    for group in sorted(set(hosts.values())):
        out[f"host:{group}"] = ~mass | docs["channel_or_portal"].map(hosts).eq(group)
    return {k: np.asarray(v, dtype=bool) for k, v in out.items()}


def deconvolution_diagnostics(built: dict[str, pd.DataFrame]) -> dict:
    full = built["deconvolution"]
    out = {}
    for name, f in built.items():
        if name != "deconvolution" and not name.startswith(DECONV_PREFIX):
            continue
        layers = {}
        for lay in LAYERS:
            s = SERIES_NAMES[lay]
            n, gap = f[f"{s}_n_docs"], f[f"{s}_a_minus_b"]
            ref = float(full[f"{s}_a_minus_b"][full[f"{s}_n_docs"] > 0].min())
            mn = float(gap[n > 0].min()) if (n > 0).any() else None
            empty = int((n == 0).sum())
            layers[lay] = {"empty_days": empty, "min_a_minus_b": mn, "full_min_a_minus_b": ref,
                           "degenerate": bool(empty > 0 or mn is None or mn < ref - GAP_TOL)}
        values = f[list(SERIES_NAMES.values())].to_numpy(dtype=float)
        out[name] = {"layers": layers, "degenerate": any(v["degenerate"] for v in layers.values()),
                     "testable": bool(np.isfinite(values).all())}
    return out


def sanity(docs: pd.DataFrame, built: dict[str, pd.DataFrame]) -> dict:
    """Счётчики для сводки: строки, слои, языки, пустые и перенесённые периоды."""
    out = {"rows_in": len(docs), "by_layer": docs["actor_type"].value_counts().to_dict(),
           "by_language": docs["language"].value_counts().to_dict(),
           "null_p": int(docs["p_on_topic"].isna().sum()), "null_S": int(docs["S"].isna().sum()),
           "charity_posts": int(docs["charity"].sum()), "variants": {}}
    for name, f in built.items():
        out["variants"][name] = {
            "periods": len(f),
            **{f"{s}_empty": int((f[f'{s}_n_docs'] == 0).sum()) for s in SERIES_NAMES.values()},
            **{f"{s}_missing_after_carry": int(f[s].isna().sum()) for s in SERIES_NAMES.values()},
            "S_gov_carried": int(f["S_gov_carried"].sum())}
    return out


# 3. Команды: файл α и сборка рядов
SENTIMENT_KEY: bytes = b"sentiment_final"
ALPHA_FIXED: dict[str, float] = {"government": -0.0691, "blogger": -0.2978, "mass": 0.3297}   # 6649ac8
FILTERED: Path = cfg.DATA_DIR / "filtered"
V5_PATH: Path = FILTERED / "all_documents_v5.parquet"
V1_SCORES: Path = FILTERED / "all_documents_v5_scored_v1.parquet"
ALPHA_SCORES: Path = FILTERED / "all_documents_v5_scored_v1_alpha.parquet"
SENTIMENT_SCORES: Path = FILTERED / "all_documents_v5_sentiment_v1.parquet"
COORDINATED: Path = FILTERED / "coordinated_v5.parquet"
SERIES_DIR: Path = cfg.LOGS_DIR / "series_v1"
V5_COLS: tuple[str, ...] = ("doc_id", "actor_type", "local_day", "language", "channel_or_portal", "source", "text")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sentiment_meta(path: Path) -> dict:
    """Метаданные оценок тональности: только финальная модель (ключ sentiment_final, стадия final)."""
    md = pio.read_schema(path).metadata or {}
    if SENTIMENT_KEY not in md:
        raise ValueError(f"{Path(path).name}: нет метаданных {SENTIMENT_KEY.decode()} — оценки не финальной модели")
    meta = json.loads(md[SENTIMENT_KEY])
    if meta.get("stage") != "final":
        raise ValueError(f"{Path(path).name}: оценки стадии {meta.get('stage')!r}, нужна 'final'")
    return meta


def assemble_docs(v5: pd.DataFrame, rel: pd.DataFrame, scores: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """v5 + p_on_topic + S + coordinated по doc_id: документы оценок = v5; флаг - ровно у комментариев, посты - False;"""
    ids = v5["doc_id"]
    if not ids.is_unique:
        raise ValueError("дубли doc_id в v5")
    for name, f in (("релевантность", rel), ("тональность", scores), ("флаг coordinated", flags)):
        if not f["doc_id"].is_unique:
            raise ValueError(f"{name}: дубли doc_id")
    for name, f in (("релевантность", rel), ("тональность", scores)):
        if len(f) != len(ids) or set(f["doc_id"]) != set(ids):
            raise ValueError(f"{name}: документы ≠ v5")
    comments = (v5["source"] == "telegram_comment").to_numpy()
    fl = flags.set_index("doc_id")["coordinated"].astype(bool)
    if set(fl.index) != set(ids[comments]):
        raise ValueError("флаг coordinated: ровно у комментариев v5")
    return v5.assign(p_on_topic=ids.map(rel.set_index("doc_id")["p_on_topic"]).astype(float),
                     S=ids.map(scores.set_index("doc_id")["S"]).astype(float),
                     coordinated=ids.map(fl).fillna(False).astype(bool), charity=charity_posts(v5)).drop(columns="text")


def alpha_command(*, src: Path = V1_SCORES, out: Path = ALPHA_SCORES) -> dict:
    """Файл оценок варианта α (6649ac8) из файла v1 - под ключом relevance_v1_alpha."""
    return write_alpha_scores(src, out, ALPHA_FIXED)


def build_command(*, relevance: Path = V1_SCORES, scores: Path = SENTIMENT_SCORES, coordinated: Path = COORDINATED,
                  out_dir: Path = SERIES_DIR, v5_path: Path = V5_PATH) -> dict:
    """Все ряды (основные и варианты робастности) из файлов оценок; файл на вариант (period) и сводка."""
    import relevance_v0 as rv
    identity = rv.run_identity()
    meta = relevance_meta(relevance)
    relevance_provenance(meta)
    smeta = sentiment_meta(scores)
    v5 = pio.read_parquet(v5_path, columns=list(V5_COLS))
    flags = pio.read_parquet(coordinated, columns=["doc_id", "coordinated"])
    docs = assemble_docs(v5, pio.read_parquet(relevance, columns=["doc_id", "p_on_topic"]),
                         pio.read_parquet(scores, columns=["doc_id", "S"]), flags)
    threshold = meta["threshold_p_on_topic_by_layer"] if is_alpha(meta) else float(meta["threshold_p_on_topic"])
    built = build_all(docs, meta, threshold=threshold)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for name, frame in built.items():
        fname = f"{name.replace(':', '_')}.parquet"
        f = frame.reset_index(names="period").assign(period=lambda x: x["period"].astype(str))
        tmp = out_dir / f"{fname}.tmp"
        pio.to_parquet(f, tmp)
        os.replace(tmp, out_dir / fname)
        files[name] = {"file": fname, "sha256": file_sha256(out_dir / fname)}
    inputs = {"v5": {"file": Path(v5_path).name, "sha256": file_sha256(v5_path)},
              "relevance": {"file": Path(relevance).name, "sha256": file_sha256(relevance),
                            "metadata_key": meta["metadata_key"], "threshold": threshold},
              "sentiment": {"file": Path(scores).name, "sha256": file_sha256(scores), "model": smeta.get("model"),
                            "oof_commit": smeta.get("oof_commit")},
              "coordinated": {"file": Path(coordinated).name, "sha256": file_sha256(coordinated),
                              "flagged": int(docs["coordinated"].sum())}}
    summary = {"run_identity": identity, "inputs": inputs, "variants": files, "sanity": sanity(docs, built),
               "deconvolution_diagnostics": deconvolution_diagnostics(built)}
    rv.write_summary(summary, out_dir / "series_summary.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    import argparse
    import stage_done as sd
    p = argparse.ArgumentParser(description="Дневные ряды тональности: файл α и сборка рядов")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("alpha", help="файл оценок варианта α (6649ac8) из файла v1")
    a.add_argument("--src", type=Path, default=V1_SCORES)
    a.add_argument("--out", type=Path, default=ALPHA_SCORES)
    b = sub.add_parser("build", help="все ряды из файлов оценок")
    b.add_argument("--relevance", type=Path, default=V1_SCORES)
    b.add_argument("--scores", type=Path, default=SENTIMENT_SCORES)
    b.add_argument("--coordinated", type=Path, default=COORDINATED)
    b.add_argument("--out-dir", type=Path, default=SERIES_DIR)
    b.add_argument("--v5", type=Path, default=V5_PATH)
    args = p.parse_args(argv)
    im.require("series")
    if args.cmd == "alpha":
        meta = alpha_command(src=args.src, out=args.out)
        print(f"файл α: {args.out}; пороги по слоям {meta['threshold_p_on_topic_by_layer']}", flush=True)
        sd.verified("series alpha", [] if Path(args.out).is_file() and pio.read_metadata(args.out).num_rows > 0
                    else [f"нет строк в {args.out}"])
    else:
        s = build_command(relevance=args.relevance, scores=args.scores, coordinated=args.coordinated, out_dir=args.out_dir,
                          v5_path=args.v5)
        print(f"ряды: {args.out_dir}; вариантов {len(s['variants'])}; документов {s['sanity']['rows_in']}", flush=True)
        sd.verified("series build", [f"изменён {v['file']}" for v in s["variants"].values()
                                     if not (Path(args.out_dir) / v["file"]).is_file()
                                     or file_sha256(Path(args.out_dir) / v["file"]) != v["sha256"]])
    return 0


if __name__ == "__main__":
    import sys
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
