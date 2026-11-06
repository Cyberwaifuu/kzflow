# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import channel_entry as ce  # noqa: E402
import config as cfg  # noqa: E402
import integrity_manifest as im  # noqa: E402
import parquet_io as pio  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_estimate as se  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402
import stationarity_check as stc  # noqa: E402

LABEL = "exploratory (post hoc): decided after the primary result; outside every family; candidate patterns are hypotheses, not findings"
SIZE_V = "not size-controlled: V was never simulated and no size simulation is run for it"
K = sc.LAG_RANGE
K_TY = K + 1
ALPHA = sc.ALPHA
COMMON_SHOCK = sc.DOWNGRADE
CANDIDATE, NO_PATTERN = "candidate pattern", "no pattern"
# (имя, уравнение Y, проверяемый ряд X)
DIRECTIONS = (("gov_to_blog", "S_blog", "S_gov"), ("gov_to_mass", "S_mass", "S_gov"), ("blog_to_mass", "S_mass", "S_blog"),
              ("blog_to_gov", "S_gov", "S_blog"), ("mass_to_blog", "S_blog", "S_mass"), ("mass_to_gov", "S_gov", "S_mass"))
STORED_MAIN = {"gov_to_blog": "P1", "gov_to_mass": "D", "blog_to_mass": "P2"}
STORED_REVERSE = ("blog_to_gov", "mass_to_blog")
STORED_LEAD = {"gov_to_blog": "P1", "gov_to_mass": "D", "blog_to_mass": "P2"}
LAYER_KEY = {"government": "gov", "blogger": "blog", "mass": "mass"}
ENTRY_LAST_START = "2025-12-07"     # первый день позже - канал входит внутри окна
ENTRY_FIRST_END = "2026-08-24"      # последний день раньше - канал уходит внутри окна
OTHER_PARENT = ("government", "blogger")
EVENT_K = 7
OVERLAP_DAYS = 2 * EVENT_K
PANELS = ("base_rate", "inflation", "holidays")


# Тесты направлений
def direction_test(series: dict, y: str, x: str, Z: np.ndarray, E: np.ndarray, K: int = K, K_test: int = K) -> tuple[float, float]:
    Xm, names = sc.lagged(series, K)
    Xm = np.column_stack([Xm, E[K:]])
    yv = np.asarray(series[y], dtype=float)[K:]
    if not (np.isfinite(Xm).all() and np.isfinite(yv).all()):
        raise ValueError("ряды с пустыми или бесконечными значениями")
    b = np.linalg.lstsq(Xm, yv, rcond=None)[0]
    _, p, tm = sc._gmax(b, sc.cov_ols(Xm, yv - Xm @ b, "HC3"), [names.index(f"{x}_L{j}") for j in range(1, K_test + 1)], Z, ALPHA)
    return float(tm), float(p)


def placebo_test(series: dict, y: str, x: str, Z: np.ndarray, E: np.ndarray, K: int = K) -> tuple[float, float]:
    """Плацебо X->Y: опережения 1..K ряда X в уравнении Y (lead_design основного) - как lead_tests."""
    Xm, yv, names = sc.lead_design(series, y, x, E, K)
    b = np.linalg.lstsq(Xm, yv, rcond=None)[0]
    _, p, tm = sc._gmax(b, sc.cov_ols(Xm, yv - Xm @ b, "HC3"), [names.index(f"lead_{x}_{j}") for j in range(1, K + 1)], Z, ALPHA)
    return float(tm), float(p)


def holm_adjusted(ps: dict) -> dict:
    """Пошаговые p Holm: p_(i)*(m - i + 1) по возрастанию, накопленный максимум, не больше 1."""
    order = sorted(ps, key=lambda k: ps[k])
    m, run, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        run = max(run, min(1.0, ps[k] * (m - i)))
        out[k] = run
    return out


def block_table(main: dict, placebo: dict) -> list[dict]:
    """Строки блока: p, Holm p, p плацебо, Holm p плацебо, метка (дополнение 6) и общий шок (дополнение 1)."""
    hm = holm_adjusted({k: v[1] for k, v in main.items()})
    hp = holm_adjusted({k: v[1] for k, v in placebo.items()})
    rows = []
    for name, _, _ in DIRECTIONS:
        p, pp = main[name][1], placebo[name][1]
        rows.append({"direction": name, "maxt": main[name][0], "p": p, "holm_p": hm[name], "holm_reject": hm[name] < ALPHA,
                     "placebo_maxt": placebo[name][0], "placebo_p": pp, "placebo_holm_p": hp[name],
                     "label": CANDIDATE if hm[name] < ALPHA and pp >= ALPHA else NO_PATTERN,
                     "common_shock": COMMON_SHOCK if p < ALPHA and pp < ALPHA else None})
    return rows


def run_block(series: dict, Z: np.ndarray, E: np.ndarray) -> tuple[dict, dict]:
    main = {n: direction_test(series, y, x, Z, E) for n, y, x in DIRECTIONS}
    plac = {n: placebo_test(series, y, x, Z, E) for n, y, x in DIRECTIONS}
    return main, plac


def e1_block(series: dict, Z: np.ndarray, E: np.ndarray, stored: dict) -> dict:
    """Пять основных и три плацебо из chain_test.json - только при точном воспроизведении; остальное считается."""
    bad = []
    ct = sc.chain_tests(series, Z, exog=E)
    lt = sc.lead_tests(series, Z, E)
    rv = sc.reverse_directions(series, Z, E)
    for key in STORED_MAIN.values():
        bad += [f"{key}_{s}" for s in ("p", "maxt") if ct[f"{key}_{s}"] != stored[f"{key}_{s}"]]
        bad += [f"lead_{key}_{s}" for s in ("p", "maxt") if lt[f"lead_{key}_{s}"] != stored[f"lead_{key}_{s}"]]
    for name in STORED_REVERSE:
        bad += [f"reverse.{name}.{s}" for s in ("p", "maxt") if rv[name][s] != stored["reverse"][name][s]]
    if bad:
        raise SystemExit(f"E1: сохранённые значения не воспроизводятся {bad} — ничего не записано")
    main, plac, source = {}, {}, {}
    for name, y, x in DIRECTIONS:
        if name in STORED_MAIN:
            k = STORED_MAIN[name]
            main[name] = (stored[f"{k}_maxt"], stored[f"{k}_p"])
        elif name in STORED_REVERSE:
            main[name] = (stored["reverse"][name]["maxt"], stored["reverse"][name]["p"])
        else:
            main[name] = direction_test(series, y, x, Z, E)
        if name in STORED_LEAD:
            k = STORED_LEAD[name]
            plac[name] = (stored[f"lead_{k}_maxt"], stored[f"lead_{k}_p"])
        else:
            plac[name] = placebo_test(series, y, x, Z, E)
        source[name] = {"main": "stored" if name in STORED_MAIN or name in STORED_REVERSE else "computed",
                        "placebo": "stored" if name in STORED_LEAD else "computed"}
    return {"rows": block_table(main, plac), "source": source,
            "reuse_guard": "chain_tests, lead_tests and reverse_directions reproduce the stored P1, D, P2, their placebos and both reverse directions exactly"}


# E2: состав слоёв и V
def parent_layers(comments: pd.DataFrame, raw_comments: pd.DataFrame, raw_posts: pd.DataFrame) -> np.ndarray:
    rc = raw_comments[["channel", "id", "parent_post_id"]].drop_duplicates()
    dup = rc.duplicated(["channel", "id"], keep=False)
    conflict = set(map(tuple, rc.loc[dup, ["channel", "id"]].to_numpy().tolist()))
    rc = rc[~dup]
    par = {(c, int(i)): p for c, i, p in rc.itertuples(index=False)}
    rp = raw_posts[["channel", "id", "actor_type"]].drop_duplicates()
    post_layer = {(c, int(i)): a for c, i, a in rp.itertuples(index=False)}
    out = []
    for ch, cid in zip(comments["channel"], comments["cid"]):
        key = (ch, int(cid))
        if key in conflict:
            out.append("parent_conflict")
        elif key not in par:
            out.append("not_in_raw")
        elif pd.isna(par[key]):
            out.append("no_parent_id")
        else:
            out.append(post_layer.get((ch, int(par[key])), "parent_not_found"))
    return np.asarray(out, dtype=object)


def composition(docs: pd.DataFrame, parent: np.ndarray) -> dict:
    """Документы слоя: посты, комментарии по слою родителя; связь с родителем у всех ли комментариев."""
    out = {}
    is_c = (docs["source"] == "telegram_comment").to_numpy()
    for lay in ss.LAYERS:
        m = (docs["actor_type"] == lay).to_numpy()
        par = pd.Series(parent[m & is_c]).value_counts().to_dict()
        other = sum(int(v) for k, v in par.items() if k in ss.LAYERS and k != lay)
        out[lay] = {"documents": int(m.sum()), "posts": int((m & ~is_c).sum()), "comments": int((m & is_c).sum()),
                    "comments_by_parent": {str(k): int(v) for k, v in sorted(par.items())},
                    "comments_under_other_layer": other,
                    "parent_link_for_all_comments": bool(all(k in ss.LAYERS or k == "news_source" for k in par))}
    return out


def channel_spans(docs: pd.DataFrame, layers=("government", "blogger")) -> dict:
    """Первый и последний день каналов слоёв; вход позже ENTRY_LAST_START или уход раньше ENTRY_FIRST_END - флаг."""
    out = {}
    for lay in layers:
        d = docs[docs["actor_type"] == lay].groupby("channel_or_portal")["local_day"].agg(["min", "max", "size"])
        out[lay] = {ch: {"first": r["min"], "last": r["max"], "documents": int(r["size"]),
                         "mid_window": bool(r["min"] > ENTRY_LAST_START or r["max"] < ENTRY_FIRST_END)} for ch, r in d.iterrows()}
    return out


def v_mask(docs: pd.DataFrame, parent: np.ndarray, spans: dict) -> tuple[np.ndarray, dict]:
    panel = ce.fixed_panel_mask(docs)
    flagged = {lay: sorted(ch for ch, r in spans[lay].items() if r["mid_window"]) for lay in spans}
    chan = np.zeros(len(docs), dtype=bool)
    for lay, chs in flagged.items():
        chan |= ((docs["actor_type"] == lay) & docs["channel_or_portal"].isin(chs)).to_numpy()
    other = (docs["actor_type"] == "mass").to_numpy() & np.isin(parent, OTHER_PARENT)
    keep = panel & ~chan & ~other
    return keep, {"removed_fixed_panel": int((~panel).sum()), "removed_mid_window_channels": int((panel & chan).sum()),
                  "mid_window_channels": flagged, "removed_other_layer_parent": int((panel & ~chan & other).sum()),
                  "kept": int(keep.sum())}


def window_guard(docs: pd.DataFrame) -> None:
    """Документ вне 2025-12-01...2026-08-31 - стоп: окно репликации остаётся нетронутым."""
    if len(docs) and (docs["local_day"].max() > ss.END or docs["local_day"].min() < ss.START):
        raise SystemExit("документы вне окна: ничего не записано")


def sum_p(docs: pd.DataFrame) -> pd.DataFrame:
    return ss.layer_series(docs, docs["p_on_topic"].to_numpy(dtype=float))


def check_sum_p(docs: pd.DataFrame, main: pd.DataFrame) -> None:
    """Σp без маски = S_<слой>_sum_w основного ряда точно; иначе стоп."""
    fr = sum_p(docs)
    bad = [n for n in ss.SERIES_NAMES.values()
           if not np.array_equal(fr[f"{n}_sum_w"].to_numpy(dtype=float), main[f"{n}_sum_w"].to_numpy(dtype=float))]
    if bad:
        raise SystemExit(f"Σp не воспроизводит main.parquet: {bad} — ничего не записано")


def v_series(docs: pd.DataFrame) -> pd.DataFrame:
    """V = ln(1 + Σp) за каждые сутки окна; сутки без документов - 0, без переноса."""
    fr = sum_p(docs)
    out = pd.DataFrame(index=fr.index)
    for n in ss.SERIES_NAMES.values():
        out[n] = np.log1p(fr[f"{n}_sum_w"].to_numpy(dtype=float))
        out[f"{n}_empty_days"] = fr[f"{n}_n_docs"].to_numpy() == 0
    return out


def stationarity_v(frame: pd.DataFrame) -> dict:
    res = {n: se.stationarity(pd.Series(frame[n].to_numpy(dtype=float), index=frame.index)) for n in sc.SERIES_ORDER}
    return {"series": res, "reaction_triggered": stc.reaction({n: r["verdict"] for n, r in res.items()})}


def ty_block(series: dict, Z: np.ndarray, E: np.ndarray, main7: dict) -> dict:
    """Тода-Ямамото: 8 лагов, тест лагов 1-7; при 7 лагах тот же код воспроизводит основной тест E2 точно, иначе стоп."""
    chk = {n: direction_test(series, y, x, Z, E, K=K, K_test=K) for n, y, x in DIRECTIONS}
    if chk != main7:
        raise SystemExit("Тода–Ямамото при 7 лагах не воспроизводит E2: ничего не записано")
    ty = {n: direction_test(series, y, x, Z, E, K=K_TY, K_test=K) for n, y, x in DIRECTIONS}
    h = holm_adjusted({k: v[1] for k, v in ty.items()})
    return {"lags": K_TY, "tested_lags": K, "label": SIZE_V,
            "rows": [{"direction": n, "maxt": ty[n][0], "p": ty[n][1], "holm_p": h[n]} for n, _, _ in DIRECTIONS]}


# E3: события
def in_window(d: str) -> bool:
    return ss.START <= d <= ss.END


def events(ev: dict) -> dict:
    """Панели: ставка (дата объявления), инфляция (дата выпуска), праздники (подряд идущие даты - одно событие)."""
    base = sorted(e["announced"] for e in ev["base_rate_decisions"]["events"] if e.get("announced") and in_window(e["announced"]))
    infl = sorted(e["date"] for e in ev["inflation_releases"]["events"] if in_window(e["date"]))
    days = sorted({d["date"] for k in ("official_holidays_december_2025", "official_holidays_2026") for d in ev[k]["days"] if in_window(d["date"])})
    hol = [d for i, d in enumerate(days) if i == 0 or (pd.Period(d, "D") - pd.Period(days[i - 1], "D")).n != 1]
    return {"base_rate": base, "inflation": infl, "holidays": hol}


def overlaps(evs: dict) -> list[dict]:
    flat = sorted((d, p) for p, ds in evs.items() for d in ds)
    out = []
    for i, (d1, p1) in enumerate(flat):
        for d2, p2 in flat[i + 1:]:
            gap = (pd.Period(d2, "D") - pd.Period(d1, "D")).n
            if gap <= OVERLAP_DAYS:
                out.append({"first": d1, "first_panel": p1, "second": d2, "second_panel": p2, "days_apart": gap})
    return out


def weekday_adjust(values: np.ndarray, valid: np.ndarray, days: pd.PeriodIndex) -> np.ndarray:
    """Отклонение от среднего того же дня недели за окно (по допустимым суткам)."""
    v = np.where(valid, values, np.nan)
    wd = np.asarray(days.dayofweek)
    means = {w: np.nanmean(v[wd == w]) for w in range(7)}
    return v - np.array([means[w] for w in wd])


def event_means(values: np.ndarray, valid: np.ndarray, days: pd.PeriodIndex, dates: list[str], k: int = EVENT_K) -> list[dict]:
    pos = {str(d): i for i, d in enumerate(days)}
    out = []
    for j in range(-k, k + 1):
        vals = []
        for d in dates:
            t = str(pd.Period(d, "D") + j)
            if t in pos and valid[pos[t]]:
                vals.append(values[pos[t]])
        out.append({"k": j, "n": len(vals), "mean": float(np.mean(vals)) if vals else None})
    return out


def e3(v: pd.DataFrame, s: pd.DataFrame, s_valid: dict, evs: dict) -> dict:
    days = v.index
    out = {"raw": {}, "weekday_adjusted": {}, "window_mean": {}}
    for kind, fr in (("V", v), ("S", s)):
        for n in sc.SERIES_ORDER:
            key = f"{kind}_{n[2:]}"
            vals = fr[n].to_numpy(dtype=float)
            ok = s_valid[n] if kind == "S" else np.ones(len(vals), dtype=bool)
            out["window_mean"][key] = float(np.mean(vals[ok]))
            adj = weekday_adjust(vals, ok, days)
            for ver, arr in (("raw", vals), ("weekday_adjusted", adj)):
                out[ver][key] = {p: event_means(arr, ok, days, evs[p]) for p in PANELS}
    return out


def figure(res: dict, version: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [f"{kind}_{n[2:]}" for kind in ("V", "S") for n in sc.SERIES_ORDER]
    fig, axes = plt.subplots(len(keys), len(PANELS), figsize=(12, 15), sharex=True, squeeze=False)
    for i, key in enumerate(keys):
        for j, p in enumerate(PANELS):
            ax = axes[i, j]
            cells = res[version][key][p]
            ks = [c["k"] for c in cells if c["mean"] is not None]
            ax.plot(ks, [c["mean"] for c in cells if c["mean"] is not None], marker="o", ms=3, lw=1.2, color="#1f5f99")
            ax.axhline(res["window_mean"][key] if version == "raw" else 0.0, color="#888888", lw=0.8, ls="--")
            ax.axvline(0, color="#b03a2e", lw=0.8)
            if i == 0:
                ax.set_title(p + (" (calendar control)" if p == "holidays" else ""), fontsize=10)
            if j == 0:
                ax.set_ylabel(key, fontsize=9)
            ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xlabel("days from event", fontsize=9)
    fig.suptitle(f"E3 event study, {version.replace('_', '-')} means, exploratory (post hoc); no tests, no intervals", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


# Прогон
def load_raw(raw_dir: Path, keys: set) -> tuple[pd.DataFrame, pd.DataFrame]:
    rc = pd.concat([pio.read_parquet(f, columns=["channel", "id", "parent_post_id"]) for f in sorted(Path(raw_dir).glob("*_comments.parquet"))],
                   ignore_index=True)
    rc = rc[[(c, int(i)) in keys for c, i in zip(rc["channel"], rc["id"])]]
    need = {(c, int(p)) for c, p in zip(rc["channel"], rc["parent_post_id"]) if not pd.isna(p)}
    files = sorted(Path(raw_dir).glob("*_posts.parquet"))     # *_posts и *_news_posts
    rp = pd.concat([pio.read_parquet(f, columns=["channel", "id", "actor_type"]) for f in files], ignore_index=True)
    rp = rp[[(c, int(i)) in need for c, i in zip(rp["channel"], rp["id"])]]
    return rc, rp


def run(series_dir: Path, chain_json: Path, scores: Path, out_dir: Path, *, relevance: Path = ss.V1_SCORES,
        coordinated: Path = ss.COORDINATED, v5_path: Path = ss.V5_PATH, raw_dir: Path = cfg.DATA_DIR / "raw" / "telegram",
        event_list: Path = cfg.DATA_DIR.parent / "docs" / "EVENT_LIST_2026-11-02.json") -> dict:
    import relevance_v0 as rv
    out_dir = Path(out_dir)
    dpath, mpath = Path(series_dir) / f"{sc.DECISION}.parquet", Path(series_dir) / f"{sc.REPORT}.parquet"
    stored_all = json.loads(Path(chain_json).read_text(encoding="utf-8"))
    sha = hashlib.sha256(dpath.read_bytes()).hexdigest()
    if sha != stored_all["inputs"][sc.DECISION]["sha256"]:
        raise SystemExit("deconvolution.parquet ≠ входу chain_test.json: ничего не записано")
    deconv, mainfr = sc.read_series(dpath), sc.read_series(mpath)
    periods = sc.frame_periods(deconv)
    days = pd.PeriodIndex(periods, freq="D")
    E = sc.calendar_exog(periods)
    Z = np.random.default_rng(sc.Z_SEED).standard_normal((sc.N_Z, K))
    s_series = {c: deconv[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    e1 = e1_block(s_series, Z, E, stored_all[sc.DECISION])

    docs = ce.load_docs(relevance, scores, coordinated, v5_path)
    window_guard(docs)
    check_sum_p(docs, mainfr)
    sid = pio.read_parquet(v5_path, columns=["doc_id", "source_id"]).set_index("doc_id")["source_id"]
    docs = docs.assign(source_id=docs["doc_id"].map(sid).to_numpy())
    is_c = (docs["source"] == "telegram_comment").to_numpy()
    cm = docs.loc[is_c, ["channel_or_portal", "source_id"]]
    cid = cm["source_id"].str.rsplit(":", n=1).str[1].astype(int)
    comments = pd.DataFrame({"channel": cm["channel_or_portal"].to_numpy(), "cid": cid.to_numpy()})
    rc, rp = load_raw(raw_dir, set(zip(comments["channel"], comments["cid"])))
    parent = np.full(len(docs), None, dtype=object)
    parent[is_c] = parent_layers(comments, rc, rp)
    comp = composition(docs, parent)
    spans = channel_spans(docs)
    keep, removed = v_mask(docs, parent, spans)
    if removed["removed_fixed_panel"] != ce.REMOVED_EXPECTED:
        raise SystemExit(f"фиксированная панель убирает {removed['removed_fixed_panel']}, запись — {ce.REMOVED_EXPECTED}")
    vfr = v_series(docs[keep])
    v_ser = {c: vfr[c].to_numpy(dtype=float) for c in sc.SERIES_ORDER}
    m2, p2 = run_block(v_ser, Z, E)
    stat = stationarity_v(vfr)
    e2 = {"label": SIZE_V, "rows": block_table(m2, p2), "stationarity": stat,
          "toda_yamamoto": ty_block(v_ser, Z, E, m2) if stat["reaction_triggered"] else None,
          "empty_layer_days": {c: int(vfr[f"{c}_empty_days"].sum()) for c in sc.SERIES_ORDER}}

    evlist = json.loads(Path(event_list).read_text(encoding="utf-8"))
    evs = events(evlist)
    s_valid = {c: np.isfinite(s_series[c]) for c in sc.SERIES_ORDER}
    s_valid["S_gov"] = s_valid["S_gov"] & ~deconv["S_gov_carried"].to_numpy(dtype=bool)
    e3r = {"events": evs, "overlaps": overlaps(evs), **e3(vfr, deconv.set_index(days), s_valid, evs),
           "carried_S_gov_days_excluded": int((~s_valid["S_gov"]).sum())}
    out_dir.mkdir(parents=True, exist_ok=True)
    for ver in ("raw", "weekday_adjusted"):
        figure(e3r, ver, out_dir / f"event_study_{ver}.png")

    summary = {"run_identity": rv.run_identity(), "label": LABEL, "window": [ss.START, ss.END],
               "inputs": {"deconvolution": {"file": dpath.name, "sha256": sha},
                          "main": {"file": mpath.name, "sha256": hashlib.sha256(mpath.read_bytes()).hexdigest()},
                          "chain_test": {"file": Path(chain_json).name, "sha256": hashlib.sha256(Path(chain_json).read_bytes()).hexdigest()},
                          "scores": {"file": str(scores), "sha256": ss.file_sha256(Path(scores))},
                          "event_list": {"file": Path(event_list).name, "sha256": hashlib.sha256(Path(event_list).read_bytes()).hexdigest()}},
               "E1": e1, "E2": e2, "E3": e3r, "composition": comp, "channel_spans": spans, "v_panel": removed,
               "sanity": {"documents_in": int(len(docs)), "by_layer": docs["actor_type"].value_counts().to_dict(),
                          "by_language": docs["language"].value_counts().to_dict(), "periods": int(len(days)),
                          "rows_per_regression": int(len(days) - K), "rows_per_placebo": int(len(days) - 2 * K),
                          "rows_ty": int(len(days) - K_TY), "nonfinite_V": int((~np.isfinite(vfr[list(sc.SERIES_ORDER)].to_numpy())).sum()),
                          "raw_comment_rows_used": int(len(rc)), "raw_post_rows_used": int(len(rp)),
                          "events_per_panel": {p: len(v) for p, v in evs.items()}}}
    rv.write_summary(summary, out_dir / "exploratory_e1_e3.json")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Разведочный блок E1–E3 (post hoc)")
    p.add_argument("--series-dir", type=Path, required=True)
    p.add_argument("--chain", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    im.require("chain")
    s = run(a.series_dir, a.chain, a.scores, a.out_dir)
    lab = {b: [r["label"] for r in s[b]["rows"]] for b in ("E1", "E2")}
    print(f"разведочный блок: {a.out_dir}; метки {lab}", flush=True)
    sd.verified("exploratory", [] if (a.out_dir / "exploratory_e1_e3.json").is_file() else ["нет сводки"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
