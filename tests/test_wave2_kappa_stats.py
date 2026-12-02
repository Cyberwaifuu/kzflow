# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import importlib.util
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402
from statsmodels.stats.proportion import proportion_confint  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "wave2_kappa.py"
OUT_DIR: Path | None = None
FAILURES: list[str] = []
# Записано в WAVE2_DECISIONS (ответы 2026-10-19) - переписано вручную.
SEED, B = 20261019, 2000
CUTOFF = 1792185732
TOPICS = ("currency", "inflation", "tariffs", "fuel", "taxes", "pensions", "wages", "policy_rate", "other")


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def load_module(path: Path = MODULE, name: str = "wave2_kappa_stats_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_frame(n: int = 100, seed: int = 1, on_share: float = 0.6) -> pd.DataFrame:
    """Популяция каппы: слои, комментарии, время первого сохранения и метки обоих (с частичным согласием)."""
    rng = np.random.default_rng(seed)
    o_on = rng.random(n) < on_share
    c_on = np.where(rng.random(n) < 0.85, o_on, ~o_on)
    o_sent = np.where(o_on, rng.choice([-1, 0, 1], n, p=[0.2, 0.6, 0.2]), 0)
    c_sent = np.where(c_on, np.where(rng.random(n) < 0.7, o_sent, rng.choice([-1, 0, 1], n)), 0)
    o_top, c_top = [], []
    for i in range(n):
        if not o_on[i]:
            o_top.append(["off_topic"])
        else:
            o_top.append(sorted(set(rng.choice(TOPICS, size=rng.integers(1, 3), p=[.3, .2, .1, .05, .05, .1, .05, .05, .1]))))
        if not c_on[i]:
            c_top.append(["off_topic"])
        else:
            base = [t for t in o_top[i] if t != "off_topic"] or ["other"]
            c_top.append(sorted(set(base if rng.random() < 0.7 else [rng.choice(TOPICS)])))
    is_c = rng.random(n) < 0.55
    o_cs = np.where(is_c, rng.choice(["yes", "no"], n, p=[0.2, 0.8]), None)
    c_cs = np.where(is_c, np.where(rng.random(n) < 0.8, o_cs, rng.choice(["yes", "no"], n)), None)
    t = CUTOFF + rng.integers(-5 * 86400, 5 * 86400, n).astype(float)
    return pd.DataFrame({"layer": rng.choice(["government", "blogger", "mass"], n), "is_comment": is_c,
                         "first_save_t": t, "o_sent": o_sent, "o_topics": o_top, "o_cs": o_cs,
                         "c_sent": c_sent, "c_topics": c_top, "c_cs": c_cs})


def ref_kappa(a, b, labels=None, weights=None):
    """Независимо: sklearn; пусто или одна общая категория - None."""
    a, b = list(a), list(b)
    if not a or (len(set(a) | set(b)) == 1):
        return None
    return float(cohen_kappa_score(a, b, labels=labels, weights=weights))


def stats_cases(mod) -> dict[str, bool]:
    """S1-S9 на синтетике. Возвращает исход каждой проверки (те же - на мутантах N1)."""
    r: dict[str, bool] = {}
    rng = np.random.default_rng(3)
    ok_u = ok_w = True
    for _ in range(50):
        n = int(rng.integers(5, 60))
        a = rng.choice([-1, 0, 1], n)
        b = np.where(rng.random(n) < 0.6, a, rng.choice([-1, 0, 1], n))
        u = mod.cohen_kappa(a, b, (-1, 0, 1))
        w = mod.cohen_kappa(a, b, (-1, 0, 1), weights="linear")
        ok_u &= u is not None and abs(u - ref_kappa(a, b)) < 1e-12
        ok_w &= w is not None and abs(w - ref_kappa(a, b, labels=[-1, 0, 1], weights="linear")) < 1e-12
    r["kappa_unweighted"], r["kappa_linear"] = ok_u, ok_w
    # AC1: p_o = 0.8; π = 0.7/0.3; p_e = 0.42 -> 0.38/0.58. Три категории: см. расчёт ниже.
    a1 = mod.gwet_ac1([1, 1, 1, 1, 0], [1, 1, 1, 0, 0], (0, 1))
    # a = [x,x,y,z], b = [x,y,y,z]: p_o = 3/4; π_x = 3/8, π_y = 3/8, π_z = 2/8; p_e = (1/2)*Σπ(1-π) = 0.3359375.
    pe3 = 0.5 * ((3 / 8) * (5 / 8) * 2 + (2 / 8) * (6 / 8))
    a3 = mod.gwet_ac1(list("xxyz"), list("xyyz"), ("x", "y", "z"))
    r["ac1_hand"] = (a1 is not None and abs(a1 - 0.38 / 0.58) < 1e-12 and a3 is not None
                     and abs(a3 - (0.75 - pe3) / (1 - pe3)) < 1e-12 and mod.gwet_ac1([], [], (0, 1)) is None
                     and abs(mod.gwet_ac1([1, 1], [1, 1], (0, 1)) - 1.0) < 1e-12)
    r["undefined"] = (mod.cohen_kappa([], [], (0, 1)) is None and mod.cohen_kappa([1, 1, 1], [1, 1, 1], (0, 1)) is None
                      and mod.cohen_kappa([1, 1], [0, 0], (0, 1)) == 0.0)
    ok = True
    for k, n in ((0, 20), (20, 20), (7, 20), (13, 18), (1, 1), (0, 1)):
        lo, hi = mod.clopper_pearson(k, n)
        rl, rh = proportion_confint(k, n, alpha=0.05, method="beta")
        ok &= abs(lo - (0.0 if k == 0 else rl)) < 1e-10 and abs(hi - (1.0 if k == n else rh)) < 1e-10
    r["clopper_pearson"] = ok
    # S5: допуск тем.
    f = synthetic_frame(80, seed=5)
    on = np.array(["off_topic" not in x for x in f["o_topics"]]) & np.array(["off_topic" not in x for x in f["c_topics"]])
    idx_on, idx_off = np.flatnonzero(on), np.flatnonzero(~on)
    g = f.copy()
    g["o_topics"] = [["other"] if on[i] else ["off_topic"] for i in range(len(g))]
    g["c_topics"] = [["other"] if on[i] else ["off_topic"] for i in range(len(g))]
    for j, i in enumerate(idx_on):
        o, c = set(g.at[i, "o_topics"]), set(g.at[i, "c_topics"])
        if j < 10:
            o.add("fuel")                       # fuel: 10 у автора, 0 у второго -> допущена
        if j < 9:
            o.add("taxes"); c.add("taxes")      # taxes: 9 и 9 -> нет
        if j < 9:
            o.add("wages")
        if j < 10:
            c.add("wages")                      # wages: 9 и 10 -> допущена
        g.at[i, "o_topics"], g.at[i, "c_topics"] = sorted(o), sorted(c)
    for i in idx_off[:5]:                        # положительные вне подмножества не считаются
        if "off_topic" not in g.at[i, "o_topics"]:
            g.at[i, "o_topics"] = sorted(set(g.at[i, "o_topics"]) | {"taxes"})
    el = mod.eligible_topics(g)
    r["topics_eligibility"] = "fuel" in el and "wages" in el and "taxes" not in el and "off_topic" not in el
    # S6: таблица на популяции против независимого расчёта.
    f = synthetic_frame(100, seed=7)
    tab = mod.kappa_table(f, mod.eligible_topics(f))
    o_on = np.array(["off_topic" not in x for x in f["o_topics"]])
    c_on = np.array(["off_topic" not in x for x in f["c_topics"]])
    both = o_on & c_on
    four_o = np.where(o_on, f["o_sent"].astype(str), "off_topic")
    four_c = np.where(c_on, f["c_sent"].astype(str), "off_topic")
    com = f["is_comment"].to_numpy()
    sent = tab.get("sentiment", {})
    r["table_sentiment_both_on"] = (sent.get("n") == int(both.sum())
                                    and abs(sent.get("estimate", 9) - ref_kappa(f["o_sent"][both], f["c_sent"][both])) < 1e-12
                                    and abs(sent.get("agreement", 9) - float((f["o_sent"][both] == f["c_sent"][both]).mean())) < 1e-12)
    r["table_relevance_cs_four"] = (
        tab["relevance"]["n"] == 100 and abs(tab["relevance"]["estimate"] - ref_kappa(o_on, c_on)) < 1e-12
        and tab["codeswitching"]["n"] == int(com.sum())
        and abs(tab["codeswitching"]["estimate"] - ref_kappa(f["o_cs"][com], f["c_cs"][com])) < 1e-12
        and abs(tab["four_class"]["estimate"] - ref_kappa(four_o, four_c)) < 1e-12
        and abs(tab["sentiment_linear"]["estimate"]
                - ref_kappa(f["o_sent"][both], f["c_sent"][both], labels=[-1, 0, 1], weights="linear")) < 1e-12)
    prev = tab["relevance"]["prevalence"]
    r["table_prevalence"] = (abs(prev["owner"]["on_topic"] - o_on.mean()) < 1e-12
                             and abs(prev["coder2"]["off_topic"] - (1 - c_on.mean())) < 1e-12
                             and all(abs(sum(v.values()) - 1) < 1e-12 for v in prev.values()))
    # S7: бутстрэп против независимого пересчёта (sklearn) на тех же индексах.
    f = synthetic_frame(40, seed=11)
    on4 = {0: (0, 0), 1: (0, 0), 2: (-1, -1), 3: (1, 0)}
    f["o_topics"] = [["other"] if i in on4 else ["off_topic"] for i in range(len(f))]
    f["c_topics"] = [["other"] if i in on4 else ["off_topic"] for i in range(len(f))]
    f["o_sent"] = [on4[i][0] if i in on4 else 0 for i in range(len(f))]
    f["c_sent"] = [on4[i][1] if i in on4 else 0 for i in range(len(f))]
    boot = mod.bootstrap(f, [], B=300, seed=SEED)
    rg = np.random.default_rng(SEED)
    vals, undef = [], 0
    for _ in range(300):
        ix = rg.integers(0, len(f), size=len(f))
        h = f.iloc[ix]
        bo = np.array(["off_topic" not in x for x in h["o_topics"]]) & np.array(["off_topic" not in x for x in h["c_topics"]])
        v = ref_kappa(h["o_sent"][bo], h["c_sent"][bo])
        if v is None:
            undef += 1
        else:
            vals.append(v)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    bs = boot.get("sentiment", {})
    r["bootstrap_subset"] = (bs.get("undefined") == undef and bs.get("defined") == 300 - undef
                             and abs(bs.get("lo", 9) - lo) < 1e-12 and abs(bs.get("hi", 9) - hi) < 1e-12)
    r["bootstrap_undefined_seen"] = undef > 0 and bs.get("undefined") == undef
    # S8: вторичная популяция.
    t = np.array([CUTOFF - 1.0, float(CUTOFF), CUTOFF + 0.001, np.nan, CUTOFF + 10.0])
    sec, missing = mod.secondary_mask(t, CUTOFF)
    r["secondary_strict"] = list(sec) == [False, False, True, False, True] and missing == 1
    # S9: дрейф.
    items = pd.DataFrame({"item_id": [f"W2-{i:04d}" for i in range(1, 7)], "position": range(6),
                          "kind": ["wave2", "drift", "wave2", "drift", "drift", "wave2"],
                          "source_id": ["tgpost_@a:1", "g1", "tgpost_@a:2", "g2", "g3", "tgpost_@a:3"]})
    lines = ["g1\t1", "g2\t3", "g3\t4"]
    frozen = pd.DataFrame({"doc_id": items["item_id"], "label_sentiment": [0, -1, 0, 0, 1, 0],
                           "label_topic": [json.dumps(x) for x in (["other"], ["pensions"], ["other"], ["off_topic"],
                                                                   ["wages", "other"], ["other"])]})
    gold = pd.DataFrame({"doc_id": ["g1", "g2", "g3"], "label_sentiment": [-1, 0, 1],
                         "label_topic": [json.dumps(["pensions"]), json.dumps(["other"]), json.dumps(["other", "wages"])]})
    try:
        d = mod.drift_measures(mod.drift_frame(frozen, items, gold, lines))
        # g1: on/on, -1/-1, темы равны; g2: off/on - релевантность расходится; g3: on/on, +1/+1, {wages, other} = {other, wages}.
        cp = proportion_confint(2, 3, alpha=0.05, method="beta")
        r["drift_measures"] = (d["relevance"]["k"] == 2 and d["relevance"]["n"] == 3
                               and d["sentiment"]["k"] == 2 and d["sentiment"]["n"] == 2
                               and d["four_class"]["k"] == 2 and d["four_class"]["n"] == 3
                               and d["topic_set"]["k"] == 2 and d["topic_set"]["n"] == 2
                               and abs(d["relevance"]["lo"] - cp[0]) < 1e-10 and abs(d["relevance"]["hi"] - cp[1]) < 1e-10
                               and not any("kappa" in k for k in d))
    except Exception:  # noqa: BLE001 - исход проверки
        r["drift_measures"] = False
    try:
        mod.drift_frame(frozen, items, gold, ["g1\t1", "g2\t3", "g3\t5"])
        r["drift_lines_refused"] = False
    except mod.KappaComputeError:
        r["drift_lines_refused"] = True
    # S11: сборка кадра каппы - по карте K2 -> W2, метки второго - по id K2, не по порядку строк.
    n = 6
    mapping = pd.DataFrame({"pass2_id": [f"K2-{i:03d}" for i in range(1, n + 1)],
                            "item_id": ["W2-0009", "W2-0002", "W2-0007", "W2-0004", "W2-0011", "W2-0001"],
                            "source_id": [f"tgpost_@x:{i}" for i in range(n)]})
    frozen_k = pd.DataFrame({"doc_id": ["W2-0001", "W2-0002", "W2-0004", "W2-0007", "W2-0009", "W2-0011"],
                             "is_comment": [True, False, True, False, True, False],
                             "label_sentiment": pd.array([1, 0, -1, 0, 1, 0], dtype="Int64"),
                             "label_topic": [json.dumps(x) for x in (["wages"], ["off_topic"], ["fuel"], ["other"],
                                                                     ["taxes"], ["pensions"])],
                             "label_codeswitching": ["no", None, "yes", None, "no", None]})
    coder = pd.DataFrame({"doc_id": [f"K2-{i:03d}" for i in (3, 1, 6, 2, 5, 4)],
                          "label_sentiment": [0, -1, 1, 0, 1, -1],
                          "label_topic": [json.dumps(x) for x in (["other"], ["taxes"], ["wages"], ["off_topic"],
                                                                  ["pensions"], ["fuel"])],
                          "label_codeswitching": [None, "yes", "no", None, None, "yes"]})
    layers = {f"tgpost_@x:{i}": ("government", "blogger", "mass")[i % 3] for i in range(n)}
    first = {"W2-0001": 5.0, "W2-0002": 1.0, "W2-0004": 3.0, "W2-0007": 2.0, "W2-0009": 4.0}   # у W2-0011 нет сохранения
    try:
        kf = mod.build_kappa_frame(mapping, frozen_k, coder, layers, first)
        fz = frozen_k.set_index("doc_id")
        cz = coder.set_index("doc_id")
        ok = len(kf) == n
        for i, row in mapping.iterrows():
            k = kf.iloc[i]
            ok &= (k["o_sent"] == int(fz.at[row.item_id, "label_sentiment"]) and k["c_sent"] == int(cz.at[row.pass2_id, "label_sentiment"])
                   and list(k["o_topics"]) == json.loads(fz.at[row.item_id, "label_topic"])
                   and list(k["c_topics"]) == json.loads(cz.at[row.pass2_id, "label_topic"])
                   and bool(k["is_comment"]) == bool(fz.at[row.item_id, "is_comment"])
                   and k["layer"] == layers[row.source_id]
                   and (np.isnan(k["first_save_t"]) if row.item_id not in first else k["first_save_t"] == first[row.item_id]))
        r["build_by_id"] = bool(ok)
    except Exception:  # noqa: BLE001
        r["build_by_id"] = False
    try:
        mod.build_kappa_frame(mapping, frozen_k, coder.iloc[:5], layers, first)
        r["build_refuses_missing"] = False
    except mod.KappaComputeError:
        r["build_refuses_missing"] = True
    ev = "\n".join(json.dumps(e) for e in ({"t": 4.0, "item": "W2-0001", "event": "save"}, {"t": 2.0, "item": "W2-0001", "event": "shown"},
                                           {"t": 9.0, "item": "W2-0001", "event": "save"}, {"t": 1.0, "item": "W2-0002", "event": "set"}))
    fs = mod.first_save_times(ev.splitlines())
    r["first_save"] = fs == {"W2-0001": 4.0}
    return r


MUTANTS = (
    ("линейные веса сняты", 'if weights == "linear":', "if False:", "kappa_linear"),
    ("AC1 с ожидаемым согласием Коэна", "    pe = sum(pi * (1 - pi) for pi in pis) / (len(categories) - 1)\n",
     "    pe = sum(pa.get(c, 0) * pb.get(c, 0) for c in categories)\n", "ac1_hand"),
    ("тональность на всех документах", '    both = o_on & c_on\n', '    both = o_on | True\n', "table_sentiment_both_on"),
    ("допуск тем по сумме", "if max(n_o, n_c) >= TOPIC_MIN_POSITIVE", "if n_o + n_c >= TOPIC_MIN_POSITIVE", "topics_eligibility"),
    ("бутстрэп без перевыбора документов", "        est = point_estimates(f.iloc[ix], topics)\n",
     "        est = point_estimates(f, topics)\n", "bootstrap_subset"),
    ("неопределённые как 0", "            if v is None:\n                undefined[name] += 1\n                continue\n",
     "            if v is None:\n                v = 0.0\n", "bootstrap_subset"),
    ("≥ вместо > у отсечки", "    sec = ok & (t > cutoff)\n", "    sec = ok & (t >= cutoff)\n", "secondary_strict"),
    ("нормальный интервал вместо точного", "    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2, k, n - k + 1))\n",
     "    lo = max(0.0, k / n - 1.96 * (k / n * (1 - k / n) / n) ** 0.5)\n", "clopper_pearson"),
    ("сверка списка дрейфа снята", "    if lines != list(sealed_lines):\n", "    if False:\n", "drift_lines_refused"),
    ("метки второго по порядку строк", "    cz = coder2.set_index(coder2[\"doc_id\"].astype(str)).loc[mapping[\"pass2_id\"]]\n",
     "    cz = coder2.set_index(coder2[\"doc_id\"].astype(str))\n", "build_by_id"),
    ("первое сохранение — последнее", "            first[e[\"item\"]] = min(first.get(e[\"item\"], t), t)\n",
     "            first[e[\"item\"]] = t\n", "first_save"),
)

LABELS = {
    "kappa_unweighted": "S1 κ невзвешенная = sklearn (50 случаев)",
    "kappa_linear": "S1 κ линейная на шкале −1/0/+1 = sklearn (50 случаев)",
    "ac1_hand": "S2 AC1 = ручным примерам (2 и 3 категории); пусто → None; полное согласие → 1",
    "undefined": "S3 пусто или одна общая категория → None; разные единственные категории → κ = 0",
    "clopper_pearson": "S4 Клоппер–Пирсон = statsmodels (beta), в том числе k = 0 и k = n",
    "topics_eligibility": "S5 темы: ≥ 10 у одного из двоих на документах, где оба on-topic; off_topic не тема",
    "table_sentiment_both_on": "S6 тональность: только оба on-topic — κ, % согласия и n",
    "table_relevance_cs_four": "S6 релевантность (все), code-switching (комментарии), четыре класса, линейная κ",
    "table_prevalence": "S6 доли категорий у каждого разметчика, в сумме 1",
    "bootstrap_subset": "S7 бутстрэп: пересчёт подмножества в каждом повторе = независимому (интервал и счёт)",
    "bootstrap_undefined_seen": "S7 неопределённые повторы встречаются, посчитаны и исключены",
    "secondary_strict": "S8 вторичная популяция: строго позже отсечки; без сохранения — не входит, посчитан",
    "drift_measures": "S9 дрейф: четыре меры k из n с Клоппером–Пирсоном; каппы нет",
    "drift_lines_refused": "S9 элементы дрейфа ≠ запечатанному списку — отказ",
    "build_by_id": "S11 кадр каппы: метки владельца по карте K2 → W2, второго — по id K2; слой, комментарий, время",
    "build_refuses_missing": "S11 нет меток второго у части документов карты — отказ",
    "first_save": "S11 время первой разметки — самое раннее событие save элемента, другие события не считаются",
}


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="wave2_kappa_stats_"))
    print("=" * 78)
    print("Статистики каппы и дрейфа волны 2 (синтетические данные)")
    print("=" * 78)
    mod = load_module()
    print("\n[S0] записанные параметры")
    check((getattr(mod, "BOOT_SEED", None), getattr(mod, "BOOT_B", None), getattr(mod, "SECONDARY_CUTOFF", None),
           getattr(mod, "TOPIC_MIN_POSITIVE", None)) == (SEED, B, CUTOFF, 10),
          "сид 20261019, 2 000 повторов, отсечка 1792185732, порог тем 10 — как записано")
    try:
        got = mod.cutoff_from_git()
    except Exception as exc:  # noqa: BLE001
        got = f"{type(exc).__name__}"
    check(got == CUTOFF, f"отсечка из git (git show -s --format=%ct 9ea514f…) = 1792185732 ({got})")

    print("\n[S1–S9]")
    r = stats_cases(mod)
    for key, label in LABELS.items():
        check(r[key], label)

    print("\n[S10] итоговый вывод без id")
    f = synthetic_frame(100, seed=13)
    f["first_save_t"] = CUTOFF + 1.0
    try:
        rep = mod.kappa_report(f, B=50)
        text = json.dumps(rep, ensure_ascii=False)
        leak = re.findall(r"W2-\d{4}|K2-\d{3}|tgpost_|tgcomment_|[0-9a-f]{8}-[0-9a-f]{4}-", text)
        ok = (not leak and {"primary", "secondary", "layers"} <= set(rep)
              and rep["primary"]["n_population"] == 100 and rep["secondary"]["n_population"] == 100
              and sum(rep["layers"]["primary"].values()) == 100
              and all({"estimate", "n", "agreement", "prevalence", "ci", "undefined_resamples"} <= set(v)
                      for v in rep["primary"]["statistics"].values()))
    except Exception as exc:  # noqa: BLE001
        ok, leak = False, [type(exc).__name__]
    check(ok, f"отчёт каппы: первичная и вторичная, состав слоёв, все поля статистики; id нет ({leak[:3]})")
    try:
        dm = mod.drift_measures(pd.DataFrame({"o_sent": [0, -1], "o_topics": [["other"], ["off_topic"]],
                                              "g_sent": [0, 0], "g_topics": [["other"], ["wages"]]}))
        txt = mod.format_totals({"inputs": {"n_kappa": 100, "comments": 56, "posts": 44, "missing_first_save": 0,
                                            "n_drift": 2}, "kappa": rep, "drift": dm})
        leak2 = re.findall(r"W2-\d{4}|K2-\d{3}|tgpost_|tgcomment_|[0-9a-f]{8}-[0-9a-f]{4}-", txt)
        ok2 = not leak2 and "слои" in txt and "primary" in txt and "secondary" in txt and "Клоппера" in txt
    except Exception as exc:  # noqa: BLE001
        ok2, leak2 = False, [type(exc).__name__]
    check(ok2, f"печатаемые итоги: обе популяции, слои, дрейф; id нет ({leak2[:3]})")

    print("\n[N1] мутанты модуля")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, key in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{key}_{abs(hash(name)) % 1000}")
        mut = dm / "wave2_kappa_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        check(not stats_cases(load_module(mut, f"wave2_kappa_stats_mut_{abs(hash(name)) % 1000}"))[key],
              f"мутант «{name}» пойман проверкой {key}")

    print("\n" + "=" * 78)
    if FAILURES:
        for f_ in FAILURES:
            print(f"  x {f_}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_wave2_kappa_stats(tmp_path: Path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None)
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
