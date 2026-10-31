# -*- coding: utf-8 -*-
from __future__ import annotations

import itertools
import math
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
_TESTS = str(PROJECT_ROOT / "tests")
if _TESTS not in sys.path:
    sys.path.insert(0, _TESTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402

try:
    import build_wave2_sample as w2  # noqa: E402
except ImportError:  # модуля нет - проверки провалятся явно
    w2 = None

R1_GROUPS = "R1"
# Из docs/RELEVANCE_CLASSIFIER_V0_2026-10-01.md §C3 (verify: in_training 620, v5 283 093).
EXPECTED_V5_ROWS = 283093
EXPECTED_IN_TRAINING = 620
THR = 0.23866606289266912          # threshold_p_on_topic из метаданных скоринга (§C3)

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def jaccard_ok(a: frozenset, b: frozenset) -> bool:
    """J >= 4/5 в целых числах - своя формула теста (правило 1); J <= min/max - отсев."""
    if 5 * min(len(a), len(b)) < 4 * max(len(a), len(b)):
        return False
    union = len(a | b)
    return union > 0 and 5 * len(a & b) >= 4 * union


def brute_pairs(labelled: dict, frame: dict) -> set[tuple[str, str]]:
    return {(f, lab) for f, b in frame.items() for lab, a in labelled.items() if jaccard_ok(a, b)}


def random_sets(seed: int):
    """Словарь с неравными частотами; почти-копии размеченных у границы 0.8."""
    rng = random.Random(seed)
    vocab = [f"w{i}" for i in range(400)]
    weights = [1 / (i + 1) for i in range(400)]

    def draw(k: int) -> frozenset:
        return frozenset(rng.choices(vocab, weights, k=k))

    labelled = {f"L{i}": draw(rng.randint(5, 60)) for i in range(40)}
    labelled = {k: v for k, v in labelled.items() if v}
    frame = {f"F{i}": draw(rng.randint(1, 60)) for i in range(1200)}
    for i, (lab, a) in enumerate(labelled.items()):
        for j in range(6):
            items = sorted(a)
            rng.shuffle(items)
            drop = rng.randint(0, max(1, len(items) // 4))
            add = {f"x{i}_{j}_{k}" for k in range(rng.randint(0, 3))}
            frame[f"P{i}_{j}"] = frozenset(items[drop:]) | add
    return labelled, frame


def tight_case():
    """A = {x1..x20}; x1..x4 - самые редкие в размеченных, B = A - {x1..x4}: J = 16/20 = 0.8."""
    a = frozenset(f"x{i:02d}" for i in range(1, 21))
    labelled = {"A": a}
    # Остальные размеченные делают x05..x20 частыми, x01..x04 остаются редкими (частота 1).
    for k in range(3):
        labelled[f"C{k}"] = frozenset(f"x{i:02d}" for i in range(5, 21)) | {f"c{k}"}
    frame = {"B": frozenset(f"x{i:02d}" for i in range(5, 21))}
    return labelled, frame


def s1_near_duplicates(quiet: bool = False) -> list[str]:
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    for seed in (1, 2, 3):
        labelled, frame = random_sets(seed)
        got = {(f, lab) for f, lab, _i, _u in w2.near_duplicate_pairs(labelled, frame.items())}
        want = brute_pairs(labelled, frame)
        rec(got == want and len(want) > 0,
            f"seed {seed}: найдено {len(got)} пар, перебор {len(want)}; лишних {len(got - want)}, "
            f"пропущено {len(want - got)}")
    labelled, frame = tight_case()
    got = {(f, lab) for f, lab, _i, _u in w2.near_duplicate_pairs(labelled, frame.items())}
    rec(("B", "A") in got, "узкий случай J = 0.8 (общий — последний элемент префикса) найден")
    if not quiet:
        s = w2.shingle_set
        check(s("Курс тенге!") == s("курс   тенге") and len(s("курс тенге")) == len("курс тенге") - 4,
              "шинглы: регистр, пунктуация и пробелы нормализованы; 5-граммы")
        check(s("абв") == frozenset({"абв"}) and s(None) == frozenset() and s("") == frozenset(),
              "шинглы: текст короче 5 — одно множество из себя; None и пусто — пусто")
    return failed


def frame_rows() -> tuple[pd.DataFrame, dict]:
    """Строки для S2 и ожидаемые страты - литералы теста."""
    thr32 = np.float32(THR)
    below_thr = np.nextafter(thr32, np.float32(0))
    c, p = "telegram_comment", "telegram_post"
    rows = [
        # doc_id, actor_type, source, keyword_pass, p, words, language, is_codeswitched, channel, expected
        ("m1", "mass", c, True, 0.5, 30, "ru", False, "@zakonkz", "mass|pass|B4|other|normal"),
        ("m2", "mass", c, False, thr32, 30, "kz", False, "@zakonkz", "mass|rej|B3|kz|normal"),
        ("m3", "mass", c, False, below_thr, 30, "kz", False, "@zakonkz", "mass|rej|B2|kz|normal"),
        ("m4", "mass", c, False, 0.06, 9, "kz", False, "@zakonkz", "mass|rej|B1-2|kz|short"),
        ("m5", "mass", c, True, 0.01, 9, "ru", False, "@zakonkz", "mass|pass|B0|other|short"),
        ("m6", "mass", c, True, 0.9, 5, "other", False, "@zakonkz", "mass|pass|above|other|short"),
        ("m7", "mass", c, False, 0.3, 281, "ru", False, "@zakonkz", "mass|*|*|*|long"),
        ("m8", "mass", c, False, 0.01, 10, "ru", False, "@zakonkz", "mass|rej|B0|other|normal"),
        ("cs1", "mass", c, False, 0.9, 3, "kz", False, "@zakonkz", "mass|*|*|*|cs_scan"),
        ("cs2", "blogger", p, True, 0.9, 40, "ru", False, "@kursivm", "blogger|pass|B4|other|normal"),
        ("cs3", "mass", c, False, 0.2, 30, "mixed", True, "@zakonkz", "mass|*|*|*|cs_scan"),
        ("d1", "mass", c, False, 0.2, 30, "mixed", False, "@zakonkz", "mass|*|*|*|cs_detector"),
        ("d2", "mass", c, True, 0.9, 4, "kz", True, "@zakonkz", "mass|*|*|*|cs_detector"),
        ("d3", "blogger", p, True, 0.9, 40, "mixed", True, "@kursivm", "blogger|pass|B4|other|normal"),
        ("f1", "blogger", p, False, 0.01, 3, "ru", False, "@financeview", "blogger|*|*|*|ch@financeview"),
        ("f2", "blogger", p, True, 0.9, 400, "kz", False, "@baidildinovoil", "blogger|*|*|*|ch@baidildinovoil"),
        ("f3", "mass", c, True, 0.9, 40, "ru", False, "@financeview", "mass|pass|B4|other|normal"),
        ("b1", "blogger", p, False, 0.3, 280, "parallel", False, "@kursivm", "blogger|rej|B3|other|normal"),
        ("b2", "blogger", p, False, 0.3, 281, "ru", False, "@kursivm", "blogger|rej|above|*|long"),
        ("b3", "blogger", p, True, 0.05, 2, "kz", False, "@kursivm", "blogger|*|below|*|short"),
        ("g1", "government", p, True, 0.1, 500, "kz", False, "@KZgovernment", "government|pass|below|*|long"),
        ("g2", "government", p, False, 0.104, 50, "kz", False, "@KZgovernment", "government|rej|B2|kz|normal"),
        ("g3", "government", p, False, 0.05, 50, "parallel", False, "@KZgovernment",
         "government|rej|B1|other|normal"),
        ("g4", "government", p, False, 0.99, 4, "ru", False, "@KZgovernment", "government|*|above|*|short"),
        ("g5", "government", p, False, 0.99, 40, "mixed", True, "@KZgovernment", "government|rej|B4|other|normal"),
    ]
    df = pd.DataFrame(rows, columns=["doc_id", "actor_type", "source", "keyword_pass", "p_on_topic", "word_count",
                                     "language", "is_codeswitched", "channel_or_portal", "expected"])
    df["p_on_topic"] = df["p_on_topic"].astype(np.float32)
    return df, {"cs1", "cs2", "cs3"}


def s2_strata(quiet: bool = False) -> list[str]:
    df, cs_ids = frame_rows()
    got = w2.stratum_keys(df, cs_ids, w2.band_cuts(THR))
    bad = [(d, g, e) for d, g, e in zip(df["doc_id"], got, df["expected"]) if g != e]
    if not quiet:
        check(not bad, f"{len(df)} строк: расхождений {len(bad)} {bad[:3]}")
    return [str(b) for b in bad]


def s3_cuts() -> None:
    t = math.log(THR / (1 - THR))
    want = [1 / (1 + math.exp(-(t + k))) for k in (-2, -1)] + [THR] + [1 / (1 + math.exp(-(t + 1)))]
    got = w2.band_cuts(THR)
    check(len(got) == 4 and got[2] == THR and all(abs(g - w) < 1e-12 for g, w in zip(got, want)),
          f"границы {[round(g, 4) for g in got]} = {[round(w, 4) for w in want]}, средняя — порог")


def s4_allocation(quiet: bool = False) -> list[str]:
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    N = {"a|rej|B0|kz|normal": 10, "a|rej|B0|other|normal": 90,      # доля kz 0.1 -> пол 4 из 10
         "a|pass|B0|kz|normal": 70, "a|pass|B0|other|normal": 30,    # доля 0.7 -> 7 из 10
         "a|rej|B1|kz|normal": 2, "a|rej|B1|other|normal": 500,      # kz только 2 -> 2 + 8
         "a|*|below|*|short": 5}                                     # не делится; предел N_h
    alloc = {"a|rej|B0|normal": 10, "a|pass|B0|normal": 10, "a|rej|B1|normal": 10, "a|*|below|short": 8}
    want = {"a|rej|B0|kz|normal": 4, "a|rej|B0|other|normal": 6, "a|pass|B0|kz|normal": 7,
            "a|pass|B0|other|normal": 3, "a|rej|B1|kz|normal": 2, "a|rej|B1|other|normal": 8,
            "a|*|below|*|short": 5}
    try:
        got = w2.allocate(N, alloc, Fraction(1, 3))
    except Exception as exc:  # noqa: BLE001
        got = f"{type(exc).__name__}: {exc}"
    rec(got == want, f"размещение {got} = {want}")
    for name, n_, a_, exc_type in (
        ("пустая страта (n_h = 0) → ValueError",
         {"a|rej|B0|kz|normal": 100, "a|rej|B0|other|normal": 3}, {"a|rej|B0|normal": 10}, ValueError),
        ("ячейка без страт → KeyError", {"a|rej|B0|kz|normal": 5}, {"a|rej|B0|normal": 2, "zz|rej|B0|normal": 1},
         KeyError),
        ("страта без ячейки → KeyError", {"a|rej|B0|kz|normal": 5, "q|*|*|*|cs": 4}, {"a|rej|B0|normal": 2},
         KeyError),
    ):
        try:
            w2.allocate(n_, a_, Fraction(1, 3))
            ok = False
        except exc_type:
            ok = True
        except Exception:  # noqa: BLE001
            ok = False
        rec(ok, name)
    return failed


SMALL_ACCOUNTS = ["a", "a", "a", "b", "b", "c", None]   # 7! = 5 040 перестановок
SMALL_N, SMALL_CAP = 3, 2


def exact_capped_pi(accounts: list, n: int, cap: int) -> list[Fraction]:
    """Точная π своей реализацией процедуры (правило 1): все перестановки равновероятны;"""
    hits = [0] * len(accounts)
    perms = 0
    for order in itertools.permutations(range(len(accounts))):
        perms += 1
        taken: Counter = Counter()
        got = 0
        for i in order:
            a = accounts[i]
            if a is not None and taken[a] >= cap:
                continue
            if a is not None:
                taken[a] += 1
            hits[i] += 1
            got += 1
            if got == n:
                break
    return [Fraction(h, perms) for h in hits]


def s5_capped(quiet: bool = False) -> list[str]:
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    rng = np.random.default_rng(5)
    accounts = [f"u{rng.integers(0, 12)}" if rng.random() < 0.9 else None for _ in range(80)]
    codes = w2.account_codes(accounts)
    bad = 0
    for seed in range(200):
        pick = w2.capped_draw(codes, 25, 2, np.random.default_rng(seed))
        per = Counter(accounts[i] for i in pick if accounts[i] is not None)
        bad += not (len(pick) == 25 and len(set(pick)) == 25 and max(per.values(), default=0) <= 2)
    rec(bad == 0, f"200 выборов: ровно n, без повторов, не больше 2 с аккаунта (нарушений {bad})")
    same = (w2.capped_draw(codes, 25, 2, np.random.default_rng(7)) == w2.capped_draw(codes, 25, 2,
                                                                                    np.random.default_rng(7)))
    rec(bool(same), "тот же seed → тот же выбор")
    exact = exact_capped_pi(SMALL_ACCOUNTS, SMALL_N, SMALL_CAP)
    rec(exact[0] == exact[1] == exact[2] and exact[3] == exact[4] and exact[5] == exact[6]
        and sum(exact) == SMALL_N,
        f"точная π зависит только от размера аккаунта: a {float(exact[0]):.4f}, b {float(exact[3]):.4f}, "
        f"c и без аккаунта {float(exact[5]):.4f}; Σπ = {float(sum(exact))}")
    mc = w2.mc_inclusion(SMALL_ACCOUNTS, SMALL_N, SMALL_CAP, runs=20000, seed=11)
    worst = max(abs(float(e) - p) / max(s, 1e-12) for e, p, s in zip(exact, mc.pi, mc.se))
    rec(worst < 4 and abs(sum(mc.pi) - SMALL_N) < 1e-9 and mc.runs == 20000,
        f"Монте-Карло (20 000 прогонов) = точная: max |разн.|/SE {worst:.2f} < 4; Σπ = {sum(mc.pi):.6f}")
    try:
        w2.mc_inclusion(["a", "a", "a"], 3, 2, runs=10, seed=1)
        ok = False
    except ValueError:
        ok = True
    rec(ok, "пул при лимите (2) меньше n (3) → ValueError")
    return failed


def s6_neyman() -> None:
    got = w2.neyman_add({"a": 1000, "b": 100}, {"a": 0.1, "b": 0.5}, 15)
    check(got == {"a": 10, "b": 5}, f"веса 100 : 50, добавка 15 → {got} = {{'a': 10, 'b': 5}}")
    got = w2.neyman_add({"a": 1, "b": 1, "c": 1}, {"a": 1.0, "b": 1.0, "c": 1.0}, 10)
    check(got == {"a": 4, "b": 3, "c": 3}, f"равные веса, остаток по ключу → {got}")
    got = w2.neyman_add({"a": 5, "b": 7}, {"a": 0.2, "b": 0.3}, 0)
    check(got == {"a": 0, "b": 0}, f"добавка 0 → {got}")


def synth_frame():
    """Рамка из трёх страт: A - SRS, B - берётся целиком, C - с лимитом 2 на аккаунт."""
    accounts = ["u0"] * 15 + ["u1"] * 10 + [f"s{i}" for i in range(15)]
    frame = pd.DataFrame({
        "doc_id": [f"a{i:03d}" for i in range(60)] + [f"b{i:03d}" for i in range(5)] + [f"c{i:03d}" for i in range(40)],
        "stratum": ["A"] * 60 + ["B"] * 5 + ["C"] * 40,
        "user_hash": [None] * 65 + accounts,
    })
    n_by, capped = {"A": 6, "B": 5, "C": 8}, {"C": True}
    frame["pi"] = frame["stratum"].map({"A": 6 / 60, "B": 1.0, "C": np.nan})
    frame.loc[frame["stratum"] == "C", "pi"] = w2.mc_inclusion(accounts, 8, 2, runs=4000, seed=3).pi
    return frame, n_by, capped


def assemble(frame, n_by, capped, seed=1, k=4):
    units = w2.draw_units(frame, n_by, capped, seed)
    kap = w2.kappa_subsample(units, k, seed + 1)
    units["kappa"] = kap
    units["kappa_pi"] = np.where(kap, units["pi"] * kap.sum() / len(units), np.nan)
    units["order"] = w2.labelling_order(kap, seed + 2)
    return units


def s7_draw() -> None:
    frame, n_by, capped = synth_frame()
    units = assemble(frame, n_by, capped)
    got = units["stratum"].value_counts().to_dict()
    check(got == n_by and units["doc_id"].is_unique and units["doc_id"].isin(frame["doc_id"]).all(),
          f"по стратам {got} = {n_by}; без повторов; все из рамки")
    again = assemble(frame, n_by, capped)
    other = assemble(frame, n_by, capped, seed=2)
    check(units["doc_id"].tolist() == again["doc_id"].tolist() and units["order"].tolist() == again["order"].tolist()
          and set(units["doc_id"]) != set(other["doc_id"]), "тот же seed → та же выборка и порядок; другой seed — другая")
    worst = 0
    for seed in range(100):
        u = w2.draw_units(frame, n_by, capped, seed)
        worst = max(worst, int(u.loc[u["stratum"] == "C", "user_hash"].value_counts().max()))
    check(worst <= 2, f"страта с лимитом, 100 seed: max документов с аккаунта {worst} ≤ 2")
    spread = all(w2.kappa_blocks_ok(assemble(frame, n_by, capped, seed=s)["order"].to_numpy(),
                                    assemble(frame, n_by, capped, seed=s)["kappa"].to_numpy()) for s in range(30))
    perm = all(sorted(assemble(frame, n_by, capped, seed=s)["order"]) == list(range(19)) for s in range(30))
    check(spread and perm, "порядок — перестановка 0..n−1; каппа — по одному в каждом из k блоков (30 seed)")
    kap = units["kappa"].to_numpy()
    check(int(kap.sum()) == 4 and np.allclose(units.loc[kap, "kappa_pi"], units.loc[kap, "pi"] * 4 / 19),
          "каппа: k документов, π = π_i · k / n")


def s8_verify(quiet: bool = False) -> list[str]:
    """verify_draw на верной выборке и на испорченных; возвращает проваленные метки."""
    failed: list[str] = []

    def rec(ok: bool, label: str) -> None:
        if not ok:
            failed.append(label)
        if not quiet:
            check(ok, label)

    frame, n_by, capped = synth_frame()
    saved = w2.KAPPA_N
    try:
        w2.KAPPA_N = 4
        units = assemble(frame, n_by, capped)
        bad = [c["check"] for c in w2.verify_draw(units, frame, n_by, capped, set()) if not c["ok"]]
        rec(not bad, f"верная выборка: все проверки пройдены {bad}")

        def fails(name: str, u, f=frame, excluded=frozenset()) -> bool:
            return name in [c["check"] for c in w2.verify_draw(u, f, n_by, capped, set(excluded)) if not c["ok"]]
        rec(fails("labelled_and_near_duplicates_excluded", units, excluded={units["doc_id"].iloc[0]}),
            "размеченный документ в выборке → провал")
        dup = pd.concat([units, units.iloc[[0]]], ignore_index=True)
        rec(fails("doc_id_unique", dup), "повтор документа → провал")
        grouped = units.copy()
        kap = grouped["kappa"].to_numpy()
        grouped.loc[kap, "order"] = np.arange(kap.sum())
        grouped.loc[~kap, "order"] = np.arange(kap.sum(), len(grouped))
        rec(fails("kappa_spread_one_per_block", grouped), "каппа в начале последовательности → провал")
        zero = frame.copy()
        zero.loc[zero.index[0], "pi"] = 0.0
        rec(fails("frame_pi_positive", units, f=zero), "документ рамки с π = 0 → провал")
        over = units.copy()
        c_rows = over.index[over["stratum"] == "C"][:3]
        over.loc[c_rows, "user_hash"] = "u0"
        rec(fails("cap:C", over), "3 документа одного аккаунта в страте с лимитом → провал")
    finally:
        w2.KAPPA_N = saved
    return failed


def s9_write_and_refusals() -> None:
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="wave2_write_"))
    df = pd.DataFrame({c: pd.Series(dtype=t) for c, t in (("a", "string"), ("n", "int64"))})
    df.loc[0] = ["x", 1]
    schema = w2.pa.schema([("a", w2.pa.string()), ("n", w2.pa.int64())])
    w2.write_parquet_checked(df, tmp / "ok.parquet", schema)
    check(w2.pio.read_schema(tmp / "ok.parquet").remove_metadata().equals(schema), "запись: схема после записи = закреплённой")
    wrong = w2.pa.schema([("a", w2.pa.string()), ("n", w2.pa.string())])
    check(raises_any(w2.write_parquet_checked, df, tmp / "bad.parquet", wrong)
          and not (tmp / "bad.parquet").exists() and not (tmp / "bad.tmp.parquet").exists(),
          "несовместимая схема → ошибка, файлов не осталось")
    original = w2.rv.run_identity
    try:
        w2.rv.run_identity = lambda: {"code_clean": False, "dirty_paths": ["scripts/x.py"], "untracked_paths": []}
        check(raises_any(w2.run_draw, w2.SCORED_PATH, tmp, False), "draw на незакоммиченном коде → отказ")
        check(raises_any(w2.run_draw, w2.SCORED_PATH, w2.WAVE2_DIR, True), "--smoke в data/annotation/wave2 → отказ")
        w2.rv.run_identity = lambda: {"code_clean": True, "dirty_paths": [], "untracked_paths": []}
        (tmp / w2.SAMPLE_PATH.name).write_bytes(b"")
        check(raises_any(w2.run_draw, w2.SCORED_PATH, tmp, False), "файл выборки уже есть → отказ, не перезапись")
    finally:
        w2.rv.run_identity = original


def s10_seal() -> None:
    import hashlib
    import json as _json
    import tempfile
    frame, n_by, capped = synth_frame()
    units = assemble(frame, n_by, capped)
    full_report = {"kappa": {"n": 4, "pi_min": 0.1, "pi_max": 0.2, "by_decile_of_sequence": [1, 1, 2],
                             "by_layer": {"mass": 4}},
                   "checks": [{"check": "kappa_spread_one_per_block", "ok": True}],
                   "run_identity": {"git_commit": "abc1234"}, "seeds": {"kappa": 7}}
    tmp = Path(tempfile.mkdtemp(prefix="wave2_seal_"))
    nonce = "ab" * 32
    prereg = w2.seal_outputs(units, full_report, tmp, nonce=nonce)
    key = w2.pio.read_table(tmp / w2.SAMPLE_PATH.name).to_pandas()
    check(list(key.columns) == ["doc_id", "stratum", "N_h", "n_h", "pi", "weight", "order"] and len(key) == len(units)
          and sorted(key["order"]) == list(range(len(units))),
          f"ключ для git: только doc_id, stratum, N_h, n_h, pi, weight, order; {len(key)} строк; порядок — перестановка")
    rep = _json.loads((tmp / w2.SAMPLING_REPORT_PATH.name).read_text(encoding="utf-8"))
    check(set(rep["kappa"]) <= {"n", "selection", "spread_one_per_block", "membership"} and w2.public_leaks(tmp) == [],
          f"отчёт для git: блок каппы {sorted(rep['kappa'])}, утечек нет")
    ids = sorted(units.loc[units["kappa"], "doc_id"])
    own = hashlib.sha256((nonce + "\n" + "\n".join(ids)).encode("utf-8")).hexdigest()
    check(prereg["kappa"]["sha256"] == own and prereg["kappa"]["n"] == 4,
          "хэш в pre-registration = свой пересчёт (соль + отсортированные doc_id)")
    check(raises_any(w2.seal_outputs, units, full_report, tmp), "повторная регистрация каппы → отказ")
    # Отрицательные контроли: каждая утечка или подмена видна.
    leak = Path(tempfile.mkdtemp(prefix="wave2_leak_"))
    w2.pio.write_table(w2.pa.Table.from_pandas(units, preserve_index=False), leak / w2.SAMPLE_PATH.name)
    (leak / w2.SAMPLING_REPORT_PATH.name).write_text(_json.dumps(full_report), encoding="utf-8")
    found = w2.public_leaks(leak)
    check(any("колонки" in f for f in found) and any("лишние поля" in f for f in found)
          and any("by_decile_of_sequence" in f for f in found),
          f"отр. контроль: полный ключ и полный отчёт в каталоге для git → утечки видны ({len(found)})")
    stored = _json.loads((tmp / w2.SEALED_DIRNAME / w2.KAPPA_SEALED_NAME).read_text(encoding="utf-8"))
    swapped = sorted(stored["doc_ids"][1:] + [key["doc_id"][~key["doc_id"].isin(ids)].iloc[0]])
    check(w2.commitment(stored["nonce"], swapped) != prereg["kappa"]["sha256"],
          "отр. контроль: подменённый список каппы не сходится с хэшем")


def raises_any(fn, *args) -> bool:
    try:
        fn(*args)
    except (Exception, SystemExit):  # noqa: BLE001 - нужен любой отказ
        return True
    return False


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    check(w2.near_duplicate_pairs({}, iter([("F", frozenset({"a"}))])) == [], "нет размеченных → нет пар")
    check(w2.near_duplicate_pairs({"A": frozenset({"a"})}, iter([])) == [], "пустая рамка → нет пар")
    check(w2.near_duplicate_pairs({"A": frozenset({"a"})}, iter([("F", frozenset())])) == [],
          "пустое множество в рамке → нет пар")
    check(w2.near_duplicate_pairs({"A": frozenset()}, iter([("F", frozenset())])) == [],
          "пустое размеченное и пустое в рамке → не почти-копии")
    empty = frame_rows()[0].iloc[0:0]
    check(len(w2.stratum_keys(empty, set(), w2.band_cuts(THR))) == 0, "stratum_keys(пусто) → пусто")
    try:
        w2.allocate({}, {}, Fraction(1, 3))
        ok = True
    except Exception:  # noqa: BLE001
        ok = False
    check(ok, "allocate(пусто, пусто) → пусто без исключения")


def r1_real_frame() -> None:
    print("\n[R1] реальная рамка: v5 со скорингом")
    design = w2.build_design(w2.SCORED_PATH)
    frame, strata, pairs = design.frame, design.strata, design.near_duplicates
    check(design.counts["v5_rows"] == EXPECTED_V5_ROWS, f"строк v5 {design.counts['v5_rows']} = {EXPECTED_V5_ROWS}")
    check(design.counts["in_training"] == EXPECTED_IN_TRAINING and not frame["in_training"].any(),
          f"размеченных {design.counts['in_training']} = {EXPECTED_IN_TRAINING}, в рамке их нет")
    labelled = design.labelled_shingles
    bad = [(f, lab) for f, lab, *_ in pairs
           if not jaccard_ok(w2.shingle_set(design.texts[f]), labelled[lab])]
    check(not bad, f"почти-копий {len(pairs)} ({len({p[0] for p in pairs})} документов): все J ≥ 0.8 "
                   f"прямым счётом; неверных {len(bad)}")
    check(not frame["doc_id"].isin({p[0] for p in pairs}).any(), "почти-копии в рамку не входят")
    rng = random.Random(20261005)
    spot = rng.sample(frame["doc_id"].tolist(), 2000)
    missed = [(d, lab) for d in spot for lab, a in labelled.items()
              if jaccard_ok(w2.shingle_set(design.texts[d]), a)]
    check(not missed, f"полный перебор 2 000 случайных документов рамки × 620: пропущенных {len(missed)}")
    expected_frame = EXPECTED_V5_ROWS - EXPECTED_IN_TRAINING - len({p[0] for p in pairs})
    check(len(frame) == expected_frame and frame["doc_id"].is_unique,
          f"рамка {len(frame)} = {EXPECTED_V5_ROWS} − {EXPECTED_IN_TRAINING} − почти-копии")
    check(int(strata["N_h"].sum()) == len(frame) and frame["stratum"].notna().all(),
          f"ΣN_h {int(strata['N_h'].sum())} = рамка; страта у каждого документа")
    check(bool((strata["N_h"] >= 1).all() and (strata["n_h"] >= 1).all()
               and (strata["n_h"] <= strata["N_h"]).all()),
          f"страт {len(strata)}: N_h ≥ 1, 1 ≤ n_h ≤ N_h; π {strata['pi'].min():.5f}–{strata['pi'].max():.3f}")
    planned = sum(w2.ALLOCATION.values()) + sum(w2.ITEM9_EXTRA_BY_STRATUM.values())
    check(int(strata["n_h"].sum()) == planned and int(strata["n_base"].sum()) == sum(w2.ALLOCATION.values()),
          f"Σn_h {int(strata['n_h'].sum())} = ΣALLOCATION {sum(w2.ALLOCATION.values())} + добавка пункта 9 "
          f"{sum(w2.ITEM9_EXTRA_BY_STRATUM.values())}")
    extra = strata.set_index("stratum")
    check(all(int(extra.loc[h, "n_h"] - extra.loc[h, "n_base"]) == x for h, x in w2.ITEM9_EXTRA_BY_STRATUM.items())
          and int((extra["n_h"] != extra["n_base"]).sum()) == len(w2.ITEM9_EXTRA_BY_STRATUM),
          f"добавка только в {len(w2.ITEM9_EXTRA_BY_STRATUM)} стратах keyword-rejected B0–B2 слоя mass")
    comment = (frame["actor_type"] == "mass") & (frame["source"] == "telegram_comment")
    scan = comment & frame["doc_id"].isin(design.cs_ids)
    detector = comment & ~scan & ((frame["language"] == "mixed") | frame["is_codeswitched"].fillna(False).astype(bool))
    check(len(frame) > 0 and scan.any() and ((frame["stratum"] == w2.CS_SCAN_STRATUM) == scan).all(),
          f"cs_scan = комментарии mass с флагом скана ({int(scan.sum())})")
    check(detector.any() and ((frame["stratum"] == w2.CS_DETECTOR_STRATUM) == detector).all(),
          f"cs_detector = остальные комментарии mass с mixed или is_codeswitched ({int(detector.sum())})")
    for handle in ("@financeview", "@baidildinovoil"):
        posts = (frame["actor_type"] == "blogger") & (frame["channel_or_portal"] == handle)
        check(posts.any() and ((frame["stratum"] == w2.channel_stratum(handle)) == posts).all(),
              f"страта {handle}: все {int(posts.sum())} постов канала в рамке и только они")
    n_det = int(strata.loc[strata["stratum"] == w2.CS_DETECTOR_STRATUM, "n_h"].iloc[0])
    top = frame.loc[detector, "user_hash"].value_counts()
    want_cap = n_det * top.iloc[0] / int(detector.sum()) >= w2.CS_CAP
    check(design.capped.get(w2.CS_DETECTOR_STRATUM) is bool(want_cap) and design.capped.get(w2.CS_SCAN_STRATUM) is True,
          f"лимит: cs_scan — да; cs_detector — {'да' if want_cap else 'нет'} "
          f"(n {n_det} × доля верхнего {top.iloc[0]}/{int(detector.sum())} = {n_det * top.iloc[0] / int(detector.sum()):.2f})")
    for h, mc in design.mc.items():
        n_h = int(strata.loc[strata["stratum"] == h, "n_h"].iloc[0])
        check(mc.runs == w2.MC_RUNS and min(mc.pi) > 0 and abs(sum(mc.pi) - n_h) < 1e-6
              and len(mc.pi) == int((frame["stratum"] == h).sum()),
              f"{h}: π Монте-Карло ({mc.runs} прогонов) min {min(mc.pi):.4f} > 0, Σπ = {sum(mc.pi):.3f} = n_h {n_h}, "
              f"max SE {max(mc.se):.5f}")


def n1_negative() -> None:
    print("\n[N1] Отрицательный контроль: сломанный код проваливает S1, S2, S4")
    original = w2.prefix_length
    try:
        w2.prefix_length = lambda size, t=w2.NEAR_DUP_JACCARD: max(original(size, t) - 1, 0)
        failed = s1_near_duplicates(quiet=True)
    finally:
        w2.prefix_length = original
    check(any("узкий случай" in f for f in failed), f"префикс на 1 короче: S1 ловит ({len(failed)})")
    original_bands = w2.bands
    try:
        w2.bands = lambda p, cuts: np.searchsorted(np.asarray(cuts, dtype=np.float32),
                                                   np.asarray(p, dtype=np.float32), side="left")
        failed = s2_strata(quiet=True)
    finally:
        w2.bands = original_bands
    check(bool(failed), f"полоса по «>» вместо «≥»: S2 ловит ({len(failed)})")
    original_check = w2.check_allocation
    try:
        w2.check_allocation = lambda n_by, N: None
        failed = s4_allocation(quiet=True)
    finally:
        w2.check_allocation = original_check
    check(any("n_h = 0" in f for f in failed), f"без проверки n_h = 0: S4 ловит ({len(failed)})")
    original_draw = w2.capped_draw

    def no_cap(codes, n, cap, rng):
        return [int(i) for i in rng.permutation(len(codes))[:n]]
    try:
        w2.capped_draw = no_cap
        failed = s5_capped(quiet=True)
    finally:
        w2.capped_draw = original_draw
    check(any("не больше 2" in f for f in failed) and any("Монте-Карло" in f for f in failed),
          f"выбор без лимита: S5 ловит ({len(failed)})")


def main() -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    FAILURES.clear()
    print("=" * 78)
    print("build_wave2_sample: рамка, near-duplicates, страты, размещение")
    print("=" * 78)
    check(w2 is not None, "scripts/build_wave2_sample.py импортируется")
    if w2 is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    print("\n[S1] near-duplicates: префиксный фильтр = полный перебор")
    s1_near_duplicates()
    print("\n[S2] страта документа")
    s2_strata()
    print("\n[S3] границы полос")
    s3_cuts()
    print("\n[S4] размещение")
    s4_allocation()
    print("\n[S5] выбор с лимитом на аккаунт, π Монте-Карло")
    s5_capped()
    print("\n[S6] добавка по Нейману")
    s6_neyman()
    print("\n[S7] извлечение, каппа, порядок разметки")
    s7_draw()
    print("\n[S8] проверки выборки и их отрицательные контроли")
    s8_verify()
    print("\n[S9] запись и отказы draw")
    s9_write_and_refusals()
    print("\n[S10] запечатывание каппы: файлы для git без членства, хэш списка")
    s10_seal()
    d1_degenerate()
    print("\n[v5_scored] данные не из git")
    has = ud.requires("v5_scored", "tests/test_wave2_sample.py", R1_GROUPS, check)
    if has:
        r1_real_frame()
    n1_negative()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ" if has else f"ЗАПУЩЕННЫЕ ПРОВЕРКИ ПРОЙДЕНЫ; {R1_GROUPS} — NOT RUN (см. выше)")
    print("=" * 78)


def test_wave2_sample() -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main()


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    try:
        main()
    except AssertionError as exc:
        print(exc)
        sys.exit(1)
