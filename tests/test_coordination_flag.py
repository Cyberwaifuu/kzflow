# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import parquet_io as pio  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "coordination_flag.py"
FAILURES: list[str] = []
BASE = "налоги снова подняли и цены растут каждый день без остановки"   # > 30 символов


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_module(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(MODULE)
    sys.modules[name] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def g_normalise(m, chk) -> None:
    got = m.normalise("Привет, @user_1! Смотри https://t.me/x?y=1 и www.site.kz — 2026 год 😀👍🏽 ҚАЗАҚСТАН   ӘҒҚҢӨҰҮҺІ")
    chk(got == "привет смотри и год қазақстан әғқңөұүһі", f"нормализация: {got!r}")
    chk(m.normalise("  a\n\tb  ") == "a b" and m.normalise("") == "", "пробелы схлопнуты, пустой текст")


def g_eligible(m, chk) -> None:
    chk(m.MIN_CHARS == 30, "порог 30 нормализованных символов")
    df = pd.DataFrame({"doc_id": ["a", "b", "c"], "text": ["x" * 29, "y" * 30, "!!! " + "z" * 29 + " 123"],
                       "user_hash": ["u1", "u2", "u3"], "date": ["2026-01-01T00:00:00+00:00"] * 3})
    chk(m.eligible(df).tolist() == [False, True, False], "участвуют только ≥ 30 нормализованных символов")


def g_jaccard(m, chk) -> None:
    a, b = m.grams("abcdefghij"), m.grams("abcdefghik")
    chk(a == {"abcde", "bcdef", "cdefg", "defgh", "efghi", "fghij"} and m.jaccard(a, b) == 5 / 7, "5-граммы символов и точный Жаккар")
    chk(m.THRESHOLD == 0.8 and m.linked(0.8) and not m.linked(0.8 - 1e-12), "связь при Жаккаре ≥ 0.8 (ровно 0.8 — связь)")


def comments(rows) -> pd.DataFrame:
    return pd.DataFrame([{"doc_id": d, "text": t, "user_hash": u, "date": ts} for d, t, u, ts in rows])


def g_window(m, chk) -> None:
    chk(m.WINDOW_HOURS == 24 and m.MIN_ACCOUNTS == 3, "окно 24 ч, не меньше 3 аккаунтов")
    t0 = pd.Timestamp("2026-08-20T10:00:00+00:00")
    ts = [t0, t0 + pd.Timedelta(hours=10), t0 + pd.Timedelta(hours=24)]
    chk(m.window_flags(pd.Series(ts), pd.Series(["a", "b", "c"])).tolist() == [True, True, True],
        "3 аккаунта в окне ровно 24 ч — помечены все")
    ts2 = [t0, t0 + pd.Timedelta(hours=10), t0 + pd.Timedelta(hours=24, seconds=1)]
    chk(m.window_flags(pd.Series(ts2), pd.Series(["a", "b", "c"])).tolist() == [False, False, False], "24 ч + 1 с — нет")
    chk(not m.window_flags(pd.Series([t0 + pd.Timedelta(minutes=i) for i in range(6)]), pd.Series(["a", "b"] * 3)).any(),
        "2 аккаунта — нет")
    ts3 = [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(days=3)]
    chk(m.window_flags(pd.Series(ts3), pd.Series(["a", "b", "c", "d"])).tolist() == [True, True, True, False],
        "комментарий вне окон с 3 аккаунтами — не помечен")


CHAIN_A = "налоги снова подняли и цены растут каждый день без остановки а зарплаты стоят на месте уже третий год подряд"
CHAIN_B = CHAIN_A[:-9] + "ы" * 9          # J(A, B) = 0.872
CHAIN_C = CHAIN_B[:-18] + "ъ" * 18        # J(B, C) = 0.819, J(A, C) = 0.789


def g_cluster(m, chk) -> None:
    ga, gb, gc = (m.grams(m.normalise(x)) for x in (CHAIN_A, CHAIN_B, CHAIN_C))
    ok_pairs = m.linked(m.jaccard(ga, gb)) and m.linked(m.jaccard(gb, gc)) and not m.linked(m.jaccard(ga, gc))
    labels = m.components(3, [(0, 1), (1, 2)])
    chk(ok_pairs and labels[0] == labels[1] == labels[2], "A~B, B~C при A≁C — один кластер")
    chk(len(set(m.components(4, [(0, 1)]))) == 3, "без связей — отдельные кластеры")
    t = "2026-08-20T10:{:02d}:00+00:00"
    out = m.flag_comments(comments([("a", CHAIN_A, "u1", t.format(0)), ("b", CHAIN_B, "u2", t.format(1)),
                                    ("c", CHAIN_C, "u3", t.format(2))]))
    chk(out["coordinated"].tolist() == [True, True, True], "три аккаунта цепочки A~B~C — помечены (кластер, не пара)")


def g_minhash(m, chk) -> None:
    chk((m.N_PERM, m.BANDS, m.ROWS, m.SEED) == (64, 16, 4, 20260929), "MinHash: 64 перестановки, 16 × 4, сид 20260929")
    texts = [m.normalise(BASE), m.normalise(BASE), m.normalise("совсем другой текст про погоду и футбол в выходные дни")]
    sig = m.signatures([m.grams(t) for t in texts])
    chk(sig.shape == (3, 64) and (sig[0] == sig[1]).all() and (m.signatures([m.grams(t) for t in texts]) == sig).all(),
        "подписи: 64 значения, одинаковые тексты — одинаковые подписи, воспроизводимо")
    pairs = m.candidate_pairs(sig)
    chk((0, 1) in pairs and (0, 2) not in pairs, "одинаковые тексты — кандидаты, разные — нет")
    big = m.signatures([m.grams(texts[0])] * 250)
    chk(sorted(m.candidate_pairs(big)) == [(0, j) for j in range(1, 250)], "корзина > 200 — каждый только с первым")
    small = m.signatures([m.grams(texts[0])] * 5)
    chk(len(m.candidate_pairs(small)) == 10, "корзина ≤ 200 — все пары")


def g_flags(m, chk) -> None:
    t = "2026-08-20T10:{:02d}:00+00:00"
    other = "совершенно другой длинный комментарий про погоду и футбол в выходные"
    rows = [("c1", BASE + "!!!", "u1", t.format(0)), ("c2", BASE + " 2026", "u2", t.format(5)),
            ("c3", "@x " + BASE, "u3", t.format(9)), ("c4", BASE, "u1", t.format(20)),
            ("c5", other, "u4", t.format(1)), ("c6", other, "u5", t.format(2)), ("c7", "коротко", "u6", t.format(3)),
            ("c8", BASE, "u9", "2026-08-25T10:00:00+00:00")]
    out = m.flag_comments(comments(rows))
    chk(out.set_index("doc_id")["coordinated"].to_dict() == {"c1": True, "c2": True, "c3": True, "c4": True, "c5": False,
                                                              "c6": False, "c7": False, "c8": False},
        "3 аккаунта одного кластера в 24 ч — помечены; 2 аккаунта, короткий, вне окна — нет")


def v5_frame() -> pd.DataFrame:
    t = "2026-08-20T10:{:02d}:00+00:00"
    rows = []
    for i, (txt, u) in enumerate([(BASE, "u1"), (BASE + "!", "u2"), (BASE + "?", "u3"), ("другой текст " * 4, "u4")]):
        rows.append({"doc_id": f"c{i}", "source": "telegram_comment", "actor_type": "mass", "text": txt, "date": t.format(i),
                     "raw_metadata": json.dumps({"user_hash": u, "channel": "@x"})})
    rows.append({"doc_id": "p0", "source": "telegram_post", "actor_type": "government", "text": BASE, "date": t.format(9),
                 "raw_metadata": json.dumps({"channel": "@x"})})
    return pd.DataFrame(rows)


def g_command(m, chk) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        pio.to_parquet(v5_frame(), d / "v5.parquet")
        s = m.run(d / "v5.parquet", d / "flags.parquet")
        tab = pio.read_table(d / "flags.parquet")
        want = pa.schema([("doc_id", pa.string()), ("coordinated", pa.bool_())])
        chk(tab.schema.remove_metadata().equals(want), f"схема: {tab.schema.remove_metadata()}")
        f = tab.to_pandas()
        chk(f["doc_id"].tolist() == ["c0", "c1", "c2", "c3"] and f["coordinated"].tolist() == [True, True, True, False],
            "ровно комментарии v5 в его порядке; помечены три аккаунта кластера")
        flat = json.dumps(s, ensure_ascii=False)
        chk(s["sanity"]["comments"] == 4 and s["sanity"]["eligible"] == 4 and s["sanity"]["flagged"] == 3
            and s["sanity"]["null_user_hash"] == 0 and "u1" not in flat and s["params"]["threshold"] == 0.8,
            "сводка: счётчики, параметры, без идентификаторов аккаунтов")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("порог Жаккара 0.9", "THRESHOLD: float = 0.8", "THRESHOLD: float = 0.9", g_jaccard),
    ("окно 48 ч", "WINDOW_HOURS: int = 24", "WINDOW_HOURS: int = 48", g_window),
    ("2 аккаунта", "MIN_ACCOUNTS: int = 3", "MIN_ACCOUNTS: int = 2", g_window),
    ("порог 20 символов", "MIN_CHARS: int = 30", "MIN_CHARS: int = 20", g_eligible),
    ("корзина без правила 200", "if len(members) > BUCKET_MAX:", "if False:", g_minhash),
    ("символы и эмодзи остаются", 'unicodedata.category(ch)[0] in "LM"', 'unicodedata.category(ch)[0] in "LMS"', g_normalise),
]


def main() -> None:
    print("coordination_flag: флаг скоординированных комментариев по зафиксированному правилу")
    for title, g in (("C1 нормализация", g_normalise), ("C2 участие", g_eligible), ("C3 связь", g_jaccard),
                     ("C4 окно", g_window), ("C5 кластер", g_cluster), ("C6 MinHash", g_minhash),
                     ("C7 флаги", g_flags), ("C8 команда", g_command)):
        print(f"\n[{title}]")
        g(load_module(MODULE.read_text(encoding="utf-8"), "coordination_flag_under_test"), check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "coordination_flag_mutant")
        got: list[bool] = []
        try:
            group(mm, lambda ok, label: got.append(bool(ok)))
            caught = not all(got)
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        check(caught, f"мутант «{name}» пойман")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_coordination_flag() -> None:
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
