# -*- coding: utf-8 -*-
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import parquet_io as pio  # noqa: E402

try:
    import wave2_recheck_markers as rm  # noqa: E402
except ImportError:
    rm = None

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, exc=Exception) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def frame(rows: list[tuple]) -> pd.DataFrame:
    """(id, текст, тональность или None, тема) -> кадр файла разметки."""
    return pd.DataFrame({"doc_id": [r[0] for r in rows], "text": [r[1] for r in rows],
                         "label_sentiment": pd.array([r[2] for r in rows], dtype="Int64"),
                         "label_topic": [r[3] for r in rows]})


IRONY_YES = ["Ну конечно, цены снизят)))", "Тарифы снова подняли 🤣", "Ну да, всё для народа",
             "Спасибо родному акимату за дороги", "Әрине, бағалар төмендейді", "Иә, иә, жалақы өседі",
             "Очередная «успешная реформа» ЖКХ", "Браво, министерство!"]
IRONY_NO = ["Цены выросли на 5%", "Курс тенге стабилен", "Спасибо за информацию)", "Зарплату подняли))",
            "Реформа ЖКХ прошла успешно"]


def m1_irony() -> None:
    rows = [(f"W2-{i + 1:04d}", t, 0, '["other"]') for i, t in enumerate(IRONY_YES + IRONY_NO)]
    lab = frame(rows)
    got = rm.irony_ids(lab, before=None)
    want = [r[0] for r in rows[:len(IRONY_YES)]]
    check(got == want, f"ирония: кандидаты = ожидаемым вручную (лишние {sorted(set(got) - set(want))}, "
                       f"пропущены {sorted(set(want) - set(got))})")
    lab = frame([("W2-0717", "Ну конечно)))", 0, '["other"]'), ("W2-0718", "Ну конечно)))", 0, '["other"]'),
                 ("W2-0719", "Ну конечно)))", 0, '["other"]')])
    check(rm.irony_ids(lab) == ["W2-0717"] and rm.IRONY_BOUNDARY == "W2-0718"
          and rm.irony_ids(lab, before=None) == ["W2-0717", "W2-0718", "W2-0719"],
          "граница W2-0718: по умолчанию только раньше неё; без границы — все")


def m2_official() -> None:
    yes = ["Министр финансов заявил, что бюджет исполнен", "По словам акима, тарифы не вырастут",
           "Әкім мәлімдеді: жол салынады", "Вице-министр атап өтті жаңа бағдарламаны",
           "Председатель Нацбанка: «Инфляция замедлится»", "По его мнению, курс устоит",
           "Министр деді: бәрі жақсы"]
    no = ["Подано заявление на субсидию", "Отметка о получении в ЦОН", "Это сказка про тенге",
          "Министерство опубликовало отчёт"]
    rows = [(f"W2-{i + 1:04d}", t, 0, '["other"]') for i, t in enumerate(yes + no)]
    got = rm.official_ids(frame(rows))
    want = [r[0] for r in rows[:len(yes)]]
    check(got == want, f"приписанная речь: = ожидаемым (лишние {sorted(set(got) - set(want))}, "
                       f"пропущены {sorted(set(want) - set(got))})")
    quoted = frame([("W2-0101", "Аким: «тарифы не вырастут»", 0, '["tariffs"]'),
                    ("W2-0102", 'Он сказал "надо подождать"', 0, '["other"]'),
                    ("W2-0103", "Министр заявил о футболе", 0, '["off_topic"]'),
                    ("W2-0104", "Аким: «турнир по футболу»", 0, '["off_topic"]')])
    check(rm.official_ids(quoted) == ["W2-0101", "W2-0102"],
          "список с кавычками (выбор владельца 2026-10-17); только документы с меткой on-topic")


FUEL_ROWS = [
    ("W2-0001", "Льготное дизтопливо для аграриев по цене 230 тенге", 0, '["other"]', True),
    ("W2-0002", "ГСМ подорожали, стоимость выросла", -1, '["other","inflation"]', True),
    ("W2-0003", "Жанармай бағасы өсті", -1, '["other"]', True),
    ("W2-0004", "Бензин по 250 тенге за литр", 0, '["other"]', True),
    ("W2-0005", "Бензин подорожал на 10 тенге", -1, '["fuel"]', False),          # тема fuel
    ("W2-0006", "Качество бензина на заправках плохое", -1, '["other"]', False),   # нет цены
    ("W2-0007", "Цены на хлеб выросли", -1, '["other"]', False),                   # нет топлива
    ("W2-0008", "Дизельное топливо удешевлено для посевной", 0, '["other"]', True),
    ("W2-0009", "Солярка по льготной цене", None, None, False),                     # не размечен
    ("W2-0010", "Центр обслуживания бензин", 0, '["other"]', False),                # «центр» - не цена
]


def m3_fuel() -> None:
    lab = frame([r[:4] for r in FUEL_ROWS])
    want = [r[0] for r in FUEL_ROWS if r[4]]
    got = rm.fuel_ids(lab)
    check(got == want, f"fuel: other И топливо И цена (лишние {sorted(set(got) - set(want))}, "
                       f"пропущены {sorted(set(want) - set(got))})")
    upper = frame([("u1", "ГСМ ПО ЛЬГОТНОЙ ЦЕНЕ", 0, '["other"]'), ("u2", "ЖАНАРМАЙ АРЗАНДАДЫ", 0, '["other"]')])
    check(rm.fuel_ids(upper) == ["u1", "u2"], "верхний регистр и кириллическая граница слова (модуль re)")


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    pio.to_parquet(df, path, index=False)


def run_main(argv: list[str]) -> tuple[int | str, str, str]:
    out, err = io.StringIO(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = rm.main(argv)
    except SystemExit as exc:
        code = f"exit:{exc.code}"
    return code, out.getvalue(), err.getvalue()


def gold_frame() -> pd.DataFrame:
    return frame([("4130947f-aaaa-4bbb-8ccc-000000000001", "ГСМ для аграриев по льготной цене", 0, '["other"]'),
                  ("d6835092-aaaa-4bbb-8ccc-000000000002", "Стоимость дизтоплива снизят", 0, '["other"]'),
                  ("99999999-aaaa-4bbb-8ccc-000000000003", "Футбол", 0, '["off_topic"]')])


def m4_guard() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        incomplete = frame([r[:4] for r in FUEL_ROWS])                     # W2-0009 не размечен
        complete = frame([r[:4] for r in FUEL_ROWS if r[2] is not None and r[3] is not None])
        write_parquet(incomplete, tmp / "inc.parquet")
        write_parquet(complete, tmp / "full.parquet")
        write_parquet(gold_frame(), tmp / "gold.parquet")
        refused = [run_main([c, "--labelling", str(tmp / "inc.parquet"), "--gold", str(tmp / "gold.parquet")])
                   for c in ("irony", "official", "fuel")]
        check(all(str(r[0]).startswith("exit:") and "4130947f" not in r[1] for r in refused),
              "неполная волна 2: каждая команда отказывает, золото не печатается")
        code, out, err = run_main(["fuel", "--labelling", str(tmp / "full.parquet"), "--gold", str(tmp / "gold.parquet")])
        lines = out.split()
        check(code == 0 and lines == ["W2-0001", "W2-0002", "W2-0003", "W2-0004", "W2-0008",
                                      "4130947f-aaaa-4bbb-8ccc-000000000001", "d6835092-aaaa-4bbb-8ccc-000000000002"],
              f"полная волна 2: в stdout только id (волна 2, затем золото): {lines}")
        check("найдено 2 из 3" in err and "# fuel: 7" in err, f"stderr: известные кандидаты v1.1 и счётчик: {err.strip()}")
        write_parquet(frame([("W2-0001", "Министр заявил: всё стабильно", 0, '["other"]')]), tmp / "w2off.parquet")
        write_parquet(frame([("gold-uuid-0001", "По словам акима, тарифы не вырастут", 0, '["tariffs"]'),
                             ("gold-uuid-0002", "Футбол", 0, '["off_topic"]')]), tmp / "goldoff.parquet")
        code, out, err = run_main(["official", "--labelling", str(tmp / "w2off.parquet"), "--gold",
                                   str(tmp / "goldoff.parquet")])
        check(code == 0 and out.split() == ["W2-0001", "gold-uuid-0001"] and "# official: 2" in err,
              f"official: волна 2, затем золото (перепроверка золота тем же списком): {out.split()}")
        out_csv = tmp / "ids.csv"
        run_main(["official", "--labelling", str(tmp / "full.parquet"), "--gold", str(tmp / "gold.parquet"),
                  "--out", str(out_csv)])
        check(out_csv.read_text(encoding="utf-8").splitlines()[0] == "id", "--out: CSV с колонкой id")
        again = run_main(["official", "--labelling", str(tmp / "full.parquet"), "--gold", str(tmp / "gold.parquet"),
                          "--out", str(out_csv)])
        check(str(again[0]).startswith("exit:"), "--out: существующий файл не перезаписывается")


def d1_degenerate() -> None:
    empty = frame([])
    check(rm.irony_ids(empty) == [] and rm.official_ids(empty) == [] and rm.fuel_ids(empty) == [],
          "пустой кадр → пустые списки")
    nan = pd.DataFrame({"doc_id": ["W2-0001", "W2-0002"], "text": [None, np.nan],
                        "label_sentiment": pd.array([0, 0], dtype="Int64"), "label_topic": [None, np.nan]})
    check(rm.irony_ids(nan) == [] and rm.official_ids(nan) == [] and rm.fuel_ids(nan) == [],
          "NaN в тексте и теме → не кандидат, без ошибки")
    check(raises(lambda: rm.require_complete(empty), SystemExit), "пустой файл разметки → отказ (волна не закончена)")


def n1_negative() -> None:
    guard = rm.require_complete
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        write_parquet(frame([r[:4] for r in FUEL_ROWS]), tmp / "inc.parquet")
        write_parquet(gold_frame(), tmp / "gold.parquet")
        try:
            rm.require_complete = lambda labelling: None
            code, out, _ = run_main(["fuel", "--labelling", str(tmp / "inc.parquet"), "--gold", str(tmp / "gold.parquet")])
        finally:
            rm.require_complete = guard
    check(code == 0 and "4130947f-aaaa-4bbb-8ccc-000000000001" in out,
          "отр. контроль: без require_complete золото печатается при неполной волне 2 (M4 ловит)")
    matches = rm.wl.matches
    try:
        rm.wl.matches = lambda texts, pattern: pd.Series(texts, dtype="string[pyarrow]").str.contains(
            pattern.pattern, case=False, regex=True).fillna(False).to_numpy(dtype=bool)
        got = rm.fuel_ids(frame([("u1", "ГСМ ПО ЛЬГОТНОЙ ЦЕНЕ", 0, '["other"]')]))
    finally:
        rm.wl.matches = matches
    check(got == [], "отр. контроль: pandas .str.contains (RE2) не находит «ГСМ» с \\b — M3 это ловит")


def main() -> None:
    FAILURES.clear()
    print("=" * 78)
    print("wave2_recheck_markers: ирония, приписанная речь, fuel")
    print("=" * 78)
    check(rm is not None, "scripts/wave2_recheck_markers.py импортируется")
    if rm is None:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    for title, fn in (("M1 ирония", m1_irony), ("M2 приписанная речь", m2_official), ("M3 fuel", m3_fuel),
                      ("M4 отказ до конца волны 2", m4_guard), ("D1 вырожденный ввод", d1_degenerate),
                      ("N1 отрицательный контроль", n1_negative)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_wave2_recheck_markers() -> None:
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
