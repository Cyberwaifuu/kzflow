# -*- coding: utf-8 -*-
from __future__ import annotations

import contextlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import types
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import pandas as pd  # noqa: E402
import parquet_io as pio  # noqa: E402

ENV = "SP_FULL_RUN"
OUT_DIR: Path | None = None
FAILURES: list[str] = []

# Образец вывода и ожидаемые числа - литералы теста (правило 1).
# Шығыс үлгісі және күтілетін сандар - тесттің өз литералдары.
SAMPLE_OUTPUT = textwrap.dedent("""\
    [P1] группа
      [PASS] первая
      [PASS] вторая
      [FAIL] третья
      [NOT RUN] tests/test_x.py P2: needs data/x.parquet (not in git); rebuild: make x
      [NOT RUN] tests/test_x.py N1: needs data/x.parquet (not in git); rebuild: make x
    метка в тексте [PASS] не в начале строки не считается
      [NOT RUN] tests/test_y.py U1: needs data/y.parquet (not in git); rebuild: make y
    [PASSED] не метка
""")
SAMPLE_COUNTS = {"PASS": 2, "FAIL": 1, "NOT RUN": 3}
SAMPLE_LINE = "PASS 2, FAIL 1, NOT RUN 3"


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    """Текст исключения или None. / Ерекшелік мәтіні немесе None."""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    """Каталог случая - всегда пустой. / Жағдай каталогы әрқашан бос."""
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _ud():
    import _untracked_data as ud
    return ud


def run_requires(ud, name: str, env: str | None) -> tuple[bool | str, str, list[str]]:
    """(результат requires или текст исключения, напечатанное, провалы check)."""
    fails: list[str] = []

    def local_check(condition: bool, label: str) -> None:
        if not condition:
            fails.append(label)

    patch_env = {ENV: env} if env is not None else {}
    buf = io.StringIO()
    with mock.patch.dict(os.environ, patch_env, clear=False):
        if env is None:
            os.environ.pop(ENV, None)
        with contextlib.redirect_stdout(buf):
            try:
                result: bool | str = ud.requires(name, "tests/test_fake.py", "G1 G2", local_check)
            except Exception as exc:  # noqa: BLE001
                result = f"{type(exc).__name__}: {exc}"
    return result, buf.getvalue(), fails


def m1_mode() -> None:
    print("\n[M1] Режим — только SP_FULL_RUN")
    ud = _ud()
    for value, expected in ((None, False), ("", False), ("1", True)):
        with mock.patch.dict(os.environ, {} if value is None else {ENV: value}):
            if value is None:
                os.environ.pop(ENV, None)
            got = raises(ud.full_run) or ud.full_run()
        check(got is expected, f"{ENV}={value!r} → полный прогон {expected}")
    for value in ("0", "true", "yes", " 1", "1 ", "01"):
        with mock.patch.dict(os.environ, {ENV: value}):
            err = raises(ud.full_run)
        check(err is not None and ENV in err, f"{ENV}={value!r} → ошибка ({err})")


def m2_requires() -> None:
    print("\n[M2] requires: NOT RUN / FAIL / запуск")
    ud = _ud()
    d = case_dir("m2")
    missing = ud.Requirement("data/absent.parquet", lambda: False, "make absent")
    present_file = d / "present.parquet"
    present_file.write_bytes(b"x")
    present = ud.Requirement("data/present.parquet", present_file.is_file, "make present")
    with mock.patch.dict(ud.UNTRACKED, {"fake_missing": missing, "fake_present": present}):
        for env in (None, ""):
            result, out, fails = run_requires(ud, "fake_missing", env)
            line = ("  [NOT RUN] tests/test_fake.py G1 G2: needs data/absent.parquet (not in git); "
                    "rebuild: make absent\n")
            check(result is False and out == line and not fails,
                  f"нет данных, {ENV}={env!r} → [NOT RUN], группа не запускается, FAIL нет "
                  f"(вывод {out!r}, провалы {fails})")
        result, out, fails = run_requires(ud, "fake_missing", "1")
        check(result is False and out == "" and len(fails) == 1
              and "data/absent.parquet" in fails[0] and "make absent" in fails[0]
              and "tests/test_fake.py G1 G2" in fails[0],
              f"нет данных, {ENV}=1 → FAIL с путём и командой ({fails})")
        for env in (None, "1"):
            result, out, fails = run_requires(ud, "fake_present", env)
            check(result is True and out == "" and not fails,
                  f"данные есть, {ENV}={env!r} → группа запускается, вывода нет")
        result, out, fails = run_requires(ud, "fake_present", "true")
        check(isinstance(result, str) and ENV in result, f"данные есть, {ENV}='true' → ошибка ({result})")
    check("v5" in ud.UNTRACKED and ud.UNTRACKED["v5"].where == "data/filtered/all_documents_v5.parquet"
          and "filter_and_annotate.py --output data/filtered/all_documents_v5.parquet" in ud.UNTRACKED["v5"].rebuild,
          "реестр: v5 → путь и команда пересборки")
    rebuild_doc = PROJECT_ROOT / "docs" / "REBUILD.md"
    text = rebuild_doc.read_text(encoding="utf-8") if rebuild_doc.is_file() else ""
    missing = [k for k, r in ud.UNTRACKED.items() if r.rebuild not in text or r.where not in text]
    check(bool(text) and not missing, f"реестр: путь и команда каждой записи дословно в docs/REBUILD.md (нет: {missing})")


def m3_read() -> None:
    print("\n[M3] read_untracked_parquet: только явные колонки")
    ud = _ud()
    d = case_dir("m3")
    path = d / "t.parquet"
    pio.to_parquet(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [0.1, 0.2, 0.3]}), path)
    req = ud.Requirement(str(path), path.is_file, "make t")
    # where - абсолютный путь: от корня проекта он разрешается в себя же.
    with mock.patch.dict(ud.UNTRACKED, {"fake_t": req}):
        for cols in (None, [], ()):
            check(raises(ud.read_untracked_parquet, "fake_t", cols) is not None,
                  f"columns={cols!r} → отказ")
        got = ud.read_untracked_parquet("fake_t", ["b", "a"])
        check(list(got.columns) == ["b", "a"] and len(got) == 3, f"только названные колонки: {list(got.columns)}")
        got = ud.read_untracked_parquet("fake_t", ["a"], filters=[("a", ">", 1)])
        check(got["a"].tolist() == [2, 3], f"фильтр передан: {got['a'].tolist()}")


def tally_defects(fn) -> list[str]:
    """Расхождения подсчёта с литералом теста. / Санаудың литералдан айырмасы."""
    got = fn(SAMPLE_OUTPUT)
    return [] if got == SAMPLE_COUNTS else [f"{got} ≠ {SAMPLE_COUNTS}"]


def m4_tally() -> None:
    print("\n[M4] tally: PASS, FAIL и NOT RUN — отдельно")
    ud = _ud()
    bad = tally_defects(ud.tally)
    check(not bad, f"образец → {SAMPLE_COUNTS} {bad}")
    check(ud.summary_line(ud.tally(SAMPLE_OUTPUT)) == SAMPLE_LINE, f"строка сводки = {SAMPLE_LINE!r}")
    check(ud.not_run_lines(SAMPLE_OUTPUT) == [
        "[NOT RUN] tests/test_x.py P2: needs data/x.parquet (not in git); rebuild: make x",
        "[NOT RUN] tests/test_x.py N1: needs data/x.parquet (not in git); rebuild: make x",
        "[NOT RUN] tests/test_y.py U1: needs data/y.parquet (not in git); rebuild: make y"],
        "строки [NOT RUN] извлекаются по порядку")

    def merged(text: str) -> dict[str, int]:
        c = ud.tally(text)
        return {**c, "PASS": c["PASS"] + c["NOT RUN"]}

    check(bool(tally_defects(merged)), "отрицательный контроль: NOT RUN, прибавленный к PASS, ловится")


FAKE_PASS = textwrap.dedent("""\
    print("[A] группа")
    print("  [PASS] a1")
    print("  [PASS] a2")
    print("  [NOT RUN] tests/test_a.py A2: needs data/v.parquet (not in git); rebuild: make v")
""")
FAKE_FAIL = textwrap.dedent("""\
    import sys
    print("  [PASS] b1")
    print("  [FAIL] b2")
    sys.exit(1)
""")


def m5_runner() -> None:
    print("\n[M5] Раннер режима скрипта")
    import _run_script_mode as runner
    d = case_dir("m5")
    (d / "tests").mkdir()
    (d / "tests" / "test_a.py").write_text(FAKE_PASS, encoding="utf-8")
    (d / "tests" / "test_b.py").write_text(FAKE_FAIL, encoding="utf-8")
    (d / "tests" / "_helper.py").write_text("print('  [PASS] не тест')\n", encoding="utf-8")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = runner.main([str(d / "tests")])
    out = buf.getvalue()
    check(code == 1, f"код возврата 1 (FAIL в test_b): {code}")
    check("test_a.py: PASS 2, FAIL 0, NOT RUN 1 (exit 0)" in out, "сводка test_a: PASS 2, FAIL 0, NOT RUN 1")
    check("test_b.py: PASS 1, FAIL 1, NOT RUN 0 (exit 1)" in out, "сводка test_b: PASS 1, FAIL 1, NOT RUN 0")
    check("ИТОГ (2 файла): PASS 3, FAIL 1, NOT RUN 1; файлов с ошибкой 1" in out,
          "итог: PASS 3, FAIL 1, NOT RUN 1 — NOT RUN не в PASS, _helper.py не запущен")
    check("[NOT RUN] tests/test_a.py A2" in out, "строка [NOT RUN] повторена в итоге")
    (d / "tests" / "test_b.py").unlink()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = runner.main([str(d / "tests")])
    check(code == 0 and "ИТОГ (1 файл): PASS 2, FAIL 0, NOT RUN 1; файлов с ошибкой 0" in buf.getvalue(),
          f"без FAIL → код 0, NOT RUN не делает прогон красным ({code})")


FAKE_PYTEST = textwrap.dedent("""\
    import pytest

    @pytest.fixture
    def noisy():
        print("  [PASS] из фикстуры")
        yield
        print("  [PASS] из teardown")

    def test_one(noisy):
        print("  [PASS] p1")
        print("  [NOT RUN] tests/test_fake.py Q1: needs data/q.parquet (not in git); rebuild: make q")

    def test_two():
        print("  [PASS] p2")
        print("  [FAIL] f1")
""")


def _pytest_project(d: Path, conftest_text: str) -> Path:
    root = d / "proj"
    (root / "tests").mkdir(parents=True)
    for name in ("_live_labelling.py", "_untracked_data.py"):
        shutil.copy2(TESTS_DIR / name, root / "tests" / name)
    (root / "tests" / "conftest.py").write_text(conftest_text, encoding="utf-8")
    (root / "tests" / "test_fake.py").write_text(FAKE_PYTEST, encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    for sub in ("logs", "scripts", "data"):
        (root / sub).mkdir()
    return root


def _run_pytest(root: Path, *extra: str) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop(ENV, None)
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", *extra],
                          cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=300)
    return proc.stdout + proc.stderr


def m6_pytest_summary() -> None:
    print("\n[M6] Итог pytest: строка сводки и [NOT RUN]")
    d = case_dir("m6")
    conftest = (TESTS_DIR / "conftest.py").read_text(encoding="utf-8")
    root = _pytest_project(d, conftest)
    out = _run_pytest(root)
    # 4 PASS: фикстура, p1, teardown, p2 - каждый один раз; FAIL - строка f1.
    check("PASS 4, FAIL 1, NOT RUN 1" in out, "pytest: PASS 4, FAIL 1, NOT RUN 1 (фикстура и teardown — по разу)")
    check("[NOT RUN] tests/test_fake.py Q1: needs data/q.parquet (not in git); rebuild: make q" in out,
          "pytest: строка [NOT RUN] в итоге")
    out_s = _run_pytest(root, "-s")
    check("не посчитано" in out_s and "PASS 4, FAIL 1, NOT RUN 1" not in out_s,
          "pytest -s: явное «не посчитано», чисел нет")
    marker = 'report.when == "teardown"'
    check(marker in conftest, f"conftest берёт вывод из отчёта teardown ({marker})")
    if marker in conftest:
        broken = _pytest_project(case_dir("m6_broken"), conftest.replace(marker, "True"))
        out_b = _run_pytest(broken)
        check("PASS 4, FAIL 1, NOT RUN 1" not in out_b,
              "отрицательный контроль: сумма отчётов всех фаз (двойной счёт) ловится")


FAKE_HANG = """\
import sys, time
print("  [PASS] проверка до зависания", flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 6)
"""
FAKE_PIPE_HOLDER = """\
import subprocess, sys
print("  [PASS] вывод до выхода", flush=True)
subprocess.Popen([sys.executable, "-c", "import time; time.sleep(8)"])
"""


def m7_timeout() -> None:
    print("\n[M7] Раннер: таймаут на файл, зависание падает громко")
    import _run_script_mode as runner
    d = case_dir("m7")
    (d / "tests").mkdir()
    hang = d / "tests" / "test_hang.py"
    hang.write_text(FAKE_HANG, encoding="utf-8")
    t0 = time.monotonic()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code, out = runner.run_file(hang, timeout_s=1)
    took = time.monotonic() - t0
    check(code != 0 and took < 5, f"зависший файл снят по таймауту: код {code}, {took:.1f} с < 5 (спит 6 с)")
    check("[PASS] проверка до зависания" in out, "вывод до зависания сохранён")
    check("[FAIL] test_hang.py: не завершился за 1 с" in out, "строка [FAIL] с именем файла и таймаутом")
    with mock.patch.dict(os.environ, {"SP_TEST_TIMEOUT_S": "1"}):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            main_code = runner.main([str(d / "tests")])
    summary = buf.getvalue()
    check(main_code == 1 and "ИТОГ (1 файл): PASS 1, FAIL 1, NOT RUN 0; файлов с ошибкой 1" in summary,
          "итог: таймаут = FAIL, код возврата 1, таймаут из SP_TEST_TIMEOUT_S")
    hang.unlink()
    (d / "tests" / "test_ok.py").write_text(FAKE_PASS, encoding="utf-8")
    with contextlib.redirect_stdout(io.StringIO()):
        code, out = runner.run_file(d / "tests" / "test_ok.py", timeout_s=60)
    check(code == 0 and "[FAIL]" not in out and out.count("[PASS]") == 2, "нормальный файл с таймаутом: как без него")
    holder = d / "test_holder.py"
    holder.write_text(FAKE_PIPE_HOLDER, encoding="utf-8")
    t0 = time.monotonic()
    with contextlib.redirect_stdout(io.StringIO()):
        code, out = runner.run_file(holder, timeout_s=60)
    took = time.monotonic() - t0
    check(code == 0 and "[PASS] вывод до выхода" in out and took < 7,
          f"внук держит pipe после выхода файла: раннер не ждёт его ({took:.1f} с < 7)")
    for bad in ("0", "-1", "abc"):
        with mock.patch.dict(os.environ, {"SP_TEST_TIMEOUT_S": bad}):
            check(raises(runner.timeout_from_env) is not None, f"SP_TEST_TIMEOUT_S={bad!r} → отказ")
    with mock.patch.dict(os.environ):
        os.environ.pop("SP_TEST_TIMEOUT_S", None)
        check(runner.timeout_from_env() == 900, "без переменной — 900 с (литерал)")
    src = Path(runner.__file__).read_text(encoding="utf-8")
    check("proc.kill()" in src, "раннер снимает процесс (proc.kill)")
    broken = types.ModuleType("runner_broken")
    broken.__dict__["__file__"] = runner.__file__
    exec(compile(src.replace("proc.kill()", "pass"), "runner_broken", "exec"), broken.__dict__)
    hang.write_text(FAKE_HANG, encoding="utf-8")
    t0 = time.monotonic()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        broken.run_file(hang, timeout_s=1)
    check(time.monotonic() - t0 >= 5, "отрицательный контроль: без proc.kill раннер ждёт до конца сна — условие < 5 с ловит")


def d1_degenerate() -> None:
    print("\n[D1] Вырожденный ввод")
    ud = _ud()
    check(ud.tally("") == {"PASS": 0, "FAIL": 0, "NOT RUN": 0}, "пустой вывод → нули")
    check(ud.summary_line(ud.tally("")) == "PASS 0, FAIL 0, NOT RUN 0", "строка сводки нулей")
    check(ud.not_run_lines("") == [], "пустой вывод → нет строк [NOT RUN]")
    err = run_requires(ud, "no_such_data", None)[0]
    check(isinstance(err, str) and "no_such_data" in err, f"неизвестное имя данных → ошибка ({err})")
    import _run_script_mode as runner
    d = case_dir("d1")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = runner.main([str(d)])
    check(code == 1 and "нет файлов test_*.py" in buf.getvalue(), f"пустой каталог тестов → код 1 ({code})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = (Path(out_dir) if out_dir is not None
                   else Path(tempfile.mkdtemp(prefix="untracked_data_")))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Данные не из git: [NOT RUN] / FAIL и сводка PASS, FAIL, NOT RUN")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _ud()
            import _run_script_mode  # noqa: F401
        except ImportError as exc:
            check(False, f"модули маркера импортируются ({exc})")
        else:
            m1_mode()
            m2_requires()
            m3_read()
            m4_tally()
            m5_runner()
            m6_pytest_summary()
            m7_timeout()
            d1_degenerate()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_untracked_data(tmp_path: Path) -> None:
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
