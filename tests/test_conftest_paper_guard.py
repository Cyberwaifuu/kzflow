from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
ENV = "SP_FULL_RUN"
FAILURES: list[str] = []
OUT_DIR: Path | None = None

WRITER = textwrap.dedent('''
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq

    ROOT = Path(__file__).resolve().parent.parent

    def test_writes_data():
        (ROOT / "data" / "leak.txt").write_text("x", encoding="utf-8")

    def test_writes_paper():
        (ROOT / "paper" / "leak.txt").write_text("x", encoding="utf-8")

    def test_writes_paper_parquet():
        pq.write_table(pa.table({"a": [1]}), str(ROOT / "paper" / "leak.parquet"))

    def test_writes_tmp(tmp_path):
        (tmp_path / "ok.txt").write_text("x", encoding="utf-8")
''')


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def project(d: Path, conftest_text: str) -> Path:
    root = d / "proj"
    (root / "tests").mkdir(parents=True)
    for name in ("_live_labelling.py", "_untracked_data.py"):
        shutil.copy2(TESTS_DIR / name, root / "tests" / name)
    (root / "tests" / "conftest.py").write_text(conftest_text, encoding="utf-8")
    (root / "tests" / "test_writer.py").write_text(WRITER, encoding="utf-8")
    (root / "pytest.ini").write_text("[pytest]\ntestpaths = tests\n", encoding="utf-8")
    for sub in ("logs", "scripts", "data", "paper"):
        (root / sub).mkdir()
    return root


def run_pytest(root: Path) -> str:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    env.pop(ENV, None)
    proc = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-rA"],
                          cwd=root, capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=env, timeout=300)
    return proc.stdout + proc.stderr


def failed(out: str, test: str) -> bool:
    """Строка итога -rA «FAILED tests/test_writer.py::<test> - ...» именно для этого теста."""
    for line in out.splitlines():
        if line.startswith(("FAILED", "ERROR")):
            ident = line.split()[1] if len(line.split()) > 1 else ""
            if ident.endswith(f"::{test}"):
                return True
    return False


def run_cases() -> None:
    conftest = (TESTS_DIR / "conftest.py").read_text(encoding="utf-8")
    print("\nP. Настоящий conftest")
    out = run_pytest(project(OUT_DIR / "real", conftest))
    check(failed(out, "test_writes_data") and "data/leak.txt" in out, "P1 запись в data/ ловится (контроль)")
    check(failed(out, "test_writes_paper") and "paper/leak.txt" in out, "P2 запись в paper/ через open ловится")
    check(failed(out, "test_writes_paper_parquet") and "paper/leak.parquet" in out,
          "P3 запись parquet в paper/ мимо хука ловится сравнением дерева")
    check(not failed(out, "test_writes_tmp"), "P4 запись во временный каталог теста не ловится")

    print("\nP5. Отрицательный контроль: без paper в GUARDED_ROOTS")
    marker = ', "paper")'
    if marker not in conftest:
        check(False, f"P5 в conftest есть {marker!r} (paper в GUARDED_ROOTS)")
        return
    out_b = run_pytest(project(OUT_DIR / "blind", conftest.replace(marker, ")")))
    check(not failed(out_b, "test_writes_paper") and not failed(out_b, "test_writes_paper_parquet")
          and failed(out_b, "test_writes_data"),
          "P5 без paper запись в paper/ проходит незамеченной, data/ по-прежнему ловится")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev = OUT_DIR
    FAILURES.clear()
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="conftest_paper_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Страж pytest следит за paper/")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            run_cases()
        except Exception as exc:  # noqa: BLE001
            check(False, f"прогон упал: {type(exc).__name__}: {exc}")
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev


def test_conftest_paper_guard(tmp_path: Path) -> None:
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
