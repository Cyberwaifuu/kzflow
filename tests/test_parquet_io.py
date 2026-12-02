# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
for _p in (str(PROJECT_ROOT / "scripts"), str(PROJECT_ROOT / "scripts" / "dev"), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

import _untracked_data as ud  # noqa: E402

FAILURES: list[str] = []
OUT_DIR: Path | None = None
OWNER = "tests/test_parquet_io.py"

# Исключения стража (записаны: docs/WAVE2_DECISIONS_2026-10-05.md, «Parquet through one helper...»).
HELPER = "scripts/parquet_io.py"
ONE_OFF = "scripts/dev/parquet_fingerprint.py"
EXEMPT_FILES: dict[str, str] = {
    HELPER: "сам помощник",
    ONE_OFF: "разовое простое чтение для отпечатка, вне набора тестов",
}
EXEMPT_DIRS: tuple[str, ...] = ("paper/",)  # принадлежит сессии статьи; .py там сейчас нет
PLAIN_ATTRS = frozenset({"read_parquet", "read_table", "ParquetFile", "read_metadata", "read_schema", "read_pandas",
                         "ParquetDataset", "write_table", "ParquetWriter", "to_parquet", "write_to_dataset"})
HELPER_ALIAS = "pio"
PQ_MODULE, DS_MODULE = "pyarrow." + "parquet", "pyarrow." + "dataset"
STRING_RE = re.compile(r"\b(pd\.read_parquet|pq\.[A-Za-z_]+\(|(?<!pio)\.to_parquet\(|pyarrow\.parquet|pyarrow\.dataset)")
FINGERPRINTS = PROJECT_ROOT / "data" / "parquet_fingerprints.json"


def check(condition: bool, label: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - проверяется текст
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _pio():
    import parquet_io
    return parquet_io


def h1_read() -> None:
    print("\n[H1] Чтение: путь, байты, columns, filters")
    pio = _pio()
    d = case_dir("h1")
    frame = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    path = d / "a.parquet"
    pio.to_parquet(frame, path)
    for label, src in (("Path", path), ("str", str(path)), ("байты", path.read_bytes())):
        got = pio.read_parquet(src)
        check(got["a"].tolist() == [1, 2, 3] and got["b"].tolist() == ["x", "y", "z"], f"read_parquet({label})")
        check(pio.read_table(src).column("a").to_pylist() == [1, 2, 3], f"read_table({label})")
    check(pio.read_parquet(path, columns=["b"]).columns.tolist() == ["b"], "columns")
    check(pio.read_parquet(path, filters=[("a", ">", 1)])["a"].tolist() == [2, 3], "filters в read_parquet")
    check(pio.read_table(path, columns=["a"], filters=[("a", "==", 3)]).column("a").to_pylist() == [3],
          "filters в read_table")
    check(pio.parquet_file(path).metadata.num_rows == 3, "parquet_file: число строк")
    check(pio.read_schema(path).names[:2] == ["a", "b"], "read_schema")
    check(pio.read_metadata(path).num_rows == 3, "read_metadata")
    with open(path, "rb") as fh:
        for name in ("read_parquet", "read_table", "parquet_file", "read_schema", "read_metadata"):
            check("TypeError" in str(raises(getattr(pio, name), fh)), f"{name}(файловый объект Python) → отказ")


PROBE = textwrap.dedent("""\
    import os, sys
    sys.path.insert(0, sys.argv[1])
    import pandas as pd
    import pyarrow as pa
    import parquet_io as pio
    d = sys.argv[2]
    frame = pd.DataFrame({"a": [1, 2]})
    opens = []
    def hook(event, args):
        if event == "open" and isinstance(args[0], str) and args[0].endswith(".parquet"):
            opens.append(args[1])
    sys.addaudithook(hook)
    # Запись объявляет себя хуку режимом wb; настоящий open Python дал бы режим "w" из pandas.
    pio.to_parquet(frame, d + "/w.parquet")
    pio.write_table(pa.table({"a": [1]}), d + "/t.parquet")
    written = list(opens)
    opens.clear()
    pio.read_parquet(d + "/w.parquet")
    pio.read_table(d + "/w.parquet")
    pio.parquet_file(d + "/w.parquet").read()
    pio.read_schema(d + "/w.parquet")
    pio.read_metadata(d + "/w.parquet")
    print(written, opens)
""")


def h2_no_python_file() -> None:
    print("\n[H2] Файловый объект Python не передаётся (open в отдельном процессе)")
    d = case_dir("h2")
    probe = d / "probe.py"
    probe.write_text(PROBE, encoding="utf-8")
    run = subprocess.run([sys.executable, str(probe), str(PROJECT_ROOT / "scripts"), str(d)], capture_output=True,
                         text=True, encoding="utf-8", timeout=120)
    check(run.returncode == 0 and run.stdout.strip() == "['wb', 'wb'] []",
          f"чтение — ни одного open, запись — только объявление wb: {run.stdout.strip()!r} {run.stderr[-200:]}")


def h3_write() -> None:
    print("\n[H3] Запись: байты, схема, хук аудита")
    pio = _pio()
    d = case_dir("h3")
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", None], "c": [0.5, float("nan")]})
    p1, p2 = d / "p1.parquet", d / "p2.parquet"
    pio.to_parquet(frame, p1)
    pio.write_table(pa.Table.from_pandas(frame), p2)
    check(p1.read_bytes() == p2.read_bytes(), "to_parquet и write_table: одинаковые байты")
    fields = [(f.name, str(f.type)) for f in pio.read_schema(p1)]
    check(fields == [("a", "int64"), ("b", "large_string"), ("c", "double")], f"схема Arrow неизменна (литерал): {fields}")
    check(pio.read_parquet(p1).equals(pio.read_table(p1).to_pandas()), "чтение записанного: read_parquet = read_table")
    p3 = d / "p3.parquet"
    pio.to_parquet(frame, p3, index=False)
    check("__index_level_0__" not in pio.read_schema(p3).names, "index=False передаётся")
    pio.write_table(pa.table({"a": [1]}), d / "p4.parquet", compression="zstd")
    check(pio.read_metadata(d / "p4.parquet").row_group(0).column(0).compression == "ZSTD", "compression передаётся")


def h4_degenerate() -> None:
    print("\n[H4] Вырожденный ввод")
    pio = _pio()
    d = case_dir("h4")
    missing = d / "нет.parquet"
    for name in ("read_parquet", "read_table", "parquet_file", "read_schema", "read_metadata"):
        check("FileNotFoundError" in str(raises(getattr(pio, name), missing)), f"{name}: нет файла → FileNotFoundError")
        check("TypeError" in str(raises(getattr(pio, name), None)), f"{name}(None) → TypeError")
    check(raises(pio.read_parquet, b"") is not None, "пустые байты → ошибка")
    check("TypeError" in str(raises(pio.to_parquet, pd.DataFrame({"a": [1]}), None)), "to_parquet(None) → TypeError")
    check("TypeError" in str(raises(pio.write_table, pa.table({"a": [1]}), None)), "write_table(None) → TypeError")
    empty = d / "e.parquet"
    pio.to_parquet(pd.DataFrame({"a": pd.Series([], dtype="int64")}), empty)
    check(len(pio.read_parquet(empty)) == 0 and pio.read_metadata(empty).num_rows == 0, "пустая таблица")
    one = d / "o.parquet"
    pio.to_parquet(pd.DataFrame({"a": [7]}), one)
    check(pio.read_parquet(one)["a"].tolist() == [7], "одна строка")


def python_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(PROJECT_ROOT), "-c", "core.quotepath=off", "ls-files", "--cached", "--others",
                          "--exclude-standard", "-z", "*.py"], capture_output=True, text=True, encoding="utf-8",
                         check=True).stdout
    return sorted(p for p in out.split("\0") if p and (PROJECT_ROOT / p).is_file())


def direct_calls(source: str) -> list[str]:
    """Прямые обращения к parquet вне помощника: атрибуты, импорты имён и модулей, getattr, строки кода."""
    found: list[str] = []
    tree = ast.parse(source)
    docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                  if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body
                  and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in PLAIN_ATTRS:
            base = node.value
            via_helper = (isinstance(base, ast.Name) and base.id == HELPER_ALIAS
                          or isinstance(base, ast.Attribute) and base.attr == HELPER_ALIAS)
            if not via_helper:
                found.append(f"строка {node.lineno}: .{node.attr}")
        elif isinstance(node, ast.ImportFrom) and node.module in (PQ_MODULE, DS_MODULE):
            found.append(f"строка {node.lineno}: from {node.module} import")
        elif isinstance(node, ast.ImportFrom) and node.module == "pyarrow":
            if any(a.name in ("parquet", "dataset") for a in node.names):
                found.append(f"строка {node.lineno}: from pyarrow import parquet/dataset")
        elif isinstance(node, ast.ImportFrom) and node.module == "pandas":
            if any(a.name == "read_parquet" for a in node.names):
                found.append(f"строка {node.lineno}: from pandas import read_parquet")
        elif isinstance(node, ast.Import):
            hit = [a.name for a in node.names if a.name in (PQ_MODULE, DS_MODULE)]
            if hit:
                found.append(f"строка {node.lineno}: import {hit[0]}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr":
            if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) and node.args[1].value in PLAIN_ATTRS:
                found.append(f"строка {node.lineno}: getattr {node.args[1].value}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            hit = STRING_RE.search(node.value)
            if hit:
                found.append(f"строка {node.lineno}: в строке {hit.group(1)}")
    return found


def exempt(path: str) -> bool:
    return path in EXEMPT_FILES or path.startswith(EXEMPT_DIRS)


def g1_guard() -> None:
    print("\n[G1] Страж: прямых вызовов нет ни в одном .py репозитория")
    files = python_files()
    check(len(files) >= 134 and "scripts/relevance_v0.py" in files and "tests/conftest.py" in files,
          f"обход видит весь репозиторий: {len(files)} файлов")
    defects = []
    for rel in files:
        if not exempt(rel):
            defects += [f"{rel} {d}" for d in direct_calls((PROJECT_ROOT / rel).read_text(encoding="utf-8"))]
    check(not defects, f"прямых вызовов вне исключений: {len(defects)} {defects[:6]}")
    for rel in EXEMPT_FILES:
        check(rel in files, f"исключение существует: {rel}")
    check(not [p for p in files if p.startswith("paper/")], "в paper/ сейчас нет .py: исключение каталога ничего не прячет")


def g2_controls() -> None:
    print("\n[G2] Отрицательные контроли стража")
    pd_, pq_, mod, data, to = "pd.", "pq.", "pyarrow." + "parquet", "pyarrow." + "dataset", ".to_"
    cases = {"чтение pandas": f"import pandas as pd\n{pd_}read_parquet('x')\n",
             "read_table": f"import {mod} as pq\n{pq_}read_table('x')\n",
             "ParquetFile": f"import {mod} as pq\n{pq_}ParquetFile('x')\n",
             "read_metadata": f"import {mod} as pq\n{pq_}read_metadata('x')\n",
             "read_schema": f"import {mod} as pq\n{pq_}read_schema('x')\n",
             "write_table": f"import {mod} as pq\n{pq_}write_table(t, 'x')\n",
             "ParquetWriter": f"import {mod} as pq\n{pq_}ParquetWriter('x', s)\n",
             "запись pandas": f"df{to}parquet('x')\n",
             "другой псевдоним": f"import {mod} as parq\nparq.read_table('x')\n",
             "from-импорт": f"from {mod} import read_table\n",
             "from pyarrow import parquet": "from pyarrow import parquet\n",
             "импорт dataset": f"import {data} as ds\n",
             "импорт parquet": f"import {mod} as anything\n",
             "from-импорт dataset": f"from {data} import dataset\n",
             "from pandas": "from pandas import read_parquet\n",
             "getattr": "getattr(pq, 'read_table')('x')\n",
             "в строке подпроцесса": f"run(['python', '-c', 'import pandas as pd; {pd_}read_parquet(p)'])\n"}
    for name, src in cases.items():
        check(bool(direct_calls(src)), f"пойман: {name}")
    check(not direct_calls("import parquet_io as pio\npio.read_parquet('x')\npio.to_parquet(df, 'x')\n"),
          "вызов через помощник не считается")
    check(not direct_calls(f'"""Упоминание {pd_}read_parquet в докстринге."""\n'), "докстринг не считается")


def f1_fingerprints() -> None:
    print("\n[F1] Вывод помощника = отпечаток простого чтения")
    import parquet_fingerprint as pf
    pio = _pio()
    recorded = json.loads(FINGERPRINTS.read_text(encoding="utf-8"))
    check({"v5", "v5_scored_v1", "coordinated_v5"} <= set(recorded["files"])
          and sum(k.startswith("labels:") for k in recorded["files"]) == 6,
          f"записаны все входы конвейера: {sorted(recorded['files'])}")
    for name, rec in recorded["files"].items():
        path = PROJECT_ROOT / rec["path"]
        requirement = rec.get("requires")
        if requirement and not ud.requires(requirement, OWNER, f"F1 {name}", check):
            continue
        schema = pio.read_schema(path)
        check(pf.fingerprint(pio.read_parquet(path), schema) == rec["read_parquet"],
              f"{name}: read_parquet = отпечаток ({rec['rows']} строк)")
        check(pf.fingerprint(pio.read_table(path).to_pandas(), schema) == rec["read_table"],
              f"{name}: read_table = отпечаток")


def f2_controls() -> None:
    print("\n[F2] Отрицательные контроли отпечатка")
    import parquet_fingerprint as pf
    frame = pd.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [[1], [2]]})
    schema = pa.Table.from_pandas(frame).schema
    base = pf.fingerprint(frame, schema)
    check(base == pf.fingerprint(frame.copy(), schema), "та же таблица → тот же отпечаток")
    other = frame.copy()
    other.loc[1, "b"] = "z"
    check(pf.fingerprint(other, schema) != base, "значение строки → другой отпечаток")
    other = frame.copy()
    other["c"] = [[1], [3]]
    check(pf.fingerprint(other, schema) != base, "значение в списке → другой отпечаток")
    other = frame.copy()
    other["a"] = other["a"].astype("int32")
    check(pf.fingerprint(other, schema) != base, "dtype → другой отпечаток")
    other = frame.copy()
    other.index = [5, 6]
    check(pf.fingerprint(other, schema) != base, "индекс → другой отпечаток")
    check(pf.fingerprint(frame, schema.with_metadata({b"k": b"v"})) != base, "метаданные схемы → другой отпечаток")
    check(pf.fingerprint(frame[["b", "a", "c"]], schema) != base, "порядок колонок → другой отпечаток")
    empty = pd.DataFrame({"a": pd.Series([], dtype="int64")})
    check(isinstance(pf.fingerprint(empty, pa.Table.from_pandas(empty).schema), dict), "пустая таблица считается")


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="parquet_io_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Единый путь parquet: помощник, страж, отпечатки")
        print("=" * 78)
        os.environ.setdefault("PYTHONIOENCODING", "utf-8")
        try:
            _pio()
        except ImportError as exc:
            check(False, f"parquet_io импортируется ({exc})")
        else:
            h1_read()
            h2_no_python_file()
            h3_write()
            h4_degenerate()
            g2_controls()
            f2_controls()
            f1_fingerprints()
        g1_guard()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ЗАПУЩЕННЫЕ ПРОВЕРКИ ПРОЙДЕНЫ (строки [NOT RUN] — выше, если есть)")
        print("=" * 78)
    finally:
        OUT_DIR = prev


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_parquet_io(tmp_path: Path) -> None:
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
