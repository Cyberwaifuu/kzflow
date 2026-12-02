# -*- coding: utf-8 -*-
"""
Закреплённые правки REVIEWED_CHANGES (scripts/relevance_diagnostics.py): переименование комментариев этапов
2026-10-30. Тексерілген өзгерістер: AST салыстыру.

Запуск:  python tests/test_reviewed_changes.py
         python -m pytest tests/test_reviewed_changes.py
"""
from __future__ import annotations

import pytest
import ast
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import relevance_diagnostics as rd  # noqa: E402

BASE = "27ea056"  # коммит до переименования комментариев этапов
HOOK = "scripts/dev/pre_commit_check.py"
# путь -> изменённые литералы (категория, sha12 старого, sha12 нового); закреплены в REVIEWED_CHANGES
PINNED: dict[str, list[tuple[str, str, str]]] = {
    "scripts/build_annotation_sample.py": [("docstring", "817412a4be9a", "bdc7f399a426"),
                                           ("argparse", "a49f49f444f9", "8e4547a0e89d")],
    "scripts/fetch_nationalbank_rss.py": [("docstring", "4a9f62abbe4e", "b54127a34f0c")],
    "scripts/filter_and_annotate.py": [("docstring", "73aad67b9a10", "aad5fcc9a262")],
    "scripts/parse_nationalbank_web.py": [("docstring", "5a8cc6872a18", "481c0bfc7dfe"),
                                          ("report", "22a8c0c1fc65", "4a96681aecf2")],
    "scripts/utils.py": [("docstring", "49dc8dc37d4c", "63b9719ca58c")],
}
# путь -> (blob новой версии, изменённые литералы); не закреплены: уже в списке из-за прежних правок
EDITED_NOT_PINNED: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
    "scripts/annotation_helpers.py": ("25582966404ce7c5fa902ae569d78c77e3d07b6f", [("docstring", "baacfbda4fee", "b62baab50d48")]),
    "scripts/annotation_ui.py": ("58761ffa6fe33c11ec92f66be0d1e11374d2f08d", [("docstring", "2bcdd45cc957", "13bd9e759f2d")]),
}
# blob версий переименования (2026-10-30); файлы позже закреплены заново заменой вызовов parquet (R5)
RENAME_BLOBS: dict[str, str] = {
    "scripts/build_annotation_sample.py": "779bbc7ed3b6354ed46417ac4618e75c350faff1",
    "scripts/fetch_nationalbank_rss.py": "5f20b0f721d08d0c5602bce929f87538765b643d",
    "scripts/filter_and_annotate.py": "863b85af377e983080be9ae5727cd52d358f97d0",
    "scripts/parse_nationalbank_web.py": "b062919a0805a67d48979c4366d3bd05be7ed34a",
    "scripts/utils.py": "e02b26f808d2abbc21d127877613a2ff0e137bef",
}
PARQUET_BASE = "7a302e5"  # коммит до замены вызовов parquet
# путь -> blob версии с parquet_io
PARQUET_BLOBS: dict[str, str] = {
    "scripts/agreement_v13.py": "69fb958bfea33e7f0c6e81e169a9705276109dca",
    "scripts/annotation_helpers.py": "bacde0e47cb98b733d33ac04221bbdf2e42a3227",
    "scripts/build_annotation_sample.py": "2b713ce0c0b1a18ba0c576c678d9bb2108b24294",
    "scripts/build_wave2_sample.py": "56bbe42cd7ae52c61edd525099ef41e1788334d7",
    "scripts/coder2_package.py": "d727a35407f1b9deeeb3041141dec17f89675e23",
    "scripts/codeswitch_scan.py": "a453a5f794d8cc05a6264fc420ca862a66301114",
    "scripts/coordination_flag.py": "50d74e1c7eafdd3fb3dca385a265b386fd38298d",
    "scripts/dev/benchmark_machine.py": "bb75b92033e008daed1c736045616ab08cb60fd7",
    "scripts/embed_store.py": "e35b3970fe71d0bbef26f590754934241e6b9e7d",
    "scripts/fetch_nationalbank_rss.py": "5e492c3154cceec9ce0f4955494cd6f3da9c28aa",
    "scripts/filter_and_annotate.py": "0a3baf2e742176a6a7c6cc13cca1dd3a66dcee10",
    "scripts/paper_facts.py": "db52d5d83875813d35c0a6eeb50a616b96a746a9",
    "scripts/parse_nationalbank_web.py": "a268a361b8b8b1fd131be96cf37552f237049261",
    "scripts/parse_telegram.py": "2de55252483580b12a2291defeaffe640c449c9b",
    "scripts/relevance_bilstm.py": "f5a16b520a01e4df4df6144d566fc17ffed6df5c",
    "scripts/relevance_cv.py": "5a5437304317cc0324a365a831a005ee051c1161",
    "scripts/relevance_encoders.py": "1271440ae30be54143b9ef06a755c753b16160df",
    "scripts/relevance_score.py": "4715229b9953288d789b460fcdc01bdf1040edaa",
    "scripts/relevance_share_check.py": "efe3dbf11e846c3cc8f696a5e782c9908b559e58",
    "scripts/relevance_v0.py": "b029abd64a8682d96788dca0e095869f98681ea0",
    "scripts/sentiment_chain.py": "39bd3cac55c620c54ffdb15dbc53dabb6a484468",
    "scripts/sentiment_final.py": "d5ba96a4e5b9892e37dd95ead3174a7b462a0cd4",
    "scripts/sentiment_run.py": "4e235b13ee39ae776367a5d4d449503eb1918e5a",
    "scripts/sentiment_series.py": "388538d982535772f0c5518ac85742411a93234d",
    "scripts/training_labels.py": "9db567278a5b3501e11bfea2154b8e9b17ac8a5b",
    "scripts/utils.py": "3ba97e54652cd1ba19e9157daa4cc91874fea140",
    "scripts/wave2_kappa.py": "8f006fef5fd6809b3bad6283dcda83acfc50656d",
    "scripts/wave2_labelling.py": "dcb0b1405026128a91bd9df4bbb97cf22bdf76ac",
    "scripts/wave2_recheck_markers.py": "eed2a80be7f3c47083f126a3f27d145a1a4167fc",
}
# Файлы, правленные после PARQUET_BASE другими записанными коммитами.
LATER_EDITS: set[str] = {"scripts/paper_refs.py", "scripts/paper_check.py", "scripts/paper_figures.py"}  # paper_figures: рисунок power_L1, 2026-11-11
FAILURES: list[str] = []
QUIET = False


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True)


def blob_text(sha: str) -> str | None:
    r = git("cat-file", "blob", sha)
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def base_text(path: str) -> str:
    return git("show", f"{BASE}:{path}").stdout.decode("utf-8")


def sha12(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:12]


def strings(tree: ast.AST) -> list[tuple[str, str]]:
    """Строковые константы в порядке ast.walk с категорией: docstring, argparse или report."""
    docs, helps = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                docs.add(id(first.value))
        if isinstance(node, ast.Call) and isinstance(node.func, (ast.Attribute, ast.Name)):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
            if name in ("add_argument", "ArgumentParser", "add_parser", "add_subparsers", "add_argument_group"):
                for kw in node.keywords:
                    if kw.arg in ("help", "description", "epilog") and isinstance(kw.value, ast.Constant):
                        helps.add(id(kw.value))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            cat = "docstring" if id(node) in docs else "argparse" if id(node) in helps else "report"
            out.append((cat, node.value))
    return out


class _Blank(ast.NodeTransformer):
    def visit_Constant(self, node: ast.Constant) -> ast.Constant:
        return ast.copy_location(ast.Constant(value="") if isinstance(node.value, str) else node, node)


def compare(old_src: str, new_src: str) -> tuple[bool, list[tuple[str, str, str]]]:
    """(структура AST совпадает без строк, список изменённых строк (категория, sha12 старой, sha12 новой))."""
    old, new = ast.parse(old_src), ast.parse(new_src)
    so, sn = strings(old), strings(new)
    shape = ast.dump(_Blank().visit(ast.parse(old_src))) == ast.dump(_Blank().visit(ast.parse(new_src)))
    if not shape or len(so) != len(sn):
        return False, []
    return True, [(cn, sha12(vo), sha12(vn)) for (co, vo), (cn, vn) in zip(so, sn) if vo != vn]


def r1_pinned() -> None:
    print("\n[R1 закреплено]")
    for path in [*PINNED, HOOK]:
        sha = rd.REVIEWED_CHANGES.get(path)
        check(bool(sha) and blob_text(sha) is not None, f"{path}: закреплён, blob есть ({(sha or 'нет')[:8]})")


def r2_pinned_ast() -> None:
    print("\n[R2 закреплённые: AST]")
    for path, want in PINNED.items():
        sha = RENAME_BLOBS.get(path)
        new = blob_text(sha) if sha else None
        if new is None:
            check(False, f"{path}: нет закреплённого blob")
            continue
        shape, diffs = compare(base_text(path), new)
        check(shape and Counter(diffs) == Counter(want),
              f"{path}: AST = {BASE}, кроме литералов {sorted(Counter(d[0] for d in diffs).items())} (перечислено {len(want)})")


def r3_edited_ast() -> None:
    print("\n[R3 отредактированные, не закреплённые: AST]")
    for path, (sha, want) in EDITED_NOT_PINNED.items():
        new = blob_text(sha) if sha else None
        if new is None:
            check(False, f"{path}: нет blob новой версии")
            continue
        shape, diffs = compare(base_text(path), new)
        check(shape and Counter(diffs) == Counter(want) and path not in rd.REVIEWED_CHANGES,
              f"{path}: AST = {BASE}, кроме перечисленных литералов; не закреплён")


def r4_hook() -> None:
    print("\n[R4 хук разработки]")
    def imports(p: Path) -> set[str]:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        names = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        return names | {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    users = [p.name for p in (PROJECT_ROOT / "scripts").glob("*.py") if any("pre_commit_check" in m for m in imports(p))]
    check(HOOK in rd.REVIEWED_CHANGES and not users, f"{HOOK}: закреплён; модули scripts/*.py его не импортируют ({users})")


class _Plain(ast.NodeTransformer):
    """Обратная подстановка: помощник -> прямой вызов; BytesIO(x) -> x."""
    NAMES = {"read_parquet": ("pd", "read_parquet"), "read_table": ("pq", "read_table"),
             "parquet_file": ("pq", "ParquetFile"), "read_schema": ("pq", "read_schema"),
             "read_metadata": ("pq", "read_metadata"), "write_table": ("pq", "write_table")}

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "io" \
                and fn.attr == "BytesIO" and len(node.args) == 1:
            return node.args[0]
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "pio":
            if fn.attr == "to_parquet":
                node.func = ast.Attribute(node.args[0], "to_parquet", ast.Load())
                node.args = node.args[1:]
            elif fn.attr in self.NAMES:
                base, attr = self.NAMES[fn.attr]
                node.func = ast.Attribute(ast.Name(base, ast.Load()), attr, ast.Load())
        return node

    def visit_Import(self, node: ast.Import) -> ast.AST | None:
        keep = [a for a in node.names if a.name not in ("parquet_io", "pyarrow." + "parquet")]
        return ast.Import(keep) if keep else None


def plain_shape(source: str) -> str:
    return ast.dump(_Plain().visit(ast.parse(source)))


def r5_parquet() -> None:
    print("\n[R5 замена вызовов parquet: AST]")
    for path, sha in PARQUET_BLOBS.items():
        new = blob_text(sha)
        old = git("show", f"{PARQUET_BASE}:{path}")
        same = new is not None and old.returncode == 0 and plain_shape(old.stdout.decode("utf-8")) == plain_shape(new)
        check(same, f"{path}: только замена вызовов parquet")
    moved = git("diff", "--name-only", "--diff-filter=M", PARQUET_BASE, "--", "scripts/").stdout.decode("utf-8").split()
    edited = {"scripts/relevance_diagnostics.py"}
    check(not (set(moved) - set(PARQUET_BLOBS) - edited - LATER_EDITS), f"каждый изменённый файл scripts/ в списке: {sorted(set(moved) - set(PARQUET_BLOBS) - edited - LATER_EDITS)}")
    src = "import parquet_io as pio\nimport pandas as pd\npio.to_parquet(df, p, index=False)\nx = pio.read_parquet(raw)\n"
    pd_, mod, to = "pd.", "pyarrow." + "parquet", ".to_"  # части: строки контроля не считаются вызовами
    old = (f"import pandas as pd\nimport {mod} as pq\nimport io\ndf{to}parquet(p, index=False)\n"
           f"x = {pd_}read_parquet(io.BytesIO(raw))\n")
    check(plain_shape(old.replace("import io\n", "")) == plain_shape(src), "контроль: подстановка сводит версии к одной форме")
    check(plain_shape(old.replace("index=False", "index=True").replace("import io\n", "")) != plain_shape(src),
          "отрицательный контроль: другой аргумент → форма другая, пойман")


def n_controls() -> None:
    print("\n[N отрицательные контроли]")
    path, want = next(iter(PINNED.items()))
    sha = RENAME_BLOBS.get(path)
    new = blob_text(sha) if sha else None
    if new is None:
        check(False, "N: нет blob для контролей")
        return
    tree = ast.parse(new)
    num = next((n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int and n.value > 1), None)
    if num is not None:
        num.value += 1
    shape, _ = compare(base_text(path), ast.unparse(tree))
    check(num is not None and not shape, "N1 изменённое число → AST другой, пойман")
    tree = ast.parse(new)
    extra = next(n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 3)
    extra.value += " x"
    shape, diffs = compare(ast.unparse(ast.parse(base_text(path))), ast.unparse(tree))
    check(Counter(diffs) != Counter(want), "N2 неперечисленный литерал → список не совпадает, пойман")
    other = git("show", f"{BASE}:scripts/utils.py").stdout.decode("utf-8") if path != "scripts/utils.py" else \
        git("show", f"{BASE}:scripts/config.py").stdout.decode("utf-8")
    shape, _ = compare(base_text(path), other)
    check(not shape, "N3 чужой blob → AST другой, пойман")


def main() -> None:
    FAILURES.clear()
    print("REVIEWED_CHANGES: переименование комментариев этапов, сравнение AST с", BASE)
    for fn in (r1_pinned, r2_pinned_ast, r3_edited_ast, r4_hook, r5_parquet, n_controls):
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_reviewed_changes() -> None:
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
