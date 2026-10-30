# -*- coding: utf-8 -*-
"""
Закреплённые правки REVIEWED_CHANGES (scripts/relevance_diagnostics.py): переименование комментариев этапов
2026-10-30. Тексерілген өзгерістер: AST салыстыру.

Запуск:  python tests/test_reviewed_changes.py
         python -m pytest tests/test_reviewed_changes.py
"""
from __future__ import annotations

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
        sha = rd.REVIEWED_CHANGES.get(path)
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


def n_controls() -> None:
    print("\n[N отрицательные контроли]")
    path, want = next(iter(PINNED.items()))
    sha = rd.REVIEWED_CHANGES.get(path)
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
    for fn in (r1_pinned, r2_pinned_ast, r3_edited_ast, r4_hook, n_controls):
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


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
