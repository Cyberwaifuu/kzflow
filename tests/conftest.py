# -*- coding: utf-8 -*-
from __future__ import annotations

import ast
import importlib.util
import os
import sys
from pathlib import Path

import pytest

from _live_labelling import is_live_labelling
from _untracked_data import not_run_lines, summary_line, tally

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
GUARDED_ROOTS = ("logs", "tests", "scripts", "data", "paper")
SKIP_DIRS = {"__pycache__", ".pytest_cache"}


def pytest_configure(config: pytest.Config) -> None:
    """`pytest -s` отдаёт вывод тестов прямо в консоль/канал. Здесь это cp1251, а"""
    if config.getoption("capture") == "no":
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8")
            except (AttributeError, ValueError):
                pass
    _install_audit_hook()
    _AUDIT["on"] = True


# Хук аудита: что пишет сам процесс тестов
_AUDIT: dict = {"on": False, "writes": []}
_HOOK_INSTALLED = False
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_PATH_ARGS = {  # событие аудита -> позиции аргументов-путей, которые операция меняет
    "os.rename": (0, 1),  # и os.replace
    "os.remove": (0,), "os.rmdir": (0,), "os.mkdir": (0,), "os.truncate": (0,),
    "os.utime": (0,), "os.chmod": (0,), "os.link": (1,), "os.symlink": (1,),
    "shutil.copyfile": (1,), "shutil.copytree": (1,), "shutil.move": (0, 1),
    "shutil.rmtree": (0,),
}
_ROOT_STR = str(PROJECT_ROOT)
_GUARDED_PREFIXES = tuple(os.path.normcase(os.path.join(_ROOT_STR, r)) + os.sep for r in GUARDED_ROOTS)


def _audit_hook(event: str, args: tuple) -> None:
    if not _AUDIT["on"]:
        return
    try:
        if event == "open":
            path, mode, flags = args[:3]
            if isinstance(mode, str):
                if not any(c in mode for c in "wax+"):
                    return
            elif not (isinstance(flags, int) and flags >= 0 and flags & _WRITE_FLAGS):
                return
            targets = (path,)
        elif event in _PATH_ARGS:
            targets = tuple(args[i] for i in _PATH_ARGS[event] if i < len(args))
        else:
            return
        for target in targets:
            if target is None or isinstance(target, int):
                continue
            full = os.path.abspath(os.fsdecode(os.fspath(target)))
            folded = os.path.normcase(full)
            if folded.startswith(_GUARDED_PREFIXES) and "__pycache__" not in folded:
                _AUDIT["writes"].append((event, full))
    except Exception:  # noqa: BLE001 - хук не имеет права ломать саму операцию
        pass


def _install_audit_hook() -> None:
    global _HOOK_INSTALLED
    if not _HOOK_INSTALLED:
        sys.addaudithook(_audit_hook)
        _HOOK_INSTALLED = True


def _drain_writes() -> list[str]:
    """Записанное с прошлого вызова: «путь от корня (события)», список очищается."""
    by_path: dict[str, set[str]] = {}
    for event, full in _AUDIT["writes"]:
        # normcase не меняет длину, так что срез по длине корня надёжнее relative_to
        # (регистр буквы диска у cwd и __file__ бывает разный).
        rel = full[len(_ROOT_STR) + 1:].replace(os.sep, "/")
        by_path.setdefault(rel, set()).add(event)
    _AUDIT["writes"].clear()
    return [f"{rel} ({', '.join(sorted(events))})" for rel, events in sorted(by_path.items())]


# 1a. Статическая проверка уровня модуля
def _is_main_guard(node: ast.stmt) -> bool:
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__")


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def import_time_violations(source: str) -> list[str]:
    """Что модуль тестов делает при импорте, кроме определений и констант."""
    found: list[str] = []

    def visit(stmts: list[ast.stmt]) -> None:
        for node in stmts:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or _is_main_guard(node):
                continue
            if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Delete)):
                targets = node.targets if isinstance(node, (ast.Assign, ast.Delete)) else [node.target]
                for t in targets:
                    if isinstance(t, (ast.Attribute, ast.Subscript)):
                        found.append(f"строка {node.lineno}: присваивание {ast.unparse(t)} при импорте")
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                name = _dotted(node.value.func)
                if not name.startswith("sys.path."):
                    found.append(f"строка {node.lineno}: вызов {name or ast.unparse(node.value.func)}() при импорте")
            # У составных узлов (if/for/with/try) смотрим заголовок, тело - рекурсией ниже.
            headers = ([node] if not hasattr(node, "body") else
                       [getattr(node, "test", None), getattr(node, "iter", None),
                        *[i.context_expr for i in getattr(node, "items", [])]])
            for header in filter(None, headers):
                for sub in ast.walk(header):
                    if isinstance(sub, ast.Attribute) and _dotted(sub) == "sys.argv":
                        found.append(f"строка {node.lineno}: sys.argv читается при импорте")
                    if isinstance(sub, ast.Call) and _dotted(sub.func).endswith("mkdtemp"):
                        found.append(f"строка {node.lineno}: mkdtemp при импорте")
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(node, field, None)
                if isinstance(inner, list):
                    visit(inner)
            for handler in getattr(node, "handlers", None) or []:
                visit(handler.body)

    visit(ast.parse(source).body)
    return sorted(set(found), key=lambda s: int(s.split()[1].rstrip(":")))


# 1b. config после сбора против чистой загрузки
def _config_diffs() -> list[str]:
    cfg = sys.modules.get("config")
    if cfg is None or Path(getattr(cfg, "__file__", "")).resolve().parent != SCRIPTS_DIR:
        return []
    spec = importlib.util.spec_from_file_location("_config_pristine", SCRIPTS_DIR / "config.py")
    pristine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pristine)
    missing = object()
    return [f"config.{name}: {getattr(cfg, name, missing)!r} вместо {value!r}"
            for name, value in vars(pristine).items()
            if name.isupper() and getattr(cfg, name, missing) != value]


def pytest_collection_finish(session: pytest.Session) -> None:
    _AUDIT["on"] = False
    problems: list[str] = []
    for path in sorted({Path(item.path) for item in session.items}):
        try:
            shown = path.relative_to(PROJECT_ROOT).as_posix()
        except ValueError:
            shown = str(path)
        problems += [f"{shown}: {v}" for v in import_time_violations(path.read_text(encoding="utf-8"))]
    problems += _config_diffs()
    problems += [f"при импорте модулей тестов записан {w}" for w in _drain_writes()]
    if problems:
        pytest.exit("Сбор отклонён — модули тестов меняют состояние при импорте:\n  "
                    + "\n  ".join(problems), returncode=pytest.ExitCode.TESTS_FAILED)


# 2. Состояние процесса и проекта вокруг каждого теста
def _project_modules() -> dict[str, object]:
    main = sys.modules.get("__main__")
    mods = {}
    for name, mod in list(sys.modules.items()):
        file = getattr(mod, "__file__", None)
        if mod is main or not file:
            continue
        try:
            if Path(file).resolve().parent == SCRIPTS_DIR:
                mods[name] = mod
        except (OSError, ValueError):
            pass
    return mods


def _loguru_handlers() -> set[int] | None:
    try:
        from loguru import logger
        return set(logger._core.handlers)  # приватный API loguru 0.7.x: {id: handler}
    except Exception:  # noqa: BLE001 - нет доступа к набору: эту часть не проверяем
        return None


def _tree_state() -> dict[str, tuple[int, int]]:
    state: dict[str, tuple[int, int]] = {}
    for root in GUARDED_ROOTS:
        for dirpath, dirnames, filenames in os.walk(PROJECT_ROOT / root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for name in filenames:
                path = Path(dirpath) / name
                rel = path.relative_to(PROJECT_ROOT).as_posix()
                # Исходники tests/ и scripts/ правят люди, а не тесты; сравнение ловит
                # артефакты (parquet/json/логи), которые тесты оставили не там.
                if rel.endswith(".py") and rel.startswith(("tests/", "scripts/")):
                    continue
                if is_live_labelling(rel):
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                state[rel] = (st.st_size, st.st_mtime_ns)
    return state


@pytest.fixture(autouse=True)
def _isolation_guard():
    mods = _project_modules()
    attrs = {name: dict(vars(mod)) for name, mod in mods.items()}
    argv, cwd, main = list(sys.argv), os.getcwd(), sys.modules.get("__main__")
    path_entries, path_list = set(sys.path), list(sys.path)
    handlers = _loguru_handlers()
    files = _tree_state()
    _AUDIT["writes"].clear()
    _AUDIT["on"] = True

    yield

    _AUDIT["on"] = False
    leaks = [f"процесс теста писал в {w}" for w in _drain_writes()]
    for name, mod in mods.items():
        now = vars(mod)
        for key, value in attrs[name].items():
            if key.startswith("__"):
                continue
            if key not in now or now[key] is not value:
                leaks.append(f"{name}.{key} перепривязан и не возвращён")
                setattr(mod, key, value)
        for key in [k for k in now if k not in attrs[name] and not k.startswith("__")]:
            leaks.append(f"{name}.{key} добавлен тестом")
            delattr(mod, key)
    if sys.argv != argv:
        leaks.append(f"sys.argv не возвращён: {sys.argv!r}")
        sys.argv[:] = argv
    if os.getcwd() != cwd:
        leaks.append(f"текущий каталог не возвращён: {os.getcwd()}")
        os.chdir(cwd)
    if sys.modules.get("__main__") is not main:
        leaks.append("sys.modules['__main__'] подменён и не возвращён")
        sys.modules["__main__"] = main
    if set(sys.path) != path_entries:
        leaks.append(f"sys.path изменён: +{sorted(set(sys.path) - path_entries)} "
                     f"-{sorted(path_entries - set(sys.path))}")
        sys.path[:] = path_list
    after = _loguru_handlers()
    if handlers is not None and after is not None and after != handlers:
        from loguru import logger
        for hid in sorted(after - handlers):
            logger.remove(hid)
        leaks.append(f"loguru: оставлены sink'и {sorted(after - handlers)}, "
                     f"сняты чужие {sorted(handlers - after)}")
    now_files = _tree_state()
    changed = sorted(p for p in files.keys() | now_files.keys() if files.get(p) != now_files.get(p))
    if changed:
        leaks.append("изменены файлы проекта: " + ", ".join(changed[:20])
                     + (f" … и ещё {len(changed) - 20}" if len(changed) > 20 else ""))
    if leaks:
        pytest.fail("Тест оставил состояние:\n  " + "\n  ".join(leaks), pytrace=False)


# 3. Сводка PASS / FAIL / NOT RUN
_OUTPUTS: list[str] = []


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    # Отчёт teardown несёт вывод всех фаз теста (setup, call, teardown) - берём только
    # его, иначе вывод setup и call посчитался бы дважды-трижды.
    if report.when == "teardown":
        _OUTPUTS.append(report.capstdout)


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    if config.getoption("capture") == "no":
        terminalreporter.write_sep("-", "PASS / FAIL / NOT RUN не посчитано: вывод не перехвачен (-s)")
        return
    text = "".join(_OUTPUTS)
    terminalreporter.write_sep("-", summary_line(tally(text)))
    for line in not_run_lines(text):
        terminalreporter.write_line(line)
