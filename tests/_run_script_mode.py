# -*- coding: utf-8 -*-
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import _untracked_data as ud  # noqa: E402


def _files_word(n: int) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return "файл"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return "файла"
    return "файлов"


def run_file(path: Path) -> tuple[int, str]:
    """Один файл отдельным процессом из корня его проекта; вывод - построчно сразу."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen([sys.executable, str(path)], cwd=path.parent.parent, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    lines = []
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    return proc.wait(), "".join(lines)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    test_dir = Path(args[0]).resolve() if args else Path(__file__).resolve().parent
    files = sorted(test_dir.glob("test_*.py"))
    if not files:
        print(f"нет файлов test_*.py в {test_dir}")
        return 1
    rows, total, not_run, failed = [], dict.fromkeys(ud.MARKS, 0), [], 0
    for path in files:
        print(f"\n### {path.name}", flush=True)
        code, out = run_file(path)
        counts = ud.tally(out)
        for mark in ud.MARKS:
            total[mark] += counts[mark]
        not_run += ud.not_run_lines(out)
        bad = code != 0 or counts["FAIL"] > 0
        failed += bad
        rows.append(f"  {'x' if bad else ' '} {path.name}: {ud.summary_line(counts)} (exit {code})")
    print("\n" + "=" * 78)
    print("\n".join(rows))
    for line in not_run:
        print(f"  {line}")
    print(f"ИТОГ ({len(files)} {_files_word(len(files))}): {ud.summary_line(total)}; "
          f"файлов с ошибкой {failed}")
    print("=" * 78)
    return 1 if failed else 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
