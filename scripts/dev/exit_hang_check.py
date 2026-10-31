from __future__ import annotations

import argparse
import concurrent.futures as cf
import contextlib
import io
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))

import _run_script_mode as runner  # noqa: E402


def upper_bound_95(hangs: int, runs: int) -> float | None:
    """Односторонняя верхняя граница 95 % при нуле зависаний (1 - 0.05^(1/n)); иначе None."""
    if runs <= 0 or hangs:
        return None
    return 1 - 0.05 ** (1 / runs)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    p.add_argument("--runs", type=int, default=72)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--timeout", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    path = a.file.resolve()

    def one(_: int) -> int:
        return runner.run_file(path, timeout_s=a.timeout)[0]

    with contextlib.redirect_stdout(io.StringIO()), cf.ThreadPoolExecutor(a.workers) as pool:
        codes = list(pool.map(one, range(a.runs)))
    hangs = sum(c == -9 for c in codes)
    other = sorted({c for c in codes if c not in (0, -9)})
    rec = {"file": str(a.file), "runs": a.runs, "workers": a.workers, "timeout_s": a.timeout, "hangs": hangs,
           "other_nonzero_codes": other, "upper_bound_95_one_sided": upper_bound_95(hangs, a.runs)}
    a.out.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec, ensure_ascii=False))
    return 0 if not hangs and not other else 1


if __name__ == "__main__":
    sys.exit(main())
