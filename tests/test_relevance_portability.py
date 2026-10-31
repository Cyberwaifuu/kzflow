# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def main() -> None:
    FAILURES.clear()
    print("=" * 78)
    print("Переносимость relevance v1")
    print("=" * 78)
    try:
        import relevance_portability as rp
    except ImportError as exc:
        check(False, f"relevance_portability импортируется ({exc})")
    else:
        n = 6000
        d = pd.DataFrame({"doc_id": [f"d{i:05d}" for i in range(n)], "actor_type": np.tile(["government", "blogger", "mass"], n // 3)})
        a = rp.sample_ids(d)
        b = rp.sample_ids(d.sample(frac=1.0, random_state=3))
        counts = d.set_index("doc_id").loc[a, "actor_type"].value_counts().to_dict()
        check(len(a) == 1000 and len(set(a)) == 1000, "P1 1000 разных документов")
        check(max(counts.values()) - min(counts.values()) <= 1, f"P1 поровну по слоям ({counts})")
        check(a == b, "P1 не зависит от порядка строк")
        check(rp.sample_ids(d, seed=1) != a, "P1 отрицательный контроль: другой сид — другая выборка")
        x = np.linspace(0.1, 0.9, 1000)
        r = rp.compare(x + 0.005, x)
        check(r["passed"] and abs(r["max_abs_diff"] - 0.005) < 1e-9 and r["violations"] == 0, "P2 в пределах допуска")
        y = x.copy()
        y[3] += 0.02
        r = rp.compare(y, x)
        check(not r["passed"] and r["violations"] == 1, "P2 отрицательный контроль: нарушение поймано")
        check(not rp.compare(x[:10], x[:10])["passed"], "P2 меньше 1000 документов → не пройдено")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_relevance_portability() -> None:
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
