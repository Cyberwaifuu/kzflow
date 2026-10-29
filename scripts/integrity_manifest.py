# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "data" / "integrity_manifest.json"
GROUPS: tuple[str, ...] = ("sealed_package", "frozen_labels", "v5", "v5_scored_v1")
STAGES: tuple[str, ...] = ("cv", "select", "final", "score", "series", "chain")
CHUNK = 1 << 20


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def mismatches(root: Path = PROJECT_ROOT, manifest: Path = MANIFEST_PATH) -> tuple[list[str], int]:
    """Расхождения с манифестом (пусто - всё совпадает) и число файлов в нём."""
    files = json.loads(Path(manifest).read_text(encoding="utf-8"))["files"]
    out: list[str] = []
    missing_groups = [g for g in GROUPS if not any(e["group"] == g for e in files.values())]
    if missing_groups:
        out.append(f"в манифесте нет групп {missing_groups}")
    for rel, entry in files.items():
        path = Path(root) / rel
        if not path.is_file():
            out.append(f"{rel}: нет файла")
            continue
        size = path.stat().st_size
        if size != entry["bytes"]:
            out.append(f"{rel}: {size} байт, записано {entry['bytes']}")
            continue
        sha = file_sha256(path)
        if sha != entry["sha256"]:
            out.append(f"{rel}: SHA-256 {sha[:8]}…, записано {entry['sha256'][:8]}…")
    return out, len(files)


def require(stage: str, root: Path = PROJECT_ROOT, manifest: Path = MANIFEST_PATH) -> int:
    """Все файлы манифеста совпадают - число файлов; иначе SystemExit: этап не начинается."""
    if stage not in STAGES:
        raise ValueError(f"этап {stage!r} не из {STAGES}")
    if not Path(manifest).is_file():
        raise SystemExit(f"манифест целостности {manifest} не найден — этап {stage} остановлен")
    bad, n = mismatches(root, manifest)
    if bad:
        raise SystemExit(f"манифест целостности: расхождений {len(bad)} (файлов {n}) — этап {stage} остановлен:\n  "
                         + "\n  ".join(bad))
    print(f"манифест целостности: {n} файлов совпадают (этап {stage})", flush=True)
    return n


def main() -> int:
    bad, n = mismatches()
    for line in bad:
        print(f"  {line}")
    print(f"манифест целостности: файлов {n}, расхождений {len(bad)}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
