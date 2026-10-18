"""
Расчёт каппы волны 2 (протокол - docs/WAVE2_DECISIONS_2026-10-05.md, «Kappa computation»
и «Kappa statistics», предрегистрация 2026-10-17). Толқын 2 каппасын есептеу.

  venv\\Scripts\\python scripts\\wave2_kappa.py verify-map      только счётчики, без id
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

import build_wave2_sample as bws
import coder2_package as cp
import wave2_labelling as wl

SEALED_DIR: Path = bws.WAVE2_DIR / bws.SEALED_DIRNAME
# Карта после пересборки пакета каппы 2026-10-18 (WAVE2_DECISIONS, шаг 4).
K2_MAP_SHA256 = "d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e"
MAP_COLUMNS: tuple[str, ...] = ("pass2_id", "item_id", "source_id")
N_KAPPA = 100


class KappaMapError(ValueError):
    """Карта K2 не та или не читается: каппа не считается. / K2 картасы жарамсыз."""


def load_k2_map(sealed_dir: Path = SEALED_DIR, expected_sha256: str = K2_MAP_SHA256) -> pd.DataFrame:
    manifest_path = sealed_dir / cp.KAPPA_MANIFEST_NAME
    if not manifest_path.is_file():
        raise KappaMapError(f"нет манифеста пакета каппы ({manifest_path.name})")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KappaMapError(f"манифест пакета каппы не читается ({type(exc).__name__})") from exc
    name = manifest.get("pass2_map") if isinstance(manifest, dict) else None
    if name is None:
        raise KappaMapError("в манифесте нет pass2_map")
    expected_name = wl.PASS2_MAP_NAME.format(coder=cp.PASS2_CODER)
    if name != expected_name:
        raise KappaMapError(f"манифест называет карту {name!r}, ожидается {expected_name} в sealed/ "
                            f"(не backups/ и не другой каталог)")
    path = sealed_dir / name
    if not path.is_file():
        raise KappaMapError(f"нет файла карты {name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise KappaMapError(f"SHA-256 карты {digest[:16]}… ≠ записанному {expected_sha256[:16]}…: "
                            f"другая карта для каппы не используется")
    mapping = pd.read_parquet(io.BytesIO(raw))
    problems = []
    if tuple(mapping.columns) != MAP_COLUMNS:
        problems.append(f"колонки {list(mapping.columns)} ≠ {list(MAP_COLUMNS)}")
    elif (len(mapping) != N_KAPPA
          or mapping["pass2_id"].tolist() != [wl.PASS2_FORMAT.format(i) for i in range(1, N_KAPPA + 1)]
          or mapping["item_id"].duplicated().any() or mapping["source_id"].duplicated().any()):
        problems.append(f"нужно {N_KAPPA} строк K2-001…K2-{N_KAPPA:03d} без повторов item_id и source_id")
    if problems:
        raise KappaMapError("структура карты: " + "; ".join(problems))
    return mapping


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["verify-map"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    parse_args(argv)
    try:
        mapping = load_k2_map()
    except KappaMapError as exc:
        print(f"карта K2 отклонена: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"k2_map": "verified", "rows": len(mapping), "sha256": K2_MAP_SHA256[:16] + "…"},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
