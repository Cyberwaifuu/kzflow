# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402
import coder2_package as cp  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "wave2_kappa.py"
DECISIONS = PROJECT_ROOT / "docs" / "WAVE2_DECISIONS_2026-10-05.md"
# Хеш карты K2 после пересборки 2026-10-18 - переписан из WAVE2_DECISIONS (шаг 4) вручную.
RECORDED_MAP_SHA = "d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e"
MAP_NAME = "wave2_kappa_pass2_coder2_map.parquet"
MANIFEST_NAME = "coder2_package_manifest.json"
BACKUP_MAP = "backups/wave2_kappa_pass2_coder2_map_before_replacement_20261018_063348.parquet"
OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path = MODULE, name: str = "wave2_kappa_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_map(n: int = 100) -> pd.DataFrame:
    return pd.DataFrame({"pass2_id": [f"K2-{i:03d}" for i in range(1, n + 1)],
                         "item_id": [f"W2-{i:04d}" for i in range(1, n + 1)],
                         "source_id": [f"tgpost_@x:{i}" for i in range(1, n + 1)]})


def make_sealed(d: Path, mapping: pd.DataFrame | None = None, map_name: str = MAP_NAME,
                manifest: str | None = None) -> Path:
    """sealed/ с картой (настоящим писателем coder2_package.write_map) и манифестом."""
    sealed = d / "sealed"
    (sealed / "backups").mkdir(parents=True)
    if mapping is not None:
        cp.write_map(mapping, sealed / map_name)
    (sealed / MANIFEST_NAME).write_text(manifest if manifest is not None else json.dumps({"pass2_map": map_name}),
                                        encoding="utf-8")
    return sealed


def refusal(mod, sealed: Path, expected: str) -> str:
    """Текст отказа load_k2_map; пусто, если карта принята."""
    try:
        mod.load_k2_map(sealed, expected)
    except mod.KappaMapError as exc:
        return str(exc)
    return ""


def scenario(mod) -> dict[str, bool]:
    """K2-K5 на синтетических sealed/. Возвращает исход каждой проверки (те же - на мутантах N1)."""
    r: dict[str, bool] = {}
    m = synthetic_map()
    s = make_sealed(case_dir("k2_ok"), m)
    try:
        got = mod.load_k2_map(s, sha(s / MAP_NAME))
        r["ok_reads"] = got.reset_index(drop=True).equals(m)
    except Exception:  # noqa: BLE001 - исход проверки, а не падение теста
        r["ok_reads"] = False
    # K3: другая карта под тем же именем; ожидается хеш первой.
    other = m.copy()
    other.loc[0, "item_id"] = "W2-0999"
    s3 = make_sealed(case_dir("k3_other"), other)
    r["other_map_refused"] = "SHA-256" in refusal(mod, s3, sha(s / MAP_NAME))
    # K4: манифест называет копию в backups/ - отказ, даже если её хеш передан как ожидаемый.
    d4 = case_dir("k4_backup")
    s4 = make_sealed(d4, None, manifest=json.dumps({"pass2_map": "backups/" + MAP_NAME}))
    cp.write_map(m, s4 / "backups" / MAP_NAME)
    why = refusal(mod, s4, sha(s4 / "backups" / MAP_NAME))
    r["backup_name_refused"] = bool(why) and "backups" in why
    # K5: вырожденный ввод.
    d5 = case_dir("k5_no_manifest")
    (d5 / "sealed").mkdir()
    r["no_manifest"] = "манифест" in refusal(mod, d5 / "sealed", RECORDED_MAP_SHA)
    r["manifest_not_json"] = "манифест" in refusal(mod, make_sealed(case_dir("k5_bad_json"), m, manifest="{не json"),
                                                   RECORDED_MAP_SHA)
    r["manifest_no_name"] = "pass2_map" in refusal(mod, make_sealed(case_dir("k5_no_name"), m, manifest="{}"),
                                                   RECORDED_MAP_SHA)
    r["no_map_file"] = "нет файла" in refusal(mod, make_sealed(case_dir("k5_no_map"), None), RECORDED_MAP_SHA)
    for case, frame in (("empty", m.iloc[0:0]), ("dup", pd.concat([m.iloc[:99], m.iloc[:1]], ignore_index=True))):
        sc = make_sealed(case_dir(f"k5_{case}"), frame)
        r[f"{case}_map_refused"] = "структура" in refusal(mod, sc, sha(sc / MAP_NAME))
    sc = case_dir("k5_columns") / "sealed"
    (sc / "backups").mkdir(parents=True)
    m.rename(columns={"source_id": "doc_id"}).to_parquet(sc / MAP_NAME, index=False)
    (sc / MANIFEST_NAME).write_text(json.dumps({"pass2_map": MAP_NAME}), encoding="utf-8")
    r["columns_refused"] = "структура" in refusal(mod, sc, sha(sc / MAP_NAME))
    return r


# Мутанты N1: (что ломает, якорь в модуле, замена, проверка, которая должна поймать).
MUTANTS = (
    ("сравнение хеша снято", "    if digest != expected_sha256:\n", "    if False:\n", "other_map_refused"),
    ("проверка имени снята", "    if name != expected_name:\n", "    if not isinstance(name, str):\n",
     "backup_name_refused"),
    ("проверка структуры снята", "    if problems:\n", "    if False:\n", "empty_map_refused"),
)

LABELS = {
    "ok_reads": "K2 карта с именем из манифеста и ожидаемым хешем читается без потерь",
    "other_map_refused": "K3 другая карта под тем же именем — отказ по SHA-256",
    "backup_name_refused": "K4 манифест называет карту в backups/ — отказ по имени при совпадающем хеше",
    "no_manifest": "K5 нет манифеста — отказ",
    "manifest_not_json": "K5 манифест не JSON — отказ",
    "manifest_no_name": "K5 в манифесте нет pass2_map — отказ",
    "no_map_file": "K5 нет файла карты — отказ",
    "empty_map_refused": "K5 пустая карта — отказ по структуре",
    "dup_map_refused": "K5 повтор K2-id — отказ по структуре",
    "columns_refused": "K5 чужие колонки — отказ по структуре",
}


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="wave2_kappa_"))
    print("=" * 78)
    print("Каппа волны 2: карта K2 проверяется по записанному SHA-256")
    print("=" * 78)
    if not MODULE.is_file():
        check(False, f"модуль {MODULE.name} существует")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    mod = load_module()

    print("\n[K1] записанный хеш")
    text = DECISIONS.read_text(encoding="utf-8")
    row = re.search(r"\| `wave2_kappa_pass2_coder2_map\.parquet` \(file\) \|[^|]*\| `([0-9a-f]{64})` \|", text)
    check(bool(row) and row.group(1) == RECORDED_MAP_SHA, "хеш карты в WAVE2_DECISIONS (шаг 4) = литералу теста")
    check(getattr(mod, "K2_MAP_SHA256", None) == RECORDED_MAP_SHA, "K2_MAP_SHA256 в модуле = литералу теста")

    print("\n[K2–K5] синтетические sealed/")
    r = scenario(mod)
    for key, label in LABELS.items():
        check(r[key], label)

    print("\n[K6] настоящие файлы sealed/ (не в git)")
    if ud.requires("wave2:sealed", "test_wave2_kappa", "K6", check):
        real = cp.bws.WAVE2_DIR / cp.bws.SEALED_DIRNAME
        check(sha(real / MAP_NAME) == RECORDED_MAP_SHA, "хеш настоящей карты (hashlib) = записанному")
        try:
            got = mod.load_k2_map()
            ok = len(got) == 100 and list(got["pass2_id"]) == [f"K2-{i:03d}" for i in range(1, 101)]
        except mod.KappaMapError:
            ok = False
        check(ok, "load_k2_map() по умолчанию: настоящая карта принята, 100 строк, K2-001…K2-100")
        backup = real / BACKUP_MAP
        check(sha(backup) != RECORDED_MAP_SHA, "хеш копии из sealed/backups/ ≠ записанному")
        d6 = case_dir("k6_backup_as_map")
        s6 = d6 / "sealed"
        s6.mkdir()
        shutil.copyfile(real / MANIFEST_NAME, s6 / MANIFEST_NAME)
        shutil.copyfile(backup, s6 / MAP_NAME)
        check("SHA-256" in refusal(mod, s6, RECORDED_MAP_SHA),
              "копия из sealed/backups/ под именем карты, настоящий манифест — отказ по SHA-256")

    print("\n[N1] мутанты модуля")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, key in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{key}")
        mut = dm / "wave2_kappa_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        check(not scenario(load_module(mut, f"wave2_kappa_mut_{key}"))[key], f"мутант «{name}» пойман проверкой {key}")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_wave2_kappa(tmp_path: Path) -> None:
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
