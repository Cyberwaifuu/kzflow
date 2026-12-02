# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import json
import os
import shutil
import stat
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _untracked_data as ud  # noqa: E402

SCRIPTS = PROJECT_ROOT / "scripts"
MODULE = SCRIPTS / "integrity_manifest.py"
MANIFEST = PROJECT_ROOT / "data" / "integrity_manifest.json"
AGREE = PROJECT_ROOT / "data" / "annotation" / "agreement_v13"
PACKAGE_DIR = "data/annotation/agreement_v13/sealed/package"
GROUP_SIZES = {"sealed_package": 3, "frozen_labels": 4, "v5": 1, "v5_scored_v1": 1}
FAILURES: list[str] = []
QUIET = False


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_source(path: Path, src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(path)
    sys.modules[name] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def stops(fn, *a, **k) -> str | None:
    """Текст SystemExit или None, если остановки не было."""
    try:
        fn(*a, **k)
    except SystemExit as exc:
        return str(exc)
    return None


def records() -> dict[str, str]:
    """Хеши из записей в git: путь -> SHA-256."""
    pre = json.loads((AGREE / "agreement_v13_preregistration.json").read_text(encoding="utf-8"))
    out = {f"{PACKAGE_DIR}/{pre['package']['page']}": pre["package"]["page_file_sha256"],
           **{f"{PACKAGE_DIR}/{k}": v for k, v in pre["package"]["pdfs"].items()},
           "data/filtered/all_documents_v5_scored_v1.parquet": pre["sample"]["scored"]["file_sha256"]}
    for rec, folder in ((AGREE / "agreement_v13_frozen_labels.json", "data/annotation/agreement_v13/labelling/frozen"),
                        (PROJECT_ROOT / "data/annotation/wave2/wave2_frozen_labels.json",
                         "data/annotation/wave2/labelling/frozen")):
        r = json.loads(rec.read_text(encoding="utf-8"))
        out[f"{folder}/{r['labels_file']}"] = r["labels_sha256"]
        out[f"{folder}/{r['events_file']}"] = r["events_sha256"]
    tl = json.loads((PROJECT_ROOT / "data/annotation/training_labels_manifest.json").read_text(encoding="utf-8"))
    out["data/filtered/all_documents_v5.parquet"] = tl["v5"]["sha256"]
    return out


def i1_manifest() -> None:
    print("\n[I1] Манифест в git = записям")
    if not MANIFEST.is_file():
        check(False, "data/integrity_manifest.json есть")
        return
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    sizes = {g: sum(1 for e in files.values() if e["group"] == g) for g in GROUP_SIZES}
    check(sizes == GROUP_SIZES and len(files) == sum(GROUP_SIZES.values()), f"группы и число файлов ({sizes})")
    check(all(rel.startswith(PACKAGE_DIR + "/") for rel, e in files.items() if e["group"] == "sealed_package"),
          "файлы пакета — в sealed/package")
    rec = records()
    bad = [rel for rel, sha in rec.items() if files.get(rel, {}).get("sha256") != sha]
    check(not bad, f"хеши = записям в git: пакет, снимки согласия и волны 2, v5, v5 v1 ({len(rec)}; расходятся {bad})")
    rest = sorted(set(files) - set(rec))
    check(rest == [f"{PACKAGE_DIR}/agreement_v13_package_manifest.json"],
          f"без записи в git только манифест пакета (его содержание сверяет I4) ({rest})")


def synth(d: Path) -> tuple[Path, Path]:
    """Корень с девятью файлами четырёх групп и манифест к нему."""
    import integrity_manifest as im
    root = d / "root"
    files = {}
    for g, n in GROUP_SIZES.items():
        for i in range(n):
            rel = f"data/{g}/f{i}.bin"
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(bytes(range(256)) * (i + 3) + g.encode())
            files[rel] = {"group": g, "bytes": p.stat().st_size, "sha256": im.file_sha256(p)}
    man = d / "manifest.json"
    man.write_text(json.dumps({"files": files}, indent=2), encoding="utf-8")
    return root, man


def i2_require(im) -> None:
    print("\n[I2] require на синтетике")
    d = Path(tempfile.mkdtemp(prefix="integrity_"))
    try:
        root, man = synth(d)
        first = next(iter(json.loads(man.read_text(encoding="utf-8"))["files"]))
        target = root / first
        original = target.read_bytes()
        before ={p: (p.read_bytes(), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}
        try:
            n = im.require("cv", root=root, manifest=man)
        except BaseException as exc:  # noqa: BLE001
            n = f"{type(exc).__name__}: {exc}"
        check(n == 9, f"всё совпадает → проходит, 9 файлов ({n})")
        check(all(before[p] == (p.read_bytes(), p.stat().st_mtime_ns) for p in before), "файлы не тронуты (байты, mtime)")
        data = bytearray(target.read_bytes())
        data[0] ^= 1
        target.write_bytes(bytes(data))
        msg = stops(im.require, "score", root=root, manifest=man)
        check(msg is not None and first in msg and "score" in msg, f"байт изменён, размер тот же → остановка с путём и этапом ({msg})")
        target.write_bytes(bytes(data) + b"x")
        msg = stops(im.require, "final", root=root, manifest=man)
        check(msg is not None and first in msg, f"размер другой → остановка ({msg})")
        target.unlink()
        msg = stops(im.require, "select", root=root, manifest=man)
        check(msg is not None and first in msg, f"файла нет → остановка ({msg})")
        msg = stops(im.require, "chain", root=root, manifest=d / "absent.json")
        check(msg is not None and "chain" in msg, f"манифеста нет → остановка ({msg})")
        target.write_bytes(original)
        rec =json.loads(man.read_text(encoding="utf-8"))
        rec["files"] = {k: v for k, v in rec["files"].items() if v["group"] != "v5_scored_v1"}
        partial = d / "partial.json"
        partial.write_text(json.dumps(rec), encoding="utf-8")
        msg = stops(im.require, "series", root=root, manifest=partial)
        check(msg is not None and "v5_scored_v1" in msg, f"в манифесте нет группы → остановка ({msg})")
        try:
            im.require("training", root=root, manifest=man)
            unknown = False
        except ValueError:
            unknown = True
        except BaseException:  # noqa: BLE001
            unknown = False
        check(unknown, "неизвестный этап → ValueError")
    finally:
        shutil.rmtree(d, ignore_errors=True)


class Stop(Exception):
    pass


# (скрипт, argv, этап, функции, которые не должны вызываться)
STAGES = [("sentiment_run", ["cv", "--model", "tfidf_lr"], "cv", ("cv_command",)),
          ("sentiment_run", ["select"], "select", ("build_data", "select_command")),
          ("sentiment_final", ["final", "--model", "tfidf_lr"], "final", ("final_command",)),
          ("sentiment_final", ["score", "--model", "tfidf_lr"], "score", ("score_command",)),
          ("sentiment_series", ["alpha"], "series", ("alpha_command",)),
          ("sentiment_series", ["build"], "series", ("build_command",)),
          ("sentiment_chain", ["--series-dir", "x", "--out", "y"], "chain", ("run",))]


def stage_ok(mod, argv: list[str], stage: str, work: tuple[str, ...]) -> tuple[bool, str]:
    """main(argv) вызывает require(stage) до любой работы."""
    import integrity_manifest as im
    seen: list[str] = []
    called: list[str] = []

    def fake_require(s, *a, **k):
        seen.append(s)
        raise Stop

    saved_req = im.require
    saved = {name: getattr(mod, name) for name in work}
    im.require = fake_require
    for name in work:
        setattr(mod, name, lambda *a, _n=name, **k: called.append(_n))
    try:
        try:
            mod.main(argv)
            stopped = False
        except Stop:
            stopped = True
    finally:
        im.require = saved_req
        for name, fn in saved.items():
            setattr(mod, name, fn)
    return stopped and seen == [stage] and not called, f"seen {seen}, called {called}, stopped {stopped}"


def i3_stages(modules: dict | None = None) -> None:
    print("\n[I3] Этапы вызывают require до работы")
    import importlib
    for script, argv, stage, work in STAGES:
        mod = (modules or {}).get(script) or importlib.import_module(script)
        ok, why = stage_ok(mod, argv, stage, work)
        check(ok, f"{script} {argv[0]}: require('{stage}') до {', '.join(work)} ({why})")


def i4_real(im) -> None:
    print("\n[I4] Настоящие файлы")
    if not ud.requires("integrity:inputs", "test_integrity_manifest.py", "I4", check):
        return
    try:
        n = im.require("cv")
    except SystemExit as exc:
        n = str(exc)
    check(n == 9, f"require на настоящих файлах проходит ({n})")
    pre = json.loads((AGREE / "agreement_v13_preregistration.json").read_text(encoding="utf-8"))
    pkg = json.loads((PROJECT_ROOT / PACKAGE_DIR / "agreement_v13_package_manifest.json").read_text(encoding="utf-8"))
    check(pkg == pre["package"], "манифест пакета = записи package в pre-registration")
    files = json.loads(MANIFEST.read_text(encoding="utf-8"))["files"]
    listed = sorted(f"{PACKAGE_DIR}/{p.name}" for p in (PROJECT_ROOT / PACKAGE_DIR).iterdir())
    check(listed == sorted(k for k, v in files.items() if v["group"] == "sealed_package"),
          f"каждый файл sealed/package в манифесте ({len(listed)})")
    writable = [rel for rel, e in files.items() if e["group"] in ("sealed_package", "frozen_labels")
                and os.stat(PROJECT_ROOT / rel).st_mode & stat.S_IWRITE]
    check(not writable, f"файлы пакета и снимков только для чтения (доступны для записи: {writable})")


MUTANTS = [  # (имя, файл, якорь, замена, группа)
    ("хеш не сверяется", MODULE, "        if sha != entry[\"sha256\"]:", "        if False:", "I2"),
    ("нет файла — не расхождение", MODULE, "            out.append(f\"{rel}: нет файла\")\n", "", "I2"),
    ("группы не проверяются", MODULE, "    if missing_groups:", "    if False:", "I2"),
    ("тест цепочки без проверки", SCRIPTS / "sentiment_chain.py", "    im.require(\"chain\")\n", "", "I3"),
    ("ряды без проверки", SCRIPTS / "sentiment_series.py", "    im.require(\"series\")\n", "", "I3"),
]


def n_mutants() -> None:
    global FAILURES, QUIET
    print("\n[N] Мутанты")
    for name, path, anchor, repl, group in MUTANTS:
        src = path.read_text(encoding="utf-8")
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        saved_mod = sys.modules.get(path.stem)
        try:
            mut = load_source(path, src.replace(anchor, repl), path.stem)
            if group == "I2":
                i2_require(mut)
            else:
                i3_stages({path.stem: mut})
            caught = bool(FAILURES)
        except Exception:  # noqa: BLE001 - упавший мутант тоже пойман
            caught = True
        finally:
            FAILURES, QUIET = saved, False
            if saved_mod is not None:
                sys.modules[path.stem] = saved_mod
            else:
                sys.modules.pop(path.stem, None)
        check(caught, f"мутант «{name}» пойман")


def main() -> None:
    print("манифест целостности: запечатанный пакет, снимки меток, v5, v5 v1 — перед каждым этапом")
    FAILURES.clear()
    i1_manifest()
    if not MODULE.exists():
        check(False, f"{MODULE.name} есть")
    else:
        import integrity_manifest as im
        i2_require(im)
        i3_stages()
        i4_real(im)
        n_mutants()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs data/ files that are not in this release")
def test_integrity_manifest() -> None:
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
