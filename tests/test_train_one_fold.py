# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

import sentiment_cv as sc  # noqa: E402
import sentiment_run as sr  # noqa: E402
import test_sentiment_run as tr  # noqa: E402

FAILURES: list[str] = []
IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}
MACHINE = {"os": "Darwin", "machine": "arm64", "processor": "arm"}


def check(condition: bool, label: str) -> None:
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def raises(fn, *a, **k) -> str | None:
    try:
        fn(*a, **k)
    except Exception as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def _data():
    units, docs = sr.on_topic_units(tr.synth_joined())
    docs = docs.reset_index(drop=True)
    return units, docs, sc.sentiment_folds(docs), None, {"labels_manifest_sha256": "L" * 64, "v5_rows": 0}


class Spy:
    """Подмена make_ft_tp: записывает конфигурацию и единицы каждого вызова, отдаёт постоянные вероятности."""

    def __init__(self):
        self.config, self.calls = [], []

    def make(self, name, **kw):
        self.config.append((name, kw))

        def tp(u_fit, u_val, u_te):
            self.calls.append((u_fit["unit_id"].tolist(), u_val["unit_id"].tolist(), u_te["unit_id"].tolist()))
            q = lambda n: np.tile([0.2, 0.3, 0.5], (n, 1))  # noqa: E731
            return q(len(u_val)), q(len(u_te)), np.ones(3), 0.1
        return tp


def _cv_path(data, model="xlmr_ft", device="mps", seed=None):
    spy = Spy()
    units, docs, folds = data[:3]
    with mock.patch.object(sc, "make_ft_tp", spy.make):
        if seed is None:
            sr.run_candidate(model, units, docs, folds, None, device=device, settings=sr.model_settings(model, None),
                             e5_store=Path("нет"), machine=MACHINE)
        else:
            with mock.patch.object(sc, "neural_split", lambda u, d, s=seed, f=sc.neural_split: f(u, d, seed)):
                sr.run_candidate(model, units, docs, folds, None, device=device, settings=sr.model_settings(model, None),
                                 e5_store=Path("нет"), machine=MACHINE)
    return spy


def _script(t1, d: Path, data, fold=0, label="a", model="xlmr_ft", device="mps"):
    spy = Spy()
    with mock.patch.object(sc, "make_ft_tp", spy.make), mock.patch.object(t1.rv, "run_identity", lambda *a, **k: IDENT):
        out = t1.train_fold(model, fold=fold, device=device, threads=None, e5_store=Path("нет"), out_dir=d, label=label, data=data)
    return spy, out


def t1_same_as_cv(t1, d: Path) -> None:
    print("\n[T1] Фолд 0 = фолду 0 в CV")
    data = _data()
    cv = _cv_path(data)
    spy, _ = _script(t1, d / "t1", data)
    check(len(cv.calls) == 5 and len(spy.calls) == 1, f"CV обучает 5 фолдов, скрипт один: {len(cv.calls)}, {len(spy.calls)}")
    check(spy.calls[0] == cv.calls[0], "единицы обучения, валидации и теста, их порядок = фолду 0 в CV")
    check(spy.config[0] == cv.config[0], f"конфигурация и устройство = CV: {spy.config[0]}")
    check(sr.model_settings("xlmr_ft", None)["ft_epochs"] == sc.FT_EPOCHS, "настройки CV без смоука")
    other = _script(t1, d / "t1b", data, fold=1, label="b")[0]
    check(other.calls[0] != cv.calls[0] and other.calls[0] == cv.calls[1], "отрицательный контроль: фолд 1 другой и равен фолду 1 в CV")
    moved = _cv_path(data, seed=sc.FOLD_SEED + 1)
    check(moved.calls[0] != spy.calls[0], "отрицательный контроль: другой сид сплита ловится")


def t2_output(t1, d: Path) -> None:
    print("\n[T2] Запись")
    data = _data()
    spy, out = _script(t1, d / "t2", data)
    rec = json.loads(Path(out).read_text(encoding="utf-8"))
    n = int((np.asarray(data[2]) == 0).sum())
    check(rec["fold"] == 0 and rec["model"] == "xlmr_ft" and rec["device"] == "mps" and len(rec["p"]) == n == len(rec["test_doc_ids"]),
          f"фолд, модель, устройство, строки {n}")
    check(rec["settings"] == sr.model_settings("xlmr_ft", None) and rec["run_identity"] == IDENT, "настройки и коммит записаны")
    check("TypeError" not in str(raises(json.loads, Path(out).read_text(encoding="utf-8"))) and len(rec["sha256_p"]) == 64, "sha256 вероятностей записан")
    check("FileExistsError" in str(raises(_script, t1, d / "t2", data)), "существующий выход не перезаписывается")
    with mock.patch.object(t1.rv, "run_identity", lambda *a, **k: {**IDENT, "code_clean": False}):
        err = raises(t1.train_fold, "xlmr_ft", fold=0, device="mps", threads=None, e5_store=Path("нет"), out_dir=d / "t2x", label="x", data=data)
    check("StaleArtifact" in str(err), "незакоммиченный код → отказ, как у CV")
    check(raises(_script, t1, d / "t2f", data, fold=7, label="f") is not None, "фолда нет → отказ")


def t3_outside(t1, d: Path) -> None:
    print("\n[T3] Вне корня выходов CV")
    data = _data()
    for bad in (sr.OUT_DIR, sr.OUT_DIR / "sub", sr.PARTS_DIR, sr.OUT_DIR / "a" / ".." / "b"):
        err = raises(t1.train_fold, "xlmr_ft", fold=0, device="mps", threads=None, e5_store=Path("нет"), out_dir=bad, label="x", data=data)
        check("ValueError" in str(err) and "CV" in str(err), f"{bad.name}: отказ")
    _, out = _script(t1, d / "t3", data)
    check(not str(Path(out).resolve()).startswith(str(sr.OUT_DIR.resolve())), "выход вне корня")
    check(Path(out).name.startswith("onefold_") and not Path(out).name.startswith("oof_"),
          f"имя не похоже на OOF, select ищет oof_<модель>.json: {Path(out).name}")


def t4_compare(t1, d: Path) -> None:
    print("\n[T4] Сравнение двух запусков")
    data = _data()
    _, a = _script(t1, d / "t4", data, label="r1")
    _, b = _script(t1, d / "t4", data, label="r2")
    r = t1.compare(Path(a), Path(b))
    check(r["bitwise"] is True and r["n"] > 0, f"одинаковые запуски: {r}")
    rec = json.loads(Path(b).read_text(encoding="utf-8"))
    rec["p"][0][0] = float(np.nextafter(rec["p"][0][0], 1.0))
    c = d / "t4" / "changed.json"
    c.write_text(json.dumps(rec), encoding="utf-8")
    r = t1.compare(Path(a), c)
    check(r["bitwise"] is False and r["differing_values"] == 1, f"отличие в один ULP ловится: {r['differing_values']}")
    rec2 = json.loads(Path(b).read_text(encoding="utf-8"))
    rec2["fold"] = 1
    c.write_text(json.dumps(rec2), encoding="utf-8")
    check("ValueError" in str(raises(t1.compare, Path(a), c)), "разные фолды не сравниваются")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("Один фолд одного кандидата")
    print("=" * 78)
    d = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="one_fold_"))
    try:
        import train_one_fold as t1
    except ImportError as exc:
        check(False, f"train_one_fold импортируется ({exc})")
    else:
        t1_same_as_cv(t1, d)
        t2_output(t1, d)
        t3_outside(t1, d)
        t4_compare(t1, d)
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_train_one_fold(tmp_path: Path) -> None:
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
