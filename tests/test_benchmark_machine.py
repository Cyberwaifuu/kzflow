# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "dev" / "benchmark_machine.py"
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

FAILURES: list[str] = []
QUIET = False


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    if not QUIET:
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn):
    try:
        fn()
    except Exception as exc:  # noqa: BLE001
        return exc
    return None


def load(name: str, text: str | None = None):
    path = SCRIPT
    if text is not None:
        path = Path(tempfile.mkdtemp(prefix="bm_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def b1_rounds(bm) -> None:
    def encode():
        time.sleep(0.02)

    def train():
        time.sleep(0.03)
        return {"train_s": 0.02, "infer_s": 0.01}
    t0 = time.perf_counter()
    rounds = bm.run_rounds(encode, train, min_seconds=0.3, min_rounds=2)
    took = time.perf_counter() - t0
    check(len(rounds) >= 2 and took >= 0.3, f"B1 раундов {len(rounds)}, прошло {took:.2f} с ≥ 0.3")
    keys = {"round", "labse_s", "ft_train_s", "ft_infer_s", "round_s", "elapsed_s"}
    check(all(keys <= set(r) for r in rounds), "B1 у раунда — время каждой части")
    check(all(r["labse_s"] >= 0.02 and r["round_s"] >= r["labse_s"] for r in rounds), "B1 время частей измерено")
    check([r["round"] for r in rounds] == list(range(1, len(rounds) + 1)) and rounds[-1]["elapsed_s"] >= 0.3,
          "B1 раунды по порядку; последний закончился после min_seconds")
    one = bm.run_rounds(lambda: None, lambda: {"train_s": 0.0, "infer_s": 0.0}, min_seconds=0.0, min_rounds=3)
    check(len(one) == 3, "B1 при нулевом времени — ровно min_rounds раундов")


def b2_summary(bm) -> None:
    rounds = [{"round": i + 1, "labse_s": v, "ft_train_s": t, "ft_infer_s": 1.0, "round_s": v + t + 1.0, "elapsed_s": 0}
              for i, (v, t) in enumerate([(10.0, 20.0), (12.0, 22.0), (14.0, 30.0)])]
    s = bm.summarize(rounds)
    check(s["labse_s"] == {"first": 10.0, "last": 14.0, "median": 12.0, "min": 10.0, "max": 14.0, "last_over_first": 1.4},
          f"B2 LaBSE: {s['labse_s']}")
    check(s["ft_train_s"]["median"] == 22.0 and s["ft_train_s"]["last_over_first"] == 1.5, "B2 эпоха тональности")


def b3_list(bm, base: Path) -> None:
    rows = [{"doc_id": f"{lay}:{i}", "actor_type": lay, "word_count": w, "text": f"text {lay} {i}"}
            for lay in ("government", "blogger", "mass") for i, w in enumerate([5, 40, 60, 80, 100, 120, 300, 90])]
    v5 = base / "v5.parquet"
    pd.DataFrame(rows).to_parquet(v5, index=False)
    out = base / "ids.json"
    rec = bm.make_list(v5, out, n=9, seed=1, words=(30, 250))
    saved = json.loads(out.read_text(encoding="utf-8"))
    check(sorted(saved) == ["doc_ids", "n", "rule", "seed"] and len(saved["doc_ids"]) == 9, "B3 в файле только id и правило")
    layers = pd.Series([d.split(":")[0] for d in saved["doc_ids"]]).value_counts().to_dict()
    wc = {r["doc_id"]: r["word_count"] for r in rows}
    check(layers == {"government": 3, "blogger": 3, "mass": 3} and all(30 <= wc[d] <= 250 for d in saved["doc_ids"]),
          f"B3 поровну по слоям, длина в границах: {layers}")
    out2 = base / "ids2.json"
    bm.make_list(v5, out2, n=9, seed=1, words=(30, 250))
    check(json.loads(out2.read_text(encoding="utf-8"))["doc_ids"] == rec["doc_ids"], "B3 тот же seed — тот же список")
    check(isinstance(raises(lambda: bm.make_list(v5, out, n=9, seed=1, words=(30, 250))), FileExistsError),
          "B3 запись поверх списка — отказ")
    ids, texts = bm.load_texts(out, v5)
    check(ids == saved["doc_ids"] and texts == [f"text {d.split(':')[0]} {d.split(':')[1]}" for d in ids],
          "B3 тексты — в порядке списка")
    bad = base / "bad.json"
    bad.write_text(json.dumps({"rule": "t", "seed": 1, "n": 1, "doc_ids": ["nope:1"]}), encoding="utf-8")
    check(isinstance(raises(lambda: bm.load_texts(bad, v5)), ValueError), "B3 документа нет в v5 — отказ")


def b4_device(bm) -> None:
    import torch
    mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    check(bm.resolve_device("auto") == ("mps" if mps else "cpu") and bm.resolve_device("cpu") == "cpu",
          f"B4 auto → {'mps' if mps else 'cpu'}")
    if not mps:
        check(isinstance(raises(lambda: bm.resolve_device("mps")), RuntimeError), "B4 mps без MPS — отказ")


def b5_environment(bm) -> None:
    env = bm.environment("cpu", threads=None)
    keys = {"os", "os_release", "machine", "python", "torch", "transformers", "sentence_transformers", "device",
            "torch_threads", "cpu_count", "git_commit", "git_dirty"}
    check(keys <= set(env) and env["device"] == "cpu", f"B5 окружение: нет {sorted(keys - set(env))}")
    texts = ["а", "b c"]
    want = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode("utf-8")).hexdigest()
    check(bm.texts_sha256(texts) == want, "B5 SHA-256 входов = литералу (JSON-список текстов, UTF-8)")


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    anchor = "    while time.perf_counter() - t0 < min_seconds or len(rounds) < min_rounds:"
    if src.count(anchor) != 1:
        check(False, f"N1 якорь встречается {src.count(anchor)} раз, нужен 1")
        return
    saved, FAILURES, QUIET = FAILURES, [], True
    try:
        b1_rounds(load("bm_mut", src.replace(anchor, "    while len(rounds) < 1:")))
        caught = bool(FAILURES)
    finally:
        FAILURES, QUIET = saved, False
    check(caught, "N1 мутант «снято условие времени» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    base = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="benchmark_"))
    print("=" * 78)
    print("benchmark_machine: раунды, сводка, список документов, окружение")
    print("=" * 78)
    check(SCRIPT.is_file(), "scripts/dev/benchmark_machine.py есть")
    if FAILURES:
        raise AssertionError("провалено проверок / тексеру сәтсіз: 1")
    bm = load("benchmark_machine_t")
    for title, fn in (("B1 раунды", lambda: b1_rounds(bm)), ("B2 сводка", lambda: b2_summary(bm)),
                      ("B3 фиксированный список", lambda: b3_list(bm, base)), ("B4 устройство", lambda: b4_device(bm)),
                      ("B5 окружение", lambda: b5_environment(bm)), ("N1 мутант", n1_mutants)):
        print(f"\n[{title}]")
        fn()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_benchmark_machine(tmp_path) -> None:
    """Точка входа для pytest. / pytest үшін кіру нүктесі."""
    main(tmp_path)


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
