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
import parquet_io as pio  # noqa: E402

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
    pio.to_parquet(pd.DataFrame(rows), v5, index=False)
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


def b6_determinism(bm) -> None:
    import numpy as np
    base = np.array([[0.1, 0.2, 0.3], [1.0, -1.0, 0.5]], dtype=np.float32)
    outs = iter([base, base.copy(), base + np.float32(0.001)])

    def train():
        return {"train_s": 0.0, "infer_s": 0.0, "loss": 0.75, "logits": next(outs)}
    rounds = bm.run_rounds(lambda: None, train, min_seconds=0.0, min_rounds=3)
    sha = hashlib.sha256(np.ascontiguousarray(base, dtype=np.float32).tobytes()).hexdigest()
    check([r.get("ft_logits_sha256") for r in rounds][:2] == [sha, sha] and rounds[2]["ft_logits_sha256"] != sha,
          "B6 SHA-256 логитов (байты float32) = литералу; изменённые логиты — другой хэш")
    diffs = [r.get("ft_logits_max_abs_diff_r1") for r in rounds]
    check(diffs[:2] == [0.0, 0.0] and abs(diffs[2] - 0.001) < 1e-6, f"B6 отличие от раунда 1: {diffs}")
    check(all(r.get("ft_train_loss") == 0.75 for r in rounds) and all("logits" not in r for r in rounds),
          "B6 потеря записана; сырые логиты в JSON не пишутся")
    d = bm.summarize(rounds).get("determinism", {})
    check(d.get("later_rounds") == 2 and d.get("later_rounds_identical_to_r1") == 1 and d.get("distinct_logits_sha256") == 2
          and abs(d.get("max_abs_diff_r1", 0) - 0.001) < 1e-6 and d.get("ft_train_loss_range") == [0.75, 0.75],
          f"B6 сводка: из 2 последующих раундов 1 совпал с раундом 1, наибольшее отличие 0.001 ({d})")
    check("determinism" not in bm.summarize([{p: 1.0 for p in bm.PARTS}]), "B6 без логитов — сводки повторяемости нет")


def b7_reset(bm) -> None:
    from unittest import mock

    import numpy as np
    import torch

    import relevance_encoders as renc
    import sentiment_finetune as sf
    seeds = []

    class Enc:
        max_seq_length = 0

        def to(self, device):
            return self

        def encode(self, *a, **k):
            pass

    class Model:
        def __init__(self):
            self.w = 0.0

        def to(self, device):
            return self

        def gradient_checkpointing_enable(self, **k):
            pass

        def state_dict(self):
            return {"w": torch.tensor(self.w)}

        def load_state_dict(self, sd):
            self.w = float(sd["w"])

    class Tok:
        pad_token_id = 0

        def __call__(self, t, **k):
            return {"input_ids": [1, 2, 3]}
    model = Model()

    def epoch(m, *a, **k):
        m.w += 1.0
        return {"loss_weighted_mean": m.w, "optimizer_steps": 1}
    real_seed = torch.manual_seed
    patches = [mock.patch.object(renc, "load_encoder", lambda name: Enc()), mock.patch.object(sf, "load_tokenizer", lambda n: Tok()),
               mock.patch.object(sf, "load_classifier", lambda n: model), mock.patch.object(sf, "apply_freeze", lambda m, f: None),
               mock.patch.object(sf, "make_optimizer", lambda m: None), mock.patch.object(sf, "train_epoch", epoch),
               mock.patch.object(sf, "predict_logits", lambda m, ids, pad, **k: np.full((len(ids), 3), m.w, dtype=np.float32)),
               mock.patch.object(torch, "manual_seed", lambda s: seeds.append(s) or real_seed(s))]
    for p in patches:
        p.start()
    try:
        _, train, _ = bm.real_parts(["т"] * 40, "cpu")
        r1, r2 = train(), train()
    finally:
        for p in patches:
            p.stop()
    check(r1["loss"] == r2["loss"] and np.array_equal(r1["logits"], r2["logits"]),
          f"B7 каждый раунд — с одного начального состояния: потери {r1['loss']} и {r2['loss']}")
    check(seeds.count(sf.SEED) >= 2, f"B7 seed {sf.SEED} задаётся в каждом раунде ({seeds})")


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    cases = [("снято условие времени", "    while time.perf_counter() - t0 < min_seconds or len(rounds) < min_rounds:",
              "    while len(rounds) < 1:", b1_rounds),
             ("раунд без сброса состояния", "        model.load_state_dict(init_state)\n", "", b7_reset),
             ("раунд без seed", "        torch.manual_seed(sf.SEED)\n", "", b7_reset)]
    for i, (name, anchor, repl, group) in enumerate(cases):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            group(load(f"bm_mut{i}", src.replace(anchor, repl)))
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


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
                      ("B5 окружение", lambda: b5_environment(bm)), ("B6 повторяемость логитов", lambda: b6_determinism(bm)),
                      ("B7 сброс состояния в каждом раунде", lambda: b7_reset(bm)), ("N1 мутанты", n1_mutants)):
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
