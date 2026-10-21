# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import tempfile
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = PROJECT_ROOT / "scripts"
for _p in (SCRIPTS, SCRIPTS / "dev"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402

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


def load(path: Path, name: str, text: str | None = None):
    if text is not None:
        path = Path(tempfile.mkdtemp(prefix="port_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


class _NoWintypes(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "ctypes.wintypes":
            raise ImportError("ctypes.wintypes недоступен (имитация macOS)")
        return None


def p1_import(renc_text: str | None = None) -> None:
    saved = sys.modules.pop("ctypes.wintypes", None)
    finder = _NoWintypes()
    sys.meta_path.insert(0, finder)
    try:
        exc = raises(lambda: load(SCRIPTS / "relevance_encoders.py", "renc_nowin", renc_text))
    finally:
        sys.meta_path.remove(finder)
        if saved is not None:
            sys.modules["ctypes.wintypes"] = saved
    check(exc is None, f"P1 relevance_encoders импортируется без ctypes.wintypes{'' if exc is None else f' ({exc})'}")


def p2_memory(renc) -> None:
    def boom(*a, **k):
        raise AssertionError("Windows API вызван вне Windows")
    with mock.patch.object(renc.sys, "platform", "darwin"), mock.patch.object(renc.ctypes, "WinDLL", boom, create=True):
        pm = raises(lambda: renc.process_memory_mb())
        out = renc.process_memory_mb() if pm is None else {}
        sm = renc.system_memory_mb() if pm is None else {}
        check(pm is None and set(out.values()) == {None} and set(sm.values()) == {None},
              f"P2 вне Windows память — None, Windows API не вызывается ({pm})")
        s = None
        try:
            with renc.MemorySampler(interval_s=0.01) as s:
                pass
        except Exception as e:  # noqa: BLE001
            check(False, f"P2 MemorySampler вне Windows падает: {e}")
        if s is not None:
            d = s.as_dict()
            check(d["peak_working_set_mb"] is None and d["samples"] >= 2, f"P2 MemorySampler: пики пустые, отсчётов {d['samples']}")
    if sys.platform == "win32":
        m = renc.process_memory_mb()
        check(isinstance(m["working_set_mb"], float) and m["working_set_mb"] > 0, "P2 в Windows — числа")


def d1_resolve(sf) -> None:
    check(sf.resolve_device("auto", mps_available=True) == "mps" and sf.resolve_device("auto", mps_available=False) == "cpu",
          "D1 auto → mps только если доступен")
    check(sf.resolve_device("cpu", mps_available=True) == "cpu" and sf.resolve_device("mps", mps_available=True) == "mps",
          "D1 cpu и mps — как заданы")
    check(isinstance(raises(lambda: sf.resolve_device("mps", mps_available=False)), RuntimeError), "D1 mps без MPS — отказ")
    check(isinstance(raises(lambda: sf.resolve_device("cuda", mps_available=True)), ValueError), "D1 неизвестное устройство — отказ")


def d2_to_device(sf) -> None:
    import torch
    batch = sf.collate([[1, 2, 3], [4, 5]], 0)
    moved = sf.to_device(batch, "meta")
    check(set(moved) == set(batch) and all(v.device.type == "meta" for v in moved.values()),
          "D2 каждый тензор батча — на заданном устройстве")
    check(all(v.device.type == "cpu" for v in sf.to_device(batch, "cpu").values()) and isinstance(moved["input_ids"], torch.Tensor),
          "D2 cpu → cpu")


class _TinyModel:
    """Модель-заглушка с интерфейсом классификатора: логиты 3 классов, обучаемый параметр."""
    def __init__(self):
        import torch
        self.w = torch.nn.Parameter(torch.zeros(3))
        self.training = True

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def __call__(self, input_ids, attention_mask):
        import torch
        logits = torch.stack([self.w + input_ids.float().mean() * 0 for _ in range(len(input_ids))])
        return type("O", (), {"logits": logits})()

    def parameters(self):
        return [self.w]


def d3_epoch_device(sf) -> None:
    import torch
    seen = []
    real = sf.to_device

    def spy(batch, device):
        seen.append((device, "input_ids" in batch))
        return real(batch, "cpu")
    model = _TinyModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    ids, y = [[1, 2], [3, 4, 5], [6], [7, 8]], np.array([0, 1, 2, 1])
    with mock.patch.object(sf, "to_device", spy):
        sf.train_epoch(model, ids, y, 0, opt, weights=np.ones(3), micro_batch=2, accum=1, device="mps")
        n_train = len(seen)
        sf.predict_logits(model, ids, 0, device="mps")
    feats_train = [d for d, is_feats in seen[:n_train] if is_feats]
    feats_infer = [d for d, is_feats in seen[n_train:] if is_feats]
    check(len(feats_train) == 2 and set(feats_train) == {"mps"} and feats_infer and set(feats_infer) == {"mps"}
          and {d for d, _ in seen} == {"mps"}, f"D3 батчи признаков (2 микробатча) и вывода — на своём устройстве ({seen})")


def d4_benchmark(bm, sf, renc) -> None:
    calls = {"to": [], "train": [], "infer": []}

    class FakeEnc:
        max_seq_length = 0

        def to(self, device):
            calls["to"].append(("enc", device))
            return self

        def encode(self, texts, **k):
            calls["infer"].append(("enc", k.get("device")))

    class FakeModel:
        def to(self, device):
            calls["to"].append(("ft", device))
            return self

        def gradient_checkpointing_enable(self, **k):
            pass

        def state_dict(self):
            return {}

        def load_state_dict(self, sd):
            pass

    class FakeTok:
        pad_token_id = 0

        def __call__(self, t, **k):
            return {"input_ids": [1, 2, 3]}
    patches = [mock.patch.object(renc, "load_encoder", lambda name: FakeEnc()),
               mock.patch.object(sf, "load_tokenizer", lambda name: FakeTok()),
               mock.patch.object(sf, "load_classifier", lambda name: FakeModel()),
               mock.patch.object(sf, "apply_freeze", lambda m, f: None),
               mock.patch.object(sf, "make_optimizer", lambda m: None),
               mock.patch.object(sf, "train_epoch", lambda *a, device="cpu", **k: calls["train"].append(device)
                                 or {"loss_weighted_mean": 1.0, "optimizer_steps": 1}),
               mock.patch.object(sf, "predict_logits", lambda *a, device="cpu", **k: calls["infer"].append(("ft", device))
                                 or np.zeros((2, 3), dtype=np.float32))]
    for p in patches:
        p.start()
    try:
        encode, train, setup = bm.real_parts(["текст"] * 40, "mps")
        encode()
        train()
    finally:
        for p in patches:
            p.stop()
    check(("ft", "mps") in calls["to"] and set(calls["train"]) == {"mps"} and ("ft", "mps") in calls["infer"],
          f"D4 модель дообучения, эпоха и вывод — на mps ({calls})")
    check(setup.get("ft_device") == "mps" and setup.get("encoder_device") == "mps", f"D4 устройство записано в setup: {setup.get('ft_device')}")


MUTANTS = [("Windows API вне Windows", SCRIPTS / "relevance_encoders.py", "    if sys.platform != \"win32\":\n        return dict.fromkeys(PROCESS_MEMORY_KEYS)",
            "    if False:\n        return dict.fromkeys(PROCESS_MEMORY_KEYS)", "renc"),
           ("auto всегда cpu", SCRIPTS / "sentiment_finetune.py", "        return \"mps\" if mps_available else \"cpu\"",
            "        return \"cpu\"", "sf_resolve"),
           ("train_epoch без устройства", SCRIPTS / "sentiment_finetune.py",
            "        feats = to_device(collate([ids[j] for j in b], pad_id), device)",
            "        feats = collate([ids[j] for j in b], pad_id)", "sf_epoch")]


def n1_mutants() -> None:
    global FAILURES, QUIET
    for i, (name, path, anchor, repl, which) in enumerate(MUTANTS):
        src = path.read_text(encoding="utf-8")
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            mod = load(path, f"port_mut{i}", src.replace(anchor, repl))
            if which == "renc":
                p2_memory(mod)
            elif which == "sf_resolve":
                d1_resolve(mod)
            else:
                d3_epoch_device(mod)
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("перенос на macOS: устройство дообучения, переносимый импорт и память")
    print("=" * 78)
    import benchmark_machine as bm
    import relevance_encoders as renc
    import sentiment_finetune as sf
    for title, fn in (("P1 импорт без ctypes.wintypes", lambda: p1_import()), ("P2 память вне Windows", lambda: p2_memory(renc)),
                      ("D1 выбор устройства", lambda: d1_resolve(sf)), ("D2 to_device", lambda: d2_to_device(sf)),
                      ("D3 эпоха и вывод на устройстве", lambda: d3_epoch_device(sf)),
                      ("D4 бенчмарк", lambda: d4_benchmark(bm, sf, renc)), ("N1 мутанты", n1_mutants)):
        print(f"\n[{title}]")
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            check(False, f"{title}: {type(exc).__name__}: {exc}")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_device_and_portability(tmp_path) -> None:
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
