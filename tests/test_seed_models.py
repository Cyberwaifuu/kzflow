# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

import relevance_v0 as rv  # noqa: E402
import sentiment_cv as sc  # noqa: E402
import sentiment_final as sf  # noqa: E402
import sentiment_finetune as ft  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "dev" / "seed_models.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except (Exception, SystemExit):  # noqa: BLE001
        return True
    return False


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("seed_models_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def mods(calls: list) -> types.SimpleNamespace:
    """Копия модулей: make_ft_trainer записывает аргументы, load_classifier - сид головы."""
    def make(name, *, epochs=sc.FT_EPOCHS, max_len=sc.FT_MAX_LEN, device="cpu", seed=sc.FOLD_SEED, load_model=None, load_tokenizer=None):
        calls.append({"name": name, "epochs": epochs, "max_len": max_len, "device": device, "seed": seed, "load_model": load_model, "load_tokenizer": load_tokenizer})
        return lambda u_fit, u_val: None
    head: list = []
    fake_ft = types.SimpleNamespace(load_classifier=lambda name, *, seed=ft.SEED: head.append(seed) or name, SEED=ft.SEED)
    fake_sc = types.SimpleNamespace(make_ft_trainer=make, FOLD_SEED=sc.FOLD_SEED, FT_MAX_LEN=sc.FT_MAX_LEN)
    def builder(name, *, epochs, device, max_len=sc.FT_MAX_LEN, load_model=None, load_tokenizer=None):
        return sf.Builder("neural", None, None, trainer=make(name, epochs=epochs, max_len=max_len, device=device, load_model=load_model, load_tokenizer=load_tokenizer))
    return types.SimpleNamespace(sc=fake_sc, ft=fake_ft, sf=types.SimpleNamespace(ft_builder=builder, Builder=sf.Builder), sr=types.SimpleNamespace(FT_NAMES={"xlmr_ft": "x"}), head=head)


def h1_seed(a) -> None:
    check(a.SEEDS == (20261102, 20261103) and a.DEFAULT_SEED == 42 == sc.FOLD_SEED == ft.SEED, "сиды записаны; сид 42 = FOLD_SEED = SEED")
    calls: list = []
    m = mods(calls)
    a.seeded_builder(m, {"ft_epochs": 4}, "mps", a.DEFAULT_SEED)
    base, seeded = calls[0], calls[-1]
    check(all(base[k] == seeded[k] for k in ("name", "epochs", "max_len", "device", "seed", "load_tokenizer")) and seeded["seed"] == 42, "сид 42: те же аргументы тренера")
    seeded["load_model"]("x")
    check(m.head == [42], "сид 42: голова с сидом SEED")
    calls2: list = []
    m2 = mods(calls2)
    a.seeded_builder(m2, {"ft_epochs": 4}, "mps", 20261102)
    calls2[-1]["load_model"]("x")
    check(calls2[-1]["seed"] == 20261102 and m2.head == [20261102], "другой сид: и тренер, и голова")
    check(calls2[-1]["epochs"] == 4 and calls2[-1]["device"] == "mps", "настройки те же")


def _final(d: Path, sd: dict, temp: float = 1.25) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    torch.save(sd, d / "model.pt")
    (d / "final.json").write_text(json.dumps({"temperature": temp, "weights": [1.0, 2.0, 3.0], "docs": 722, "units": 800}), encoding="utf-8")
    return d


def h2_compare(a) -> None:
    sd = {"a": torch.tensor([1.0, 2.0]), "b": torch.tensor([[3.0]])}
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        ref = _final(t / "ref", sd)
        r = a.compare_models(_final(t / "same", {k: v.clone() for k, v in sd.items()}), ref)
        check(r["exact"] and r["tensors"] == 2 and r["differing_tensors"] == 0 and r["max_abs_diff"] == 0.0, "те же тензоры и температура: точно")
        bit = sd["a"].clone()
        bit[0] = torch.nextafter(bit[0], torch.tensor(9.0))
        r = a.compare_models(_final(t / "bit", {**sd, "a": bit}), ref)
        check(not r["exact"] and r["differing_tensors"] == 1 and r["max_abs_diff"] > 0, "отличие в последнем бите: не точно, разность показана")
        check(not a.compare_models(_final(t / "key", {"a": sd["a"]}), ref)["exact"], "другой набор ключей: не точно")
        check(not a.compare_models(_final(t / "temp", sd, temp=1.5), ref)["exact"], "другая температура: не точно")


def h3_order(a) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        check(raises(a.require_default_exact, d), "сверки нет: сиды не обучаются")
        (d / a.VERIFY_NAME).write_text(json.dumps({"exact": False}), encoding="utf-8")
        check(raises(a.require_default_exact, d), "сверка не точная: сиды не обучаются")
        (d / a.VERIFY_NAME).write_text(json.dumps({"exact": True}), encoding="utf-8")
        check(not raises(a.require_default_exact, d), "сверка точная: можно")
    check(a.seed_dir(Path("/x"), 42) == Path("/x/seed42"), "каталог сида")


def h4_report(a) -> None:
    n = 120
    r = np.random.default_rng(3)
    lab = r.integers(-1, 2, n)
    other = np.where(r.random(n) < 0.8, lab, r.integers(-1, 2, n))
    layer = np.where(np.arange(n) % 2 == 0, "mass", "blogger")
    f = pd.DataFrame({"o_rel": ["economic"] * n, "c_rel": ["economic"] * n, "o_sent": lab, "c_sent": other, "layer": layer})
    s = lab * 0.5 + (layer == "blogger") * 0.2
    onehot = np.column_stack([(lab == -1) * 0.8 + 0.1, (lab == 0) * 0.8 + 0.1, (lab == 1) * 0.8 + 0.1])
    q = np.roll(onehot, 1, axis=1)
    got = a.check_row(f, s, onehot, q)
    own, cod = got["annotators"]["owner"], got["annotators"]["coder2"]
    check(set(got["annotators"]) == {"owner", "coder2"} and abs(own["kappa_argmax_p"] - 1) < 1e-12 and cod["kappa_argmax_p"] < 1, "κ по p против обоих разметчиков, разметчики различаются")
    check(own["kappa_argmax_q"] < 0.5, "κ по q считается отдельно")
    check(abs(cod["mse_s"] - float(np.mean((other - s) ** 2))) < 1e-12, "MSE против второго разметчика")
    m = (layer == "mass") & (other == 1)
    mo = (layer == "mass") & (lab == 1)
    check(got["mass_plus1"]["coder2"]["n"] == int(m.sum()) and abs(got["mass_plus1"]["coder2"]["mean"] - float(s[m].mean())) < 1e-12 and got["mass_plus1"]["owner"]["n"] == int(mo.sum()), "mass +1: только масса, по меткам каждого разметчика")
    check(got["documents"] == n, "число документов")
    check(raises(a.assert_blind_ids, {"x": "doc-1"}, ["doc-1"]) and not raises(a.assert_blind_ids, got, ["doc-1"]), "идентификатор в сводке — отказ; сводка — только агрегаты")


GROUPS = (("H1 сид", h1_seed), ("H2 сверка", h2_compare), ("H3 порядок", h3_order), ("H4 отчёт", h4_report))
MUTANTS = [("сид только тренера", "load_model=lambda name: mods.ft.load_classifier(name, seed=seed), ", "", h1_seed),
           ("голова со старым сидом", "mods.ft.load_classifier(name, seed=seed)", "mods.ft.load_classifier(name)", h1_seed),
           ("тренер без сида", "seed=seed, load_model", "load_model", h1_seed),
           ("другие сиды", "SEEDS = (20261102, 20261103)", "SEEDS = (1, 2)", h1_seed),
           ("сверка с допуском", "same = a_.tobytes() == b_.tobytes()", "same = bool(np.allclose(a_, b_))", h2_compare),
           ("температура не сверяется", 'and t_same', '', h2_compare),
           ("ключи не сверяются", "exact = set(a_sd) == set(b_sd)", "exact = True", h2_compare),
           ("сиды без сверки", 'if not rec.get("exact"):', "if False:", h3_order),
           ("только один разметчик", '("owner", "o_sent"), ("coder2", "c_sent")', '("owner", "o_sent"), ("coder2", "o_sent")', h4_report),
           ("mass +1 по всем слоям", 'layer == "mass"', 'layer == layer', h4_report)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Варианты итоговой модели с другим сидом")
    for name, g in GROUPS:
        print(f"\n[{name}]")
        g(a)
    print("\n[N мутанты]")
    for name, anchor, repl, g in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз")
            continue
        m = load(src.replace(anchor, repl))
        SINK = []
        try:
            g(m)
            caught = not all(SINK)
        except Exception:  # noqa: BLE001
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_seed_models() -> None:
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
