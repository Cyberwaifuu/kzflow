# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "sentiment_run.py"
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import parquet_io as pio  # noqa: E402

FAILURES: list[str] = []
QUIET = False
IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}
MACHINE = {"os": "Windows", "machine": "AMD64", "processor": "x86 test"}
WORDS = {-1: ("плохо", "кризис", "долг"), 0: ("отчёт", "данные", "встреча"), 1: ("рост", "успех", "доход")}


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
        path = Path(tempfile.mkdtemp(prefix="srun_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def synth_joined() -> pd.DataFrame:
    """Метки + колонки v5 + группа: 3 источника x 3 слоя x 3 метки x 4, каждый 9-й parallel, каждый 7-й off_topic."""
    rows, i = [], 0
    for src in ("gold", "recall", "wave2"):
        for layer in ("government", "blogger", "mass"):
            for y in (-1, 0, 1):
                for k in range(4):
                    off = i % 7 == 0
                    par = i % 9 == 0
                    words = " ".join(WORDS[y][(k + j) % 3] for j in range(4))
                    text = (f"Бұл қазақ тіліндегі ұзын мәтін: экономика, бюджет және салықтар туралы жаңалықтар бүгін "
                            f"жарияланды.\n\nЭто русский текст о новостях экономики: {words}, сегодня опубликованы."
                            if par else words)
                    rows.append({"doc_id_v3": f"d{i:03d}", "label_source": src, "actor_type": layer, "label_sentiment": y,
                                 "label_topic": json.dumps(["off_topic"] if off else ["budget"]), "on_topic": not off,
                                 "lang_v5": "parallel" if par else "ru", "text": text, "group": f"g{i // 2:03d}",
                                 "design_weight": 10.0 + i if src == "wave2" else np.nan})
                    i += 1
    return pd.DataFrame(rows)


def u1_units(sr) -> None:
    joined = synth_joined()
    units, docs = sr.on_topic_units(joined)
    on = joined[joined["on_topic"]]
    check(set(docs["doc_id_v3"]) == set(on["doc_id_v3"]) and len(docs) == len(on), "U1 только on-topic документы")
    par = on.loc[on["lang_v5"] == "parallel", "doc_id_v3"]
    halves = units[units["doc_id_v3"].isin(par)]
    check(len(par) > 0 and len(halves) == 2 * len(par) and set(halves["half"]) == {"kz", "ru"}
          and halves.groupby("doc_id_v3")[["y", "group"]].nunique().max().max() == 1,
          "U1 parallel → две единицы с меткой и группой документа")
    check((docs.set_index("doc_id_v3")["y"] == on.set_index("doc_id_v3")["label_sentiment"]).all()
          and docs["doc_id_v3"].is_unique and "design_weight" in docs, "U1 y = label_sentiment; документ — одна строка с весом")
    bad = joined.copy()
    bad.loc[bad.index[1], "label_sentiment"] = np.nan
    check(isinstance(raises(lambda: sr.on_topic_units(bad)), ValueError), "U1 on-topic без метки → ValueError")


def lr_setup(sr):
    import sentiment_cv as sc
    units, docs = sr.on_topic_units(synth_joined())
    docs = docs.reset_index(drop=True)
    return sc, units, docs, sc.sentiment_folds(docs)


def u2_parts(sr) -> None:
    from sklearn.base import BaseEstimator, ClassifierMixin
    sc, units, docs, folds = lr_setup(sr)
    fits = []

    class Spy(BaseEstimator, ClassifierMixin):
        def fit(self, X, y):
            fits.append(1)
            self.m_ = sc.make_tfidf_lr().fit(X, y)
            self.classes_ = self.m_.classes_
            return self

        def predict_proba(self, X):
            return self.m_.predict_proba(X)
    d = Path(tempfile.mkdtemp(prefix="srun_parts_"))
    settings = {"model": "tfidf_lr"}

    def run(ident=IDENT, machine=MACHINE, st=settings):
        parts = sr.FoldParts(d, "tfidf_lr", ident, machine, st, "cpu")
        return sc.run_lr(units, docs, folds, lambda u: u["text"].tolist(), Spy, parts=parts)
    first = run()
    n_first = len(fits)
    check(len(list(d.glob("tfidf_lr_fold*.json"))) == 5 and n_first == 5 * 6, f"U2 первый прогон: 5 частей, {n_first} подгонок")
    again = run()
    check(len(fits) == n_first and np.array_equal(again.p, first.p) and np.array_equal(again.p_dec, first.p_dec)
          and all(v["reused"] for v in again.folds.values()), "U2 повтор: ни одной подгонки, те же p, все части переиспользованы")
    for what, kw in (("другая машина", {"machine": {**MACHINE, "processor": "arm"}}),
                     ("другой коммит", {"ident": {**IDENT, "git_commit": "e" * 40}}),
                     ("другие настройки", {"st": {"model": "tfidf_lr", "max_epochs": 1}})):
        before = len(fits)
        out = run(**kw)
        check(len(fits) == before + 30 and not any(v["reused"] for v in out.folds.values()), f"U2 {what} → пересчёт всех фолдов")
    run()
    part = d / "tfidf_lr_fold0.json"
    rec = json.loads(part.read_text(encoding="utf-8"))
    rec["test_doc_ids"] = rec["test_doc_ids"][::-1]
    part.write_text(json.dumps(rec), encoding="utf-8")
    check(isinstance(raises(run), ValueError), "U2 другие документы фолда → ValueError")


def u3_neural_timing(sr) -> None:
    sc, units, docs, folds = lr_setup(sr)

    def tp(u_fit, u_val, u_te):
        q = np.full((len(u_val), 3), 1 / 3)
        return q, np.full((len(u_te), 3), 1 / 3), np.ones(3), 0.25
    out = sc.run_neural(units, docs, folds, tp)
    check(sorted(out.folds) == [0, 1, 2, 3, 4] and all(v["infer_s"] == 0.25 and v["test_units"] > 0 for v in out.folds.values()),
          "U3 run_neural: время вывода из train_predict и число единиц внешнего фолда в сведениях фолда")


def fake_oof(sr, d: Path, name: str, docs: pd.DataFrame, folds, *, machine=MACHINE, ident=IDENT, seed=0,
             fold_devices: dict | None = None) -> Path:
    """fold_devices: фолд -> устройство переиспользованной части (в сведениях фолда); остальные посчитаны сейчас."""
    import sentiment_cv as sc
    rng = np.random.default_rng(seed)
    y = sc.label_index(docs["y"])
    p = np.full((len(docs), 3), 0.1)
    p[np.arange(len(docs)), y] = 0.8
    p = 0.7 * p + 0.3 * rng.dirichlet(np.ones(3), len(docs))
    info = {f: {"seconds": 1.0, "infer_s": 0.5, "test_units": 10, "reused": False} for f in range(5)}
    for f, dev in (fold_devices or {}).items():
        info[f] = {**info[f], "reused": True, "device": dev}
    out = sc.CVOut(p, p, {f: 1.0 for f in range(5)}, 1.0, info)
    env = {**machine, "python": "3.14", "torch": "x", "transformers": "x", "sklearn": "x", "numpy": "x", "device": "cpu",
           "torch_threads": 4, "cpu_count": 4}
    return sr.write_oof(d / f"oof_{name}.json", name, out, docs, folds, identity=ident, environment=env,
                        settings={"model": name}, labels_sha="ab" * 32, v5_units=1000)


def u4_oof(sr) -> None:
    _, units, docs, folds = lr_setup(sr)
    d = Path(tempfile.mkdtemp(prefix="srun_oof_"))
    path = fake_oof(sr, d, "tfidf_lr", docs, folds)
    rec = json.loads(path.read_text(encoding="utf-8"))
    env = rec.get("environment", {})
    need = {"os", "machine", "processor", "python", "torch", "transformers", "sklearn", "numpy", "device", "torch_threads"}
    check(need <= set(env) and rec["run_identity"]["git_commit"] == "d" * 40 and rec["model"] == "tfidf_lr",
          f"U4 окружение, коммит и модель записаны ({sorted(need - set(env))})")
    check(rec["doc_ids"] == docs["doc_id_v3"].tolist() and rec["folds"] == [int(f) for f in folds]
          and np.asarray(rec["p"]).shape == (len(docs), 3) and np.asarray(rec["p_dec"]).shape == (len(docs), 3),
          "U4 документы, фолды, p и p_dec в порядке docs")
    check(abs(rec["v5_hours_estimate"] - 5 * 0.5 / 50 * 1000 / 3600) < 1e-12, f"U4 часы скоринга v5 = Σвывод/Σединиц × v5 / 3600 ({rec['v5_hours_estimate']})")
    env_now = sr.environment("cpu")
    check(need <= set(env_now) and env_now["device"] == "cpu", "U4 environment() собирает те же поля")
    check(rec.get("fold_devices") == {str(f): "cpu" for f in range(5)},
          f"U4 устройство каждого фолда записано: посчитанные сейчас — устройство прогона ({rec.get('fold_devices')})")
    rec = json.loads(fake_oof(sr, d, "bilstm", docs, folds, fold_devices={3: "mps"}).read_text(encoding="utf-8"))
    check(rec.get("fold_devices") == {"0": "cpu", "1": "cpu", "2": "cpu", "3": "mps", "4": "cpu"},
          f"U4 переиспользованный фолд — устройство из его части ({rec.get('fold_devices')})")


def u5_select(sr) -> None:
    import sentiment_select as ss
    _, units, docs, folds = lr_setup(sr)
    table = pd.DataFrame({"doc_id_v3": docs["doc_id_v3"], "y": docs["y"].astype(int), "fold": np.asarray(folds),
                          "group": docs["group"], "stratum": docs["y"].astype(str) + "|" + docs["label_source"],
                          "layer": docs["actor_type"], "frame": docs["label_source"], "w": 1.0})

    def build(variants: dict) -> Path:
        d = Path(tempfile.mkdtemp(prefix="srun_sel_"))
        for i, name in enumerate(ss.SIMPLICITY):
            kw = variants.get(name, {})
            fake_oof(sr, d, name, kw.get("docs", docs), folds, machine=kw.get("machine", MACHINE),
                     ident=kw.get("ident", IDENT), seed=i, fold_devices=kw.get("fold_devices"))
        return d
    good = build({})
    res = raises(lambda: sr.select_command(good, table, out=good / "selection.json"))
    rec = json.loads((good / "selection.json").read_text(encoding="utf-8")) if (good / "selection.json").exists() else {}
    check(res is None and rec.get("result", {}).get("selected") in ss.SIMPLICITY and rec.get("machine") == MACHINE,
          f"U5 OOF одной машины и коммита → выбор записан ({res})")
    bad = [("другая машина", {"bilstm": {"machine": {**MACHINE, "os": "Darwin"}}}),
           ("другой коммит", {"e5_lr": {"ident": {**IDENT, "git_commit": "e" * 40}}}),
           ("другие документы", {"xlmr_ft": {"docs": docs.iloc[::-1].reset_index(drop=True)}}),
           ("фолды кандидата на двух устройствах", {"mbert_ft": {"fold_devices": {2: "mps"}}})]
    for what, variants in bad:
        d = build(variants)
        err = raises(lambda d=d: sr.select_command(d, table, out=d / "selection.json"))
        check(isinstance(err, ValueError) and not (d / "selection.json").exists(), f"U5 {what} → отказ ({err})")
    d = build({"xlmr_ft": {"fold_devices": {f: "mps" for f in range(5)}}})
    err = raises(lambda: sr.select_command(d, table, out=d / "selection.json"))
    check(err is None, f"U5 все фолды кандидата на одном устройстве (другом, чем у остальных) → выбор ({err})")
    d = build({})
    path = d / "oof_tfidf_lr.json"
    rec = json.loads(path.read_text(encoding="utf-8"))
    rec.pop("fold_devices", None)
    path.write_text(json.dumps(rec), encoding="utf-8")
    err = raises(lambda: sr.select_command(d, table, out=d / "selection.json"))
    check(isinstance(err, ValueError) and not (d / "selection.json").exists(), f"U5 устройства фолдов не записаны → отказ ({err})")
    d = build({})
    (d / "oof_mbert_ft.json").unlink()
    err = raises(lambda: sr.select_command(d, table, out=d / "selection.json"))
    check(isinstance(err, (ValueError, FileNotFoundError)), f"U5 нет кандидата → отказ ({type(err).__name__})")


def u6_counters(sr) -> None:
    _, units, docs, folds = lr_setup(sr)
    c = sr.counters(units, docs, folds)
    flat = json.dumps(c, ensure_ascii=False).lower()
    check(c["docs"] == len(docs) and c["units"] == len(units) and sum(c["by_fold"].values()) == len(docs)
          and set(c["by_label"]) == {"-1", "0", "1"} and {"by_source", "by_layer", "by_lang_v5"} <= set(c),
          "U6 счётчики по источнику, слою, языку, метке и фолду")
    banned = [k for k in sr.METRIC_WORDS if k in flat]
    check(not banned and {"mse", "recall_", "precision", "f1", "brier", "citl", "accuracy"} <= set(sr.METRIC_WORDS),
          f"U6 в счётчиках нет ключей метрик ({banned})")


def u7_e5_store(sr) -> None:
    import pyarrow as pa
    _, units, docs, folds = lr_setup(sr)
    d = Path(tempfile.mkdtemp(prefix="srun_e5_"))
    keys = [(r.doc_id_v3, r.half) for r in units.itertuples()]

    def store(name, machine, drop_kz=False):
        rows = [(k, h) for k, h in keys if not (drop_kz and h == "kz")]
        emb = [np.full(4, i, dtype=np.float16).tolist() for i in range(len(rows))]
        t = pa.table({"doc_id": [k for k, _ in rows], "unit": [h for _, h in rows],
                      "emb": pa.array(emb, pa.list_(pa.float16(), 4))})
        md = {"rows": len(rows)} if machine is None else {"rows": len(rows), "machine": machine}
        pio.write_table(t.replace_schema_metadata({b"embedding_store": json.dumps(md).encode()}), d / name)
        return d / name
    fn = sr.e5_inputs(units, store("ok.parquet", MACHINE), MACHINE)
    X = fn(units.iloc[:5])
    want = np.array([keys.index(k) for k in keys[:5]], dtype=float)
    check(X.shape == (5, 4) and np.array_equal(X[:, 0], want), "U7 векторы единиц из хранилища по (doc_id, unit)")
    for what, path in (("другая машина", store("m.parquet", {**MACHINE, "os": "Darwin"})),
                       ("машина не записана", store("n.parquet", None)), ("нет kz-половин", store("k.parquet", MACHINE, True))):
        err = raises(lambda p=path: sr.e5_inputs(units, p, MACHINE))
        check(isinstance(err, ValueError), f"U7 {what} → отказ ({err})")


def u8_device(sr) -> None:
    sc, units, docs, folds = lr_setup(sr)
    d = Path(tempfile.mkdtemp(prefix="srun_dev_"))

    def run(device):
        parts = sr.FoldParts(d, "tfidf_lr", IDENT, MACHINE, {"model": "tfidf_lr"}, device)
        return sc.run_lr(units, docs, folds, lambda u: u["text"].tolist(), sc.make_tfidf_lr, parts=parts)
    run("cpu")
    recs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(d.glob("tfidf_lr_fold*.json"))]
    check(len(recs) == 5 and all(r.get("device") == "cpu" for r in recs), "U8 часть фолда записывает устройство")
    again = run("cpu")
    check(all(v["reused"] and v.get("device") == "cpu" for v in again.folds.values()),
          "U8 то же устройство → части переиспользованы, устройство части в сведениях фолда")
    before = {p.name: p.read_bytes() for p in d.glob("*.json")}
    err = raises(lambda: run("mps"))
    after = {p.name: p.read_bytes() for p in d.glob("*.json")}
    check(isinstance(err, ValueError) and before == after, f"U8 продолжение на другом устройстве → отказ, части не тронуты ({err})")
    part = d / "tfidf_lr_fold2.json"
    rec = json.loads(part.read_text(encoding="utf-8"))
    rec.pop("device", None)
    part.write_text(json.dumps(rec), encoding="utf-8")
    err = raises(lambda: run("cpu"))
    check(isinstance(err, ValueError), f"U8 часть без записи устройства → отказ ({err})")


MUTANTS = [("часть другой машины переиспользуется", "                and saved.get(\"machine\") == self.machine",
            "", u2_parts),
           ("select не сверяет машину", "    machines = {json.dumps(r[\"environment_machine\"], sort_keys=True) for r in recs.values()}",
            "    machines = {\"one\"}", u5_select),
           ("продолжение не сверяет устройство", "        if saved.get(\"device\") != self.device:",
            "        if False:", u8_device),
           ("select не сверяет устройства фолдов",
            "    devices = {m: sorted({str(v) for v in (r.get(\"fold_devices\") or {}).values()}) for m, r in recs.items()}",
            "    devices = {m: [\"one\"] for m in recs}", u5_select)]


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    for i, (name, anchor, repl, group) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            group(load(f"srun_mut{i}", src.replace(anchor, repl)))
            caught = bool(FAILURES)
        except Exception:  # noqa: BLE001 - упавший мутант тоже пойман
            caught = True
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("sentiment_run: данные, части фолдов, OOF, отбор, dry run")
    print("=" * 78)
    sr = load("sentiment_run")
    for name, fn in (("U1 on-topic единицы", u1_units), ("U2 части фолдов", u2_parts), ("U3 время вывода", u3_neural_timing),
                     ("U4 OOF-файл", u4_oof), ("U5 select", u5_select), ("U6 счётчики", u6_counters),
                     ("U7 хранилище e5", u7_e5_store), ("U8 устройство в ключе частей", u8_device)):
        print(f"\n[{name}]")
        fn(sr)
    print("\n[N1 мутанты]")
    n1_mutants()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_sentiment_run() -> None:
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
