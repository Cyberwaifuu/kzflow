# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import json
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402

import relevance_v0 as rv  # noqa: E402
import sentiment_cv as sc  # noqa: E402
import parquet_io as pio  # noqa: E402
import sentiment_run as sr  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "sentiment_final.py"
CV_BEFORE = "19f4133"          # последний коммит sentiment_cv.py до рефакторинга 2026-10-29
IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}
MACHINE = {"os": "Windows", "machine": "AMD64", "processor": "x86 test"}
# Устройство дообучения в F0/F1 (CPU-модели - всегда CPU); на Mac CV-устройство: SP_FT_DEVICE=mps.
FT_DEVICE_ENV = "SP_FT_DEVICE"
FT_DEVICES = ("cpu", "mps")
WORDS = {-1: ("плохо", "дорого", "кризис", "падение"), 0: ("сообщил", "отчёт", "заседание", "данные"),
         1: ("рост", "успех", "выгодно", "поддержка")}
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def load_module(src: str, name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__file__ = str(MODULE)
    sys.modules[name] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def raises(fn, *a, **k) -> bool:
    try:
        fn(*a, **k)
    except Exception:  # noqa: BLE001
        return True
    return False


def synth(n_per: int = 30, seed: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Документы трёх классов (слова класса + шум), три источника, слои по кругу; каждый 10-й - parallel."""
    rng = np.random.default_rng(seed)
    docs, units = [], []
    i = 0
    for y in (-1, 0, 1):
        for k in range(n_per):
            src = ("gold", "recall", "wave2")[k % 3]
            layer = ("government", "blogger", "mass")[(k // 3) % 3]
            words = list(rng.choice(WORDS[y], 4)) + list(rng.choice(sum(WORDS.values(), ()), 2))
            d = f"d{i:03d}"
            docs.append({"doc_id_v3": d, "y": y, "label_source": src, "actor_type": layer, "group": d, "lang_v5": "ru"})
            halves = [("kz", " ".join(words) + " kz"), ("ru", " ".join(words))] if i % 10 == 0 else [("", " ".join(words))]
            units += [{"doc_id_v3": d, "unit_id": f"{d}#{h}" if h else d, "half": h, "text": t, "y": y} for h, t in halves]
            i += 1
    return pd.DataFrame(docs), pd.DataFrame(units)


VOCAB = {w: i + 3 for i, w in enumerate(sorted({w for ws in WORDS.values() for w in ws} | {"kz"}))}


def tokenize(texts: list[str]) -> list[list[int]]:
    return [[VOCAB[w] for w in t.split()] for t in texts]


def tiny_bert():
    import torch
    import transformers

    class Tok:
        pad_token_id = 0

        def __call__(self, t, truncation=True, max_length=512):
            return {"input_ids": ([1] + [VOCAB[w] for w in t.split()] + [2])[:max_length]}

    def load_model(name):
        torch.manual_seed(0)
        cfg = transformers.BertConfig(vocab_size=len(VOCAB) + 3, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                      intermediate_size=32, num_labels=3, max_position_embeddings=64)
        return transformers.BertForSequenceClassification(cfg)
    return load_model, (lambda name: Tok())


def embeddings():
    import torch
    torch.manual_seed(0)
    return torch.randn(len(VOCAB) + 3, 8, dtype=torch.float16)


def ft_device(env=None) -> str:
    """Устройство дообучения в F0/F1 из SP_FT_DEVICE: cpu (по умолчанию) или mps; иное - отказ."""
    dev = (os.environ if env is None else env).get(FT_DEVICE_ENV, "cpu")
    if dev not in FT_DEVICES:
        raise ValueError(f"{FT_DEVICE_ENV}={dev!r}: только {FT_DEVICES}")
    return dev


def kinds(m, device: str | None = None) -> dict:
    """Вид -> (CV-запуск(units, docs, folds, scv), построитель финала); дообучение на device (None - ft_device())."""
    device = ft_device() if device is None else device
    emb = embeddings()
    load_model, load_tok = tiny_bert()

    def cv_lr(units, docs, folds, s):
        return s.run_lr(units, docs, folds, lambda u: u["text"].tolist(), s.make_tfidf_lr)

    def cv_bilstm(units, docs, folds, s):
        seqs = dict(zip(units["unit_id"], tokenize(units["text"].tolist())))
        return s.run_neural(units, docs, folds, s.make_bilstm_tp(emb, seqs, max_epochs=6, patience=3))

    def cv_ft(units, docs, folds, s):
        return s.run_neural(units, docs, folds, s.make_ft_tp("mbert", epochs=2, device=device, load_model=load_model,
                                                             load_tokenizer=load_tok))
    return {"tfidf_lr": (cv_lr, lambda: m.lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)),
            "bilstm": (cv_bilstm, lambda: m.bilstm_builder(emb, tokenize, max_epochs=6, patience=3)),
            "mbert_ft": (cv_ft, lambda: m.ft_builder("mbert", epochs=2, device=device, load_model=load_model,
                                                     load_tokenizer=load_tok))}


def old_cv():
    src = subprocess.run(["git", "-C", str(PROJECT_ROOT), "show", f"{CV_BEFORE}:scripts/sentiment_cv.py"],
                         capture_output=True, check=True).stdout.decode("utf-8")
    mod = types.ModuleType("sentiment_cv_19f4133")
    sys.modules[mod.__name__] = mod
    exec(compile(src, "sentiment_cv_19f4133.py", "exec"), mod.__dict__)
    return mod


def g_refactor(m, chk) -> None:
    old = old_cv()
    docs, units = synth()
    folds = sc.sentiment_folds(docs)
    for name, (cv, _) in kinds(m).items():
        a, b = cv(units, docs, folds, sc), cv(units, docs, folds, old)
        ok = np.array_equal(a.p, b.p) and np.array_equal(a.p_dec, b.p_dec) and a.temperatures == b.temperatures
        chk(ok, f"{name}: OOF p, p_dec и температуры = sentiment_cv.py {CV_BEFORE} побитово")


def fold_parts(docs, units, folds, f):
    tr_d, te_d = docs[np.asarray(folds) != f], docs[np.asarray(folds) == f]
    return (units[units["doc_id_v3"].isin(tr_d["doc_id_v3"])], tr_d,
            units[units["doc_id_v3"].isin(te_d["doc_id_v3"])].reset_index(drop=True), te_d)


def g_reproduce(m, chk) -> None:
    docs, units = synth()
    folds = sc.sentiment_folds(docs)
    for name, (cv, make_builder) in kinds(m).items():
        out = cv(units, docs, folds, sc)
        u_tr, d_tr, u_te, d_te = fold_parts(docs, units, folds, 0)
        rows = np.flatnonzero(np.asarray(folds) == 0)
        b = make_builder()
        try:
            fitted = m.train_final(b, u_tr, d_tr)
            with tempfile.TemporaryDirectory() as tmp:
                m.save_final(b, fitted, Path(tmp), {"model": name})
                rec, loaded = m.load_final(Path(tmp), b)
                p, q = m.score_units(b, loaded, u_te, d_te["doc_id_v3"])
            ok = (np.array_equal(p, out.p[rows]) and np.array_equal(q, out.p_dec[rows])
                  and rec["temperature"] == out.temperatures[0])
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"    {name}: {type(exc).__name__}: {exc}")
        chk(ok, f"{name}: финал на обучающей части фолда 0 → сохранение → загрузка → скоринг = OOF фолда 0 побитово")


def oof_rec(docs, *, devices=("cpu",) * 5, machine=MACHINE, smoke=False, commit="c" * 40) -> dict:
    return {"run_identity": {**IDENT, "git_commit": commit}, "environment_machine": machine,
            "fold_devices": {str(i): d for i, d in enumerate(devices)}, "settings": {"model": "tfidf_lr", "smoke": smoke},
            "doc_ids": docs["doc_id_v3"].astype(str).tolist(), "labels_manifest_sha256": "L" * 64}


def g_provenance(m, chk) -> None:
    mods = m.cv_modules()
    want = {"scripts/sentiment_run.py", "scripts/sentiment_cv.py", "scripts/relevance_v0.py", "scripts/sentiment_select.py",
            "scripts/training_labels.py", "scripts/relevance_bilstm.py", "scripts/sentiment_finetune.py"}
    chk(want <= set(mods) and not {"scripts/sentiment_final.py", "scripts/sentiment_series.py",
                                   "scripts/sentiment_chain.py"} & set(mods),
        f"модули CV (подпроцесс): sentiment_run, sentiment_cv, relevance_v0, … без финала, рядов и цепочки ({len(mods)})")
    hist = subprocess.run(["git", "-C", str(PROJECT_ROOT), "log", "-2", "--format=%H", "--", "scripts/sentiment_cv.py"],
                          capture_output=True, text=True, check=True).stdout.split()
    chk(m.changed_since(hist[1], ["scripts/sentiment_cv.py", "scripts/relevance_v0.py"], head=hist[0]) == ["scripts/sentiment_cv.py"]
        and m.changed_since(hist[0], mods, head=hist[0]) == [], "изменённые после коммита OOF файлы — по git; тот же коммит — нет")
    docs, _ = synth()
    ok = dict(identity=IDENT, machine=MACHINE, device="cpu", changed=[])
    chk(m.provenance_problems(oof_rec(docs), **ok) == [], "чистый код, тот же код CV, машина и устройство — без замечаний")
    cases = {"незакоммиченный код": dict(ok, identity={**IDENT, "code_clean": False}),
             "изменённый код CV": dict(ok, changed=["scripts/sentiment_cv.py"]),
             "другая машина": dict(ok, machine={**MACHINE, "os": "Darwin"}), "другое устройство": dict(ok, device="mps")}
    for what, kw in cases.items():
        chk(len(m.provenance_problems(oof_rec(docs), **kw)) == 1, f"отказ: {what}")
    chk(len(m.provenance_problems(oof_rec(docs, devices=("cpu", "cpu", "mps", "cpu", "cpu")), **ok)) == 1
        and len(m.provenance_problems(oof_rec(docs, smoke=True), **ok)) == 1, "отказ: фолды на разных устройствах; смоук")


def setup_final(m, tmp: Path, docs, units, *, selected="tfidf_lr"):
    oof_dir = tmp / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    (oof_dir / "selection.json").write_text(json.dumps({"result": {"selected": selected}}), encoding="utf-8")
    (oof_dir / "oof_tfidf_lr.json").write_text(json.dumps(oof_rec(docs)), encoding="utf-8")
    folds = sc.sentiment_folds(docs)
    data = (units, docs, folds, None, {"labels_manifest_sha256": "L" * 64, "v5_rows": 0})
    env = {**MACHINE, "device": "cpu"}
    return dict(oof_dir=oof_dir, final_dir=tmp / "final", data=data, identity=IDENT, env=env, changed=[])


def g_final(m, chk) -> None:
    docs, units = synth()
    b = m.lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)
    with tempfile.TemporaryDirectory() as tmp:
        kw = setup_final(m, Path(tmp), docs, units)
        s = m.final_command("tfidf_lr", builder=b, **kw)
        rec = json.loads((kw["final_dir"] / "tfidf_lr" / "final.json").read_text(encoding="utf-8"))
        files_ok = all(m.file_sha256(kw["final_dir"] / "tfidf_lr" / f) == h for f, h in rec["files"].items())
        chk(rec["model"] == "tfidf_lr" and rec["oof_commit"] == "c" * 40 and np.isfinite(rec["temperature"])
            and len(rec["weights"]) == 3 and files_ok and rec["machine"] == MACHINE and rec["device"] == "cpu"
            and rec["docs"] == len(docs) and s["docs"] == len(docs),
            "final.json: модель, коммит OOF, температура, веса классов, SHA-256 файлов, машина, устройство, документы")
        fitted = m.train_final(b, units, docs)
        _, loaded = m.load_final(kw["final_dir"] / "tfidf_lr", b)
        chk(loaded.temperature == fitted.temperature, "финал — на всех документах (та же температура, что fit_lr на всех)")
    with tempfile.TemporaryDirectory() as tmp:
        kw = setup_final(m, Path(tmp), docs, units, selected="bilstm")
        chk(raises(m.final_command, "tfidf_lr", builder=b, **kw), "модель ≠ выбранной — отказ")
    with tempfile.TemporaryDirectory() as tmp:
        kw = setup_final(m, Path(tmp), docs, units, selected=None)
        chk(raises(m.final_command, "tfidf_lr", builder=b, **kw), "отбор без выбора — отказ")
    with tempfile.TemporaryDirectory() as tmp:
        kw = setup_final(m, Path(tmp), docs, units)
        d2 = docs.iloc[::-1].reset_index(drop=True)
        kw["data"] = (units, d2, sc.sentiment_folds(d2), None, kw["data"][4])
        chk(raises(m.final_command, "tfidf_lr", builder=b, **kw), "документы не в порядке OOF — отказ")
    with tempfile.TemporaryDirectory() as tmp:
        kw = setup_final(m, Path(tmp), docs, units)
        kw["changed"] = ["scripts/sentiment_cv.py"]
        chk(raises(m.final_command, "tfidf_lr", builder=b, **kw), "код CV изменён после OOF — отказ")


def v5_frame(n: int = 40, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        y = (-1, 0, 1)[i % 3]
        ws = " ".join(rng.choice(WORDS[y], 3))
        lang = "parallel" if i % 7 == 0 else ("kz" if i % 5 == 0 else "ru")
        text = f"{' '.join(rng.choice(WORDS[-y], 3))} kz||{ws}" if lang == "parallel" else ws
        rows.append({"doc_id": f"v{i:03d}", "text": text, "language": lang, "actor_type": ("government", "blogger", "mass")[i % 3],
                     "local_day": "2026-01-01"})
    return pd.DataFrame(rows)


def split2(text):
    return tuple(text.split("||"))


def g_score(m, chk) -> None:
    docs, units = synth()
    b = m.lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)
    v5 = v5_frame()
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rv.fa, "split_parallel", split2):
        tmp = Path(tmp)
        kw = setup_final(m, tmp, docs, units)
        m.final_command("tfidf_lr", builder=b, **kw)
        pio.to_parquet(v5, tmp / "v5.parquet")
        skw = dict(final_dir=kw["final_dir"], parts_dir=tmp / "parts", v5_path=tmp / "v5.parquet", builder=b,
                   identity=IDENT, env=kw["env"], changed=[], chunk=6)
        out = tmp / "scores.parquet"
        s1 = m.score_command("tfidf_lr", out=out, **skw)
        tab = pio.read_table(out)
        want = pa.schema([("doc_id", pa.string()), ("actor_type", pa.string()), ("p_neg", pa.float64()),
                          ("p_neu", pa.float64()), ("p_pos", pa.float64()), ("S", pa.float64())])
        chk(tab.schema.remove_metadata().equals(want), f"схема Arrow: {tab.schema.remove_metadata()}")
        d = tab.to_pandas()
        chk(d["doc_id"].tolist() == v5["doc_id"].tolist() and np.array_equal(d["S"], d["p_pos"] - d["p_neg"])
            and np.allclose(d[["p_neg", "p_neu", "p_pos"]].sum(axis=1), 1, atol=1e-12, rtol=0),
            "строки = v5 в его порядке; S = p_pos − p_neg; вероятности в сумме 1")
        _, loaded = m.load_final(kw["final_dir"] / "tfidf_lr", b)
        par = v5[v5["language"] == "parallel"].iloc[0]
        one = pd.DataFrame([{"doc_id_v3": par["doc_id"], "unit_id": par["doc_id"], "half": "", "text": split2(par["text"])[1]}])
        p_ru, _ = m.score_units(b, loaded, one, [par["doc_id"]])
        chk(np.array_equal(d.loc[d["doc_id"] == par["doc_id"], ["p_neg", "p_neu", "p_pos"]].to_numpy(), p_ru),
            "parallel — по ru-половине")
        meta = json.loads(pio.read_schema(out).metadata[m.META_KEY])
        chk(meta["stage"] == "final" and meta["model"] == "tfidf_lr" and meta["oof_commit"] == "c" * 40
            and meta["device"] == "cpu" and meta["machine"] == MACHINE and len(meta["final_sha256"]) == 64,
            "метаданные sentiment_final: стадия, модель, коммит OOF, устройство, машина, SHA-256 final.json")
        chk(s1["sanity"]["rows_in"] == s1["sanity"]["rows_out"] == len(v5) and s1["sanity"]["null_S"] == 0
            and sum(s1["sanity"]["by_layer"].values()) == len(v5) and set(s1["sanity"]["by_language"]) == {"ru", "kz", "parallel"}
            and s1["chunks"] == {"total": 7, "reused": 0, "computed": 7}, f"сводка: строки, пустые, слои, языки, части {s1['chunks']}")
        s2 = m.score_command("tfidf_lr", out=tmp / "scores2.parquet", **skw)
        chk(s2["chunks"]["reused"] == 7 and pio.read_table(tmp / "scores2.parquet").equals(tab),
            "повторный запуск: все части переиспользованы, тот же результат")
        docs2, units2 = synth(seed=6)
        kw2 = setup_final(m, tmp / "b", docs2, units2)
        m.final_command("tfidf_lr", builder=b, **kw2)
        s3 = m.score_command("tfidf_lr", out=tmp / "scores3.parquet", **{**skw, "final_dir": kw2["final_dir"]})
        chk(s3["chunks"]["reused"] == 0, "части другой финальной модели не переиспользуются")
        chk(raises(m.score_command, "tfidf_lr", out=tmp / "x.parquet", **{**skw, "changed": ["scripts/sentiment_cv.py"]}),
            "код CV изменён после OOF — отказ")


def g_units(m, chk) -> None:
    v5 = v5_frame()
    with mock.patch.object(rv.fa, "split_parallel", split2):
        got = m.v5_units(v5)
        ref = rv.expand_parallel(v5.rename(columns={"doc_id": "doc_id_v3", "language": "lang_v5"}))
    ref = ref[ref["half"] != "kz"].reset_index(drop=True)
    cols = ["doc_id_v3", "unit_id", "half", "text"]
    chk(got[cols].equals(ref[cols]), "единицы v5 = rv.expand_parallel без kz-половин, порядок документов сохранён")
    chk(got["doc_id_v3"].is_unique and len(got) == len(v5), "по одной единице на документ")


def g_device(m, chk) -> None:
    chk(ft_device({}) == "cpu", "устройство дообучения по умолчанию — cpu")
    chk(ft_device({FT_DEVICE_ENV: "mps"}) == "mps", f"{FT_DEVICE_ENV}=mps → mps")
    chk(raises(ft_device, {FT_DEVICE_ENV: "cuda"}) and raises(ft_device, {FT_DEVICE_ENV: "auto"}),
        "другое значение (cuda, auto) — отказ: устройство F1 называется явно")
    for how, dev, env in (("аргумент", "mps", {}), ("окружение", None, {FT_DEVICE_ENV: "mps"})):
        seen: list[tuple[str, str]] = []
        fake_s = types.SimpleNamespace(make_ft_tp=lambda name, **k: seen.append(("cv", k["device"])),
                                       run_neural=lambda *a, **k: None)
        fake_m = types.SimpleNamespace(ft_builder=lambda name, **k: seen.append(("final", k["device"])))
        with mock.patch.dict("os.environ", env):
            cv, make_builder = kinds(fake_m, device=dev)["mbert_ft"]
        cv(None, None, None, fake_s)
        make_builder()
        chk(seen == [("cv", "mps"), ("final", "mps")], f"{how}: CV и финал дообучения получают одно устройство ({seen})")


def g_robust(m, chk) -> None:
    docs, units = synth()
    b = m.lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)
    chk(m.ROBUSTNESS_MODELS == ("mbert_ft", "e5_lr") and m.ROBUSTNESS_DIR.parts[-3:] == ("models", "sentiment_v1", "robustness"),
        "модели и папка записи f3b9c66")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        kw = setup_final(m, tmp, docs, units, selected="xlmr_ft")
        (kw["oof_dir"] / "oof_e5_lr.json").write_text(json.dumps(oof_rec(docs)), encoding="utf-8")
        chk(raises(m.final_command, "e5_lr", builder=b, **kw), "без --robustness невыбранная модель — отказ")
        s = m.final_command("e5_lr", builder=b, robustness=True, **{**kw, "final_dir": tmp / "rob"})
        rec = json.loads((tmp / "rob" / "e5_lr" / "final.json").read_text(encoding="utf-8"))
        chk(rec["model"] == "e5_lr" and rec["robustness"] is True and s["docs"] == len(docs), "final --robustness: своя модель, метка robustness, все документы")
        chk(raises(m.final_command, "tfidf_lr", builder=b, robustness=True, **kw), "--robustness: не mbert_ft и не e5_lr — отказ")
        kw2 = setup_final(m, tmp / "two", docs, units, selected="e5_lr")
        (kw2["oof_dir"] / "oof_e5_lr.json").write_text(json.dumps(oof_rec(docs)), encoding="utf-8")
        chk(raises(m.final_command, "e5_lr", builder=b, robustness=True, **kw2), "--robustness для выбранной модели — отказ")
    a = m.parse_args(["final", "--model", "mbert_ft", "--robustness", "--oof-dir", "o"])
    chk(a.robustness and a.oof_dir == Path("o") and m.resolve_paths(a) == (m.ROBUSTNESS_DIR, None), "final: --robustness, --oof-dir; папка robustness")
    a = m.parse_args(["score", "--model", "e5_lr", "--robustness", "--e5-store", "e"])
    fd, out = m.resolve_paths(a)
    chk(fd == m.ROBUSTNESS_DIR and out.name == "all_documents_v5_sentiment_v1_e5_lr.parquet" and a.e5_store == Path("e"),
        "score --robustness: папка robustness, выход …_sentiment_v1_<модель>.parquet; --e5-store")
    a = m.parse_args(["score", "--model", "xlmr_ft", "--final-dir", "seed", "--parts-dir", "pp", "--out", "x.parquet"])
    chk(m.resolve_paths(a) == (Path("seed"), Path("x.parquet")) and a.parts_dir == Path("pp"), "score сида: --final-dir, --parts-dir, --out")
    a = m.parse_args(["score", "--model", "xlmr_ft"])
    chk(m.resolve_paths(a) == (m.FINAL_DIR, m.SCORES_PATH) and a.parts_dir == m.PARTS_DIR, "без флагов — как раньше")


def g_e5_units(m, chk) -> None:
    v5 = v5_frame()
    with tempfile.TemporaryDirectory() as tmp, mock.patch.object(rv.fa, "split_parallel", split2):
        units = m.v5_units(v5)
        rows = [{"doc_id": d, "unit": h, "emb": [float(i), 1.0, 0.5]} for i, (d, h) in enumerate(zip(units["doc_id_v3"], units["half"]))]
        meta = {b"embedding_store": json.dumps({"machine": MACHINE}).encode()}
        full = pa.Table.from_pylist(rows).replace_schema_metadata(meta)
        pio.write_table(full, Path(tmp) / "store.parquet")
        f = sr.e5_inputs(units, Path(tmp) / "store.parquet", MACHINE)
        X = f(units)
        chk(X.shape == (len(units), 3) and np.array_equal(X[:, 0], np.arange(len(units), dtype=float)) and set(units["half"]) <= {"", "ru"},
            "каждая единица v5 (документ или ru-половина) получает свой вектор, kz-половины не скорятся")
        part = pa.Table.from_pylist([r for r in rows if r["unit"] != "ru"]).replace_schema_metadata(meta)
        pio.write_table(part, Path(tmp) / "part.parquet")
        chk(raises(sr.e5_inputs, units, Path(tmp) / "part.parquet", MACHINE), "нет вектора ru-половины — отказ до скоринга")


MUTANTS = [  # (имя, якорь, замена, группа)
    ("скоринг kz-половины", 'units[units["half"] != "kz"]', 'units[units["half"] != "ru"]', g_units),
    ("без температуры", "p, q, _ = sc.probabilities(fitted, units)", "q, p, _ = sc.probabilities(fitted, units)", g_reproduce),
    ("проверка кода CV снята", "    if changed:\n", "    if False:\n", g_provenance),
    ("часть другой модели переиспользуется", '"final_sha256": final_sha,', '"final_sha256": None,', g_score),
    ("S = p_pos", "S = probs[:, 2] - probs[:, 0]", "S = probs[:, 2]", g_score),
    ("отбор не сверяется", "if selected != model:", "if False:", g_final),
    ("robustness — любая модель", "if model not in ROBUSTNESS_MODELS or selected == model:", "if selected == model:", g_robust),
    ("score robustness — папка финала", "return (Path(a.final_dir) if a.final_dir else ROBUSTNESS_DIR if a.robustness else FINAL_DIR)",
     "return (Path(a.final_dir) if a.final_dir else FINAL_DIR)", g_robust),
]


def main() -> None:
    print(f"sentiment_final: финальное обучение и скоринг v5 — те же функции, что в CV; дообучение на {ft_device()}")
    for title, g in (("F0 рефакторинг CV", g_refactor), ("F1 воспроизведение фолда", g_reproduce),
                     ("F2 происхождение", g_provenance), ("F3 final", g_final), ("F4 score", g_score),
                     ("F5 единицы v5", g_units), ("F6 устройство дообучения", g_device),
                     ("F7 устойчивость и сиды: флаги", g_robust), ("F8 путь e5 по v5", g_e5_units)):
        print(f"\n[{title}]")
        g(load_module(MODULE.read_text(encoding="utf-8"), "sentiment_final_under_test"), check)
    print("\n[N мутанты модуля]")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, group in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        mm = load_module(src.replace(anchor, repl), "sentiment_final_mutant")
        got: list[bool] = []
        try:
            group(mm, lambda ok, label: got.append(bool(ok)))
            caught = not all(got)
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        check(caught, f"мутант «{name}» пойман")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_sentiment_final() -> None:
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
