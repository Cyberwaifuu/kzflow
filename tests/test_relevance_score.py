# -*- coding: utf-8 -*-
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = str(PROJECT_ROOT / "scripts")
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)
import parquet_io as pio  # noqa: E402

OUT_DIR: Path | None = None
FAILURES: list[str] = []
LAYERS = ("government", "blogger", "mass")
COEF = np.array([0.5, 1.0, 0.3, 0.2])
INTERCEPT = -1.0
PLATT = (1.2, -0.3)


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def raises(fn, *args, **kwargs) -> str | None:
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001 - нужно любое исключение
        return f"{type(exc).__name__}: {exc}"
    return None


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def _rs():
    import relevance_score as rs
    return rs


def synth_v5(path: Path, n: int = 25, *, tag: str = "") -> pd.DataFrame:
    """Мини-v5 с колонками настоящего (часть) и pandas-метаданными; без parallel."""
    rows = [{"doc_id": f"tg_{i:03d}", "source": "telegram_post" if i % 2 else "telegram_comment",
             "actor_type": LAYERS[i % 3], "language": "ru" if i % 4 else "kz",
             "text": f"текст {i}{tag} " + "налог бюджет " * (i % 3) + "сегодня", "word_count": 3 + i,
             "n_keywords_self": i % 3, "parent_keyword_pass": None if i % 2 else bool(i % 3),
             "keyword_pass": bool(i % 3), "build_run_id": "synth", "raw_metadata": json.dumps({"i": i})}
            for i in range(n)]
    df = pd.DataFrame(rows)
    if n == 0:
        df = pd.DataFrame({c: pd.Series(dtype=t) for c, t in (
            ("doc_id", str), ("source", str), ("actor_type", str), ("language", str), ("text", str),
            ("word_count", "int64"), ("n_keywords_self", "int64"), ("parent_keyword_pass", "boolean"),
            ("keyword_pass", bool), ("build_run_id", str), ("raw_metadata", str))})
    pio.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
    return df


def fake_encode(texts) -> np.ndarray:
    return np.array([[len(t) / 50.0, t.count("налог")] for t in texts], dtype=float).reshape(len(texts), 2)


def fake_model(sha: str = "a" * 64):
    rs = _rs()
    head = rs.Head(mean=np.zeros(4), scale=np.ones(4), coef=COEF.copy(), intercept=INTERCEPT)
    thr_raw = 0.5
    return rs.ScoringModel(head=head, platt=PLATT, variant="ru", kw="self+parent", threshold_raw=thr_raw,
                           threshold_p=float(rs.rcv.platt_apply([thr_raw], *PLATT)[0]),
                           training_doc_ids=["tg_000", "tg_005", "nope_not_in_v5"],
                           info={"encoder": "fake", "repo": "fake/enc", "revision": "0" * 40, "prefix": "query: ",
                                 "long_variant": "b", "selected": "m3|fake|long=b|kw=self+parent|par=ru",
                                 "train_run_identity": {"git_commit": "c" * 40, "code_clean": True}},
                           sha256=sha)


def expected_p(df: pd.DataFrame) -> np.ndarray:
    """Независимо от модуля: признаки -> LR -> sigmoid -> Platt на logit."""
    x = np.column_stack([df["text"].str.len() / 50.0, df["text"].str.count("налог"),
                         np.log1p(df["n_keywords_self"].astype(float)),
                         df["parent_keyword_pass"].fillna(False).astype(float)])
    raw = 1 / (1 + np.exp(-(x @ COEF + INTERCEPT)))
    s = np.clip(raw, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(PLATT[0] * np.log(s / (1 - s)) + PLATT[1])))


IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}


def run_all(d: Path, v5: Path, model, *, encode=fake_encode, batch_docs: int = 7):
    rs = _rs()
    sha = rs.file_sha256(v5)
    stats = rs.score_batches(v5, model, encode, d / "parts", batch_docs=batch_docs, identity=IDENT, v5_sha=sha)
    out = d / "scored.parquet"
    fin = rs.finalize(v5, d / "parts", model, out, identity=IDENT)
    return stats, fin, out


def s1_end_to_end() -> None:
    print("\n[S1] Сквозной прогон на мини-v5")
    rs = _rs()
    d = case_dir("s1")
    v5 = d / "v5.parquet"
    df = synth_v5(v5)
    stats, fin, out = run_all(d, v5, fake_model())
    t, v = pio.read_table(out), pio.read_table(v5)
    check(stats["batches"] == 4 and stats["computed"] == 4 and stats["docs"] == 25, f"батчи: {stats}")
    check(t.num_rows == v.num_rows and t.column("doc_id").to_pylist() == v.column("doc_id").to_pylist(),
          "строки и doc_id = v5, тот же порядок")
    check(t.schema.names == v.schema.names + ["p_on_topic", "in_training"]
          and t.schema.field("p_on_topic").type == pa.float32() and t.schema.field("in_training").type == pa.bool_(),
          "ровно две новые колонки: p_on_topic float32, in_training bool")
    check(all(t.column(n).equals(v.column(n)) for n in v.schema.names), "колонки v5 не изменились")
    p = t.column("p_on_topic").to_numpy()
    check(np.max(np.abs(p - expected_p(df))) < 1e-6, "p = формула теста (LR → sigmoid → Platt)")
    check(t.column("in_training").to_pylist() == [i in ("tg_000", "tg_005") for i in df["doc_id"]],
          "in_training — документы обучения, найденные в v5")
    meta = json.loads(t.schema.metadata[rs.METADATA_KEY])
    need = {"commit", "code_clean", "train_commit", "encoder", "encoder_revision", "long_variant", "parallel_variant",
            "keyword_set", "threshold_raw", "threshold_p_on_topic", "calibration", "usage", "v5_sha256", "model_sha256"}
    check(need <= set(meta) and meta["calibration"] == rs.CALIBRATION_FLAG and meta["parallel_variant"] == "ru"
          and meta["long_variant"] == "b" and meta["commit"] == "d" * 40, f"метаданные файла: {sorted(need - set(meta))}")
    check(b"pandas" in t.schema.metadata and len(t.to_pandas()) == 25, "pandas-метаданные v5 сохранены, to_pandas работает")
    check(fin["rows"] == 25 and fin["in_training"] == 2, f"сводка finalize: {fin['rows']}, {fin['in_training']}")


def s2_resume() -> None:
    print("\n[S2] Возобновление после обрыва")
    rs = _rs()
    d = case_dir("s2")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    calls = {"n": 0}

    def flaky(texts):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("обрыв")
        return fake_encode(texts)

    sha = rs.file_sha256(v5)
    err = raises(rs.score_batches, v5, fake_model(), flaky, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    parts = sorted(p.name for p in (d / "parts").glob("part_*.parquet"))
    check(err is not None and parts == ["part_00000.parquet", "part_00001.parquet"], f"обрыв на третьем батче: {parts}")
    stats = rs.score_batches(v5, fake_model(), fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    check(stats["computed"] == 2 and stats["reused"] == 2, f"готовые части не пересчитаны: {stats}")
    rs.finalize(v5, d / "parts", fake_model(), d / "scored.parquet", identity=IDENT)
    d2 = case_dir("s2_ref")
    v5b = d2 / "v5.parquet"
    synth_v5(v5b)
    _, _, ref = run_all(d2, v5b, fake_model())
    a, b = pio.read_table(d / "scored.parquet"), pio.read_table(ref)
    ids = a.column("doc_id").to_pylist()
    check(a.column("p_on_topic").equals(b.column("p_on_topic")) and len(ids) == len(set(ids)) == 25,
          "итог = прогон без обрыва; нет дублей и пропусков")


def s3_finalize_guards() -> None:
    print("\n[S3] finalize: отказы")
    rs = _rs()
    d = case_dir("s3")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    run_all(d, v5, fake_model())
    parts = d / "parts"
    keep = d / "keep"
    shutil.copytree(parts, keep)

    def reset():
        shutil.rmtree(parts)
        shutil.copytree(keep, parts)

    (parts / "part_00001.parquet").unlink()
    err = raises(rs.finalize, v5, parts, fake_model(), d / "x.parquet", identity=IDENT)
    check(err is not None and "нет" in err, f"нет части → отказ ({err})")
    reset()
    shutil.copy(parts / "part_00000.parquet", parts / "part_00099.parquet")
    err = raises(rs.finalize, v5, parts, fake_model(), d / "x.parquet", identity=IDENT)
    check(err is not None and "дубл" in err, f"копия части → дубли → отказ ({err})")
    reset()
    err = raises(rs.finalize, v5, parts, fake_model("b" * 64), d / "x.parquet", identity=IDENT)
    check(err is not None and "StaleArtifact" in err, f"часть другой модели → отказ ({err})")
    synth_v5(v5, tag="!")
    err = raises(rs.finalize, v5, parts, fake_model(), d / "x.parquet", identity=IDENT)
    check(err is not None and "StaleArtifact" in err and "v5" in err, f"v5 изменился → отказ ({err})")
    check(not (d / "x.parquet").exists(), "при отказе итоговый файл не создан")


def s4_stale_parts() -> None:
    print("\n[S4] Части другой модели не переиспользуются")
    rs = _rs()
    d = case_dir("s4")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = rs.file_sha256(v5)
    rs.score_batches(v5, fake_model(), fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    same = rs.score_batches(v5, fake_model(), fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    check(same["reused"] == 4 and same["computed"] == 0, f"отр. контроль: та же модель — всё переиспользовано {same}")
    other = rs.score_batches(v5, fake_model("b" * 64), fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    check(other["computed"] == 4 and other["reused"] == 0, f"другая модель — всё пересчитано {other}")
    newer = {**IDENT, "git_commit": "e" * 40}
    again = rs.score_batches(v5, fake_model("b" * 64), fake_encode, d / "parts", batch_docs=7, identity=newer, v5_sha=sha)
    check(again["computed"] == 4, f"другой коммит — всё пересчитано {again}")


def s5_atomic() -> None:
    print("\n[S5] Атомарная запись")
    rs = _rs()
    d = case_dir("s5")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    sha = rs.file_sha256(v5)
    rs.score_batches(v5, fake_model(), fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    orig = rs.pio.write_table

    def broken(table, where, **kw):
        Path(where).write_bytes(b"half")
        raise OSError("диск")
    rs.pio.write_table = broken
    try:
        err = raises(rs.finalize, v5, d / "parts", fake_model(), d / "scored.parquet", identity=IDENT)
    finally:
        rs.pio.write_table = orig
    leftovers = sorted(p.name for p in d.iterdir() if p.name.startswith("scored"))
    check(err is not None and leftovers == [], f"сбой записи → ни итогового, ни временного файла ({leftovers})")


def s6_verify() -> None:
    print("\n[S6] verify")
    rs = _rs()
    d = case_dir("s6")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    _, _, out = run_all(d, v5, fake_model())
    t = pio.read_table(out)
    non = ~np.asarray(t.column("in_training").to_pylist())
    above = t.column("p_on_topic").to_numpy() >= np.float32(fake_model().threshold_p)
    layer = np.asarray(t.column("actor_type").to_pylist())
    share = {lay: float(above[non & (layer == lay)].mean()) for lay in LAYERS}
    total = float(above[non].mean())
    ref = {"layers": {lay: {"share_above_ci": [s - 0.01, s + 0.01]} for lay, s in share.items()},
           "total": {"share_above_ci": [total - 0.01, total + 0.01]}}
    ok = rs.verify(v5, out, fake_model(), ref)
    check(ok["all_ok"] and all(c["ok"] for c in ok["checks"]), f"верный файл проходит: {[c['name'] for c in ok['checks'] if not c['ok']]}")
    check({"rows", "doc_id_set", "columns", "v5_fields", "types", "metadata", "p_range", "in_training"}
          <= {c["name"] for c in ok["checks"]} and len(ok["retention"]["layers"]) == 3, "все проверки и таблица удержания")

    def failed(table: pa.Table, reference=ref) -> set[str]:
        bad = d / "bad.parquet"
        pio.write_table(table, bad)
        r = rs.verify(v5, bad, fake_model(), reference)
        return {c["name"] for c in r["checks"] if not c["ok"]}
    check("rows" in failed(t.slice(1)), "отр. контроль: пропала строка → rows")
    check("columns" in failed(t.append_column("extra", pa.array([1] * t.num_rows))), "отр. контроль: лишняя колонка → columns")
    i = t.schema.get_field_index("p_on_topic")
    t64 = t.set_column(i, pa.field("p_on_topic", pa.float64()), t.column("p_on_topic").cast(pa.float64()))
    check("types" in failed(t64), "отр. контроль: p в float64 → types")
    far = {"layers": {lay: {"share_above_ci": [s + 0.2, s + 0.3]} for lay, s in share.items()},
           "total": {"share_above_ci": [total - 0.01, total + 0.01]}}
    check("share_above:blogger" in failed(t, far), "отр. контроль: доля слоя вне CI эталона → share_above")


def s7_head() -> None:
    print("\n[S7] Голова модели без pickle")
    rs = _rs()
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    d = case_dir("s7")
    rng = np.random.default_rng(3)
    X = rng.normal(size=(80, 5)) * [1, 10, 0.1, 3, 1] + [0, 5, 0, -2, 1]
    y = (X[:, 0] + 0.1 * X[:, 1] + rng.normal(size=80) > 0.5)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]).fit(X, y)
    head = rs.head_from_pipeline(pipe)
    check(np.max(np.abs(head.raw(X) - pipe.predict_proba(X)[:, 1])) < 1e-9, "голова = sklearn predict_proba")
    path = d / "head.npz"
    rs.save_head(head, path)
    back = rs.load_head(path)
    check(np.array_equal(back.raw(X), head.raw(X)), "сохранение .npz и загрузка без pickle — те же вероятности")
    bad = rs.Head(mean=head.mean, scale=head.scale * 1.5, coef=head.coef, intercept=head.intercept)
    check(np.max(np.abs(bad.raw(X) - pipe.predict_proba(X)[:, 1])) > 1e-3, "отр. контроль: испорченный масштаб → расхождение")


def s8_subset() -> None:
    print("\n[S8] smoke-подвыборка")
    rs = _rs()
    d = case_dir("s8")
    v5 = d / "v5.parquet"
    df = synth_v5(v5)
    info = rs.smoke_subset(v5, d / "sub.parquet", n=10, n_parallel=0, seed=1)
    t, v = pio.read_table(d / "sub.parquet"), pio.read_table(v5)
    ids = t.column("doc_id").to_pylist()
    pos = [df["doc_id"].tolist().index(i) for i in ids]
    check(t.num_rows == 10 and pos == sorted(pos) and t.schema.equals(v.schema, check_metadata=True)
          and info["rows"] == 10, "10 строк v5 в исходном порядке, схема и метаданные v5")


def s9_preflight() -> None:
    print("\n[S9] Предварительная проверка parallel")
    rs = _rs()
    d = case_dir("s9")
    v5 = d / "v5.parquet"
    df = synth_v5(v5)
    check(rs.preflight_parallel(v5) == [], "нет parallel → пусто")
    df.loc[3, "language"] = "parallel"
    df.loc[3, "text"] = "Только русский текст без казахской половины, совсем."
    pio.write_table(pa.Table.from_pandas(df, preserve_index=False), v5)
    check(rs.preflight_parallel(v5) == ["tg_003"], "отр. контроль: неделимый parallel → в списке")


def s10_train_reuse() -> None:
    print("\n[S10] Готовая модель переиспользуется, только если записаны и model.json, и сводка")
    rs = _rs()
    d = case_dir("s10")
    sel = "m3|fake|long=b|kw=self+parent|par=ru"
    inputs = {"selection.json": "1" * 64, "labels_gold": "2" * 64}
    data = json.dumps({"run_identity": IDENT, "selected": sel, "inputs_sha256": inputs}).encode("utf-8")
    (d / "model.json").write_bytes(data)
    summary = d / "final_model.json"
    good = {"model_sha256": rs.hashlib.sha256(data).hexdigest(), "ok": 1}
    summary.write_text(json.dumps(good), encoding="utf-8")
    check(rs.trained_model_reusable(d, summary, IDENT, sel, inputs) == good,
          "model.json этого коммита, тех же входов, и сводка с его хэшем → переиспользуется")
    check(rs.trained_model_reusable(d, summary, {**IDENT, "git_commit": "e" * 40}, sel, inputs) is None, "другой коммит → нет")
    check(rs.trained_model_reusable(d, summary, IDENT, "m3|other|long=a|kw=none|par=ru", inputs) is None,
          "другая конфигурация → нет")
    check(rs.trained_model_reusable(d, summary, IDENT, sel, {**inputs, "labels_gold": "3" * 64}) is None,
          "отр. контроль: другие входы → нет")
    summary.write_text(json.dumps({"model_sha256": "0" * 64}), encoding="utf-8")
    check(rs.trained_model_reusable(d, summary, IDENT, sel, inputs) is None, "отр. контроль: хэш в сводке не совпал → нет")
    summary.unlink()
    check(rs.trained_model_reusable(d, summary, IDENT, sel, inputs) is None, "отр. контроль: сводки нет (сбой до неё) → нет")


def s11_train_restart() -> None:
    print("\n[S11] Перезапуск train с готовой моделью не переобучает")
    rs = _rs()
    d = case_dir("s11")
    label = "m3|e5-small|long=b|kw=self+parent|par=ru"
    sdir = d / "summaries"
    sdir.mkdir()
    (sdir / "selection.json").write_text(json.dumps({"selected": label}), encoding="utf-8")
    (sdir / "cv_m3_e5-small.json").write_text("{}", encoding="utf-8")
    labels = d / "labels.parquet"
    labels.write_bytes(b"labels v1")
    paths = {"selection.json": sdir / "selection.json", "cv": sdir / "cv_m3_e5-small.json", "labels": labels}
    mdir = d / "model"
    mdir.mkdir()
    data = json.dumps({"run_identity": IDENT, "selected": label,
                       "inputs_sha256": {k: rs.file_sha256(p) for k, p in paths.items()}}).encode("utf-8")
    (mdir / "model.json").write_bytes(data)
    summary = d / "final_model.json"
    summary.write_text(json.dumps({"model_sha256": rs.hashlib.sha256(data).hexdigest(), "reused": True}), encoding="utf-8")
    calls = []

    def would_retrain(*a, **k):
        calls.append(1)
        raise RuntimeError("would retrain")
    # train строит единицы меток для обучения (rcv.training_units, шаг 5 открытой задачи 3).
    orig_units, orig_check = rs.rcv.training_units, rs.rdg.check_inputs
    rs.rcv.training_units = would_retrain
    rs.rdg.check_inputs = lambda *a, **k: "c" * 40
    try:
        out = rs.train(mdir, summary, summary_dir=sdir, identity=IDENT, input_paths=paths)
        check(out.get("reused") is True and not calls, "готовая модель того же коммита и входов → возвращена, без переобучения")
        labels.write_bytes(b"labels v2")
        err = raises(rs.train, mdir, summary, summary_dir=sdir, identity=IDENT, input_paths=paths)
        check(err is not None and "would retrain" in err, "отр. контроль: входы изменились → переобучение")
        labels.write_bytes(b"labels v1")
        err = raises(rs.train, mdir, summary, summary_dir=sdir, identity={**IDENT, "git_commit": "e" * 40},
                     input_paths=paths)
        check(err is not None and "would retrain" in err, "отр. контроль: другой коммит → переобучение")
    finally:
        rs.rcv.training_units, rs.rdg.check_inputs = orig_units, orig_check


def s12_model_hash() -> None:
    print("\n[S12] Хэш модели в каждой части включает калибровку")
    rs = _rs()
    d = case_dir("s12")
    v5 = d / "v5.parquet"
    synth_v5(v5)
    mdir = d / "model"
    mdir.mkdir()
    rs.save_head(rs.Head(np.zeros(4), np.ones(4), COEF.copy(), INTERCEPT), mdir / "head.npz")
    info = {"run_identity": IDENT, "platt": list(PLATT), "parallel_variant": "ru", "keyword_set": "self+parent",
            "threshold_raw": 0.5, "threshold_p_on_topic": 0.4, "training_doc_ids": [],
            "head_sha256": rs.file_sha256(mdir / "head.npz")}
    (mdir / "model.json").write_text(json.dumps(info), encoding="utf-8")
    sha = rs.file_sha256(v5)
    m1 = rs.load_model(mdir, IDENT)
    rs.score_batches(v5, m1, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    same = rs.score_batches(v5, rs.load_model(mdir, IDENT), fake_encode, d / "parts", batch_docs=7, identity=IDENT,
                            v5_sha=sha)
    check(same["reused"] == 4 and same["computed"] == 0, f"отр. контроль: та же модель → части переиспользованы {same}")
    info["platt"] = [1.3, -0.3]
    (mdir / "model.json").write_text(json.dumps(info), encoding="utf-8")
    m2 = rs.load_model(mdir, IDENT)
    again = rs.score_batches(v5, m2, fake_encode, d / "parts", batch_docs=7, identity=IDENT, v5_sha=sha)
    md = json.loads(pio.read_schema(d / "parts" / "part_00000.parquet").metadata[rs.METADATA_KEY])
    check(m2.sha256 != m1.sha256 and again["computed"] == 4 and md["model_sha256"] == m2.sha256,
          f"изменена только калибровка → другой хэш, все части пересчитаны {again}")


class FakeTok:
    """Символы -> id 2...38 (PAD = 1 не встречается); обрезка max_length."""

    def __call__(self, texts, truncation=True, max_length=None, add_special_tokens=True):
        return {"input_ids": [[2 + ord(c) % 37 for c in t][:max_length] for t in texts]}


def tiny_m2(seed: int = 0):
    import torch

    import relevance_bilstm as rb
    torch.manual_seed(seed)
    emb = torch.randn(40, 6).to(torch.float16)
    return emb, rb.BiLSTMRelevance(emb, 2, hidden=3)


def m2_expected_p(net, df: pd.DataFrame) -> np.ndarray:
    """Независимо от relevance_score: токены, log1p(n_keywords_self), parent -> сеть -> сигмоида -> Platt."""
    import relevance_bilstm as rb
    seqs = FakeTok()(df["text"].tolist(), max_length=256)["input_ids"]
    extra = np.column_stack([np.log1p(df["n_keywords_self"].astype(float)),
                             df["parent_keyword_pass"].fillna(False).astype(float)])
    raw = 1 / (1 + np.exp(-rb.predict_logits(net, seqs, extra)))
    s = np.clip(raw, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-(PLATT[0] * np.log(s / (1 - s)) + PLATT[1])))


def write_m2_model(mdir: Path, net, *, smoke=None) -> dict:
    import relevance_bilstm as rb
    rs = _rs()
    mdir.mkdir(parents=True, exist_ok=True)
    rs.save_state(rb.trainable_state(net), mdir / "state.npz")
    info = {"run_identity": IDENT, "model": "M2", "selected": "m2|kw=self+parent|par=ru", "platt": list(PLATT),
            "parallel_variant": "ru", "keyword_set": "self+parent", "threshold_raw": 0.5, "threshold_p_on_topic": 0.4,
            "training_doc_ids": ["tg_000"], "hidden": 3, "n_extra": 2, "smoke": smoke,
            "tokenizer_repo": "fake/tok", "tokenizer_revision": "0" * 40, "max_tokens": 256,
            "state_sha256": rs.file_sha256(mdir / "state.npz")}
    (mdir / "model.json").write_text(json.dumps(info), encoding="utf-8")
    return info


def s13_m2_scoring() -> None:
    print("\n[S13] M2: состояние без pickle → сеть → скоринг")
    rs = _rs()
    d = case_dir("s13")
    v5 = d / "v5.parquet"
    df = synth_v5(v5)
    emb, net = tiny_m2()
    write_m2_model(d / "model", net)
    m = rs.load_model(d / "model", IDENT)
    check(m.kind == "m2" and m.head is None and m.state is not None, f"load_model: модель M2 ({m.kind})")
    encode = rs.m2_unit_scorer(rs.m2_network(m, emb), FakeTok(), m.kw)
    _, fin, out = run_all(d, v5, m, encode=encode)
    t = pio.read_table(out)
    p = t.column("p_on_topic").to_numpy()
    check(np.max(np.abs(p - m2_expected_p(net, df))) < 1e-6, "p = сеть теста (токены, ключевые признаки, сигмоида, Platt)")
    meta = json.loads(t.schema.metadata[rs.METADATA_KEY])
    check(rs.METADATA_KEY == b"relevance_v1" and b"relevance_v0" not in t.schema.metadata and meta.get("stage") == "final"
          and meta.get("model") == "M2" and meta.get("tokenizer_revision") == "0" * 40
          and meta.get("calibration") == rs.CALIBRATION_FLAG != "v0_single_map_platt"
          and not str(meta.get("usage")).startswith("ranking only"),
          f"метаданные: ключ relevance_v1, stage final, M2, токенизатор, калибровка и использование v1 ({sorted(meta)})")
    _, other = tiny_m2(seed=1)
    p_other = m2_expected_p(other, df)
    check(np.max(np.abs(p - p_other)) > 1e-3, "отр. контроль: другое состояние сети → другие p")
    raw = (d / "model" / "state.npz").read_bytes()
    (d / "model" / "state.npz").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    err = raises(rs.load_model, d / "model", IDENT)
    check(err is not None and "StaleArtifact" in err, f"отр. контроль: испорченный state.npz → отказ ({err})")


def synth_units(n: int = 70) -> pd.DataFrame:
    """Единицы без parallel: пары документов - одна группа и один фолд."""
    rows = []
    for i in range(n):
        on = i % 3 == 0
        rows.append({"unit_id": f"u{i:03d}", "doc_id_v3": f"d{i:03d}", "half": "", "on_topic": on,
                     "group": f"g{i // 2:03d}", "fold": (i // 2) % 5,
                     "text": ("налог бюджет " if on else "погода кино ") * (1 + i % 4) + str(i),
                     "n_keywords_self": int(on) * (1 + i % 2), "parent_keyword_pass": None if i % 2 else on})
    return pd.DataFrame(rows)


def m2_inputs(units: pd.DataFrame):
    rs = _rs()
    return FakeTok()(units["text"].tolist(), max_length=256)["input_ids"], rs.rcv.keyword_columns(units, "self+parent")


def s14_final_fit() -> None:
    print("\n[S14] Финальная M2 = один фолд CV на всех единицах")
    import relevance_bilstm as rb
    rs = _rs()
    units = synth_units()
    seqs, extra = m2_inputs(units)
    emb, _ = tiny_m2()
    r = rs.fit_final_m2(units, seqs, extra, emb, max_epochs=3, patience=2, seed=42, hidden=3, batch_size=8)
    fit_i, val_i = np.asarray(r["fit_idx"]), np.asarray(r["val_idx"])
    check(len(set(fit_i) & set(val_i)) == 0 and sorted(set(fit_i) | set(val_i)) == list(range(len(units))),
          "обучение и валидация не пересекаются и покрывают все единицы")
    check(np.array_equal(val_i, rb.validation_split(units, 42)[1]), "валидационная часть — rb.validation_split (как в фолде CV)")
    check(not set(units["group"].iloc[fit_i]) & set(units["group"].iloc[val_i]), "группы не делятся")
    check(0 < len(r["history"]) <= 3, f"эпох: {len(r['history'])}")
    net = rb.restore(emb, extra.shape[1], r["state"], 3)
    p_val = 1 / (1 + np.exp(-rb.predict_logits(net, [seqs[i] for i in val_i], extra[val_i])))
    thr, platt = rs.rcv.thresholds_and_platt(units.iloc[val_i].reset_index(drop=True), p_val)
    check(thr == r["thresholds"] and platt == r["platt"] and np.array_equal(p_val, r["p_val"]),
          "порог и Platt — по валидационным единицам восстановленной сети")


def s15_cv_reproduction() -> None:
    print("\n[S15] Воспроизведение фолда CV")
    import relevance_bilstm as rb
    rs = _rs()
    d = case_dir("s15")
    units = synth_units()
    seqs, extra = m2_inputs(units)
    emb, _ = tiny_m2()
    rb.cross_validate(units, seqs, extra, emb, max_epochs=3, patience=2, batch_size=8, hidden=3, seed=42,
                      parts_dir=d, label="m2_self+parent", identity=IDENT)
    part = d / "m2_self+parent_fold0.json"
    kw = {"hidden": 3, "batch_size": 8, "seed": 42}
    err = raises(rs.cv_fold_reproduction, units, seqs, extra, emb, part, **kw)
    r = rs.cv_fold_reproduction(units, seqs, extra, emb, part, **kw) if err is None else {}
    check(err is None and r.get("fold") == 0 and r.get("abs_diff", 1.0) <= rs.REPRO_TOL,
          f"одна эпоха того же фолда → та же потеря на валидации ({err or r.get('abs_diff')})")
    saved = json.loads(part.read_text(encoding="utf-8"))
    bad = d / "bad.json"
    for what, change in (("потеря в части изменена", lambda s: s["history"][0].update(val_loss=s["history"][0]["val_loss"] + 0.01)),
                         ("другие единицы фолда", lambda s: s["unit_ids"].reverse())):
        s = json.loads(json.dumps(saved))
        change(s)
        bad.write_text(json.dumps(s), encoding="utf-8")
        err = raises(rs.cv_fold_reproduction, units, seqs, extra, emb, bad, **kw)
        check(err is not None and "ValueError" in err, f"отр. контроль: {what} → отказ")
    err = raises(rs.cv_fold_reproduction, units, seqs, extra, emb, part, **{**kw, "seed": 7})
    check(err is not None and "ValueError" in err, "отр. контроль: другой seed → отказ")


SMOKE_GUARD = "        raise ValueError(f\"смоук пишется только в отдельный --model-dir, не в {MODEL_DIR}\")\n"
SMOKE_MUTANTS = (("защита снята", "        pass\n"),
                 ("защита пишет в модель до отказа",
                  "        (Path(model_dir) / \"model.json\").write_text(\"smoke\", encoding=\"utf-8\")\n" + SMOKE_GUARD))


def file_shas(folder: Path, names) -> dict:
    return {n: hashlib.sha256((folder / n).read_bytes()).hexdigest() if (folder / n).is_file() else None for n in names}


def smoke_into_final(rs_mod, d: Path) -> tuple[str | None, bool]:
    """Смоук в каталог финальной модели (MODEL_DIR модуля подменён на d/final с файлами-образцами):"""
    final = d / "final"
    final.mkdir(parents=True)
    names = ("model.json", "state.npz")
    for n in names:
        (final / n).write_bytes(f"sentinel {n}".encode("utf-8"))
    before = file_shas(final, names)
    with mock.patch.object(rs_mod, "MODEL_DIR", final):
        err = raises(rs_mod.train, final, d / "final_model.json", smoke=100, identity=IDENT, summary_dir=d)
    return err, file_shas(final, names) == before


def load_copy(src: str, name: str, d: Path):
    path = d / f"{name}.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                    # dataclass ищет модуль в sys.modules при загрузке
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def s16_smoke_guards() -> None:
    print("\n[S16] Смоук не попадает в финальную модель")
    rs = _rs()
    d = case_dir("s16")
    real = file_shas(rs.MODEL_DIR, ("model.json", "state.npz"))
    err, unchanged = smoke_into_final(rs, case_dir("s16_guard"))
    check(err is not None and err.startswith("ValueError") and "смоук" in err and unchanged,
          "смоук в каталог финальной модели → отказ, файлы модели побайтно те же")
    check(file_shas(rs.MODEL_DIR, ("model.json", "state.npz")) == real, "настоящая финальная модель не тронута")
    src = Path(rs.__file__).read_text(encoding="utf-8")
    for i, (name, repl) in enumerate(SMOKE_MUTANTS):
        if src.count(SMOKE_GUARD) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(SMOKE_GUARD)} раз, нужен 1")
            continue
        dm = case_dir(f"s16_mut{i}")
        m_err, m_unchanged = smoke_into_final(load_copy(src.replace(SMOKE_GUARD, repl), f"rs_s16_mut{i}", dm), dm)
        caught = not (m_err is not None and m_err.startswith("ValueError") and "смоук" in m_err and m_unchanged)
        check(caught, f"мутант «{name}» пойман ({(m_err or '')[:60]}; файлы те же: {m_unchanged})")
    _, net = tiny_m2()
    sel = "m2|kw=self+parent|par=ru"
    for smoke, want in ((100, None), (None, 100)):
        info = write_m2_model(d / f"m{smoke}", net, smoke=smoke)
        info["inputs_sha256"] = {"a": "1" * 64}
        data = json.dumps(info).encode("utf-8")
        (d / f"m{smoke}" / "model.json").write_bytes(data)
        summary = d / f"s{smoke}.json"
        summary.write_text(json.dumps({"model_sha256": rs.hashlib.sha256(data).hexdigest()}), encoding="utf-8")
        same = rs.trained_model_reusable(d / f"m{smoke}", summary, IDENT, sel, info["inputs_sha256"], smoke=smoke)
        other = rs.trained_model_reusable(d / f"m{smoke}", summary, IDENT, sel, info["inputs_sha256"], smoke=want)
        check(same is not None and other is None, f"модель smoke={smoke}: переиспользуется тем же режимом, не smoke={want}")


def d1_empty() -> None:
    print("\n[D1] Пустой v5")
    d = case_dir("d1")
    v5 = d / "v5.parquet"
    synth_v5(v5, n=0)
    err = raises(run_all, d, v5, fake_model())
    t = pio.read_table(d / "scored.parquet") if (d / "scored.parquet").exists() else None
    check(err is None and t is not None and t.num_rows == 0 and t.schema.names[-2:] == ["p_on_topic", "in_training"],
          f"0 строк, две новые колонки, не падение ({err})")


def main(out_dir: Path | None = None) -> None:
    """Все случаи; провал - AssertionError. / Барлық жағдай; сәтсіздік - AssertionError."""
    global OUT_DIR
    prev_out_dir = OUT_DIR
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="relevance_score_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FAILURES.clear()
        print("=" * 78)
        print("Скоринг v5: батчи, возобновление, сборка, проверка")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        try:
            _rs()
        except ImportError as exc:
            check(False, f"relevance_score импортируется ({exc})")
        else:
            s1_end_to_end()
            s2_resume()
            s3_finalize_guards()
            s4_stale_parts()
            s5_atomic()
            s6_verify()
            s7_head()
            s8_subset()
            s9_preflight()
            s10_train_reuse()
            s11_train_restart()
            s12_model_hash()
            s13_m2_scoring()
            s14_final_fit()
            s15_cv_reproduction()
            s16_smoke_guards()
            d1_empty()
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out_dir


def test_relevance_score(tmp_path: Path) -> None:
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
