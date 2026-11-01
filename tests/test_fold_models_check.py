# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "scripts" / "dev", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import relevance_v0 as rv  # noqa: E402
import sentiment_cv as sc  # noqa: E402
import sentiment_final as sf  # noqa: E402
import sentiment_run as sr  # noqa: E402
import test_sentiment_run as tr  # noqa: E402
import train_one_fold as tf  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "dev" / "fold_models_check.py"
FAILURES: list[str] = []
SINK: list | None = None
IDENT = {"git_commit": "d" * 40, "git_dirty": False, "dirty_paths": [], "untracked_paths": [], "code_clean": True}


def check(condition: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(condition))
        return
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")
    if not condition:
        FAILURES.append(label)


def raises(fn, *a, **k) -> str | None:
    try:
        fn(*a, **k)
    except (Exception, SystemExit) as exc:  # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"
    return None


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("fold_models_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def _data():
    units, docs = sr.on_topic_units(tr.synth_joined())
    docs = docs.reset_index(drop=True)
    return units, docs, sc.sentiment_folds(docs), None, {"labels_manifest_sha256": "L" * 64, "v5_rows": 0}


class Stub:
    """Подмена make_ft_trainer: q зависит от текста, обучающей части и всех настроек; записывает настройки вызова."""

    def __init__(self):
        self.config = []

    def make(self, name, *, epochs=sc.FT_EPOCHS, max_len=sc.FT_MAX_LEN, device="cpu", seed=sc.FOLD_SEED, load_model=None, load_tokenizer=None):
        cfg = (name, epochs, max_len, device, seed, load_model, load_tokenizer)
        self.config.append(cfg)

        def train(u_fit, u_val):
            return stub_trained(len(u_fit) + seed % 97 + epochs + max_len)
        return train


def stub_trained(k: int) -> sc.Trained:
    def predict(texts):
        z = np.array([[len(t) % 7 + 1.0, (len(t) * k) % 5 + 1.0, k % 3 + 1.0] for t in texts])
        return z / z.sum(axis=1, keepdims=True)
    return sc.Trained(lambda df: df["text"].tolist(), predict, np.array([1.2, 0.7, 1.5]), {"k": k})


def stub_builder() -> sf.Builder:
    def save(trained, d):
        (d / "model.pt").write_text(json.dumps(trained.model), encoding="utf-8")
        return ["model.pt"]

    def load_(d, w):
        return stub_trained(json.loads((d / "model.pt").read_text(encoding="utf-8"))["k"])
    return sf.Builder("neural", save, load_)


MODS = types.SimpleNamespace(sr=sr, sc=sc, sf=sf, rv=rv, tf=tf)


def _oof_from_cv(data, stub) -> dict:
    units, docs, folds, _, _ = data
    with mock.patch.object(sc, "make_ft_trainer", stub.make):
        out = sc.run_neural(units, docs, folds, sc.make_ft_tp(sr.FT_NAMES["xlmr_ft"], epochs=sc.FT_EPOCHS, device="cpu"))
    return {"doc_ids": docs["doc_id_v3"].astype(str).tolist(), "folds": [int(f) for f in np.asarray(folds)], "p": np.asarray(out.p).tolist(),
            "p_dec": np.asarray(out.p_dec).tolist(), "temperatures": {str(k): v for k, v in out.temperatures.items()}}


def _train_all(a, data, d: Path, stub) -> dict:
    with mock.patch.object(sc, "make_ft_trainer", stub.make), mock.patch.object(rv, "run_identity", lambda: IDENT):
        return {f: a.train_fold(MODS, "xlmr_ft", fold=f, device="cpu", threads=None, out_dir=d, data=data, builder=stub_builder())
                for f in sorted(set(np.asarray(data[2]).tolist()))}


def g1_same_path(a) -> None:
    data = _data()
    cv_stub, st = Stub(), Stub()
    oof = _oof_from_cv(data, cv_stub)
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        _train_all(a, data, d, st)
        check(set(st.config) == set(cv_stub.config) and len(set(st.config)) == 1, "настройки тренера = make_ft_tp, как в CV")
        recs = a.read_fold_records(d, sorted(set(oof["folds"])))
        r = a.compare_oof(oof, recs)
        check(r["exact"] and r["differing_values"] == 0 and r["max_abs_diff"] == 0.0 and r["documents"] == len(oof["doc_ids"]), "пять фолдов = OOF побитно")
        check((d / "fold0" / "final.json").is_file() and (d / "fold0" / "model.pt").is_file(), "модель фолда сохранена")
        before = (d / "fold0.json").read_text(encoding="utf-8")
        calls = len(st.config)
        with mock.patch.object(sc, "make_ft_trainer", st.make), mock.patch.object(rv, "run_identity", lambda: IDENT):
            a.train_fold(MODS, "xlmr_ft", fold=0, device="cpu", threads=None, out_dir=d, data=data, builder=stub_builder())
        check(len(st.config) == calls and (d / "fold0.json").read_text(encoding="utf-8") == before, "готовый фолд не обучается заново")
    with tempfile.TemporaryDirectory() as t, mock.patch.object(rv, "run_identity", lambda: {**IDENT, "code_clean": False}):
        check(raises(a.train_fold, MODS, "xlmr_ft", fold=0, device="cpu", threads=None, out_dir=Path(t), data=data, builder=stub_builder()) is not None, "незакоммиченный код — отказ")


def _oof_small() -> tuple[dict, dict]:
    p = np.array([[0.2, 0.3, 0.5], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4], [0.25, 0.25, 0.5]])
    oof = {"doc_ids": ["a", "b", "c", "d"], "folds": [0, 1, 0, 1], "p": p.tolist(), "p_dec": (p[::-1]).tolist(), "temperatures": {"0": 1.1, "1": 0.9}}
    rec = {f: {"test_doc_ids": [d for d, x in zip(oof["doc_ids"], oof["folds"]) if x == f], "p": p[np.array(oof["folds"]) == f].tolist(),
               "p_dec": p[::-1][np.array(oof["folds"]) == f].tolist(), "temperature": oof["temperatures"][str(f)]} for f in (0, 1)}
    return oof, rec


def g2_compare(a) -> None:
    oof, rec = _oof_small()
    check(a.compare_oof(oof, rec)["exact"], "равны")
    bit = json.loads(json.dumps(rec))
    bit = {int(k): v for k, v in bit.items()}
    bit[1]["p"][0][1] = float(np.nextafter(bit[1]["p"][0][1], 1.0))
    r = a.compare_oof(oof, bit)
    check(not r["exact"] and r["differing_values"] == 1 and 0 < r["max_abs_diff"] < 1e-15, "последний бит p ловится; разность показана")
    q = {k: {**v, "p_dec": np.asarray(v["p_dec"]).tolist()} for k, v in rec.items()}
    q[0]["p_dec"][0][0] += 0.01
    check(not a.compare_oof(oof, q)["exact"], "p_dec сравнивается")
    t_ = {k: dict(v) for k, v in rec.items()}
    t_[0]["temperature"] = 1.2
    r = a.compare_oof(oof, t_)
    check(not r["exact"] and not r["folds"]["0"]["temperature_equal"], "температура сравнивается")
    check(not a.compare_oof(oof, {0: rec[0]})["exact"], "нет фолда — не равны")
    o = {k: dict(v) for k, v in rec.items()}
    o[0]["test_doc_ids"] = ["c", "a"]
    check(not a.compare_oof(oof, o)["exact"], "другой порядок документов — не равны")


def g3_guards(a) -> None:
    check(a.out_dir_problem(Path("/x/co/logs/sentiment_v1/o"), Path("/x/co/logs/sentiment_v1"), Path("/x/co")) is not None, "внутри корня CV — отказ")
    check(a.out_dir_problem(Path("/x/co/models/o"), Path("/x/co/logs/sentiment_v1"), Path("/x/co")) is not None, "внутри закреплённой копии — отказ")
    check(a.out_dir_problem(Path("/y/o"), Path("/x/co/logs/sentiment_v1"), Path("/x/co")) is None, "снаружи — можно")
    env = {k: "v" for k in a.ENV_KEYS}
    check(a.environment_problems(env, dict(env)) == [], "то же окружение")
    check(a.environment_problems({**env, "torch": "w"}, env) == ["torch"] and a.environment_problems({**env, "device": "cpu"}, env) == ["device"], "другое окружение называется")
    good = types.SimpleNamespace(__file__="/x/co/scripts/m.py")
    bad = types.SimpleNamespace(__file__="/x/main/scripts/m.py")
    check(a.foreign_modules({"g": good}, Path("/x/co")) == [] and a.foreign_modules({"g": good, "b": bad}, Path("/x/co")) == ["b"], "модуль не из копии называется")


def _score_setup(a, d: Path, data, stub):
    _train_all(a, data, d, stub)
    _, docs, _, _, _ = data
    v5 = pd.DataFrame({"doc_id": docs["doc_id_v3"].astype(str), "text": [f"текст {'x' * (i % 11)}" for i in range(len(docs))],
                       "language": "ru", "actor_type": "mass"}).reset_index(drop=True)
    ids = v5["doc_id"].tolist()[:12]
    final_dir = d / "final"
    fitted = sc.Fitted(stub_trained(500), 1.05)
    sf.save_final(stub_builder(), fitted, final_dir, {"model": "xlmr_ft"})
    u = sf.v5_units(v5[v5["doc_id"].isin(ids)].reset_index(drop=True))
    p, _ = sf.score_units(stub_builder(), fitted, u, ids)
    scores = pd.DataFrame({"doc_id": ids, **{c: p[:, i] for i, c in enumerate(sf.PROB_COLS)}, "S": p[:, 2] - p[:, 0]})
    return v5, ids, final_dir, scores


def g4_score(a) -> None:
    data = _data()
    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        st = Stub()
        oof = _oof_from_cv(data, Stub())
        v5, ids, final_dir, scores = _score_setup(a, d, data, st)
        kw = dict(data=data, v5=v5, ids=ids, final_dir=final_dir, scores=scores, builder=stub_builder(), oof=oof)
        check(raises(a.score_folds, MODS, d, **kw) is not None, "нет записи сверки — отказ")
        (d / a.VERIFY_NAME).write_text(json.dumps({"exact": False}), encoding="utf-8")
        check(raises(a.score_folds, MODS, d, **kw) is not None, "сверка не точная — отказ")
        (d / a.VERIFY_NAME).write_text(json.dumps({"exact": True}), encoding="utf-8")
        res = a.score_folds(MODS, d, **kw)
        z = np.load(d / a.SCORES_NAME)
        check(z["S_folds"].shape == (5, 12) and z["S_final"].shape == (12,) and list(z["doc_ids"]) == ids, "S пяти фолдов и итоговой модели на документах")
        check(np.abs(z["S_final"] - scores["S"].to_numpy()).max() < 1e-12 and res["final_rescored_max_abs_diff"] <= a.RELOAD_TOL, "итоговая модель = файлу оценок")
        check(res["reload_max_abs_diff"] == 0.0 and z["S_folds"].std(axis=0).max() > 0, "перезагруженные модели воспроизводят фолды; модели различаются")
        _, fit0 = sf.load_final(d / "fold0", stub_builder())
        p0, _ = sf.score_units(stub_builder(), fit0, sf.v5_units(v5[v5["doc_id"].isin(ids)].set_index("doc_id", drop=False).loc[ids].reset_index(drop=True)), ids)
        check(np.array_equal(z["S_folds"][0], p0[:, 2] - p0[:, 0]), "S фолда = P(+1) − P(−1)")
        check("doc_ids" not in res and not any(i in json.dumps(res) for i in ids), "в записи скоринга нет документов")
        wrong = scores.assign(**{sf.PROB_COLS[0]: scores[sf.PROB_COLS[0]] + 0.01})
        check(raises(a.score_folds, MODS, d, **{**kw, "scores": wrong}) is not None, "итоговая модель ≠ файлу — отказ")
        bad_oof = json.loads(json.dumps(oof))
        bad_oof["p"][0][0] += 0.01
        check(raises(a.score_folds, MODS, d, **{**kw, "oof": bad_oof}) is not None, "перезагруженный фолд ≠ OOF — отказ")


def g5_table(a) -> None:
    lay = np.array(["mass"] * 13 + ["government"] * 7 + ["mass"] * 2)
    y = np.array([1] * 20 + [-1] * 2)
    final = np.array([0.5] * 13 + [0.9] * 7 + [-0.2, -0.3])
    folds = np.vstack([np.array([v] * 13 + [0.8] * 7 + [-0.1, -0.1]) for v in (0.1, 0.2, 0.3, 0.2, 0.2)])
    t = a.folds_table(folds, final, lay, y, seed=1)
    m = t["mass|1"]
    check(m["final"]["n"] == 13 and m["final"]["mean"] == 0.5, "итоговая модель: свой слой")
    check([round(x["mean"], 6) for x in m["folds"]] == [0.1, 0.2, 0.3, 0.2, 0.2], "каждая модель фолда")
    check(abs(m["mean_of_folds"]["mean"] - 0.2) < 1e-12 and m["mean_of_folds"]["n"] == 13, "среднее пяти")
    check(abs(m["final_minus_folds"]["mean"] - 0.3) < 1e-12 and m["final_minus_folds"]["ci"][0] > 0, "парная разность итоговая − среднее")
    check(t["mass|-1"]["final"] == {"n": 2, "mean": None, "ci": None} and t["mass|-1"]["final_minus_folds"]["mean"] is None, "два документа: средних нет")


def g6_within(a) -> None:
    o = np.array([0] * 10 + [0] * 6 + [0] * 2 + [1] * 8 + [1] * 4)
    c = np.array([0] * 10 + [1] * 6 + [-1] * 2 + [1] * 8 + [0] * 4)
    s = np.array([0.0] * 10 + [0.4] * 6 + [-0.5, -0.6] + [0.7] * 8 + [0.2] * 4)
    t = a.within_table(s, o, c, seed=1)
    check(t["cells"]["0|1"]["n"] == 6 and abs(t["cells"]["0|1"]["mean"] - 0.4) < 1e-12 and t["cells"]["0|0"]["mean"] == 0.0, "ячейки: метка владельца | метка второго")
    check(t["cells"]["0|-1"] == {"n": 2, "mean": None, "ci": None}, "меньше трёх: среднего нет")
    x = t["contrasts"]["owner 0: second 1 minus 0"]
    check(abs(x["mean"] - 0.4) < 1e-12 and np.allclose(x["ci"], [0.4, 0.4]) and x["n"] == [6, 10], "контраст внутри метки владельца")
    check(not any("-1" in k.split(":")[1] for k in t["contrasts"] if k.startswith("owner 0")), "контраст только по показанным ячейкам")
    check(abs(t["contrasts"]["owner 1: second 1 minus 0"]["mean"] - 0.5) < 1e-12, "контраст второй метки")
    ids = ["DOCX1", "DOCX2"]
    check(raises(a.assert_blind, {"x": "DOCX1"}, ids) is not None and raises(a.assert_blind, {"x": list(range(400))}, ids) is not None and raises(a.assert_blind, t, ids) is None,
          "идентификатор или длинный список — отказ; таблица проходит")


GROUPS = (("G1", g1_same_path), ("G2", g2_compare), ("G3", g3_guards), ("G4", g4_score), ("G5", g5_table), ("G6", g6_within))
MUTANTS = [("другой сид тренера", "epochs=settings[\"ft_epochs\"], device=device)", "epochs=settings[\"ft_epochs\"], device=device, seed=sc.FOLD_SEED + 1)", g1_same_path),
           ("сверка с допуском", "same = a_.tobytes() == b_.tobytes()", "same = bool(np.allclose(a_, b_))", g2_compare),
           ("p_dec не сверяется", 'for key in ("p", "p_dec"):', 'for key in ("p",):', g2_compare),
           ("температура не сверяется", "exact = exact and t_equal", "exact = exact", g2_compare),
           ("скоринг без сверки", "if not verified.get(\"exact\"):", "if False:", g4_score),
           ("файл оценок не сверяется", "if final_diff > RELOAD_TOL:", "if False:", g4_score),
           ("перезагрузка не сверяется", "if reload_diff > RELOAD_TOL:", "if False:", g4_score),
           ("S не тот", "p[:, 2] - p[:, 0]", "p[:, 2]", g4_score),
           ("разность не парная", "d.unpooled(final - avg, m, lab, seed=seed)", "d.unpooled(final, m, lab, seed=seed)", g5_table),
           ("контраст поверх скрытых ячеек", "if cells[hi][\"mean\"] is None or cells[lo][\"mean\"] is None:", "if False:", g6_within),
           ("проверка слепоты отключена", "amc.assert_aggregates(obj, ids)", "pass", g6_within)]


def main() -> None:
    global SINK
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Диагностики пункта 7")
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
        except Exception:  # noqa: BLE001 - падение группы тоже ловит мутанта
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_fold_models_check() -> None:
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
