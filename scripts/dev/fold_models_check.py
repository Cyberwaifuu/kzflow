from __future__ import annotations

import argparse
import json
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

MAIN_ROOT = Path(__file__).resolve().parents[2]
MODEL = "xlmr_ft"
VERIFY_NAME = "verify.json"
SCORES_NAME = "fold_scores.npz"
RELOAD_TOL = 1e-4               # как P_TOL проверки согласия: повторный скоринг и файл
ENV_KEYS = ("os", "machine", "processor", "python", "torch", "transformers", "sklearn", "numpy", "device", "torch_threads")
LAYERS = ("government", "blogger", "mass")
LABELS = (-1, 0, 1)
CHECKOUT_MODULES = ("relevance_v0", "sentiment_run", "sentiment_cv", "sentiment_final", "sentiment_finetune", "train_one_fold",
                    "integrity_manifest", "stage_done", "parquet_io", "training_labels")


# 1. Проверки / Тексерулер
def out_dir_problem(out: Path, cv_root: Path, checkout: Path) -> str | None:
    out, cv_root, checkout = Path(out).resolve(), Path(cv_root).resolve(), Path(checkout).resolve()
    if out == cv_root or cv_root in out.parents:
        return f"{out} внутри корня выходов CV: select не должен его видеть"
    if out == checkout or checkout in out.parents:
        return f"{out} внутри закреплённой копии"
    return None


def environment_problems(env: dict, recorded: dict) -> list[str]:
    return [k for k in ENV_KEYS if env.get(k) != recorded.get(k)]


def foreign_modules(mods: dict, checkout: Path) -> list[str]:
    root = Path(checkout).resolve()
    return [name for name, m in mods.items() if root not in Path(m.__file__).resolve().parents]


def assert_blind(obj, ids) -> None:
    """Ничего на документ: проверка расхождений автора идёт вслепую к модели."""
    import agreement_model_check as amc
    amc.assert_aggregates(obj, ids)


# 2. Фолды / Фолдтар
def train_fold(mods, model: str, *, fold: int, device: str, threads: int | None, out_dir: Path, data=None, builder=None) -> Path:
    sr, sc, sf, rv, tf = mods.sr, mods.sc, mods.sf, mods.rv, mods.tf
    out_dir = Path(out_dir)
    if (bad := out_dir_problem(out_dir, sr.OUT_DIR, rv.PROJECT_ROOT)) is not None:
        raise ValueError(bad)
    path = out_dir / f"fold{fold}.json"
    if path.is_file():
        print(f"{path.name}: готов, не считается заново", flush=True)
        return path
    identity = rv.run_identity()
    if not identity["code_clean"]:
        raise rv.StaleArtifact("код не закоммичен — как у CV")
    device = sr.resolve_device(model, device)
    env = sr.environment(device, threads)
    units, docs, folds, _, info = data if data is not None else sr.build_data()
    settings = sr.model_settings(model, None)
    held: dict = {}
    base = sc.make_ft_trainer(sr.FT_NAMES[model], epochs=settings["ft_epochs"], device=device)

    def train(u_fit, u_val):
        held["trained"] = base(u_fit, u_val)
        return held["trained"]
    parts = tf._OneFoldParts(fold)
    t0 = time.time()
    try:
        sc.run_neural(units, docs, folds, sc.as_train_predict(train), parts=parts)
    except tf._FoldDone:
        pass
    if parts.rec is None:
        raise ValueError(f"фолд {fold} не обучен")
    rec = {"model": model, "fold": fold, "device": device, "settings": settings, "run_identity": identity, "environment": env,
           "labels_manifest_sha256": info["labels_manifest_sha256"], "seconds": round(time.time() - t0, 1), **parts.rec}
    sf.save_final(builder if builder is not None else fold_builder(mods, model, settings, device), sc.Fitted(held["trained"], float(rec["temperature"])),
                  out_dir / f"fold{fold}", {k: rec[k] for k in ("model", "fold", "device", "settings", "run_identity", "labels_manifest_sha256")})
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def fold_builder(mods, model: str, settings: dict, device: str):
    epochs = settings["ft_epochs"]
    return mods.sf.ft_builder(mods.sr.FT_NAMES[model], epochs=epochs, device=device)


def read_fold_records(out_dir: Path, folds: list[int]) -> dict:
    return {f: json.loads((Path(out_dir) / f"fold{f}.json").read_text(encoding="utf-8")) for f in folds if (Path(out_dir) / f"fold{f}.json").is_file()}


def compare_oof(oof: dict, recs: dict) -> dict:
    """Побитно: документы фолда и их порядок, p, p_dec, температура. Разность показывается, допуска нет."""
    ids, fold_of = np.asarray(oof["doc_ids"]), np.asarray(oof["folds"])
    exact, out, n_diff, max_abs = True, {}, 0, 0.0
    missing = [int(f) for f in sorted(set(fold_of.tolist())) if int(f) not in recs]
    exact = exact and not missing
    docs = 0
    for f, rec in sorted(recs.items()):
        rows = np.flatnonzero(fold_of == f)
        same_ids = ids[rows].tolist() == list(rec["test_doc_ids"])
        exact = exact and same_ids
        row: dict = {"documents": int(len(rows)), "same_documents": bool(same_ids)}
        if same_ids:
            docs += int(len(rows))
            for key in ("p", "p_dec"):
                a_, b_ = np.asarray(oof[key], dtype=np.float64)[rows], np.asarray(rec[key], dtype=np.float64)
                same = a_.tobytes() == b_.tobytes()
                exact = exact and same
                row[f"{key}_differing"], row[f"{key}_max_abs_diff"] = int((a_ != b_).sum()), float(np.abs(a_ - b_).max())
                n_diff += row[f"{key}_differing"]
                max_abs = max(max_abs, row[f"{key}_max_abs_diff"])
        t_equal = float(oof["temperatures"][str(f)]) == float(rec["temperature"])
        exact = exact and t_equal
        row["temperature_equal"] = t_equal
        out[str(f)] = row
    return {"exact": bool(exact), "documents": docs, "differing_values": n_diff, "max_abs_diff": max_abs, "missing_folds": missing, "folds": out}


def score_folds(mods, out_dir: Path, *, data, v5, ids: list[str], final_dir: Path, scores, builder, oof: dict, device: str = "cpu") -> dict:
    sc, sf = mods.sc, mods.sf
    out_dir = Path(out_dir)
    v_path = out_dir / VERIFY_NAME
    verified = json.loads(v_path.read_text(encoding="utf-8")) if v_path.is_file() else {}
    if not verified.get("exact"):
        raise SystemExit("скоринг только после точной сверки с OOF")
    units, docs, folds, _, _ = data
    docs, folds = docs.reset_index(drop=True), np.asarray(folds)
    u = units.reset_index(drop=True)
    uf = u["doc_id_v3"].map(dict(zip(docs["doc_id_v3"], folds))).to_numpy()
    frame = v5[v5["doc_id"].astype(str).isin(set(ids))].set_index("doc_id", drop=False).loc[ids].reset_index(drop=True)
    target = sf.v5_units(frame)
    stored, fold_of = np.asarray(oof["p"], dtype=np.float64), np.asarray(oof["folds"])
    fold_ids = sorted(set(fold_of.tolist()))
    S_folds = np.empty((len(fold_ids), len(ids)))
    reload_diff = 0.0
    t0 = time.time()
    for j, f in enumerate(fold_ids):
        _, fitted = sf.load_final(out_dir / f"fold{f}", builder)
        rows = np.flatnonzero(fold_of == f)
        p_te, _ = sf.score_units(builder, fitted, u[uf == f].reset_index(drop=True), np.asarray(oof["doc_ids"])[rows].tolist())
        reload_diff = max(reload_diff, float(np.abs(p_te - stored[rows]).max()))
        if reload_diff > RELOAD_TOL:
            raise SystemExit(f"фолд {f}: перезагруженная модель ≠ OOF: {reload_diff}")
        p, _ = sf.score_units(builder, fitted, target, ids)
        S_folds[j] = p[:, 2] - p[:, 0]
        release(fitted, device)
    _, final = sf.load_final(final_dir, builder)
    p_final, _ = sf.score_units(builder, final, target, ids)
    release(final, device)
    t = scores.set_index("doc_id").loc[ids]
    final_diff = float(np.abs(t[list(sf.PROB_COLS)].to_numpy(dtype=float) - p_final).max())
    if final_diff > RELOAD_TOL:
        raise SystemExit(f"итоговая модель ≠ файлу оценок: {final_diff}")
    tmp = out_dir / (SCORES_NAME + ".tmp.npz")
    np.savez(tmp, doc_ids=np.asarray(ids), S_folds=S_folds, S_final=t["S"].to_numpy(dtype=float))
    os.replace(tmp, out_dir / SCORES_NAME)
    return {"documents": len(ids), "fold_models": len(fold_ids), "reload_max_abs_diff": reload_diff, "final_rescored_max_abs_diff": final_diff,
            "reload_tolerance": RELOAD_TOL, "seconds": round(time.time() - t0, 1), "nan": int(np.isnan(S_folds).sum())}


def release(fitted, device: str) -> None:
    del fitted
    if device == "mps":
        import torch
        torch.mps.empty_cache()


# 3. Таблицы / Кестелер
def folds_table(S_folds: np.ndarray, final: np.ndarray, layer: np.ndarray, y: np.ndarray, *, seed: int) -> dict:
    """Слой x метка: итоговая модель, каждый фолд, среднее пяти, парная разность итоговая - среднее пяти."""
    import _chain_dummies_mc as d
    out = {}
    avg = S_folds.mean(axis=0)
    for lay in LAYERS:
        m = layer == lay
        for lab_value in LABELS:
            lab = y == lab_value
            out[f"{lay}|{lab_value}"] = {"final": d.unpooled(final, m, lab, seed=seed), "folds": [d.unpooled(s, m, lab, seed=seed) for s in S_folds],
                                         "mean_of_folds": d.unpooled(avg, m, lab, seed=seed), "final_minus_folds": d.unpooled(final - avg, m, lab, seed=seed)}
    return out


def within_table(s: np.ndarray, owner: np.ndarray, second: np.ndarray, *, seed: int) -> dict:
    """Внутри метки основного разметчика: S по метке второго разметчика и контрасты показанных ячеек с независимым бутстрепом."""
    import _chain_dummies_mc as d
    rng = np.random.default_rng(seed)
    table, contrasts = {}, {}
    all_docs = np.ones(len(s), dtype=bool)
    for o in LABELS:
        cells = {c: d.unpooled(s, owner == o, second == c, seed=seed) for c in LABELS}
        table.update({f"{o}|{c}": cells[c] for c in LABELS})
        for hi in LABELS:
            for lo in LABELS:
                if hi <= lo:
                    continue
                if cells[hi]["mean"] is None or cells[lo]["mean"] is None:
                    continue
                a, b = s[all_docs & (owner == o) & (second == hi)], s[all_docs & (owner == o) & (second == lo)]
                boot = a[rng.integers(0, len(a), (d.BOOT_B, len(a)))].mean(axis=1) - b[rng.integers(0, len(b), (d.BOOT_B, len(b)))].mean(axis=1)
                contrasts[f"owner {o}: second {hi} minus {lo}"] = {"n": [int(len(a)), int(len(b))], "mean": float(a.mean() - b.mean()),
                                                                   "ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return {"cells": table, "contrasts": contrasts, "documents": int(len(s)), "boot": d.BOOT_B}


# 4. Команды / Командалар
def use_checkout(checkout: Path) -> types.SimpleNamespace:
    """Код и данные закреплённой копии; основной репозиторий убирается из пути, чтобы ничего не подхватить из него."""
    import importlib
    root = Path(checkout).expanduser().resolve()
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [str(root / "scripts"), str(root / "scripts" / "dev")] + [p for p in sys.path if p != here]
    loaded = {name: importlib.import_module(name) for name in CHECKOUT_MODULES}
    if (bad := foreign_modules(loaded, root)):
        raise SystemExit(f"модули не из копии: {bad}")
    return types.SimpleNamespace(sr=loaded["sentiment_run"], sc=loaded["sentiment_cv"], sf=loaded["sentiment_final"], rv=loaded["relevance_v0"],
                                 tf=loaded["train_one_fold"], im=loaded["integrity_manifest"], sd=loaded["stage_done"], pio=loaded["parquet_io"],
                                 tl=loaded["training_labels"])


def read_oof(mods) -> dict:
    return json.loads((Path(mods.sr.OUT_DIR) / f"oof_{MODEL}.json").read_text(encoding="utf-8"))


def require_environment(mods, oof: dict, device: str) -> str:
    device = mods.sr.resolve_device(MODEL, device)
    if (bad := environment_problems(mods.sr.environment(device, None), oof["environment"])):
        raise SystemExit(f"окружение ≠ OOF: {bad}")
    return device


def cmd_train(a) -> int:
    mods = use_checkout(a.checkout)
    mods.im.require("cv")
    device = require_environment(mods, read_oof(mods), a.device)
    path = train_fold(mods, MODEL, fold=a.fold, device=device, threads=None, out_dir=a.out_dir)
    rec = json.loads(path.read_text(encoding="utf-8"))
    print(f"фолд {a.fold}: строк {len(rec['p'])}, {rec['seconds']} с", flush=True)
    mods.sd.verified(f"fold check train {a.fold}", [] if len(rec["p"]) == len(rec["test_doc_ids"]) else ["строки"])
    return 0


def cmd_verify(a) -> int:
    mods = use_checkout(a.checkout)
    oof = read_oof(mods)
    r = compare_oof(oof, read_fold_records(a.out_dir, sorted(set(oof["folds"]))))
    path = Path(a.out_dir) / VERIFY_NAME
    path.write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps({k: r[k] for k in ("exact", "documents", "differing_values", "max_abs_diff", "missing_folds")}), flush=True)
    if not r["exact"]:
        print("НЕ ПОБИТНО: стоп, до скоринга нужен отчёт владельцу", flush=True)
        return 1
    mods.sd.verified("fold check verify", [])
    return 0


def cmd_score(a) -> int:
    mods = use_checkout(a.checkout)
    mods.im.require("cv")
    oof = read_oof(mods)
    device = require_environment(mods, oof, a.device)
    root = mods.rv.PROJECT_ROOT
    ids = sorted(mods.tl.agreement_doc_ids(root))
    v5 = mods.pio.read_parquet(mods.rv.V5_PATH, columns=["doc_id", "text", "language", "actor_type"])
    scores = mods.pio.read_parquet(root / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet", columns=["doc_id", *mods.sf.PROB_COLS, "S"])
    res = score_folds(mods, a.out_dir, data=mods.sr.build_data(), v5=v5, ids=ids, final_dir=root / "models" / "sentiment_v1" / "final" / MODEL,
                      scores=scores[scores["doc_id"].isin(set(ids))], builder=fold_builder(mods, MODEL, mods.sr.model_settings(MODEL, None), device), oof=oof, device=device)
    (Path(a.out_dir) / "score.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res), flush=True)
    mods.sd.verified("fold check score", [] if res["nan"] == 0 else ["NaN"])
    return 0


def _main_paths() -> None:
    for p in (MAIN_ROOT / "scripts", MAIN_ROOT / "scripts" / "dev", MAIN_ROOT / "tests"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def cmd_report(a) -> int:
    _main_paths()
    import _chain_dummies_mc as d
    import agreement_model_check as amc
    import stage_done as sd
    z = np.load(Path(a.out_dir) / SCORES_NAME)
    f, cids, items = amc.population()
    ids = z["doc_ids"].tolist()
    if set(ids) != set(cids):
        raise SystemExit("документы оценок ≠ популяции проверки согласия")
    pos = {doc: i for i, doc in enumerate(ids)}
    order = np.array([pos[c] for c in cids])
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    S_folds, final = z["S_folds"][:, order][:, both], z["S_final"][order][both]
    pools = np.load(d.am.POOLS)
    control = float(np.abs(final - pools["model_check_s"]).max())
    if control > 0 or (f["c_sent"].to_numpy()[both] != pools["model_check_y"]).any():
        raise SystemExit(f"S итоговой модели или метки ≠ пулу проверки: {control}")
    layer = f["layer"].to_numpy()[both]
    out = {"documents": {"population": len(f), "both_economic": int(both.sum()), "by_layer": {k: int((layer == k).sum()) for k in LAYERS}},
           "boot": d.BOOT_B, "min_show": d.MIN_SHOW, "second_annotator_labels": folds_table(S_folds, final, layer, f["c_sent"].to_numpy()[both], seed=7),
           "owner_labels": folds_table(S_folds, final, layer, f["o_sent"].to_numpy()[both], seed=7),
           "verify": json.loads((Path(a.out_dir) / VERIFY_NAME).read_text(encoding="utf-8")), "score": json.loads((Path(a.out_dir) / "score.json").read_text(encoding="utf-8"))}
    assert_blind(out, [*cids, *items])
    path = d.OUT_DIR / "item7_folds.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["second_annotator_labels"]["mass|1"]), flush=True)
    sd.verified("fold check report", [])
    return 0


def cmd_within(_a) -> int:
    _main_paths()
    import _chain_dummies_mc as d
    import agreement_model_check as amc
    import stage_done as sd
    f, cids, items = amc.population()
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    pools = np.load(d.am.POOLS)
    second = f["c_sent"].to_numpy()[both]
    if (second != pools["model_check_y"]).any():
        raise SystemExit("метки ≠ пулу проверки")
    out = within_table(pools["model_check_s"], f["o_sent"].to_numpy()[both], second, seed=7)
    assert_blind(out, [*cids, *items])
    path = d.OUT_DIR / "item7_within.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["contrasts"]), flush=True)
    sd.verified("within-label signal", [])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Диагностики пункта 7")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "verify", "score"):
        s = sub.add_parser(name)
        s.add_argument("--checkout", type=Path, required=True)
        s.add_argument("--out-dir", type=Path, required=True)
        if name != "verify":
            s.add_argument("--device", choices=("cpu", "mps"), required=True)
        if name == "train":
            s.add_argument("--fold", type=int, required=True)
    s = sub.add_parser("report")
    s.add_argument("--out-dir", type=Path, required=True)
    sub.add_parser("within")
    a = p.parse_args(argv)
    return {"train": cmd_train, "verify": cmd_verify, "score": cmd_score, "report": cmd_report, "within": cmd_within}[a.cmd](a)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
