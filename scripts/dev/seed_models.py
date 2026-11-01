from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

import numpy as np

import fold_models_check as fm

MAIN_ROOT = Path(__file__).resolve().parents[2]
MODEL = fm.MODEL
DEFAULT_SEED = 42
SEEDS = (20261102, 20261103)
VERIFY_NAME = "verify_default.json"
SCORES_NAME = "seed_scores.npz"


def seed_dir(out_dir: Path, seed: int) -> Path:
    return Path(out_dir) / f"seed{seed}"


def seeded_builder(mods, settings: dict, device: str, seed: int):
    """ft_builder итоговой модели; тренер с этим сидом, голова с этим сидом. Сохранение и загрузка те же."""
    name = mods.sr.FT_NAMES[MODEL]
    base = mods.sf.ft_builder(name, epochs=settings["ft_epochs"], device=device)
    trainer = mods.sc.make_ft_trainer(name, epochs=settings["ft_epochs"], device=device, seed=seed, load_model=lambda name: mods.ft.load_classifier(name, seed=seed), load_tokenizer=None)
    return dataclasses.replace(base, trainer=trainer)


def compare_models(d: Path, ref: Path) -> dict:
    """Побитно: набор ключей, тензоры, температура и веса классов. Разность показывается, допуска нет."""
    import torch
    a_sd, b_sd = (torch.load(Path(x) / "model.pt", map_location="cpu") for x in (d, ref))
    a_rec, b_rec = (json.loads((Path(x) / "final.json").read_text(encoding="utf-8")) for x in (d, ref))
    exact = set(a_sd) == set(b_sd)
    n_diff, max_abs = 0, 0.0
    for k in sorted(set(a_sd) & set(b_sd)):
        a_, b_ = a_sd[k].cpu().numpy(), b_sd[k].cpu().numpy()
        same = a_.tobytes() == b_.tobytes()
        if not same:
            n_diff += 1
            max_abs = max(max_abs, float(np.abs(a_.astype(np.float64) - b_.astype(np.float64)).max()))
    t_same = a_rec["temperature"] == b_rec["temperature"] and a_rec["weights"] == b_rec["weights"]
    exact = exact and n_diff == 0 and t_same
    return {"exact": bool(exact), "tensors": len(set(a_sd) & set(b_sd)), "differing_tensors": n_diff, "max_abs_diff": max_abs, "temperature_equal": bool(t_same), "temperature": a_rec["temperature"]}


def require_default_exact(out_dir: Path) -> None:
    p = Path(out_dir) / VERIFY_NAME
    rec = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    if not rec.get("exact"):
        raise SystemExit("сиды только после точной сверки сида 42 с итоговой моделью")


def check_row(f, s: np.ndarray, p: np.ndarray, q: np.ndarray) -> dict:
    from sklearn.metrics import cohen_kappa_score
    import sentiment_select as ss
    layer = f["layer"].to_numpy()
    out: dict = {"documents": int(len(f)), "annotators": {}, "mass_plus1": {}}
    for who, col in (("owner", "o_sent"), ("coder2", "c_sent")):
        y = f[col].to_numpy(dtype=int)
        out["annotators"][who] = {"kappa_argmax_p": float(cohen_kappa_score(y, ss.decision(p))), "kappa_argmax_q": float(cohen_kappa_score(y, ss.decision(q))), "mse_s": ss.mse_s(y, np.asarray(s, dtype=float))}
        m = (layer == "mass") & (y == 1)
        out["mass_plus1"][who] = {"n": int(m.sum()), "mean": float(np.asarray(s)[m].mean()) if m.sum() >= 3 else None}
    return out


def assert_blind_ids(obj, ids) -> None:
    fm.assert_blind(obj, ids)


def cmd_train(a) -> int:
    mods = _mods(a.checkout)
    mods.im.require("cv")
    oof = fm.read_oof(mods)
    device = fm.require_environment(mods, oof, a.device)
    if a.seed != DEFAULT_SEED:
        if a.seed not in SEEDS:
            raise SystemExit(f"сид {a.seed} не записан")
        require_default_exact(a.out_dir)
    d = seed_dir(a.out_dir, a.seed)
    if (bad := fm.out_dir_problem(d, mods.sr.OUT_DIR, mods.rv.PROJECT_ROOT)) is not None:
        raise SystemExit(bad)
    if (d / MODEL / "final.json").is_file():
        print(f"сид {a.seed}: готов, не считается заново", flush=True)
    else:
        settings = mods.sr.model_settings(MODEL, None)
        res = mods.sf.final_command(MODEL, device=device, final_dir=d, builder=seeded_builder(mods, settings, device, a.seed))
        print(json.dumps({"seed": a.seed, "docs": res["docs"], "temperature": res["temperature"], "seconds": res["seconds"]}), flush=True)
    mods.sd.verified(f"seed train {a.seed}", [] if (d / MODEL / "final.json").is_file() else ["нет модели"])
    return 0


def cmd_verify(a) -> int:
    mods = _mods(a.checkout)
    r = compare_models(seed_dir(a.out_dir, DEFAULT_SEED) / MODEL, mods.rv.PROJECT_ROOT / "models" / "sentiment_v1" / "final" / MODEL)
    (Path(a.out_dir) / VERIFY_NAME).write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(json.dumps(r), flush=True)
    if not r["exact"]:
        print("НЕ ПОБИТНО: стоп, сиды не обучаются, нужен отчёт владельцу", flush=True)
        return 1
    mods.sd.verified("seed verify", [])
    return 0


def cmd_score(a) -> int:
    mods = _mods(a.checkout)
    require_default_exact(a.out_dir)
    device = fm.require_environment(mods, fm.read_oof(mods), a.device)
    root = mods.rv.PROJECT_ROOT
    ids = sorted(mods.tl.agreement_doc_ids(root))
    v5 = mods.pio.read_parquet(mods.rv.V5_PATH, columns=["doc_id", "text", "language", "actor_type"])
    frame = v5[v5["doc_id"].astype(str).isin(set(ids))].set_index("doc_id", drop=False).loc[ids].reset_index(drop=True)
    target = mods.sf.v5_units(frame)
    builder = fm.fold_builder(mods, MODEL, mods.sr.model_settings(MODEL, None), device)
    arrays = {"doc_ids": np.asarray(ids)}
    for seed in (DEFAULT_SEED, *SEEDS):
        _, fitted = mods.sf.load_final(seed_dir(a.out_dir, seed) / MODEL, builder)
        arrays[f"p_{seed}"], arrays[f"q_{seed}"] = mods.sf.score_units(builder, fitted, target, ids)
        fm.release(fitted, device)
    tmp = Path(a.out_dir) / (SCORES_NAME + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, Path(a.out_dir) / SCORES_NAME)
    bad = [s for s in (DEFAULT_SEED, *SEEDS) if np.isnan(arrays[f"p_{s}"]).any()]
    print(json.dumps({"documents": len(ids), "seeds": [DEFAULT_SEED, *SEEDS], "nan_seeds": bad}), flush=True)
    mods.sd.verified("seed score", [f"NaN: {bad}"] if bad else [])
    return 0


def cmd_report(a) -> int:
    fm._main_paths()
    import _chain_dummies_mc as d
    import agreement_model_check as amc
    import stage_done as sd
    z = np.load(Path(a.out_dir) / SCORES_NAME)
    f, cids, items = amc.population()
    pos = {doc: i for i, doc in enumerate(z["doc_ids"].tolist())}
    order = np.array([pos[c] for c in cids])
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    fb = f[both].reset_index(drop=True)
    rows = {}
    for seed in (DEFAULT_SEED, *SEEDS):
        p = z[f"p_{seed}"][order][both]
        rows[str(seed)] = check_row(fb, p[:, 2] - p[:, 0], p, z[f"q_{seed}"][order][both])
    pools = np.load(d.am.POOLS)
    p0 = z[f"p_{DEFAULT_SEED}"][order][both]
    control = float(np.abs((p0[:, 2] - p0[:, 0]) - pools["model_check_s"]).max())
    out = {"documents": {"population": len(f), "both_economic": int(both.sum())}, "seeds": rows, "default_seed_is_final_model": True, "default_max_abs_diff_to_check_pool": control,
           "note": "robustness, not a size-controlled test; the primary model does not change"}
    assert_blind_ids(out, [*cids, *items])
    path = d.OUT_DIR / "seed_check.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({k: v["mass_plus1"]["coder2"] for k, v in rows.items()}), flush=True)
    sd.verified("seed report", [f"сид 42 ≠ пулу проверки: {control}"] if control > fm.RELOAD_TOL else [])
    return 0


def _mods(checkout: Path):
    import importlib
    mods = fm.use_checkout(checkout)
    mods.ft = importlib.import_module("sentiment_finetune")
    if (bad := fm.foreign_modules({"sentiment_finetune": mods.ft}, Path(checkout).expanduser().resolve())):
        raise SystemExit(f"модули не из копии: {bad}")
    return mods


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Варианты итоговой модели с другим сидом")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("train", "verify", "score"):
        s = sub.add_parser(name)
        s.add_argument("--checkout", type=Path, required=True)
        s.add_argument("--out-dir", type=Path, required=True)
        if name != "verify":
            s.add_argument("--device", choices=("cpu", "mps"), required=True)
        if name == "train":
            s.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("report")
    s.add_argument("--out-dir", type=Path, required=True)
    a = p.parse_args(argv)
    return {"train": cmd_train, "verify": cmd_verify, "score": cmd_score, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
