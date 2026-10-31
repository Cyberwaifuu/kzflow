from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import agreement_v13 as ag  # noqa: E402
import integrity_manifest as im  # noqa: E402
import parquet_io as pio  # noqa: E402
import relevance_v0 as rv  # noqa: E402
import sentiment_final as sf  # noqa: E402
import sentiment_run as sr  # noqa: E402
import sentiment_select as ss  # noqa: E402
import stage_done as sd  # noqa: E402

MODEL = "xlmr_ft"
OUT_PATH: Path = ROOT / "logs" / "agreement_v13" / "agreement_model_check.json"
KAPPA_SHA256 = "a2748f5978a4e7c182be1a88764956e89e5879ab2f2df0b24a18c2ea1d092ebb"   # запись 2026-10-28
HUMAN_TOL = 1e-12
P_TOL = 1e-4                                                                        # p повторного скоринга и файла
MAX_LIST = 50
NOTE = ("documents both annotators called economic: a subset selected on human agreement and likely easier than the "
        "corpus, so the check is conditional on it; descriptive only, it does not change the selection")


def hard_label(probs: np.ndarray) -> np.ndarray:
    return ss.decision(probs)


def _point_ci(f: pd.DataFrame, fn, B: int, seed: int) -> dict:
    """Перцентильный бутстрэп agreement_v13.bootstrap (те же выборки документов), подмножество пересчитывается."""
    rng = np.random.default_rng(seed)
    n = len(f)
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    vals = []
    for _ in range(B):
        i = rng.integers(0, n, size=n)
        vals.append(fn(i[both[i]]))
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {"estimate": fn(np.flatnonzero(both)), "ci": [float(lo), float(hi)]}


def against(f: pd.DataFrame, s: np.ndarray, pred: np.ndarray, target: str, B: int) -> dict:
    """Модель на месте другого разметчика: тот же путь stat_pairs, те же сиды; target - чьи метки сравниваются."""
    col, other = ("o_sent", "c_sent") if target == "owner" else ("c_sent", "o_sent")
    y = f[col].to_numpy(dtype=int)
    g = f.assign(**{other: np.asarray(pred, dtype=int)})
    rep = ag.kappa_report(g, B, ag.BOOT_SEED)["statistics"]
    wt = ag.weighted_table(g)["sentiment"]
    wb = ag.stratified_bootstrap(g, B, ag.WEIGHTED_BOOT_SEED)["sentiment"]
    row = lambda r: {k: r[k] for k in ("estimate", "ci", "n", "undefined_resamples")}  # noqa: E731
    s, pred = np.asarray(s, dtype=float), np.asarray(pred, dtype=int)
    return {"n": rep["sentiment"]["n"], "agreement": rep["sentiment"]["agreement"],
            "kappa": row(rep["sentiment"]), "kappa_linear": row(rep["sentiment_linear"]),
            "kappa_design": {"estimate": wt["estimate"], "ci": [wb["lo"], wb["hi"]], "n": wt["n"],
                             "undefined_resamples": wb["undefined"]},
            "mse_s": _point_ci(f, lambda i: ss.mse_s(y[i], s[i]), B, ag.BOOT_SEED),
            "macro_f1": _point_ci(f, lambda i: ss.class_metrics(y[i], pred[i])["macro_f1"], B, ag.BOOT_SEED)}


def compare(f: pd.DataFrame, s: np.ndarray, pred: np.ndarray, *, B: int = ag.BOOT_B) -> dict:
    return {t: against(f, s, pred, t, B) for t in ("owner", "coder2")}


def human_mse(f: pd.DataFrame) -> float:
    """MSE меток двух разметчиков на «оба экономика»: дискретное против дискретного."""
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    return ss.mse_s(f["o_sent"].to_numpy(dtype=float)[both], f["c_sent"].to_numpy(dtype=float)[both])


def mse_references(f: pd.DataFrame, s: np.ndarray, preds: dict[str, np.ndarray]) -> dict:
    """MSE жёстких меток -1/0/+1 и S против каждого разметчика на «оба экономика»."""
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    ys = {"owner": f["o_sent"].to_numpy(dtype=float), "coder2": f["c_sent"].to_numpy(dtype=float)}
    out = {name: {t: ss.mse_s(y[both], np.asarray(pred, dtype=float)[both]) for t, y in ys.items()}
           for name, pred in preds.items()}
    out["S"] = {t: ss.mse_s(y[both], np.asarray(s, dtype=float)[both]) for t, y in ys.items()}
    return out


def paired_differences(f: pd.DataFrame, s: np.ndarray, preds: dict[str, np.ndarray], *, B: int = ag.BOOT_B) -> dict:
    """
    Разности «модель - человек» со вторым разметчиком: те же выборки документов для обоих членов (сид и схема
    agreement_v13.bootstrap), подмножество пересчитывается. MSE по S - другая шкала: непрерывное против дискретного.
    """
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    yo, yc = f["o_sent"].to_numpy(dtype=int), f["c_sent"].to_numpy(dtype=int)
    s = np.asarray(s, dtype=float)
    kappa = lambda a, b: ag.wk.cohen_kappa([int(v) for v in a], [int(v) for v in b], ag.wk.SENT_CATS)  # noqa: E731
    out = {}
    for name, pred in preds.items():
        pred = np.asarray(pred, dtype=int)

        def stats(j: np.ndarray) -> dict:
            ka, kb = kappa(pred[j], yc[j]), kappa(yo[j], yc[j])
            human = ss.mse_s(yc[j], yo[j])
            return {"kappa_vs_coder2": None if ka is None or kb is None else ka - kb,
                    "mse_hard_vs_coder2": ss.mse_s(yc[j], pred[j]) - human,
                    "mse_s_vs_coder2": ss.mse_s(yc[j], s[j]) - human}
        rng = np.random.default_rng(ag.BOOT_SEED)
        draws: dict[str, list[float]] = {}
        undefined: dict[str, int] = {}
        for _ in range(B):
            i = rng.integers(0, len(f), size=len(f))
            for k, v in stats(i[both[i]]).items():
                draws.setdefault(k, [])
                undefined.setdefault(k, 0)
                if v is None:
                    undefined[k] += 1
                else:
                    draws[k].append(v)
        point = stats(np.flatnonzero(both))
        out[name] = {k: {"estimate": point[k], "ci": [float(x) for x in np.quantile(v, [0.025, 0.975])],
                         "undefined_resamples": undefined[k]} for k, v in draws.items()}
    return out


def class_rates(y: np.ndarray, p: np.ndarray, q: np.ndarray) -> dict:
    """Перенос в S: средние p и q, доли argmax и меток, средняя S и средняя метка; только размеченные документы."""
    y, p, q = np.asarray(y, dtype=float), np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    return {"n": int(len(y)), "label_share_pos": float((y == 1).mean()), "label_share_neg": float((y == -1).mean()),
            "mean_p_pos": float(p[:, 2].mean()), "mean_p_neg": float(p[:, 0].mean()),
            "mean_q_pos": float(q[:, 2].mean()), "mean_q_neg": float(q[:, 0].mean()),
            "argmax_q_share_pos": float((hard_label(q) == 1).mean()), "argmax_p_share_pos": float((hard_label(p) == 1).mean()),
            "mean_S": float((p[:, 2] - p[:, 0]).mean()), "mean_label": float(y.mean())}


def human_control(f: pd.DataFrame, recorded: dict, *, B: int = ag.BOOT_B) -> dict:
    """Записанные каппы людей тем же кодом; расхождение -> SystemExit."""
    rep = ag.kappa_report(f, B, ag.BOOT_SEED)["statistics"]
    wt = ag.weighted_table(f)["sentiment"]
    wb = ag.stratified_bootstrap(f, B, ag.WEIGHTED_BOOT_SEED)["sentiment"]
    rs, rw = recorded["primary"]["statistics"], recorded["secondary_weighted"]["statistics"]["sentiment"]
    got = {"kappa": [rep["sentiment"]["estimate"], *rep["sentiment"]["ci"]],
           "kappa_linear": [rep["sentiment_linear"]["estimate"], *rep["sentiment_linear"]["ci"]],
           "kappa_design": [wt["estimate"], wb["lo"], wb["hi"]]}
    want = {"kappa": [rs["sentiment"]["estimate"], *rs["sentiment"]["ci"]],
            "kappa_linear": [rs["sentiment_linear"]["estimate"], *rs["sentiment_linear"]["ci"]],
            "kappa_design": [rw["estimate"], *rw["ci"]]}
    diff = max(abs(a - b) for k in got for a, b in zip(got[k], want[k]))
    if diff > HUMAN_TOL:
        raise SystemExit(f"каппы людей не воспроизведены: максимальная разность {diff}")
    return {"max_abs_diff": float(diff), "n": rep["sentiment"]["n"], "agreement": rep["sentiment"]["agreement"],
            **{k: {"estimate": v[0], "ci": v[1:]} for k, v in got.items()}}


def scores_for(file: pd.DataFrame, ids: list[str], p: np.ndarray) -> tuple[np.ndarray, float]:
    """S файла по doc_id в порядке ids и максимальная разность p повторного скоринга с файлом."""
    t = file.set_index("doc_id")
    missing = [d for d in ids if d not in t.index]
    if missing:
        raise ValueError(f"в файле оценок нет документов: {len(missing)}")
    t = t.loc[ids]
    diff = float(np.abs(t[list(sf.PROB_COLS)].to_numpy(dtype=float) - np.asarray(p, dtype=float)).max())
    if diff > P_TOL:
        raise ValueError(f"p повторного скоринга ≠ файлу: {diff} > {P_TOL}")
    return t["S"].to_numpy(dtype=float), diff


def assert_aggregates(obj, ids) -> None:
    """Ничего на документ: ни идентификатора в ключах и значениях, ни длинного списка."""
    ids = set(ids)

    def walk(x) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, (list, tuple)):
            if len(x) > MAX_LIST:
                raise ValueError(f"в сводке список длиной {len(x)}")
            for v in x:
                walk(v)
        elif isinstance(x, str) and any(d in x for d in ids):
            raise ValueError("в сводке идентификатор документа")
    walk(obj)


def check_and_score(f: pd.DataFrame, recorded: dict, score, *, problems: list[str], B: int = ag.BOOT_B) -> tuple[dict, tuple]:
    """Порядок: происхождение, контроль людей, и только затем загрузка модели."""
    if problems:
        raise SystemExit("проверка: " + "; ".join(problems))
    control = human_control(f, recorded, B=B)
    return control, score()


def population() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Популяция run_compute: замороженные метки, импорт, ключ; строки в порядке пакета."""
    out_dir = ag.AGREE_DIR
    if not ag.frozen_ok(out_dir):
        raise SystemExit("метки владельца не заморожены или снимок изменён")
    key = ag.verify_sealed_key(out_dir)
    rec = json.loads((out_dir / ag.FROZEN_RECORD_NAME).read_text(encoding="utf-8"))
    fdir = out_dir / ag.LABELLING_DIRNAME / ag.FROZEN_DIRNAME
    owner = pio.read_parquet(fdir / rec["labels_file"])
    events = (fdir / rec["events_file"]).read_text(encoding="utf-8").splitlines()
    coder = pio.read_parquet(out_dir / ag.RETURNS_DIRNAME / ag.IMPORT_NAME)
    order = key["item_id"].tolist()
    if list(owner["doc_id"]) != order or list(coder["doc_id"]) != order:
        raise SystemExit("позиции снимка или импорта не совпадают с порядком пакета")
    pop = ag.prefix_population(order, ag.done_by_deadline(ag.last_saves_owner(events)),
                               ag.done_by_deadline(ag.last_saves_coder(coder)))
    if not pop["defined"]:
        raise SystemExit("популяция не определена")
    n = pop["n"]
    f = pd.DataFrame({"o_rel": owner["label_relevance"].iloc[:n].to_numpy(), "c_rel": coder["label_relevance"].iloc[:n].to_numpy(),
                      "o_sent": owner["label_sentiment"].iloc[:n].astype(int).to_numpy(),
                      "c_sent": coder["label_sentiment"].iloc[:n].astype(int).to_numpy(),
                      "layer": key["actor_type"].iloc[:n].to_numpy(), "stratum": key["stratum"].iloc[:n].to_numpy(),
                      "weight": key["weight"].iloc[:n].to_numpy(dtype=float)})
    return f, key["doc_id"].astype(str).iloc[:n].tolist(), order[:n]


def provenance(checkout: Path, final_dir: Path, scores: Path, identity: dict, env: dict) -> tuple[dict, dict, list[str]]:
    head = json.loads((final_dir / "final.json").read_text(encoding="utf-8"))
    meta = json.loads((pio.read_schema(scores).metadata or {})[sf.META_KEY])
    sel = json.loads((checkout / "logs" / "sentiment_v1" / "selection.json").read_text(encoding="utf-8"))
    changed = sf.changed_since(head["oof_commit"], sf.cv_modules())
    problems = sf.provenance_problems({"environment_machine": head["machine"], "fold_devices": {"0": head["device"]},
                                       "settings": head["settings"]}, identity=identity, machine=sr.machine_of(env),
                                      device=env["device"], changed=changed)
    if (sel.get("result") or {}).get("selected") != MODEL or head.get("model") != MODEL or meta.get("model") != MODEL:
        problems.append(f"модель не {MODEL}")
    if meta.get("final_sha256") != sf.file_sha256(final_dir / "final.json"):
        problems.append("файл оценок не от этой финальной модели")
    if meta.get("v5_sha256") != sf.file_sha256(rv.V5_PATH):
        problems.append("v5 ≠ v5 скоринга")
    if sf.file_sha256(ag.RESULTS_PATH) != KAPPA_SHA256:
        problems.append("сводка каппы ≠ записанной")
    return head, meta, problems


def main(argv: list[str] | None = None) -> int:
    a = argparse.ArgumentParser(description="Описательная проверка финальной модели на документах проверки согласия")
    a.add_argument("--checkout", type=Path, required=True)
    a.add_argument("--out", type=Path, default=OUT_PATH)
    args = a.parse_args(argv)
    im.require("score")
    checkout = args.checkout.expanduser().resolve()
    final_dir = checkout / "models" / "sentiment_v1" / "final" / MODEL
    scores = checkout / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
    identity = rv.run_identity()
    device = json.loads((final_dir / "final.json").read_text(encoding="utf-8"))["device"]
    env = sr.environment(device, None)
    head, meta, problems = provenance(checkout, final_dir, scores, identity, env)
    f, ids, items = population()
    recorded = json.loads(ag.RESULTS_PATH.read_text(encoding="utf-8"))

    def score() -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        v5 = pio.read_parquet(rv.V5_PATH, columns=["doc_id", "text", "language", "actor_type"])
        v5 = v5[v5["doc_id"].astype(str).isin(set(ids))].set_index("doc_id", drop=False).loc[ids].reset_index(drop=True)
        builder = sf.default_builder(MODEL, head["settings"], device, sr.E5_STORE, sr.machine_of(env))
        _, fitted = sf.load_final(final_dir, builder)
        p, q = sf.score_units(builder, fitted, sf.v5_units(v5), ids)
        return p, q, v5

    control, (p, q, v5) = check_and_score(f, recorded, score, problems=problems)
    file = pio.read_parquet(scores, columns=["doc_id", *sf.PROB_COLS, "S"])
    s, diff = scores_for(file[file["doc_id"].isin(set(ids))], ids, p)
    both = ((f["o_rel"] == "economic") & (f["c_rel"] == "economic")).to_numpy()
    labels = {"argmax_q": hard_label(q), "argmax_p": hard_label(p)}
    shares = lambda x: {str(c): float((x == c).mean()) for c in ss.LABELS}  # noqa: E731
    out = {"run_identity": identity, "note": NOTE, "model_name": MODEL, "final_sha256": meta["final_sha256"],
           "scores_sha256": sf.file_sha256(scores), "population_300": len(f), "both_economic": int(both.sum()),
           "parallel_among_both_economic": int((v5["language"].to_numpy()[both] == "parallel").sum()),
           "rescored_p_max_abs_diff": diff, "p_tolerance": P_TOL, "human": control,
           "shares_among_both_economic": {"owner": shares(f["o_sent"].to_numpy()[both]),
                                          "coder2": shares(f["c_sent"].to_numpy()[both]),
                                          **{k: shares(v[both]) for k, v in labels.items()}},
           "model": {k: compare(f, s, v) for k, v in labels.items()},
           "bootstrap": {"B": ag.BOOT_B, "seed": ag.BOOT_SEED, "weighted_seed": ag.WEIGHTED_BOOT_SEED}}
    out["human_mse"] = human_mse(f)
    out["mse_references"] = mse_references(f, s, labels)
    out["paired_differences"] = paired_differences(f, s, labels)
    oof = json.loads((checkout / "logs" / "sentiment_v1" / f"oof_{MODEL}.json").read_text(encoding="utf-8"))
    _, docs, _, _, _ = sr.build_data()
    if docs["doc_id_v3"].astype(str).tolist() != oof["doc_ids"]:
        raise ValueError("документы CV ≠ OOF")
    out["class_rates"] = {"check_owner": class_rates(f["o_sent"].to_numpy()[both], p[both], q[both]),
                          "check_coder2": class_rates(f["c_sent"].to_numpy()[both], p[both], q[both]),
                          "oof_722": class_rates(docs["y"].to_numpy(), np.asarray(oof["p"]), np.asarray(oof["p_dec"]))}
    assert_aggregates(out, [*ids, *items])
    rv.write_summary(out, args.out)
    print(json.dumps({k: out[k] for k in ("both_economic", "parallel_among_both_economic", "rescored_p_max_abs_diff")}))
    sd.verified("agreement model check", [] if Path(args.out).is_file() else [f"нет {args.out}"])
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
