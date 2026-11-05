# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import _chain_amend_mc as am  # noqa: E402
import _chain_dummies_mc as cd  # noqa: E402
import _chain_mc as cm  # noqa: E402
import _placebo_mc as pm  # noqa: E402
import sentiment_chain as sc  # noqa: E402
import sentiment_series as ss  # noqa: E402
import stage_done as sd  # noqa: E402
import test_sentiment_estimate as t  # noqa: E402

OUT_DIR = PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic_applied"
SUMMARY = PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic_calibration_applied.json"
REFERENCE = PROJECT_ROOT / "logs" / "estimation_mc" / "offtopic_calibration.json"          # прогон 6e96fec, запись 54b8554
REFERENCE_SHA256 = "f4d9bc6c118ac3a41fd585a98579a772b762e9590c9553523ff1c05aa840839e"
COMBINED_LABEL = "as run at 6e96fec, not applied"
P_OFF = ss.P_OFF
REPS = 1000
SEED0 = cd.SEED0
GUARDED = ("P1", "P2", "chain", "holm_chain")
PLACEBO_SUMMARY = pm.SUMMARY
PLACEBO_GUARDED = ("holm4_chain", "lead_P1", "lead_P2", "lead_D")
OFF_NULL_MAX = am.SIZE_MAX          # (a)
OFF_TRUE_MAX = 0.10                 # (b)
N_MIN = 30                          # доля среди обнаруженных цепочек
READ_SCENARIOS = ("base", "model_cv", "model_check")


def off_series(day, layer, p, S, T: int) -> np.ndarray:
    """3 x T: простое среднее S документов с p < P_OFF; пустой день S_gov <- последний непустой."""
    m = p < P_OFF
    key = layer[m] * T + day[m]
    n = np.bincount(key, minlength=3 * T)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.bincount(key, S[m], 3 * T) / n).reshape(3, T)
    out[0] = pd.Series(out[0]).ffill().to_numpy()
    return out


def cells() -> list[dict]:
    return [c for c in pm.cells() if c["T"] == cd.BASE_T]


def role(cell: dict, path: str) -> str:
    return "null" if cell["A1" if path == "P1" else "B2"] == 0 else "true"


def chain_downs(fam: dict, lead: dict, adds: list[str]) -> tuple[bool, bool]:
    """Обнаруженная цепочка (Holm-4) понижена плацебо (sentiment_chain.downgraded) и off-topic (добавка на любом пути)."""
    lead_down = "chain" in sc.downgraded({**fam, **lead})
    off_down = fam["holm4_chain"] and bool(adds)
    return lead_down, off_down


def replicate(inp: dict, cell: dict, s: int) -> dict:
    col: dict = {}
    _, ds = cd.scenario_series(inp, cell, s, None, collect=col)
    series = {k: np.asarray(v, dtype=float) for k, v in t.as_series(ds["main"]).items()}
    Z = np.random.default_rng(s).standard_normal((cm.N_Z, am.K))
    E = cd.primary_exog(cell["T"])
    m = sc.chain_tests(series, Z, exog=E)
    fam = sc.family_decisions(m)
    oser = {k: np.asarray(v, dtype=float) for k, v in t.as_series(off_series(inp["day"], inp["layer"], inp["p"], col["S"], cell["T"])).items()}
    try:
        off = sc.chain_tests(oser, Z, exog=E)
    except ValueError:                 # пустой день blogger или mass: тест не определён и не отвергает
        off = {"P1": False, "P2": False, "P1_p": None, "P2_p": None, "defined": False}
    adds = adds_of(fam, off)
    lead = sc.lead_tests(series, Z, E)
    lead_down, off_down = chain_downs(fam, lead, adds)
    return {"seed": s, "P1": m["P1"], "P2": m["P2"], "chain": m["chain"], "holm_chain": m["holm_chain"], "p_chain": m["p_chain"], **fam,
            "off_defined": off.get("defined", True), "off_P1": off["P1"], "off_P2": off["P2"], "off_P1_p": off["P1_p"], "off_P2_p": off["P2_p"], "adds": adds,
            "lead_P1": lead["lead_P1"], "lead_P2": lead["lead_P2"], "lead_D": lead["lead_D"], "lead_down": lead_down, "off_down": off_down}


def adds_of(fam: dict, off: dict) -> list[str]:
    """Как sentiment_chain.offtopic_adds: отвержение на пути с положительным основным тестом (Holm-4)."""
    return [path for path in ("P1", "P2") if fam["holm4_" + path] and off[path]]


def _given(rows: list[dict], cond: str, what: str) -> dict:
    hit = [r for r in rows if r[cond]]
    return {"n": len(hit), "rate": float(np.mean([r[what] for r in hit])) if hit else None}


def summarize(rows: list[dict]) -> dict:
    rates = {k: float(np.mean([r[k] for r in rows])) for k in ("P1", "P2", "chain", "holm_chain", "holm4_P1", "holm4_P2", "off_P1", "off_P2",
                                                               "holm4_chain", "lead_P1", "lead_P2", "lead_D")}
    rates["adds_any"] = float(np.mean([bool(r["adds"]) for r in rows]))
    det = [r for r in rows if r["holm4_chain"]]
    detected = {"n": len(det), **{k: int(sum(bool(r[k]) for r in det)) for k in ("off_P1", "off_P2", "off_down", "lead_down")},
                "combined": int(sum(bool(r["off_down"] or r["lead_down"]) for r in det)),
                "applied": int(sum(bool(r["off_P1"] or r["lead_down"]) for r in det)), "seeds": sorted(int(r["seed"]) for r in det)}
    return {"rates": rates, "detected": detected, "off_undefined": int(sum(not r["off_defined"] for r in rows)), "given": {"P1": _given(rows, "P1", "off_P1"), "P2": _given(rows, "P2", "off_P2"),
                                      "holm4_P1": _given(rows, "holm4_P1", "off_P1"), "holm4_P2": _given(rows, "holm4_P2", "off_P2")}}


def guard_mismatches(got: dict, grid: dict) -> list[dict]:
    out = []
    for key, c in got.items():
        for w in GUARDED:
            a_, b_ = c["rates"][w], grid[key]["rates"]["main/HC3"][w]
            if a_ != b_:
                out.append({"cell": key, "what": w, "got": a_, "grid": b_})
    return out


def placebo_mismatches(got: dict, placebo: dict) -> list[dict]:
    """Плацебо на тех же повторениях против калибровки плацебо (9b044817...), те же ячейки и сиды."""
    return [{"cell": k, "what": w, "got": c["rates"][w], "placebo": placebo[k]["rates"][w]}
            for k, c in got.items() for w in PLACEBO_GUARDED if c["rates"][w] != placebo[k]["rates"][w]]


def reference_mismatches(new: dict, old: dict) -> list[dict]:
    out = []
    for key, oc in old.items():
        nc = new.get(key)
        if nc is None:
            out.append({"cell": key, "what": "missing"})
            continue
        for k in oc:
            if k == "seconds":
                continue
            if k == "detected":
                out += [{"cell": key, "what": f"detected.{dk}"} for dk, dv in oc[k].items() if nc[k].get(dk) != dv]
                continue
            sub = nc.get(k)
            if sub != oc.get(k):
                out.append({"cell": key, "what": k})
    return out


def _bound(cs: dict, keep, what: str, bound: float) -> dict:
    out = {}
    for scn in READ_SCENARIOS:
        sel = [c for c in cs.values() if c["scenario"] == scn and keep(c)]
        top = max(sel, key=lambda c: c["rates"][what]) if sel else None
        out[scn] = {"cells": len(sel), "max": top["rates"][what] if top else None, "max_cell": top["key"] if top else None,
                    "above": int(sum(c["rates"][what] > bound + 1e-12 for c in sel)),
                    "per_cell": [{"cell": c["key"], "rate": c["rates"][what], "n": c["replications"]} for c in sorted(sel, key=lambda c: c["key"])]}
    return {"bound": bound, "by_scenario": out, "holds": all(v["cells"] > 0 and v["above"] == 0 for v in out.values())}


DET_KEYS = ("off_P1", "off_P2", "off_down", "lead_down", "combined", "applied")
NOT_COMPUTED = ("combined", "applied")
POOLED_CAVEAT = "pooled over the forms: rates over replication × form pairs; the forms share replications (same seeds), so n_distinct counts distinct replications"


def _rates(tot: dict, n: int, ok: bool) -> dict:
    """combined - оба пути, как при 6e96fec (не применяется); applied - off-topic P1 или плацебо, правило production."""
    out = {f"{k}_k": tot[k] for k in DET_KEYS}
    out.update({k: tot[k] / n if ok else ("not computed" if k in NOT_COMPUTED else None) for k in DET_KEYS})
    out["combined_label"] = COMBINED_LABEL
    return out


def _per_form(c: dict) -> dict:
    d = c["detected"]
    return {"n": d["n"], **_rates(d, d["n"], d["n"] >= N_MIN)}


def _pooled(cs: dict, scn: str, cfg: str) -> dict:
    sel = [c for c in cs.values() if c["scenario"] == scn and c["config"] == cfg]
    tot = {k: int(sum(c["detected"][k] for c in sel)) for k in ("n", *DET_KEYS)}
    n_distinct = len(set().union(*(c["detected"]["seeds"] for c in sel)))
    return {"n_distinct": n_distinct, "n_pairs": tot["n"], "forms": len(sel), **_rates(tot, tot["n"], n_distinct >= N_MIN), "caveat": POOLED_CAVEAT}


def reading(cs: dict) -> dict:
    paths = {}
    for path in ("P1", "P2"):
        a = _bound(cs, lambda c: role(c, path) == "null", f"off_{path}", OFF_NULL_MAX)
        b = _bound(cs, lambda c: role(c, path) == "true", f"off_{path}", OFF_TRUE_MAX)
        paths[path] = {"a_false": a, "b_true": b, "downgrade_stays": a["holds"] and b["holds"]}
    configs = sorted({c["config"] for c in cs.values()})
    return {"paths": paths, "n_min": N_MIN, "detected_chains": {"per_form": {k: _per_form(c) for k, c in sorted(cs.items())},
                                                                "pooled": {f"{cfg}|{scn}": _pooled(cs, scn, cfg) for cfg in configs for scn in READ_SCENARIOS}}}


def role_table(cs: dict) -> dict:
    out: dict = {}
    for c in cs.values():
        for path in ("P1", "P2"):
            g = out.setdefault(f"{path}|{role(c, path)}|{c['scenario']}", {"configs": set(), "min": 1.0, "max": 0.0, "above": 0, "cells": 0,
                                                                          "given_n": 0, "given_k": 0, "given_h4_n": 0, "given_h4_k": 0})
            v = c["rates"][f"off_{path}"]
            g["configs"].add(c["config"])
            g["min"], g["max"] = min(g["min"], v), max(g["max"], v)
            g["above"] += int(v > am.SIZE_MAX + 1e-12)
            g["cells"] += 1
            for tag, cond in (("given", path), ("given_h4", f"holm4_{path}")):
                x = c["given"][cond]
                g[f"{tag}_n"] += x["n"]
                g[f"{tag}_k"] += round(x["n"] * (x["rate"] or 0))
    return {k: {**v, "configs": sorted(v["configs"])} for k, v in sorted(out.items())}


def run_cells(inp: dict, todo: list[dict], reps: int, identity: dict, d: Path | None) -> dict:
    done = {}
    for cell in todo:
        if d is not None and (got := am.read_part(d, cell, identity, reps)) is not None:
            done[cell["key"]] = got
            continue
        c0 = time.time()
        inp_t = am.inputs_for_T(inp, cell["T"])
        rows = [replicate(inp_t, cell, s) for s in range(SEED0, SEED0 + reps)]
        res = {**cell, "replications": reps, **summarize(rows), "seconds": round(time.time() - c0, 1)}
        if d is not None:
            am.write_part(d, cell, res, identity, reps)
        done[cell["key"]] = res
        print(f"{cell['key']}: {res['seconds']} с", flush=True)
    return done


def cmd_run(part: str) -> int:
    import relevance_v0 as rv
    k, n = (int(x) for x in part.split("/"))
    identity = rv.run_identity()
    if not identity.get("code_clean"):
        raise SystemExit("код не закоммичен — запуск чистым коммитом")
    run_cells(am.real_inputs(), am.part_of(cells(), k, n), REPS, identity, OUT_DIR)
    sd.verified(f"offtopic part {part}", [])
    return 0


def cmd_merge() -> int:
    import relevance_v0 as rv
    identity = rv.run_identity()
    res = {c["key"]: am.read_part(OUT_DIR, c, identity, REPS) for c in cells()}
    miss = [k for k, v in res.items() if v is None]
    if miss:
        raise SystemExit(f"нет ячеек: {len(miss)}, напр. {miss[:5]}")
    bad = guard_mismatches(res, json.loads(pm.GRID_SUMMARY.read_text(encoding="utf-8"))["cells"])
    bad_pl = placebo_mismatches(res, json.loads(PLACEBO_SUMMARY.read_text(encoding="utf-8"))["cells"])
    ref_bytes = REFERENCE.read_bytes()
    ref_sha = hashlib.sha256(ref_bytes).hexdigest()
    ref_bad = reference_mismatches(res, json.loads(ref_bytes)["cells"]) if ref_sha == REFERENCE_SHA256 else []
    out = {"run_identity": identity, "replications_per_cell": REPS, "seeds": [SEED0, SEED0 + REPS - 1], "cells_total": len(res), "p_off": P_OFF,
           "guard_mismatches": bad, "placebo_mismatches": bad_pl,
           "reference": {"file": REFERENCE.name, "sha256": ref_sha, "sha256_ok": ref_sha == REFERENCE_SHA256, "mismatches": len(ref_bad), "first": ref_bad[:10]},
           "reading": reading(res), "roles": role_table(res),
           "seconds_total": round(sum(c["seconds"] for c in res.values()), 1), "cells": res,
           "limit": "off-topic S in the scheme: daily mood shared by the three layers plus noise; model error changes only on-topic S",
           "assumption": "off-topic mood shared by the three layers is an assumption of the DGP; no data have checked it"}
    rv.write_summary(out, SUMMARY)
    print(json.dumps({"cells": len(res), "guard_mismatches": len(bad), "placebo_mismatches": len(bad_pl), "reference_sha256_ok": ref_sha == REFERENCE_SHA256,
                      "reference_mismatches": len(ref_bad), "downgrade_stays": {k: v["downgrade_stays"] for k, v in out["reading"]["paths"].items()}}))
    sd.verified("offtopic merge", ([f"расхождений с сеткой: {len(bad)}"] if bad else []) + ([f"расхождений с плацебо: {len(bad_pl)}"] if bad_pl else [])
                + ([] if ref_sha == REFERENCE_SHA256 else [f"эталон 6e96fec: sha256 {ref_sha}"]) + ([f"расхождений с 6e96fec: {len(ref_bad)}"] if ref_bad else []))
    return 0


def cmd_smoke(reps: int) -> int:
    import relevance_v0 as rv
    got = run_cells(am.real_inputs(), [c for c in cells() if c["key"] in ("P_L1_base", "P_L1_model_cv", "N0_U_model_check")], reps, rv.run_identity(), None)
    per = {k: v["seconds"] / reps for k, v in got.items()}
    print(json.dumps({"seconds_per_replication": per, "process_hours_total": round(np.mean(list(per.values())) * REPS * len(cells()) / 3600, 2)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Калибровка off-topic")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("run")
    a.add_argument("--part", required=True)
    sub.add_parser("merge")
    a = sub.add_parser("smoke")
    a.add_argument("--reps", type=int, default=20)
    args = p.parse_args(argv)
    if args.cmd == "run":
        return cmd_run(args.part)
    if args.cmd == "merge":
        return cmd_merge()
    return cmd_smoke(args.reps)


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
