# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = PROJECT_ROOT / "scripts" / "relevance_share_check.py"
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

FAILURES: list[str] = []
QUIET = False
LAYERS = ("government", "blogger", "mass")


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
        path = Path(tempfile.mkdtemp(prefix="shc_mut_")) / f"{name}.py"
        path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(name, None)
    return mod


def w_sample(seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(240):
        lay = LAYERS[i % 3]
        rows.append({"doc_id_v3": f"w{i:03d}", "actor_type": lay, "on_topic": bool(rng.random() < (0.2, 0.35, 0.15)[i % 3]),
                     "weight": float(rng.choice([5.0, 20.0, 80.0])), "group": f"g{i // 2:03d}", "label_source": "wave2"})
    return pd.DataFrame(rows)


def h1_share(sh) -> None:
    docs = w_sample()
    b = sh.share_block(docs, B=200, seed=42)
    w, y = docs["weight"].to_numpy(), docs["on_topic"].to_numpy(dtype=float)
    check(abs(b["share"] - (w * y).sum() / w.sum()) < 1e-12 and b["n"] == 240 and b["n_on"] == int(y.sum()),
          "H1 доля = Σ w·y / Σ w")
    lo, hi = b["share_ci"]
    check(lo <= b["share"] <= hi and sh.share_block(docs, B=200, seed=42)["share_ci"] == [lo, hi],
          f"H1 CI [{lo}, {hi}] содержит точку и повторяется при том же seed")


def synth_frame(d: Path) -> tuple[Path, Path, pd.DataFrame]:
    rows = [{"doc_id": f"v{i:03d}", "actor_type": LAYERS[i % 3], "in_training": i < 6} for i in range(60)]
    v0 = pd.DataFrame(rows)
    pq.write_table(pa.Table.from_pandas(v0, preserve_index=False), d / "v0.parquet")
    nd = ["v010", "v011"]
    frame = v0[~v0["in_training"] & ~v0["doc_id"].isin(nd)]
    design = {"counts": {"frame": int(len(frame))},
              "sanity": {"frame_by_layer": frame["actor_type"].value_counts().to_dict()},
              "near_duplicates": [{"doc_id": x, "labelled": "v000", "jaccard": 1.0} for x in nd]}
    (d / "design.json").write_text(json.dumps(design), encoding="utf-8")
    return d / "v0.parquet", d / "design.json", frame


def h2_frame(sh) -> None:
    d = Path(tempfile.mkdtemp(prefix="shc_frame_"))
    v0, design, want = synth_frame(d)
    f = sh.frame_ids(v0, design)
    check(sorted(f["doc_id"]) == sorted(want["doc_id"]), "H2 рамка = v5 без in_training v0 и без почти-копий")
    bad = json.loads(design.read_text(encoding="utf-8"))
    bad["counts"]["frame"] += 1
    (d / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
    check(isinstance(raises(lambda: sh.frame_ids(v0, d / "bad.json")), ValueError), "H2 число ≠ design.json → ValueError")


def scored(d: Path, frame: pd.DataFrame, p_by_layer: dict, *, key: bytes = b"relevance_v1", drop: int = 0) -> Path:
    f = frame.iloc[drop:]
    t = pa.table({"doc_id": f["doc_id"].tolist(), "actor_type": f["actor_type"].tolist(),
                  "p_on_topic": pa.array([p_by_layer[a] for a in f["actor_type"]], pa.float32())})
    path = d / f"scored_{len(list(d.glob('scored_*')))}.parquet"
    pq.write_table(t.replace_schema_metadata({key: json.dumps({"stage": "final"}).encode()}), path)
    return path


def reference_for(sh, d: Path, v0: Path, design: Path, cis: dict) -> Path:
    ref = {"frame_ids_sha256": sh.ids_sha256(sh.frame_ids(v0, design)["doc_id"]),
           "layers": {lay: {"share": sum(c) / 2, "share_ci": list(c)} for lay, c in cis.items()}}
    (d / "ref.json").write_text(json.dumps(ref), encoding="utf-8")
    return d / "ref.json"


def h3_check(sh) -> None:
    d = Path(tempfile.mkdtemp(prefix="shc_check_"))
    v0, design, frame = synth_frame(d)
    cis = {"government": (0.25, 0.375), "blogger": (0.375, 0.5), "mass": (0.125, 0.25)}  # точны во float32
    ref = reference_for(sh, d, v0, design, cis)
    ok = sh.run_check(scored(d, frame, {"government": 0.3125, "blogger": 0.375, "mass": 0.25}), ref, v0, design)
    check(ok["passed"] and all(ok["layers"][lay]["inside"] for lay in LAYERS),
          "H3 средний p внутри CI во всех слоях (границы включены) → проходит")
    shift = sh.run_check(scored(d, frame, {"government": 0.3125, "blogger": 0.5625, "mass": 0.1875}), ref, v0, design)
    check(not shift["passed"] and not shift["layers"]["blogger"]["inside"] and shift["layers"]["mass"]["inside"],
          "H3 сдвиг в одном слое → слой и итог не проходят")
    for what, path in (("документ рамки без p", scored(d, frame, {a: 0.2 for a in LAYERS}, drop=1)),
                       ("нет ключа relevance_v1", scored(d, frame, {a: 0.2 for a in LAYERS}, key=b"relevance_v0"))):
        check(isinstance(raises(lambda p=path: sh.run_check(p, ref, v0, design)), ValueError), f"H3 {what} → ValueError")
    r = json.loads(ref.read_text(encoding="utf-8"))
    r["frame_ids_sha256"] = "0" * 64
    (d / "ref2.json").write_text(json.dumps(r), encoding="utf-8")
    err = raises(lambda: sh.run_check(scored(d, frame, {a: 0.2 for a in LAYERS}), d / "ref2.json", v0, design))
    check(isinstance(err, ValueError), "H3 другая рамка (хэш ≠ эталону) → ValueError")


def h4_no_model_output(sh) -> None:
    params = set(inspect.signature(sh.build_reference).parameters)
    check(not {p for p in params if "scored" in p and "v0" not in p}, f"H4 эталон без скорингового файла v1 ({sorted(params)})")


MUTANTS = [("хоть один слой", "    passed = all(r[\"inside\"] for r in layers.values())",
            "    passed = any(r[\"inside\"] for r in layers.values())", h3_check),
           ("граница не включена", "        inside = lo <= mean <= hi", "        inside = lo < mean < hi", h3_check)]


def n1_mutants() -> None:
    global FAILURES, QUIET
    src = SCRIPT.read_text(encoding="utf-8")
    for i, (name, anchor, repl, group) in enumerate(MUTANTS):
        if src.count(anchor) != 1:
            check(False, f"N1 мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        saved, FAILURES, QUIET = FAILURES, [], True
        try:
            group(load(f"shc_mut{i}", src.replace(anchor, repl)))
            caught = bool(FAILURES)
        finally:
            FAILURES, QUIET = saved, False
        check(caught, f"N1 мутант «{name}» пойман")


def main(out_dir: Path | None = None) -> None:
    FAILURES.clear()
    print("=" * 78)
    print("relevance_share_check: эталон долей W и проверка среднего p v1")
    print("=" * 78)
    sh = load("relevance_share_check")
    for name, fn in (("H1 доля и CI", h1_share), ("H2 рамка W", h2_frame), ("H3 проверка", h3_check),
                     ("H4 эталон без выходов модели", h4_no_model_output)):
        print(f"\n[{name}]")
        fn(sh)
    print("\n[N1 мутанты]")
    n1_mutants()
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


def test_relevance_share_check() -> None:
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
