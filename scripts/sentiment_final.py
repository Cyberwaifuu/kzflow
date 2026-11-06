from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
from loguru import logger

import integrity_manifest as im
import relevance_v0 as rv
import stage_done as sd
import sentiment_cv as sc
import sentiment_run as sr
import parquet_io as pio

FINAL_DIR: Path = rv.PROJECT_ROOT / "models" / "sentiment_v1" / "final"
ROBUSTNESS_DIR: Path = rv.PROJECT_ROOT / "models" / "sentiment_v1" / "robustness"   # запись f3b9c66
ROBUSTNESS_MODELS: tuple[str, ...] = ("mbert_ft", "e5_lr")
SCORES_PATH: Path = rv.PROJECT_ROOT / "data" / "filtered" / "all_documents_v5_sentiment_v1.parquet"
PARTS_DIR: Path = sr.OUT_DIR / "score_parts"
META_KEY: bytes = b"sentiment_final"
PART_KEY: bytes = b"sentiment_score_part"
# Точки входа CV: sentiment_run и модули, которые раннер импортирует лениво (BiLSTM, дообучение).
CV_ENTRY: tuple[str, ...] = ("sentiment_run", "relevance_bilstm", "sentiment_finetune")
CHUNK: int = 5000
PROB_COLS: tuple[str, ...] = ("p_neg", "p_neu", "p_pos")
SCHEMA = pa.schema([("doc_id", pa.string()), ("actor_type", pa.string()), *[(c, pa.float64()) for c in PROB_COLS],
                    ("S", pa.float64())])


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# 1. Построители моделей
@dataclass
class Builder:
    """Обучение, сохранение и загрузка модели одного вида; prepare - подготовка единиц (токены BiLSTM)."""
    kind: str
    save: Callable
    load: Callable
    inputs_for: Callable | None = None
    make_model: Callable | None = None
    trainer: Callable | None = None
    prepare: Callable | None = None


def lr_builder(inputs_for, make_model) -> Builder:
    """LR: inputs_for(единицы) -> функция входа (как в CV); модель - pickle."""
    def save(trained, d: Path) -> list[str]:
        (d / "model.pkl").write_bytes(pickle.dumps(trained.model))
        return ["model.pkl"]

    def load(d: Path, w: np.ndarray):
        return sc.lr_trained(pickle.loads((d / "model.pkl").read_bytes()), None, w)
    return Builder("lr", save, load, inputs_for=inputs_for, make_model=make_model)


def bilstm_builder(embeddings, tokenize, *, max_epochs: int, patience: int | None = None, hidden: int | None = None) -> Builder:
    """BiLSTM: токены единиц - tokenize(тексты) в общий словарь seqs (перед обучением и каждой частью скоринга)."""
    import relevance_bilstm as rb
    import torch

    patience = rb.PATIENCE if patience is None else patience
    hidden = rb.HIDDEN if hidden is None else hidden
    seqs: dict = {}

    def prepare(units: pd.DataFrame) -> None:
        seqs.clear()
        seqs.update(zip(units["unit_id"], tokenize(units["text"].tolist())))

    def save(trained, d: Path) -> list[str]:
        torch.save(rb.trainable_state(trained.model), d / "model.pt")
        return ["model.pt"]

    def load(d: Path, w: np.ndarray):
        model = sc.BiLSTMSentiment(embeddings, 0, hidden)
        missing, unexpected = model.load_state_dict(torch.load(d / "model.pt"), strict=False)
        if set(missing) != {"emb.weight"} or unexpected:
            raise ValueError(f"состояние BiLSTM: нет {missing}, лишние {unexpected}")
        return sc.bilstm_trained(model, seqs, w)
    trainer = sc.make_bilstm_trainer(embeddings, seqs, max_epochs=max_epochs, patience=patience, hidden=hidden)
    return Builder("neural", save, load, trainer=trainer, prepare=prepare)


def ft_builder(name: str, *, epochs: int, device: str, max_len: int = sc.FT_MAX_LEN, load_model=None,
               load_tokenizer=None) -> Builder:
    """Дообучение трансформера: state_dict модели; загрузка - та же архитектура, тот же токенизатор и устройство."""
    import sentiment_finetune as sf
    import torch

    load_model = load_model or sf.load_classifier
    load_tokenizer = load_tokenizer or sf.load_tokenizer

    def save(trained, d: Path) -> list[str]:
        torch.save(trained.model.state_dict(), d / "model.pt")
        return ["model.pt"]

    def load(d: Path, w: np.ndarray):
        model = load_model(name).to(device)
        model.load_state_dict(torch.load(d / "model.pt", map_location=device))
        return sc.ft_trained(model, load_tokenizer(name), w, max_len=max_len, device=device)
    trainer = sc.make_ft_trainer(name, epochs=epochs, max_len=max_len, device=device, load_model=load_model,
                                 load_tokenizer=load_tokenizer)
    return Builder("neural", save, load, trainer=trainer)


def default_builder(model: str, settings: dict, device: str, e5_store: Path, machine: dict) -> Builder:
    """Построитель модели как в sentiment_run.run_candidate (те же входы, фабрики и настройки OOF)."""
    if model == "tfidf_lr":
        return lr_builder(lambda units: (lambda u: u["text"].tolist()), sc.make_tfidf_lr)
    if model == "e5_lr":
        return lr_builder(lambda units: sr.e5_inputs(units, e5_store, machine), sc.make_e5_lr)
    if model == "bilstm":
        import relevance_bilstm as rb
        tok = rb.load_tokenizer()
        return bilstm_builder(rb.load_full_embeddings(), lambda texts: rb.tokenize(tok, texts),
                              max_epochs=settings["max_epochs"])
    if model in sr.FT_NAMES:
        return ft_builder(sr.FT_NAMES[model], epochs=settings["ft_epochs"], device=device)
    raise ValueError(f"неизвестная модель {model}")


# 2. Обучение, сохранение, скоринг единиц
def train_final(builder: Builder, units: pd.DataFrame, docs: pd.DataFrame) -> sc.Fitted:
    """Финальная модель на единицах и документах - fit_lr / fit_neural, как обучающая часть фолда CV."""
    if builder.prepare is not None:
        builder.prepare(units)
    if builder.kind == "lr":
        return sc.fit_lr(units, docs, builder.inputs_for(units), builder.make_model)
    return sc.fit_neural(units, docs, builder.trainer)


def scorer(builder: Builder, fitted: sc.Fitted, units: pd.DataFrame) -> sc.Fitted:
    """Модель для скоринга единиц: у LR - вход inputs_for(единицы), у BiLSTM - их токены."""
    if builder.prepare is not None:
        builder.prepare(units)
    if builder.kind == "lr":
        t = fitted.trained
        return sc.Fitted(sc.lr_trained(t.model, builder.inputs_for(units), t.weights), fitted.temperature)
    return fitted


def score_units(builder: Builder, fitted: sc.Fitted, units: pd.DataFrame, doc_ids) -> tuple[np.ndarray, np.ndarray]:
    """Единицы -> (p для S, q модели) документов doc_ids: probabilities и doc_level, как внешний фолд CV."""
    fitted = scorer(builder, fitted, units.reset_index(drop=True))
    units = units.reset_index(drop=True)
    p, q, _ = sc.probabilities(fitted, units)
    return sc.doc_level(units, p, doc_ids), sc.doc_level(units, q, doc_ids)


def save_final(builder: Builder, fitted: sc.Fitted, d: Path, record: dict) -> dict:
    """Файлы модели и final.json (запись, температура, веса классов, SHA-256 файлов) - атомарно."""
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    files = builder.save(fitted.trained, d)
    rec = {**record, "temperature": float(fitted.temperature), "weights": [float(x) for x in fitted.trained.weights],
           "files": {f: file_sha256(d / f) for f in files}}
    tmp = d / "final.json.tmp"
    tmp.write_text(json.dumps(rv.to_jsonable(rec), ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, d / "final.json")
    return rec


def load_final(d: Path, builder: Builder) -> tuple[dict, sc.Fitted]:
    """final.json и модель; SHA-256 файлов ≠ записанным - ValueError."""
    d = Path(d)
    rec = json.loads((d / "final.json").read_text(encoding="utf-8"))
    bad = [f for f, h in rec["files"].items() if file_sha256(d / f) != h]
    if bad:
        raise ValueError(f"файлы финальной модели изменены: {bad}")
    return rec, sc.Fitted(builder.load(d, np.asarray(rec["weights"], dtype=float)), float(rec["temperature"]))


# 3. Происхождение
def cv_modules(entry: tuple[str, ...] = CV_ENTRY, root: Path = rv.PROJECT_ROOT) -> list[str]:
    """Файлы scripts/, которые импортирует CV (в отдельном процессе, без этого модуля)."""
    code = ("import importlib, pathlib, sys; sys.path.insert(0, 'scripts'); "
            f"[importlib.import_module(m) for m in {list(entry)!r}]; r = pathlib.Path('scripts').resolve(); "
            "print('\\n'.join(sorted('scripts/' + pathlib.Path(m.__file__).name for m in list(sys.modules.values()) "
            "if getattr(m, '__file__', None) and pathlib.Path(m.__file__).resolve().parent == r)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, encoding="utf-8",
                         check=True)
    return [line for line in out.stdout.splitlines() if line]


def changed_since(commit: str, files: list[str], *, head: str = "HEAD", root: Path = rv.PROJECT_ROOT) -> list[str]:
    """Файлы из files, изменённые между commit и head (git diff --name-only)."""
    out = subprocess.run(["git", "-C", str(root), "diff", "--name-only", commit, head, "--", *files],
                         capture_output=True, text=True, encoding="utf-8", check=True)
    return sorted(out.stdout.split())


def provenance_problems(oof: dict, *, identity: dict, machine: dict, device: str, changed: list[str]) -> list[str]:
    """Причины отказа финала и скоринга: код, код CV после коммита OOF, машина, устройство, смоук."""
    problems = []
    if not identity.get("code_clean"):
        problems.append("код в scripts/ или tests/ не закоммичен")
    if changed:
        problems.append(f"модули CV изменены после коммита OOF: {changed}")
    if oof.get("environment_machine") != machine:
        problems.append(f"машина {machine} ≠ машине OOF {oof.get('environment_machine')} (решение 3)")
    devices = sorted({str(v) for v in (oof.get("fold_devices") or {}).values()})
    if devices != [device]:
        problems.append(f"устройство {device!r} ≠ устройству фолдов OOF {devices}")
    if (oof.get("settings") or {}).get("smoke"):
        problems.append("OOF смоука")
    return problems


# 4. Команды / Командалар
def final_command(model: str, *, device: str = "auto", threads: int | None = None, e5_store: Path = sr.E5_STORE,
                  oof_dir: Path = sr.OUT_DIR, final_dir: Path = FINAL_DIR, data=None, builder: Builder | None = None,
                  identity: dict | None = None, env: dict | None = None, changed: list[str] | None = None,
                  robustness: bool = False) -> dict:
    """Финальная модель выбранного кандидата на всех документах CV; запись в final_dir/<модель>/."""
    sel = json.loads((Path(oof_dir) / "selection.json").read_text(encoding="utf-8"))
    selected = (sel.get("result") or {}).get("selected")
    if robustness:
        if model not in ROBUSTNESS_MODELS or selected == model:
            raise ValueError(f"--robustness — только {ROBUSTNESS_MODELS}, не выбранная модель: выбрана {selected!r}, запрошена {model!r}")
    elif selected != model:
        raise ValueError(f"финал — только выбранной модели: выбрана {selected!r}, запрошена {model!r}")
    oof = json.loads((Path(oof_dir) / f"oof_{model}.json").read_text(encoding="utf-8"))
    oof_commit = (oof.get("run_identity") or {}).get("git_commit")
    identity = identity or rv.run_identity()
    env = env or sr.environment(sr.resolve_device(model, device), threads)
    changed = changed_since(oof_commit, cv_modules()) if changed is None else changed
    problems = provenance_problems(oof, identity=identity, machine=sr.machine_of(env), device=env["device"], changed=changed)
    if problems:
        raise rv.StaleArtifact("final: " + "; ".join(problems))
    units, docs, _, _, info = data if data is not None else sr.build_data()
    if docs["doc_id_v3"].astype(str).tolist() != oof["doc_ids"] or info["labels_manifest_sha256"] != oof["labels_manifest_sha256"]:
        raise ValueError("документы или манифест меток ≠ OOF")
    builder = builder or default_builder(model, oof["settings"], env["device"], e5_store, sr.machine_of(env))
    t0 = time.time()
    fitted = train_final(builder, units, docs)
    record = {"run_identity": identity, "model": model, "kind": builder.kind, "oof_commit": oof_commit,
              "environment": env, "machine": sr.machine_of(env), "device": env["device"], "settings": oof["settings"],
              "labels_manifest_sha256": info["labels_manifest_sha256"], "docs": int(len(docs)), "units": int(len(units)),
              "cv_modules_changed": changed, "robustness": bool(robustness), "seconds": round(time.time() - t0, 1)}
    rec = save_final(builder, fitted, Path(final_dir) / model, record)
    return {"model": model, "final": str(Path(final_dir) / model / "final.json"), "docs": rec["docs"],
            "temperature": rec["temperature"], "seconds": rec["seconds"]}


def v5_units(v5: pd.DataFrame) -> pd.DataFrame:
    """Документы v5 -> единицы скоринга в порядке документов: parallel - ru-половина (rv.expand_parallel), иначе документ."""
    df = v5.rename(columns={"doc_id": "doc_id_v3", "language": "lang_v5"}).reset_index(drop=True)
    df = df.assign(_pos=np.arange(len(df)))
    par = (df["lang_v5"] == "parallel").to_numpy()
    units = pd.concat([df[~par].assign(unit_id=df.loc[~par, "doc_id_v3"], half=""), rv.expand_parallel(df[par])],
                      ignore_index=True)
    units = units[units["half"] != "kz"]
    return units.sort_values("_pos", kind="stable").drop(columns="_pos").reset_index(drop=True)


def read_part(path: Path, key: dict) -> pd.DataFrame | None:
    """Готовая часть скоринга, если записана с тем же ключом; иначе None."""
    if not path.is_file():
        return None
    saved = json.loads((pio.read_schema(path).metadata or {}).get(PART_KEY, b"{}"))
    if saved != key:
        logger.warning("{}: другая финальная модель, часть, машина или устройство, часть считается заново", path.name)
        return None
    return pio.read_table(path).to_pandas()


def write_part(path: Path, part: pd.DataFrame, key: dict) -> None:
    table = pa.Table.from_pandas(part, preserve_index=False).replace_schema_metadata({PART_KEY: json.dumps(key).encode()})
    tmp = path.with_name(path.name + ".tmp")
    pio.write_table(table, tmp)
    os.replace(tmp, path)


def score_command(model: str, *, chunk: int = CHUNK, out: Path = SCORES_PATH, final_dir: Path = FINAL_DIR,
                  parts_dir: Path = PARTS_DIR, v5_path: Path = rv.V5_PATH, builder: Builder | None = None,
                  identity: dict | None = None, env: dict | None = None, changed: list[str] | None = None,
                  threads: int | None = None, e5_store: Path = sr.E5_STORE) -> dict:
    """Скоринг всех документов v5 финальной моделью частями по chunk единиц; файл оценок и сводка."""
    t0 = time.time()
    d = Path(final_dir) / model
    head = json.loads((d / "final.json").read_text(encoding="utf-8"))
    identity = identity or rv.run_identity()
    env = env or sr.environment(head["device"], threads)
    changed = changed_since(head["oof_commit"], cv_modules()) if changed is None else changed
    problems = provenance_problems({"environment_machine": head["machine"], "fold_devices": {"0": head["device"]},
                                    "settings": head["settings"]}, identity=identity, machine=sr.machine_of(env),
                                   device=env["device"], changed=changed)
    if problems:
        raise rv.StaleArtifact("score: " + "; ".join(problems))
    builder = builder or default_builder(model, head["settings"], env["device"], Path(e5_store), sr.machine_of(env))
    rec, fitted = load_final(d, builder)
    final_sha = file_sha256(d / "final.json")
    v5 = pio.read_parquet(v5_path, columns=["doc_id", "text", "language", "actor_type"])
    units = v5_units(v5)
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_chunks, reused, frames = math.ceil(len(units) / chunk), 0, []
    for i in range(n_chunks):
        cu = units.iloc[i * chunk:(i + 1) * chunk].reset_index(drop=True)
        key = {"model": model, "final_sha256": final_sha, "chunk": i, "chunk_size": chunk,
               "doc_ids_sha256": hashlib.sha256("\n".join(cu["doc_id_v3"].astype(str)).encode()).hexdigest(),
               "machine": sr.machine_of(env), "device": env["device"]}
        path = parts_dir / f"{model}_chunk{i:05d}.parquet"
        part = read_part(path, key)
        from_file = part is not None
        if not from_file:
            p, _ = score_units(builder, fitted, cu, cu["doc_id_v3"])
            part = pd.DataFrame(p, columns=list(PROB_COLS)).assign(doc_id=cu["doc_id_v3"].astype(str).to_numpy())
            write_part(path, part, key)
        reused += from_file
        frames.append(part)
        logger.info("часть {}/{}: {}", i + 1, n_chunks, "из файла" if from_file else "посчитана")
    probs_df = pd.concat(frames, ignore_index=True)
    if probs_df["doc_id"].tolist() != v5["doc_id"].astype(str).tolist():
        raise ValueError("части скоринга не покрывают v5 в его порядке")
    probs = probs_df[list(PROB_COLS)].to_numpy(dtype=float)
    S = probs[:, 2] - probs[:, 0]
    table = pa.table({"doc_id": pa.array(v5["doc_id"].astype(str), pa.string()),
                      "actor_type": pa.array(v5["actor_type"].astype(str), pa.string()),
                      **{c: pa.array(probs[:, j], pa.float64()) for j, c in enumerate(PROB_COLS)},
                      "S": pa.array(S, pa.float64())})
    meta = {"stage": "final", "model": model, "oof_commit": rec["oof_commit"], "final_sha256": key["final_sha256"],
            "final_commit": (rec.get("run_identity") or {}).get("git_commit"), "temperature": rec["temperature"],
            "machine": sr.machine_of(env), "device": env["device"], "v5_sha256": file_sha256(Path(v5_path)),
            "score": "S = P(+1) - P(-1) after class-weight removal and temperature; parallel posts by the Russian half"}
    table = table.replace_schema_metadata({META_KEY: json.dumps(meta).encode()})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    pio.write_table(table, tmp)
    if not pio.read_schema(tmp).remove_metadata().equals(SCHEMA):
        tmp.unlink()
        raise ValueError("схема файла оценок ≠ ожидаемой")
    os.replace(tmp, out)
    summary = {"run_identity": identity, "model": model, "out": str(out), "meta": meta,
               "chunks": {"total": n_chunks, "reused": reused, "computed": n_chunks - reused},
               "sanity": {"rows_in": int(len(v5)), "rows_out": int(table.num_rows), "units_scored": int(len(units)),
                          "parallel_docs": int((v5["language"] == "parallel").sum()), "null_S": int(np.isnan(S).sum()),
                          "by_layer": {str(k): int(v) for k, v in v5["actor_type"].value_counts().items()},
                          "by_language": {str(k): int(v) for k, v in v5["language"].value_counts().items()}},
               "seconds": round(time.time() - t0, 1)}
    rv.write_summary(summary, out.with_name(out.stem + "_summary.json"))
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Финальное обучение выбранной модели тональности и скоринг v5")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("final", "score"):
        s = sub.add_parser(name)
        s.add_argument("--model", choices=sr.MODELS, required=True)
        s.add_argument("--threads", type=int, default=None)
        s.add_argument("--robustness", action="store_true", help="модели устойчивости mbert_ft, e5_lr (запись f3b9c66)")
        s.add_argument("--final-dir", type=Path, default=None, help="папка финальных моделей (по умолчанию final или robustness)")
        s.add_argument("--e5-store", type=Path, default=sr.E5_STORE)
        if name == "final":
            s.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
            s.add_argument("--oof-dir", type=Path, default=sr.OUT_DIR)
        else:
            s.add_argument("--chunk", type=int, default=CHUNK)
            s.add_argument("--out", type=Path, default=None)
            s.add_argument("--parts-dir", type=Path, default=PARTS_DIR)
    return p.parse_args(argv)


def final_dir_of(a: argparse.Namespace) -> Path:
    return (Path(a.final_dir) if a.final_dir else ROBUSTNESS_DIR if a.robustness else FINAL_DIR)


def resolve_paths(a: argparse.Namespace) -> tuple[Path, Path | None]:
    fd = final_dir_of(a)
    if a.cmd == "final":
        return fd, None
    if a.out:
        return fd, Path(a.out)
    return fd, (SCORES_PATH.with_name(f"all_documents_v5_sentiment_v1_{a.model}.parquet") if a.robustness else SCORES_PATH)


def final_output_problems(s: dict) -> list[str]:
    """Проверка выхода final: final.json читается, SHA-256 файлов модели = записанным."""
    path = Path(s["final"])
    if not path.is_file():
        return [f"нет {path}"]
    rec = json.loads(path.read_text(encoding="utf-8"))
    return [f"изменён {f}" for f, h in rec["files"].items() if not (path.parent / f).is_file() or file_sha256(path.parent / f) != h]


def score_output_problems(s: dict) -> list[str]:
    """Проверка выхода score: строк как в v5 и в файле, без пустых S."""
    out, sanity = Path(s["out"]), s["sanity"]
    if not out.is_file():
        return [f"нет {out}"]
    problems = [] if sanity["null_S"] == 0 else [f"пустых S: {sanity['null_S']}"]
    rows = pio.read_metadata(out).num_rows
    if not (rows == sanity["rows_in"] == sanity["rows_out"]):
        problems.append(f"строк в файле {rows}, в v5 {sanity['rows_in']}, в сводке {sanity['rows_out']}")
    return problems


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    im.require(a.cmd)
    logger.remove()
    logger.add(sys.stderr, level="INFO", diagnose=False)
    fd, out = resolve_paths(a)
    if a.cmd == "final":
        s = final_command(a.model, device=a.device, threads=a.threads, e5_store=a.e5_store, oof_dir=a.oof_dir, final_dir=fd,
                          robustness=a.robustness)
        logger.info("Финальная модель {}: {} документов, температура {:.4f}, {}", s["model"], s["docs"], s["temperature"], s["final"])
        sd.verified(f"final {s['model']}", final_output_problems(s))
    else:
        s = score_command(a.model, chunk=a.chunk, out=out, threads=a.threads, final_dir=fd, parts_dir=a.parts_dir, e5_store=a.e5_store)
        logger.info("Оценки v5: {} строк, части {}, {}", s["sanity"]["rows_out"], s["chunks"], s["out"])
        sd.verified(f"score {a.model}", score_output_problems(s))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
