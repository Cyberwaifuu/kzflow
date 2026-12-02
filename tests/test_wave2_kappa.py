# -*- coding: utf-8 -*-
from __future__ import annotations

import pytest
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

import _untracked_data as ud  # noqa: E402
import coder2_package as cp  # noqa: E402
import parquet_io as pio  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "wave2_kappa.py"
DECISIONS = PROJECT_ROOT / "docs" / "WAVE2_DECISIONS_2026-10-05.md"
# Хеш карты K2 после пересборки 2026-10-18 - переписан из WAVE2_DECISIONS (шаг 4) вручную.
RECORDED_MAP_SHA = "d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e"
MAP_NAME = "wave2_kappa_pass2_coder2_map.parquet"
MANIFEST_NAME = "coder2_package_manifest.json"
BACKUP_MAP = "backups/wave2_kappa_pass2_coder2_map_before_replacement_20261018_063348.parquet"
OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def case_dir(name: str) -> Path:
    d = OUT_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    return d


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_module(path: Path = MODULE, name: str = "wave2_kappa_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def synthetic_map(n: int = 100) -> pd.DataFrame:
    return pd.DataFrame({"pass2_id": [f"K2-{i:03d}" for i in range(1, n + 1)],
                         "item_id": [f"W2-{i:04d}" for i in range(1, n + 1)],
                         "source_id": [f"tgpost_@x:{i}" for i in range(1, n + 1)]})


def make_sealed(d: Path, mapping: pd.DataFrame | None = None, map_name: str = MAP_NAME,
                manifest: str | None = None) -> Path:
    """sealed/ с картой (настоящим писателем coder2_package.write_map) и манифестом."""
    sealed = d / "sealed"
    (sealed / "backups").mkdir(parents=True)
    if mapping is not None:
        cp.write_map(mapping, sealed / map_name)
    (sealed / MANIFEST_NAME).write_text(manifest if manifest is not None else json.dumps({"pass2_map": map_name}),
                                        encoding="utf-8")
    return sealed


def refusal(mod, sealed: Path, expected: str) -> str:
    """Текст отказа load_k2_map; пусто, если карта принята."""
    try:
        mod.load_k2_map(sealed, expected)
    except mod.KappaMapError as exc:
        return str(exc)
    return ""


def scenario(mod) -> dict[str, bool]:
    """K2-K5 на синтетических sealed/. Возвращает исход каждой проверки (те же - на мутантах N1)."""
    r: dict[str, bool] = {}
    m = synthetic_map()
    s = make_sealed(case_dir("k2_ok"), m)
    try:
        got = mod.load_k2_map(s, sha(s / MAP_NAME))
        r["ok_reads"] = got.reset_index(drop=True).equals(m)
    except Exception:  # noqa: BLE001 - исход проверки, а не падение теста
        r["ok_reads"] = False
    # K3: другая карта под тем же именем; ожидается хеш первой.
    other = m.copy()
    other.loc[0, "item_id"] = "W2-0999"
    s3 = make_sealed(case_dir("k3_other"), other)
    r["other_map_refused"] = "SHA-256" in refusal(mod, s3, sha(s / MAP_NAME))
    # K4: манифест называет копию в backups/ - отказ, даже если её хеш передан как ожидаемый.
    d4 = case_dir("k4_backup")
    s4 = make_sealed(d4, None, manifest=json.dumps({"pass2_map": "backups/" + MAP_NAME}))
    cp.write_map(m, s4 / "backups" / MAP_NAME)
    why = refusal(mod, s4, sha(s4 / "backups" / MAP_NAME))
    r["backup_name_refused"] = bool(why) and "backups" in why
    # K5: вырожденный ввод.
    d5 = case_dir("k5_no_manifest")
    (d5 / "sealed").mkdir()
    r["no_manifest"] = "манифест" in refusal(mod, d5 / "sealed", RECORDED_MAP_SHA)
    r["manifest_not_json"] = "манифест" in refusal(mod, make_sealed(case_dir("k5_bad_json"), m, manifest="{не json"),
                                                   RECORDED_MAP_SHA)
    r["manifest_no_name"] = "pass2_map" in refusal(mod, make_sealed(case_dir("k5_no_name"), m, manifest="{}"),
                                                   RECORDED_MAP_SHA)
    r["no_map_file"] = "нет файла" in refusal(mod, make_sealed(case_dir("k5_no_map"), None), RECORDED_MAP_SHA)
    for case, frame in (("empty", m.iloc[0:0]), ("dup", pd.concat([m.iloc[:99], m.iloc[:1]], ignore_index=True))):
        sc = make_sealed(case_dir(f"k5_{case}"), frame)
        r[f"{case}_map_refused"] = "структура" in refusal(mod, sc, sha(sc / MAP_NAME))
    sc = case_dir("k5_columns") / "sealed"
    (sc / "backups").mkdir(parents=True)
    pio.to_parquet(m.rename(columns={"source_id": "doc_id"}), sc / MAP_NAME, index=False)
    (sc / MANIFEST_NAME).write_text(json.dumps({"pass2_map": MAP_NAME}), encoding="utf-8")
    r["columns_refused"] = "структура" in refusal(mod, sc, sha(sc / MAP_NAME))
    return r


# Мутанты N1: (что ломает, якорь в модуле, замена, проверка, которая должна поймать).
MUTANTS = (
    ("сравнение хеша снято", "    if digest != expected_sha256:\n", "    if False:\n", "other_map_refused"),
    ("проверка имени снята", "    if name != expected_name:\n", "    if not isinstance(name, str):\n",
     "backup_name_refused"),
    ("проверка структуры снята", "    if problems:\n", "    if False:\n", "empty_map_refused"),
)

RECORDED_LITERAL = {
    "k2_map": RECORDED_MAP_SHA,
    "final_list": "f93e211dd857a0a4de52fd5c9a34898c287012e20ee2249e4ad74813323e339f",
    "package_block": "26858805418f066d9b426f2ee04748dc5d5f2a64f11f34f567ca66ba15794481",
    "page": "bd9e98c62ce37591e14dfa6f959024ad334accd923e9e2d5cfc04725c6d5fdb6",
    "frozen_labels": "37ddfe6572a01cc1ae7fcf6e740087e95432c4bfc5a584f28be863db9f2ac922",
    "frozen_events": "5d018a059938e25823b8612a6fcd09d61a3b9ccfad8a67dc486f2a1cf05625a6",
    "drift_list": "c89b3f2fc5eb5b19b9809448ab0ce195af55faf0b02e20d61e0648cf4c152160",
    "gold": "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86",
    "export": "ac5820f5bf38d9ca73b891b5c5a2efe3191b3bba2b51299da8935cb7c7196b30",
}


def recorded_in_docs() -> dict[str, str | None]:
    """Те же хеши, найденные в документах (независимый источник для K7)."""
    text = DECISIONS.read_text(encoding="utf-8")

    def find(pattern: str, group: int = 1) -> str | None:
        m = re.search(pattern, text)
        return m.group(group) if m else None
    h = r"`([0-9a-f]{64})`"
    prereg = json.loads((PROJECT_ROOT / "data" / "annotation" / "wave2" / "wave2_preregistration.json").read_text(encoding="utf-8"))
    return {
        "k2_map": find(r"\| `wave2_kappa_pass2_coder2_map\.parquet` \(file\) \|[^|]*\| " + h),
        "final_list": find(r"\| final kappa list \(`final_sha256`[^|]*\|[^|]*\| " + h),
        "package_block": find(r"\| package SHA-256 \(`package_sha256`, items block\) \| `[0-9a-f]{64}` \| " + h),
        "page": find(r"\| `K2_labelling_tool\.html` \| `[0-9a-f]{64}` \| " + h),
        "frozen_labels": find(r"\| `wave2_for_labeling_frozen\.parquet` \(labels, 1,502 rows\) \| " + h),
        "frozen_events": find(r"\| `wave2_for_labeling_frozen\.events\.jsonl` \(event log\) \| " + h),
        "drift_list": prereg["drift"]["sha256"],
        "gold": find(r"Recorded now, before any gold relabelling: `data/annotation/sample_for_labeling\.parquet`, SHA-256 \*\*" + h),
        "export": find(r"\| SHA-256 \| " + h + r" \|"),
    }


def git(*args: str) -> bytes:
    import subprocess
    return subprocess.run(["git", "-C", str(PROJECT_ROOT), *args], capture_output=True, check=True).stdout


def make_preflight_fixture(d: Path) -> tuple[dict, dict]:
    """Синтетические файлы всех проверок preflight и их хеши (золото - настоящий blob из git)."""
    sealed = d / "sealed"
    (sealed / "coder2_package").mkdir(parents=True)
    (sealed / "backups").mkdir()
    m = synthetic_map()
    cp.write_map(m, sealed / MAP_NAME)
    block = json.dumps([{"id": f"K2-{i:03d}"} for i in range(1, 101)], ensure_ascii=False)
    page = sealed / "coder2_package" / "K2_labelling_tool.html"
    page.write_text(f'<html><script type="application/json" id="items">{block}</script></html>', encoding="utf-8")
    block_sha = hashlib.sha256(block.encode("utf-8")).hexdigest()
    (sealed / MANIFEST_NAME).write_text(json.dumps({"pass2_map": MAP_NAME, "package_sha256": block_sha}), encoding="utf-8")
    nonce, nonce2 = "ab" * 32, "cd" * 32
    (sealed / "wave2_kappa.json").write_text(json.dumps({"nonce": nonce, "doc_ids": sorted(m["source_id"])}), encoding="utf-8")
    final = hashlib.sha256((nonce + "\n" + "\n".join(sorted(m["source_id"]))).encode("utf-8")).hexdigest()
    lines = [f"u{i:03d}\t{10 * i}" for i in range(20)]
    (sealed / "wave2_drift.json").write_text(json.dumps({"nonce": nonce2, "lines": lines}), encoding="utf-8")
    drift = hashlib.sha256((nonce2 + "\n" + "\n".join(lines)).encode("utf-8")).hexdigest()
    frozen = d / "labelling" / "frozen"
    frozen.mkdir(parents=True)
    (frozen / "labels.parquet").write_bytes(b"labels")
    (frozen / "events.jsonl").write_bytes(b"events")
    record = d / "wave2_frozen_labels.json"
    record.write_text(json.dumps({"labels_file": "labels.parquet", "labels_sha256": sha(frozen / "labels.parquet"),
                                  "events_file": "events.jsonl", "events_sha256": sha(frozen / "events.jsonl")}),
                      encoding="utf-8")
    returns = d / "coder2_returns"
    returns.mkdir()
    (returns / "export.json").write_bytes(b'{"export_sha256":"0","payload":{}}\n')
    recorded = {"k2_map": sha(sealed / MAP_NAME), "final_list": final, "package_block": block_sha, "page": sha(page),
                "frozen_labels": sha(frozen / "labels.parquet"), "frozen_events": sha(frozen / "events.jsonl"),
                "drift_list": drift, "gold": RECORDED_LITERAL["gold"], "export": sha(returns / "export.json")}
    # repo - явно: копия-мутант лежит во временном каталоге, её PROJECT_ROOT - не репозиторий.
    paths = {"sealed_dir": sealed, "frozen_dir": frozen, "record_path": record, "returns_dir": returns,
             "repo": PROJECT_ROOT}
    return paths, recorded


def preflight_cases(mod) -> dict[str, bool]:
    """K9: исход каждого случая (те же - на мутантах N2): ok - прошёл; остальные - отказ своей проверкой."""
    def outcome(name: str, spoil=None, recorded_change: dict | None = None) -> str:
        d = case_dir(f"k9_{name}")
        paths, recorded = make_preflight_fixture(d)
        if spoil:
            spoil(paths)
        try:
            mod.preflight(**paths, recorded={**recorded, **(recorded_change or {})})
        except mod.PreflightError as exc:
            return str(exc)
        return ""

    def rewrite(path: Path, old: bytes, new: bytes) -> None:
        path.write_bytes(path.read_bytes().replace(old, new))
    r = {"ok": outcome("ok") == ""}
    spoils = {
        "k2_map": lambda p: (p["sealed_dir"] / MAP_NAME).unlink() or cp.write_map(
            synthetic_map().assign(item_id=lambda f: f["item_id"].str.replace("W2-0001", "W2-0999")), p["sealed_dir"] / MAP_NAME),
        "final_list": lambda p: rewrite(p["sealed_dir"] / "wave2_kappa.json", b"abab", b"abac"),
        "package_block": lambda p: rewrite(p["sealed_dir"] / MANIFEST_NAME, b'"package_sha256": "', b'"package_sha256": "0'),
        "page": lambda p: rewrite(p["sealed_dir"] / "coder2_package" / "K2_labelling_tool.html", b"<html>", b"<html> "),
        "page_block": lambda p: rewrite(p["sealed_dir"] / "coder2_package" / "K2_labelling_tool.html", b"K2-001", b"K2-00l"),
        "frozen": lambda p: (p["frozen_dir"] / "labels.parquet").write_bytes(b"labelz"),
        "drift_list": lambda p: rewrite(p["sealed_dir"] / "wave2_drift.json", b"u000", b"u999"),
        "export": lambda p: (p["returns_dir"] / "export.json").write_bytes(b"other"),
    }
    def note(check: str, msg: str) -> None:
        """Отказ своей проверкой; «__passes» - preflight прошёл целиком (так должно быть у мутанта без неё)."""
        r[check], r[check + "__passes"] = msg.startswith(check + ":"), msg == ""
    for check, spoil in spoils.items():
        if check != "page_block":
            note(check, outcome(check, spoil))
    # page_block: страница испорчена, но её хеш передан как записанный - ловит сверка блока документов.
    d = case_dir("k9_page_block_only")
    paths, recorded = make_preflight_fixture(d)
    spoils["page_block"](paths)
    try:
        mod.preflight(**paths, recorded={**recorded, "page": sha(paths["sealed_dir"] / "coder2_package" / "K2_labelling_tool.html")})
        note("page_block", "")
    except mod.PreflightError as exc:
        note("page_block", str(exc))
    note("frozen_record", outcome("frozen_record", None, {"frozen_labels": "0" * 64}))
    note("gold", outcome("gold", None, {"gold": "0" * 64}))
    r["two_exports"] = outcome("two", lambda p: (p["returns_dir"] / "second.json").write_bytes(b"x")).startswith("export:")
    r["no_export"] = outcome("none", lambda p: (p["returns_dir"] / "export.json").unlink()).startswith("export:")
    r["unreadable"] = bool(outcome("unreadable", lambda p: (p["sealed_dir"] / "wave2_drift.json").write_text("{не json",
                                                                                                         encoding="utf-8")))
    return r


# Мутанты N2: снята одна проверка preflight -> случай K9 проходит (ловится).
PREFLIGHT_MUTANTS = (
    ("final_list", '    require(bws.commitment(kappa["nonce"]', '    (lambda *a: None)(bws.commitment(kappa["nonce"]'),
    ("package_block", '    require(manifest.get("package_sha256")', '    (lambda *a: None)(manifest.get("package_sha256")'),
    ("page", "    require(_sha(raw_page) ==", "    (lambda *a: None)(_sha(raw_page) =="),
    ("page_block", "    require(cp.block_sha256(", "    (lambda *a: None)(cp.block_sha256("),
    ("frozen", "    require(wl.verify_frozen(", "    (lambda *a: None)(wl.verify_frozen("),
    ("frozen_record", '    require((record.get("labels_sha256")', '    (lambda *a: None)((record.get("labels_sha256")'),
    ("drift_list", '    require(bws.commitment(drift["nonce"]', '    (lambda *a: None)(bws.commitment(drift["nonce"]'),
    ("export", "    require(_sha(export.read_bytes())", "    (lambda *a: None)(_sha(export.read_bytes())"),
    ("gold", "    if digest != expected:\n", "    if False:\n"),
)

LABELS = {
    "ok_reads": "K2 карта с именем из манифеста и ожидаемым хешем читается без потерь",
    "other_map_refused": "K3 другая карта под тем же именем — отказ по SHA-256",
    "backup_name_refused": "K4 манифест называет карту в backups/ — отказ по имени при совпадающем хеше",
    "no_manifest": "K5 нет манифеста — отказ",
    "manifest_not_json": "K5 манифест не JSON — отказ",
    "manifest_no_name": "K5 в манифесте нет pass2_map — отказ",
    "no_map_file": "K5 нет файла карты — отказ",
    "empty_map_refused": "K5 пустая карта — отказ по структуре",
    "dup_map_refused": "K5 повтор K2-id — отказ по структуре",
    "columns_refused": "K5 чужие колонки — отказ по структуре",
}


def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    FAILURES.clear()
    OUT_DIR = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="wave2_kappa_"))
    print("=" * 78)
    print("Каппа волны 2: карта K2 проверяется по записанному SHA-256")
    print("=" * 78)
    if not MODULE.is_file():
        check(False, f"модуль {MODULE.name} существует")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    mod = load_module()

    print("\n[K1] записанный хеш")
    text = DECISIONS.read_text(encoding="utf-8")
    row = re.search(r"\| `wave2_kappa_pass2_coder2_map\.parquet` \(file\) \|[^|]*\| `([0-9a-f]{64})` \|", text)
    check(bool(row) and row.group(1) == RECORDED_MAP_SHA, "хеш карты в WAVE2_DECISIONS (шаг 4) = литералу теста")
    check(getattr(mod, "K2_MAP_SHA256", None) == RECORDED_MAP_SHA, "K2_MAP_SHA256 в модуле = литералу теста")

    print("\n[K2–K5] синтетические sealed/")
    r = scenario(mod)
    for key, label in LABELS.items():
        check(r[key], label)

    print("\n[K6] настоящие файлы sealed/ (не в git)")
    if ud.requires("wave2:sealed", "test_wave2_kappa", "K6", check):
        real = cp.bws.WAVE2_DIR / cp.bws.SEALED_DIRNAME
        check(sha(real / MAP_NAME) == RECORDED_MAP_SHA, "хеш настоящей карты (hashlib) = записанному")
        try:
            got = mod.load_k2_map()
            ok = len(got) == 100 and list(got["pass2_id"]) == [f"K2-{i:03d}" for i in range(1, 101)]
        except mod.KappaMapError:
            ok = False
        check(ok, "load_k2_map() по умолчанию: настоящая карта принята, 100 строк, K2-001…K2-100")
        backup = real / BACKUP_MAP
        check(sha(backup) != RECORDED_MAP_SHA, "хеш копии из sealed/backups/ ≠ записанному")
        d6 = case_dir("k6_backup_as_map")
        s6 = d6 / "sealed"
        s6.mkdir()
        shutil.copyfile(real / MANIFEST_NAME, s6 / MANIFEST_NAME)
        shutil.copyfile(backup, s6 / MAP_NAME)
        check("SHA-256" in refusal(mod, s6, RECORDED_MAP_SHA),
              "копия из sealed/backups/ под именем карты, настоящий манифест — отказ по SHA-256")

    print("\n[N1] мутанты модуля")
    src = MODULE.read_text(encoding="utf-8")
    for name, anchor, repl, key in MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{name}»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_{key}")
        mut = dm / "wave2_kappa_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        check(not scenario(load_module(mut, f"wave2_kappa_mut_{key}"))[key], f"мутант «{name}» пойман проверкой {key}")

    print("\n[K7] хеши проверки перед импортом")
    docs = recorded_in_docs()
    rec = getattr(mod, "RECORDED", {})
    check(set(rec) == set(RECORDED_LITERAL) and all(rec.get(k) == RECORDED_LITERAL[k] == docs[k] for k in RECORDED_LITERAL),
          f"RECORDED = записанным в документах = литералам ({sorted(k for k in RECORDED_LITERAL if not rec.get(k) == RECORDED_LITERAL[k] == docs[k])})")
    check(getattr(mod, "GOLD_COMMIT", None) == "8edec17"
          and getattr(mod, "GOLD_GIT_PATH", None) == "data/annotation/sample_for_labeling.parquet",
          "золото дрейфа — из git на 8edec17, путь золотого набора")

    print("\n[K8] золото из git на 8edec17")
    blob = git("cat-file", "blob", "8edec17:data/annotation/sample_for_labeling.parquet")
    check(hashlib.sha256(blob).hexdigest() == RECORDED_LITERAL["gold"], "SHA-256 blob 8edec17 (git cat-file) = c25bb1e5…")
    try:
        gold = mod.gold_at_commit()
        ok = len(gold) == 500 and gold.equals(pio.read_parquet(blob))
    except Exception:  # noqa: BLE001 - исход проверки
        ok = False
    check(ok, "gold_at_commit(): 500 строк, те же байты, что blob 8edec17")
    bad = []
    for kw in ({"expected": "0" * 64}, {"commit": "0000000"}, {"path": "data/annotation/нет_такого.parquet"}):
        try:
            mod.gold_at_commit(**kw)
            bad.append(False)
        except mod.PreflightError as exc:
            bad.append(str(exc).startswith("gold:"))
    check(all(bad), f"другой ожидаемый хеш, несуществующий коммит, путь — отказ ({bad})")

    print("\n[K9] preflight на синтетических файлах")
    r = preflight_cases(mod)
    check(r["ok"], "всё сходится — preflight проходит")
    for key in ("k2_map", "final_list", "package_block", "page", "page_block", "frozen", "frozen_record", "drift_list",
                "gold", "export", "two_exports", "no_export", "unreadable"):
        check(r[key], f"испорчено: {key} — отказ с названием проверки")

    print("\n[K10] настоящие файлы")
    if ud.requires("wave2:kappa_inputs", "test_wave2_kappa", "K10", check):
        try:
            res = mod.preflight()
            ok = res.get("n_kappa") == 100 and res.get("n_drift") == 20 and len(res.get("checks", [])) == 10
        except mod.PreflightError as exc:
            ok = False
            print(f"    отказ: {exc}")
        check(ok, "preflight на настоящих файлах проходит: 10 проверок, каппа 100, дрейф 20")

    print("\n[N2] мутанты preflight")
    for key, anchor, repl in PREFLIGHT_MUTANTS:
        if src.count(anchor) != 1:
            check(False, f"мутант «{key} снята»: якорь встречается {src.count(anchor)} раз, нужен 1")
            continue
        dm = case_dir(f"mut_pf_{key}")
        mut = dm / "wave2_kappa_mut.py"
        mut.write_text(src.replace(anchor, repl), encoding="utf-8")
        mr = preflight_cases(load_module(mut, f"wave2_kappa_pf_{key}"))
        check(not mr[key] and mr[key + "__passes"],
              f"мутант «проверка {key} снята» пойман: испорченный случай проходит preflight целиком")

    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    print("=" * 78)


@pytest.mark.skip(reason="needs commits of the original history, which this release does not have")
def test_wave2_kappa(tmp_path: Path) -> None:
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
