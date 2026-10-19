"""
Расчёт каппы волны 2 (протокол - docs/WAVE2_DECISIONS_2026-10-05.md, «Kappa computation»
и «Kappa statistics», предрегистрация 2026-10-17). Толқын 2 каппасын есептеу.

  venv\\Scripts\\python scripts\\wave2_kappa.py verify-map      только счётчики, без id
  venv\\Scripts\\python scripts\\wave2_kappa.py preflight
  venv\\Scripts\\python scripts\\wave2_kappa.py import
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

import build_wave2_sample as bws
import coder2_package as cp
import wave2_labelling as wl

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
SEALED_DIR: Path = bws.WAVE2_DIR / bws.SEALED_DIRNAME
RETURNS_DIR: Path = bws.WAVE2_DIR / "coder2_returns"
IMPORT_NAME = "kappa_coder2.parquet"
IMPORT_REPORT_NAME = "kappa_coder2_import.json"
# Карта после пересборки пакета каппы 2026-10-18 (WAVE2_DECISIONS, шаг 4).
K2_MAP_SHA256 = "d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e"
# Золото, из которого взят список дрейфа (WAVE2_DECISIONS, шаг 3): blob этого коммита.
GOLD_COMMIT = "8edec17"
GOLD_GIT_PATH = "data/annotation/sample_for_labeling.parquet"
# Хеши, записанные до импорта: WAVE2_DECISIONS - шаг 1 (снимок), шаг 3 (золото), шаг 4 (пакет после
# замены), «Coder-2 export»; дрейф - wave2_preregistration.json.
RECORDED: dict[str, str] = {
    "k2_map": K2_MAP_SHA256,
    "final_list": "f93e211dd857a0a4de52fd5c9a34898c287012e20ee2249e4ad74813323e339f",
    "package_block": "26858805418f066d9b426f2ee04748dc5d5f2a64f11f34f567ca66ba15794481",
    "page": "bd9e98c62ce37591e14dfa6f959024ad334accd923e9e2d5cfc04725c6d5fdb6",
    "frozen_labels": "37ddfe6572a01cc1ae7fcf6e740087e95432c4bfc5a584f28be863db9f2ac922",
    "frozen_events": "5d018a059938e25823b8612a6fcd09d61a3b9ccfad8a67dc486f2a1cf05625a6",
    "drift_list": "c89b3f2fc5eb5b19b9809448ab0ce195af55faf0b02e20d61e0648cf4c152160",
    "gold": "c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86",
    "export": "ac5820f5bf38d9ca73b891b5c5a2efe3191b3bba2b51299da8935cb7c7196b30",
}
MAP_COLUMNS: tuple[str, ...] = ("pass2_id", "item_id", "source_id")
N_KAPPA = 100


class KappaMapError(ValueError):
    """Карта K2 не та или не читается: каппа не считается. / K2 картасы жарамсыз."""


class PreflightError(ValueError):
    """Проверка перед импортом не прошла; сообщение начинается с названия проверки."""


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_k2_map(sealed_dir: Path = SEALED_DIR, expected_sha256: str = K2_MAP_SHA256) -> pd.DataFrame:
    manifest_path = sealed_dir / cp.KAPPA_MANIFEST_NAME
    if not manifest_path.is_file():
        raise KappaMapError(f"нет манифеста пакета каппы ({manifest_path.name})")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise KappaMapError(f"манифест пакета каппы не читается ({type(exc).__name__})") from exc
    name = manifest.get("pass2_map") if isinstance(manifest, dict) else None
    if name is None:
        raise KappaMapError("в манифесте нет pass2_map")
    expected_name = wl.PASS2_MAP_NAME.format(coder=cp.PASS2_CODER)
    if name != expected_name:
        raise KappaMapError(f"манифест называет карту {name!r}, ожидается {expected_name} в sealed/ "
                            f"(не backups/ и не другой каталог)")
    path = sealed_dir / name
    if not path.is_file():
        raise KappaMapError(f"нет файла карты {name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise KappaMapError(f"SHA-256 карты {digest[:16]}… ≠ записанному {expected_sha256[:16]}…: "
                            f"другая карта для каппы не используется")
    mapping = pd.read_parquet(io.BytesIO(raw))
    problems = []
    if tuple(mapping.columns) != MAP_COLUMNS:
        problems.append(f"колонки {list(mapping.columns)} ≠ {list(MAP_COLUMNS)}")
    elif (len(mapping) != N_KAPPA
          or mapping["pass2_id"].tolist() != [wl.PASS2_FORMAT.format(i) for i in range(1, N_KAPPA + 1)]
          or mapping["item_id"].duplicated().any() or mapping["source_id"].duplicated().any()):
        problems.append(f"нужно {N_KAPPA} строк K2-001…K2-{N_KAPPA:03d} без повторов item_id и source_id")
    if problems:
        raise KappaMapError("структура карты: " + "; ".join(problems))
    return mapping


def gold_at_commit(commit: str = GOLD_COMMIT, path: str = GOLD_GIT_PATH, expected: str = RECORDED["gold"],
                   repo: Path = PROJECT_ROOT) -> pd.DataFrame:
    """
    Золото дрейфа из git (blob коммита, не рабочий файл): SHA-256 прочитанных байтов = expected,
    иначе PreflightError. Таблица читается из тех же байтов.
    """
    proc = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{commit}:{path}"], capture_output=True)
    if proc.returncode != 0:
        raise PreflightError(f"gold: git не отдал {commit}:{path}")
    digest = _sha(proc.stdout)
    if digest != expected:
        raise PreflightError(f"gold: SHA-256 {digest[:16]}… ≠ записанному {expected[:16]}…")
    return pd.read_parquet(io.BytesIO(proc.stdout))


def export_path(returns_dir: Path = RETURNS_DIR) -> Path:
    """Единственный файл экспорта в coder2_returns/ (отчёт импорта не считается). Имя не печатается."""
    files = [p for p in returns_dir.glob("*.json") if p.is_file() and p.name != IMPORT_REPORT_NAME] \
        if returns_dir.is_dir() else []
    if len(files) != 1:
        raise PreflightError(f"export: в {returns_dir.name}/ файлов экспорта {len(files)}, нужен ровно один")
    return files[0]


def preflight(sealed_dir: Path = SEALED_DIR, frozen_dir: Path = wl.LABELLING_DIR / wl.FROZEN_DIRNAME,
              record_path: Path = wl.FROZEN_RECORD_PATH, returns_dir: Path = RETURNS_DIR,
              recorded: dict[str, str] = RECORDED, repo: Path = PROJECT_ROOT) -> dict:
    """Все проверки перед импортом, по порядку; первая не прошедшая - PreflightError «<проверка>: причина»."""
    def require(ok: bool, check: str, why: str) -> None:
        if not ok:
            raise PreflightError(f"{check}: {why}")
        done.append(check)

    done: list[str] = []
    try:
        try:
            mapping = load_k2_map(sealed_dir, recorded["k2_map"])
        except KappaMapError as exc:
            raise PreflightError(f"k2_map: {exc}") from exc
        done.append("k2_map")
        kappa = json.loads((sealed_dir / bws.KAPPA_SEALED_NAME).read_text(encoding="utf-8"))
        require(bws.commitment(kappa["nonce"], sorted(mapping["source_id"])) == recorded["final_list"],
                "final_list", "итоговый список каппы (карта и соль) ≠ записанному хешу")
        manifest = json.loads((sealed_dir / cp.KAPPA_MANIFEST_NAME).read_text(encoding="utf-8"))
        require(manifest.get("package_sha256") == recorded["package_block"],
                "package_block", "хеш блока документов в манифесте ≠ записанному")
        page = sealed_dir / cp.PACKAGE_DIRNAME / cp.KAPPA_HTML_NAME
        raw_page = page.read_bytes()
        require(_sha(raw_page) == recorded["page"], "page", "SHA-256 страницы пакета ≠ записанному")
        require(cp.block_sha256(cp.extract_block(raw_page.decode("utf-8"), "items")) == recorded["package_block"],
                "page_block", "блок документов страницы ≠ записанному хешу пакета")
        record = json.loads(record_path.read_text(encoding="utf-8"))
        require(wl.verify_frozen(frozen_dir, record_path), "frozen", "копии снимка не совпадают с записью снимка")
        require((record.get("labels_sha256"), record.get("events_sha256")) == (recorded["frozen_labels"],
                                                                               recorded["frozen_events"]),
                "frozen_record", "запись снимка ≠ хешам шага 1")
        drift = json.loads((sealed_dir / wl.DRIFT_SEALED_NAME).read_text(encoding="utf-8"))
        require(bws.commitment(drift["nonce"], drift["lines"]) == recorded["drift_list"],
                "drift_list", "запечатанный список дрейфа ≠ хешу pre-registration")
        gold_at_commit(expected=recorded["gold"], repo=repo)
        done.append("gold")
        export = export_path(returns_dir)
        require(_sha(export.read_bytes()) == recorded["export"], "export", "SHA-256 экспорта ≠ записанному")
    except PreflightError:
        raise
    except (OSError, ValueError, KeyError, TypeError) as exc:
        step = done[-1] if done else "начало"
        raise PreflightError(f"файл не читается после проверки {step}: {type(exc).__name__}") from exc
    return {"checks": done, "n_kappa": len(mapping), "n_drift": len(drift["lines"])}


def run_import() -> dict:
    """preflight, затем импорт экспорта в coder2_returns/ (coder2_import). Возвращает только счётчики."""
    import coder2_import as ci
    preflight()
    report = ci.run_import(export_path(), SEALED_DIR / cp.PACKAGE_DIRNAME / cp.KAPPA_HTML_NAME, RETURNS_DIR / IMPORT_NAME)
    return {k: report[k] for k in ("rows_in", "rows_out", "comments", "posts", "nulls")}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("command", choices=["verify-map", "preflight", "import"])
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "verify-map":
            mapping = load_k2_map()
            out = {"k2_map": "verified", "rows": len(mapping), "sha256": K2_MAP_SHA256[:16] + "…"}
        elif args.command == "preflight":
            res = preflight()
            out = {"preflight": "passed", "checks": len(res["checks"]), "n_kappa": res["n_kappa"], "n_drift": res["n_drift"]}
        else:
            out = {"import": "done", **run_import()}
    except (KappaMapError, PreflightError) as exc:
        print(f"остановлено: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    sys.exit(main())
