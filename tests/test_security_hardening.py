from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"

SALT = "SALT_SENTINEL_9f3c"
USERNAME = "user_sentinel_x7"

OUT_DIR: Path | None = None
FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if not condition:
        FAILURES.append(label)
    print(f"  [{'PASS' if condition else 'FAIL'}] {label}")


def child_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONUTF8"] = "1"
    return env


def streamlit_server_options(cwd: Path) -> tuple[str, str]:
    """server.address и server.headless так, как их видит `streamlit run` из cwd."""
    code = (
        "from streamlit import config\n"
        "config.get_config_options(force_reparse=True)\n"
        "print(repr(config.get_option('server.address')), config.get_option('server.headless'))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=cwd, env=child_env(),
                         capture_output=True, text=True, encoding="utf-8", timeout=120)
    last = (out.stdout.strip().splitlines() or ["? ?"])[-1].split()
    return last[0], last[-1]


def h1_streamlit_local_only() -> None:
    print("\nH1. Интерфейс слушает только localhost, браузер не открывается")
    address, headless = streamlit_server_options(PROJECT_ROOT)
    check(address == "'localhost'", f"из корня проекта server.address = {address}")
    check(headless == "True", f"из корня проекта server.headless = {headless}")
    elsewhere, _ = streamlit_server_options(OUT_DIR)
    check(elsewhere == "None", f"контроль: вне корня проекта адрес не задан ({elsewhere})")


def h2_every_sink_hides_locals() -> None:
    print("\nH2. У каждого sink loguru в scripts/ diagnose=False")
    sinks, bad = 0, []
    for path in sorted(SCRIPTS_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add" and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "logger"):
                sinks += 1
                flag = next((k.value for k in node.keywords if k.arg == "diagnose"), None)
                if not (isinstance(flag, ast.Constant) and flag.value is False):
                    bad.append(f"{path.name}:{node.lineno}")
    check(sinks >= 8, f"найдено sink'ов: {sinks} (ожидается не меньше 8)")
    check(not bad, f"без diagnose=False: {bad}")


def h3_traceback_has_no_values() -> None:
    print("\nH3. Трассировка в логе Telegram-сборщика без значений переменных")
    logs = OUT_DIR / "h3_logs"
    logs.mkdir()
    probe = OUT_DIR / "h3_probe.py"
    # Значения приходят из argv, а не литералами: строка вызова в трассировке
    # показывает исходный код, и литерал попал бы в лог независимо от diagnose.
    probe.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "from unittest import mock\n"
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
        "import config as cfg\n"
        "import utils\n"
        "from loguru import logger\n"
        "logs, salt, username = Path(sys.argv[1]), sys.argv[2], sys.argv[3]\n"
        "def collect(salt, username):\n"
        "    sender_id = len(username) * 1000003\n"
        "    raise RuntimeError('сбой посреди сбора')\n"
        "with mock.patch.object(cfg, 'LOGS_DIR', logs):\n"
        "    utils.setup_logging()\n"
        "    try:\n"
        "        collect(salt, username)\n"
        "    except RuntimeError:\n"
        "        logger.exception('ошибка сбора')\n"
        "logger.complete()\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(probe), str(logs), SALT, USERNAME], cwd=OUT_DIR,
                   env=child_env(), capture_output=True, text=True, encoding="utf-8", timeout=120)
    text = "".join(p.read_text(encoding="utf-8", errors="replace") for p in logs.glob("*.log"))
    check("ошибка сбора" in text and "RuntimeError" in text,
          "трассировка в логе есть (иначе проверка ниже была бы пустой)")
    check(SALT not in text, "значение соли в лог не попало")
    check(USERNAME not in text, "имя пользователя в лог не попало")


H4_PROBE = """\
import sys
from pathlib import Path
from unittest import mock
sys.path.insert(0, sys.argv[4])
from loguru import logger
logs, secret, which = Path(sys.argv[1]), sys.argv[2], sys.argv[3]

class Stop(Exception):
    pass

def boom(salt):
    raise RuntimeError('сбой в конвейере')

def leaky(*args, **kwargs):
    salt = secret
    try:
        boom(salt)
    except RuntimeError:
        logger.exception('конвейер упал')
    raise Stop()

try:
    if which == 'annotation_ui':
        import annotation_helpers as ah
        with mock.patch.object(ah, 'LOGS_DIR', logs):
            ah.setup_logging('2026-09-27')
            leaky()
    elif which == 'build_annotation_sample':
        import build_annotation_sample as m
        with mock.patch.object(m, 'LOGS_DIR', logs), mock.patch.object(m, 'run', leaky):
            m.main(['--input', str(logs / 'in.parquet'), '--output', str(logs / 'x.parquet')])
    elif which == 'filter_and_annotate':
        import filter_and_annotate as m
        with mock.patch.object(m, 'LOGS_DIR', logs), mock.patch.object(m, 'run', leaky):
            m.main([])
    elif which == 'fetch_nationalbank_rss':
        import fetch_nationalbank_rss as m
        with mock.patch.multiple(m, LOGS_DIR=logs, RAW_NEWS_DIR=logs, FILTERED_DIR=logs), \\
                mock.patch.object(m.fa, 'load_keywords', leaky):
            m.run()
except Stop:
    pass
logger.complete()
"""


def h4_console_hides_locals() -> None:
    print("\nH4. Консоль четырёх точек входа: трассировка без значений переменных")
    probe = OUT_DIR / "h4_probe.py"
    probe.write_text(H4_PROBE, encoding="utf-8")
    for which in ("annotation_ui", "build_annotation_sample", "filter_and_annotate",
                  "fetch_nationalbank_rss"):
        logs = OUT_DIR / f"h4_{which}"
        logs.mkdir()
        out = subprocess.run([sys.executable, str(probe), str(logs), SALT, which, str(SCRIPTS_DIR)],
                             cwd=OUT_DIR, env=child_env(), capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=300)
        seen = out.stderr + out.stdout + "".join(
            f.read_text(encoding="utf-8", errors="replace") for f in logs.glob("*.log"))
        check("конвейер упал" in seen and "RuntimeError" in seen,
              f"{which}: трассировка есть (иначе проверка пустая)")
        check(SALT not in seen, f"{which}: значение соли не напечатано (консоль и лог)")

def main(out_dir: Path | None = None) -> None:
    global OUT_DIR
    prev_out = OUT_DIR
    FAILURES.clear()
    try:
        OUT_DIR = Path(out_dir) if out_dir is not None else Path(tempfile.mkdtemp(prefix="security_hardening_"))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        print("=" * 78)
        print("Минимальная защита: localhost, трассировки без значений")
        print(f"Артефакты: {OUT_DIR}")
        print("=" * 78)
        for case in (h1_streamlit_local_only, h2_every_sink_hides_locals, h3_traceback_has_no_values,
                     h4_console_hides_locals):
            try:
                case()
            except Exception as exc:  # noqa: BLE001
                check(False, f"{case.__name__} упал: {type(exc).__name__}: {exc}")
        print("\n" + "=" * 78)
        if FAILURES:
            for f in FAILURES:
                print(f"  x {f}")
            raise AssertionError(f"провалено проверок / тексеру сәтсіз: {len(FAILURES)}")
        print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
        print("=" * 78)
    finally:
        OUT_DIR = prev_out


def test_security_hardening(tmp_path: Path) -> None:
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
