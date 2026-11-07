# -*- coding: utf-8 -*-
from __future__ import annotations

import sys
import types
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (PROJECT_ROOT / "scripts", PROJECT_ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd  # noqa: E402

import config as cfg  # noqa: E402

MODULE = PROJECT_ROOT / "scripts" / "exploratory_descriptives.py"
FAILURES: list[str] = []
SINK: list[bool] | None = None


def check(ok: bool, label: str) -> None:
    if SINK is not None:
        SINK.append(bool(ok))
        return
    if not ok:
        FAILURES.append(label)
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def load(src: str) -> types.ModuleType:
    mod = types.ModuleType("exploratory_descriptives_under_test")
    mod.__file__ = str(MODULE)
    sys.modules[mod.__name__] = mod
    exec(compile(src, str(MODULE), "exec"), mod.__dict__)
    return mod


def d1_days(a) -> None:
    ts = ["2026-05-09T18:59:59+00:00", "2026-05-09T19:00:00+00:00", "2025-11-30T19:30:00+00:00", "2026-08-31T18:00:00+00:00"]
    got = list(a.local_days(pd.Series(ts)))
    ref = [cfg.local_day(datetime.fromisoformat(t).astimezone(timezone.utc)) for t in ts]
    check(got == ref == ["2026-05-09", "2026-05-10", "2025-12-01", "2026-08-31"], "сутки Астаны = config.local_day (UTC+5)")


def _v5():
    return pd.DataFrame({
        "channel_or_portal": ["@g", "@g", "@g", "@g", "@b", "@b", "@b"],
        "actor_type": ["government", "government", "mass", "mass", "blogger", "mass", "government"],
        "source": ["telegram_post", "telegram_post", "telegram_comment", "telegram_comment", "telegram_post", "telegram_comment", "telegram_post"],
        "local_day": ["2025-12-01", "2026-05-10", "2026-05-10", "2026-05-26", "2025-12-03", "2026-02-05", "2026-05-12"]})


def d2_channels(a) -> None:
    raw = {"@g": ["2026-05-09", "2026-09-03"], "@b": ["2026-02-05"]}
    t = a.seven_channels(_v5(), raw, channels=("@g", "@b"))
    g, b = t["@g"], t["@b"]
    check(g["post_layers"] == {"government": 2} and g["first_post"] == "2025-12-01" and g["last_post"] == "2026-05-10",
          "слой и сутки постов в окне")
    check(g["first_comment"] == "2026-05-10" and g["last_comment"] == "2026-05-26" and g["comments"] == 2, "сутки комментариев в окне (mass v5)")
    check(g["raw_first_comment"] == "2026-05-09" and g["raw_last_comment"] == "2026-05-09", "сырые комментарии: только сутки окна (2026-09-03 не используется)")
    check(b["post_layers"] == {"blogger": 1, "government": 1}, "все слои постов канала")


def d3_may(a) -> None:
    v = pd.concat([_v5(), pd.DataFrame({"channel_or_portal": ["@g"], "actor_type": ["government"], "source": ["telegram_comment"],
                                        "local_day": ["2026-05-10"]})], ignore_index=True)
    t = a.government_posts_may(v, channels=("@g", "@b"))
    check(len(t) == 31 and t[0]["day"] == "2026-05-01" and t[-1]["day"] == "2026-05-31", "сутки 2026-05-01…05-31")
    row = {r["day"]: r for r in t}
    check(row["2026-05-10"]["by_channel"] == {"@g": 1, "@b": 0} and row["2026-05-12"]["by_channel"] == {"@g": 0, "@b": 1}
          and row["2026-05-10"]["all_government_posts"] == 1, "посты government по каналам и всего; комментарий с меткой government не считается")


def d4_timing(a) -> None:
    com = pd.DataFrame({"channel": ["@b"] * 5 + ["@n"] * 2, "id": [1, 2, 3, 4, 5, 6, 7], "parent_post_id": [10, 10, 10, 11, None, 20, 20],
                        "date": ["2026-05-10T10:00:00+00:00", "2026-05-10T20:00:00+00:00", "2026-05-11T09:00:00+00:00",
                                 "2026-05-12T00:00:00+00:00", "2026-05-12T00:00:00+00:00", "2026-05-10T12:00:00+00:00", "2026-05-13T12:00:00+00:00"]})
    par = pd.DataFrame({"channel": ["@b", "@b", "@n"], "id": [10, 11, 20], "actor_type": ["blogger", "blogger", "news_source"],
                        "date": ["2026-05-10T09:00:00+00:00", "2026-05-12T01:00:00+00:00", "2026-05-10T12:00:00+00:00"]})
    r = a.comment_timing(com, par)
    bl, nw = r["blogger"], r["news_source"]
    # задержки blogger: 1 ч (те же сутки), 11 ч (20:00 UTC = следующие сутки Астаны), 24 ч, -1 ч
    check(bl["n"] == 4 and bl["negative_delay"] == 1 and abs(bl["same_astana_day"] - 1 / 4) < 1e-12, "те же сутки Астаны: 20:00 UTC — уже следующие")
    check(abs(bl["within_24h"] - 3 / 4) < 1e-12, "не дольше 24 ч включительно, отрицательная задержка не входит")
    check(abs(bl["median_delay_hours"] - 6.0) < 1e-12, "медиана задержки в часах")
    check(nw["n"] == 2 and nw["same_astana_day"] == 0.5 and nw["within_24h"] == 0.5 and nw["median_delay_hours"] == 36.0,
          "родитель — новостной канал, отдельно")
    check(r["no_parent_id"] == 1 and r["parent_not_found"] == 0, "без id родителя — отдельно")


GROUPS = (("D1 сутки", d1_days), ("D2 семь каналов", d2_channels), ("D3 май", d3_may), ("D4 задержки", d4_timing))
MUTANTS = [("сутки UTC", "+ pd.Timedelta(hours=5)", "+ pd.Timedelta(hours=0)", d1_days),
           ("сырые комментарии после окна", "if x <= ss.END])", "])", d2_channels),
           ("комментарии в счёте постов", '(v5["source"] == "telegram_post")', '(v5["source"] != "")', d3_may),
           ("24 ч не включительно", "(h >= 0) & (h <= 24)", "(h >= 0) & (h < 24)", d4_timing),
           ("среднее вместо медианы", "float(np.median(h))", "float(np.mean(h))", d4_timing),
           ("сутки родителя по UTC", "same = (cd == pd_)", "same = (cs.str[:10].to_numpy() == ps.str[:10].to_numpy())", d4_timing)]


def main() -> None:
    global SINK
    if not MODULE.exists():
        check(False, "scripts/exploratory_descriptives.py есть")
        raise AssertionError("нет модуля")
    src = MODULE.read_text(encoding="utf-8")
    a = load(src)
    print("Описательные проверки после разведочного блока")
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
        except Exception:  # noqa: BLE001
            caught = True
        SINK = None
        check(caught, f"мутант «{name}» пойман")
    print("\n" + "=" * 78)
    if FAILURES:
        for f in FAILURES:
            print(f"  x {f}")
        raise AssertionError(f"провалено: {len(FAILURES)}")
    print("ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


def test_exploratory_descriptives() -> None:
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
