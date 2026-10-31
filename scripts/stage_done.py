from __future__ import annotations

LINE = "outputs written and verified"


def verified(stage: str, problems: list[str]) -> None:
    """Печатает строку этапа; есть проблемы - RuntimeError без строки."""
    if problems:
        raise RuntimeError(f"{stage}: выходы не прошли проверку: {problems}")
    print(f"{stage} {LINE}", flush=True)
