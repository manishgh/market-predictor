"""Report how much memory this process uses. This is information only: it never stops work."""
from __future__ import annotations

from market_predictor.process_memory import process_memory_snapshot


def memory_usage() -> dict[str, float | None]:
    snapshot = process_memory_snapshot()
    return {
        "current_working_set_gib": snapshot[0] / 1024**3 if snapshot is not None else None,
        "peak_working_set_gib": snapshot[1] / 1024**3 if snapshot is not None else None,
    }
