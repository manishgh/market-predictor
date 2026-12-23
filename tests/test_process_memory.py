from __future__ import annotations

import unittest
from concurrent.futures import ThreadPoolExecutor

from market_predictor.process_memory import process_memory_snapshot


class ProcessMemoryTests(unittest.TestCase):

    def test_concurrent_snapshots_use_stable_native_types(self) -> None:
        initial = process_memory_snapshot()
        if initial is None:
            self.skipTest("process memory is not available on this platform")

        with ThreadPoolExecutor(max_workers=8) as pool:
            snapshots = list(pool.map(lambda _: process_memory_snapshot(), range(64)))

        self.assertTrue(all(snapshot is not None for snapshot in snapshots))
        for snapshot in snapshots:
            assert snapshot is not None
            working_set, peak_working_set = snapshot
            self.assertGreater(working_set, 0)
            self.assertGreaterEqual(peak_working_set, working_set)


if __name__ == "__main__":
    unittest.main()


GIB = 1024**3


def _guard_with(monkeypatch, *readings):
    """Run the shared guard on synthetic RAM readings (percent used) without real waiting."""
    from market_predictor.core import runtime_memory, system_memory
    events = []
    left = list(readings)
    clock = [0.0]

    def snapshot():
        events.append("measure")
        used = left.pop(0) if len(left) > 1 else left[0]
        return None if used is None else system_memory.SystemMemory(100 * GIB, (100 - used) * GIB)

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(runtime_memory, "system_memory_snapshot", snapshot)
    monkeypatch.setattr(runtime_memory, "release_unused_process_memory", lambda: events.append("cleanup"))
    monkeypatch.setattr(runtime_memory.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(runtime_memory.time, "sleep", sleep)
    return runtime_memory.guard, events, clock


def test_process_size_alone_never_stops_work_below_90_percent(monkeypatch):
    from market_predictor import process_memory
    monkeypatch.setattr(process_memory, "process_memory_snapshot", lambda: (12 * GIB, 12 * GIB))
    guard, events, clock = _guard_with(monkeypatch, 89)
    guard("test")
    assert events == ["cleanup", "measure"]
    assert clock == [0.0]


def test_cleanup_opt_out_still_measures_system_memory(monkeypatch):
    guard, events, _ = _guard_with(monkeypatch, 89)
    guard("test", reclaim_unused_memory=False)
    assert events == ["measure"]


def test_guard_waits_at_90_percent_and_resumes_below_it(monkeypatch):
    guard, _, clock = _guard_with(monkeypatch, 90, 95, 89)
    guard("test")
    assert clock == [10.0]


def test_guard_stops_after_the_bounded_wait(monkeypatch):
    import pytest

    from market_predictor.core.errors import MemoryBudgetError
    guard, _, clock = _guard_with(monkeypatch, 90)
    with pytest.raises(MemoryBudgetError, match="strictly below 90%"):
        guard("test")
    assert clock == [120.0]


def test_guard_refuses_unknown_memory(monkeypatch):
    import pytest

    from market_predictor.core.errors import MemoryBudgetError
    guard, _, _ = _guard_with(monkeypatch, None)
    with pytest.raises(MemoryBudgetError, match="measurement unavailable"):
        guard("test")
