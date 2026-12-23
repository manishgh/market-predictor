"""The nightly collector run: one broken provider must not stop the others."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

import market_predictor.collection.free_feeds.runner as runner
from market_predictor.core.run_config import FreeDataCollectorsRunConfig, load_run_config

REPOSITORY = Path(__file__).resolve().parents[1]


def test_checked_in_config_collects_sec_every_night() -> None:
    config = load_run_config(REPOSITORY / "configs/runs/free_data_collectors.toml", FreeDataCollectorsRunConfig)
    assert config.enable_sec_live and config.enable_finviz_screener and config.enable_sp500_members


def test_one_failing_feed_is_reported_and_the_others_still_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    def broken(name: str) -> object:
        def collect(**_: object) -> None:
            calls.append(name)
            raise RuntimeError(f"{name} is down")
        return collect

    monkeypatch.setattr(runner, "collect_cboe_vix", broken("vix"))
    monkeypatch.setattr(runner, "collect_sec_live", broken("sec"))
    enabled = {"enable_cboe_vix", "enable_sec_live"}
    switches = {name: name in enabled for name in FreeDataCollectorsRunConfig.model_fields if name.startswith("enable_")}
    config = FreeDataCollectorsRunConfig(output_root=tmp_path, use_heavy_job_lease=False, **switches)
    summary = runner.run_free_data_collectors(config, session_date=date(2026, 12, 9), memory_guard=lambda _: None)
    assert calls == ["vix", "sec"]
    assert {r.feed_name: r.status for r in summary.results if r.status != "skipped"} == {"cboe_vix": "failed", "sec_live": "failed"}
    saved = json.loads((tmp_path / "_runs" / "2026-12-09_summary.json").read_text(encoding="utf-8"))
    assert "vix is down" in json.dumps(saved)
