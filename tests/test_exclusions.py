"""Causal regression tests for dated, cohort-agnostic security exclusions (`configs/runs/exclusions.toml`)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from market_predictor.core.run_config import ExclusionsRunConfig, load_run_config

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_EXCLUSIONS_TOML = REPO_ROOT / "configs" / "runs" / "exclusions.toml"


def test_exclusions_config_enforces_point_in_time_effective_dates() -> None:
    """On 2026-11-30 (< 2026-12-09), exclusions.toml must NOT suppress ANSS/ITGR/PCRX/AHT."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    assert cfg.active_for_date(date(2026, 11, 30)) == {}
    assert cfg.active_for_date(date(2026, 12, 8)) == {}

    active = cfg.active_for_date(date(2026, 12, 9))
    assert sorted((entry.cik, entry.ticker, entry.reason_code) for entry in active.values()) == [
        ("0001013462", "ANSS", "delisted_acquired"),
        ("0001114483", "ITGR", "delisted_sec_25_nse"),
        ("0001232582", "AHT", "delisted_lost_ticker"),
        ("0001232582", "AHTR", "delisted_lost_ticker"),
        ("0001396814", "PCRX", "delisted_sec_25_nse"),
    ]
    for entry in active.values():
        assert entry.excluded_from_date == date(2026, 12, 9)
        assert entry.detail
