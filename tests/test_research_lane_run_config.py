"""Unit tests for typed TOML run configurations and CLI --config wiring."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from market_predictor.research_lane import three_cohort_shadow, train_three_cohorts
from market_predictor.research_lane.run_config import (
    ApiServerRunConfig,
    MidcapLiquidRunConfig,
    ShadowDailyRunConfig,
    Sp500TwoSignalRunConfig,
    ThreeCohortTrainingRunConfig,
    load_any_run_config,
    load_run_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "configs" / "runs"


@pytest.mark.parametrize(
    ("filename", "expected_cls"),
    [
        ("three_cohort_train.toml", ThreeCohortTrainingRunConfig),
        ("sp500_two_signal.toml", Sp500TwoSignalRunConfig),
        ("midcap_liquid.toml", MidcapLiquidRunConfig),
        ("shadow_daily.toml", ShadowDailyRunConfig),
        ("api_server.toml", ApiServerRunConfig),
    ],
)
def test_repository_run_configs_validate_and_hash_deterministically(
    filename: str,
    expected_cls: type[Any],
) -> None:
    cfg_path = RUNS_DIR / filename
    loaded = load_any_run_config(cfg_path)
    typed = load_run_config(cfg_path, expected_cls)

    assert isinstance(loaded, expected_cls)
    assert loaded == typed
    digest_1 = loaded.config_sha256()
    digest_2 = typed.config_sha256()
    assert len(digest_1) == 64
    assert digest_1 == digest_2


def test_run_config_rejects_unknown_keys(tmp_path: Path) -> None:
    bad_toml = tmp_path / "bad.toml"
    bad_toml.write_text(
        'schema_version = "market_predictor.run_config.v1"\n'
        'run_type = "sp500_two_signal"\n'
        "unknown_setting = 123\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_run_config(bad_toml, Sp500TwoSignalRunConfig)


def test_run_config_rejects_invalid_date_and_threshold_invariants() -> None:
    with pytest.raises(ValidationError):
        ThreeCohortTrainingRunConfig(decision_start=date(2018, 1, 2))

    with pytest.raises(ValidationError):
        Sp500TwoSignalRunConfig(buy_rank_threshold=0.60, hold_rank_threshold=0.75)

    with pytest.raises(ValidationError):
        MidcapLiquidRunConfig(core_spy_weight=0.70, sleeve_weight=0.40)


def test_train_three_cohorts_cli_loads_config_and_allows_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(train_three_cohorts, "run_three_cohort_training", _fake_run)

    cfg_path = RUNS_DIR / "three_cohort_train.toml"
    exit_code = train_three_cohorts.main(
        [
            "--config",
            str(cfg_path),
            "--bundle-dir",
            str(tmp_path / "custom_bundle"),
            "--no-lease",
        ]
    )
    assert exit_code == 0
    assert captured["decision_start"] == date(2019, 7, 9)
    assert captured["development_end"] == date(2024, 5, 28)
    assert captured["bundle_dir"] == tmp_path / "custom_bundle"
    assert captured["use_heavy_job_lease"] is False


def test_shadow_cli_loads_config_and_emits_config_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, Any] = {}

    def _fake_smoke(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "decision_date": "2024-05-28",
            "intended_entry_date": "2024-05-29",
            "bundle_manifest_sha256": "a" * 64,
            "snapshot_dir": str(tmp_path / "snap"),
            "fillability_guard": {"admitted": False},
        }

    def _fake_verify(snapshot_dir: Path, *, expected_bundle_manifest_sha256: str) -> dict[str, Any]:
        return {
            "verified": True,
            "snapshot_manifest_sha256": "b" * 64,
            "candidate_counts": {"sp500": 5},
        }

    monkeypatch.setattr(three_cohort_shadow, "run_shadow_smoke_check_from_bundle", _fake_smoke)
    monkeypatch.setattr(three_cohort_shadow, "verify_shadow_snapshot", _fake_verify)

    cfg_path = RUNS_DIR / "shadow_daily.toml"
    exit_code = three_cohort_shadow.main(["--config", str(cfg_path), "--top-k", "5"])
    assert exit_code == 0
    assert captured["top_k"] == 5
    assert captured["notional_per_order_usd"] == 2000.0
    out = capsys.readouterr().out
    assert "run_config_sha256" in out
    assert '"actionable": false' in out
