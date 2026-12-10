"""Unit tests for typed TOML run configurations and CLI --config wiring."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from market_predictor.cohorts.shadow import cli as shadow_cli
from market_predictor.cohorts.training import cli as training_cli
from market_predictor.core.run_config import (
    ApiServerRunConfig,
    DefensiveAsset,
    ExclusionEntry,
    ExclusionsRunConfig,
    FreeDataCollectorsRunConfig,
    MacroStressShieldMode,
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
        ("exclusions.toml", ExclusionsRunConfig),
        ("shadow_daily.toml", ShadowDailyRunConfig),
        ("api_server.toml", ApiServerRunConfig),
        ("free_data_collectors.toml", FreeDataCollectorsRunConfig),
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


def test_macro_shield_and_defensive_asset_run_config_fields_and_validation() -> None:
    midcap_cfg = load_run_config(RUNS_DIR / "midcap_liquid.toml", MidcapLiquidRunConfig)
    sp500_cfg = load_run_config(RUNS_DIR / "sp500_two_signal.toml", Sp500TwoSignalRunConfig)

    assert midcap_cfg.macro_stress_shield_mode == "macro_2of3"
    assert midcap_cfg.defensive_asset == "SPY"
    assert midcap_cfg.effective_macro_shield_mode == "macro_2of3"
    assert midcap_cfg.max_finra_days_to_cover == 10.0
    assert sp500_cfg.defensive_asset == "SPY"

    # max_finra_days_to_cover accepts default 10.0, None, or positive finite float/int; rejects bool/<=0/non-finite
    assert MidcapLiquidRunConfig().max_finra_days_to_cover == 10.0
    assert MidcapLiquidRunConfig(max_finra_days_to_cover=None).max_finra_days_to_cover is None
    assert MidcapLiquidRunConfig(max_finra_days_to_cover=7.5).max_finra_days_to_cover == 7.5
    assert MidcapLiquidRunConfig(max_finra_days_to_cover=12).max_finra_days_to_cover == 12.0
    for bad_dtc in (0.0, -5.0, True, False, float("nan"), float("inf"), "10.0"):
        with pytest.raises(ValidationError):
            MidcapLiquidRunConfig.model_validate({"max_finra_days_to_cover": bad_dtc})

    # Backward compatibility: disabling enable_vix_panic_shield forces effective mode to "none"
    disabled_shield = MidcapLiquidRunConfig(
        enable_vix_panic_shield=False,
        macro_stress_shield_mode="macro_2of3",
    )
    assert disabled_shield.effective_macro_shield_mode == "none"

    vix_1d_mode: MacroStressShieldMode = "vix_1d"
    sgov_asset: DefensiveAsset = "SGOV"
    midcap_vix = MidcapLiquidRunConfig(macro_stress_shield_mode=vix_1d_mode, defensive_asset=sgov_asset)
    assert midcap_vix.effective_macro_shield_mode == "vix_1d"
    assert midcap_vix.defensive_asset == "SGOV"

    sp500_sgov = Sp500TwoSignalRunConfig(defensive_asset=sgov_asset)
    assert sp500_sgov.defensive_asset == "SGOV"

    # Invalid literal values must fail closed
    with pytest.raises(ValidationError):
        MidcapLiquidRunConfig.model_validate({"macro_stress_shield_mode": "vix_99d"})
    with pytest.raises(ValidationError):
        MidcapLiquidRunConfig.model_validate({"defensive_asset": "QQQ"})
    with pytest.raises(ValidationError):
        Sp500TwoSignalRunConfig.model_validate({"defensive_asset": "TLT"})


def test_train_three_cohorts_cli_loads_config_and_allows_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def _fake_run(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr(training_cli, "run_three_cohort_training", _fake_run)

    cfg_path = RUNS_DIR / "three_cohort_train.toml"
    exit_code = training_cli.main(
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

    monkeypatch.setattr(shadow_cli, "run_shadow_smoke_check_from_bundle", _fake_smoke)
    monkeypatch.setattr(shadow_cli, "verify_shadow_snapshot", _fake_verify)

    cfg_path = RUNS_DIR / "shadow_daily.toml"
    exit_code = shadow_cli.main(["--config", str(cfg_path), "--top-k", "5"])
    assert exit_code == 0
    assert captured["top_k"] == 5
    assert captured["notional_per_order_usd"] == 2000.0
    out = capsys.readouterr().out
    assert "run_config_sha256" in out
    assert '"actionable": false' in out


def test_exclusions_config_validation_and_filtering() -> None:
    cfg = load_run_config(RUNS_DIR / "exclusions.toml", ExclusionsRunConfig)
    assert len(cfg.exclusions) == 5

    # Causality boundary: inactive strictly before excluded_from_date, active on/after it
    assert cfg.active_for_date(date(2026, 12, 8)) == {}
    active = cfg.active_for_date(date(2026, 12, 9))
    assert set(active) == {
        ("0001013462", "ANSS"),
        ("0001114483", "ITGR"),
        ("0001396814", "PCRX"),
        ("0001232582", "AHT"),
        ("0001232582", "AHTR"),
    }

    # Machine-readable reason_code filtering
    by_25_nse = cfg.active_by_reason(date(2026, 12, 9), {"delisted_sec_25_nse"})
    assert set(by_25_nse) == {("0001114483", "ITGR"), ("0001396814", "PCRX")}
    assert set(cfg.active_by_reason(date(2026, 12, 9), {"delisted_acquired"})) == {("0001013462", "ANSS")}
    assert set(cfg.active_by_reason(date(2026, 12, 9), {"delisted_lost_ticker"})) == {
        ("0001232582", "AHT"),
        ("0001232582", "AHTR"),
    }
    assert cfg.active_by_reason(date(2026, 12, 9), None) == active
    assert cfg.active_by_reason(date(2026, 12, 9), set()) == {}
    assert cfg.active_by_reason(date(2026, 12, 8), {"delisted_acquired"}) == {}

    # CIK zero-padding and ticker normalization
    normalized = ExclusionEntry(
        cik="1013462",
        ticker=" anss ",
        excluded_from_date=date(2026, 7, 9),
        reason_code="delisted_acquired",
        detail="  merged  ",
    )
    assert normalized.cik == "0001013462"
    assert normalized.ticker == "ANSS"
    assert normalized.detail == "merged"

    # Pre-holdout dates (<= 2026-07-08) must be rejected
    with pytest.raises(ValidationError):
        ExclusionEntry(
            cik="0001013462",
            ticker="ANSS",
            excluded_from_date=date(2026, 7, 8),
            reason_code="delisted_acquired",
        )

    # Freeform / unknown reason_code must be rejected
    with pytest.raises(ValidationError):
        ExclusionEntry.model_validate(
            {
                "cik": "0001013462",
                "ticker": "ANSS",
                "excluded_from_date": date(2026, 12, 9),
                "reason_code": "freeform_unknown_reason",
            }
        )

    # Non-digit/empty/overlong CIK or blank ticker must be rejected
    for bad_cik in ("", "ABC", "00010134621", "123-456"):
        with pytest.raises(ValidationError):
            ExclusionEntry(
                cik=bad_cik,
                ticker="ANSS",
                excluded_from_date=date(2026, 12, 9),
                reason_code="operator_manual",
            )
    with pytest.raises(ValidationError):
        ExclusionEntry(
            cik="0001013462",
            ticker="   ",
            excluded_from_date=date(2026, 12, 9),
            reason_code="operator_manual",
        )

    # Duplicate (cik, ticker) pairs must be rejected even before padding/casing
    with pytest.raises(ValidationError, match="Duplicate"):
        ExclusionsRunConfig(
            exclusions=(
                ExclusionEntry(
                    cik="1013462",
                    ticker="anss",
                    excluded_from_date=date(2026, 12, 9),
                    reason_code="delisted_acquired",
                ),
                ExclusionEntry(
                    cik="0001013462",
                    ticker="ANSS",
                    excluded_from_date=date(2026, 12, 10),
                    reason_code="operator_manual",
                ),
            )
        )
