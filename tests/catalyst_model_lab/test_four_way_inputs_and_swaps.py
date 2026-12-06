from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from market_predictor.catalyst_model_lab.calendar_clock import resolve_overnight_window
from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
from market_predictor.catalyst_model_lab.four_way_inputs import INPUT_SCHEMA, load_inputs, load_universe_inputs
from market_predictor.catalyst_model_lab.four_way_swaps import build_swap_report
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import HISTORICAL_DEV_SCHEMA_VERSION
from market_predictor.catalyst_model_lab.historical_comparison import ARM_A_FEATURES
from tests.support.catalyst_four_way_fixture import write_fixture


def _write_rows(path: Path, manifest: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    data = b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n"
    manifest["data"] = {"path": "panel.jsonl", "sha256": bytes_sha256(data)}
    (path.parent / "panel.jsonl").write_bytes(data)
    path.write_bytes(canonical_json_bytes(manifest))


def test_fixture_uses_complete_session_grid_and_keeps_unresolved_outcomes(tmp_path: Path) -> None:
    manifest = write_fixture(tmp_path, session_count=50)
    panel, sessions, meta = load_inputs(manifest)
    assert meta["synthetic"]
    assert len(sessions) == 50
    assert panel["entry_session_date"].nunique() < len(sessions)
    assert panel["ticker"].nunique() == 9
    assert set(panel["fill_state"]) == {"filled", "no_fill", "partial", "pending"}
    filled = panel[panel["fill_state"] == "filled"]
    index = {day.isoformat(): i for i, day in enumerate(sessions)}
    for _, row in filled.iterrows():
        exit_day = row["label_available_at"].date()
        assert exit_day == sessions[index[row["entry_session_date"]] + 10]
        assert row["entry_at"] > row["decision_at"]
    unfilled = panel[panel["fill_state"] == "no_fill"]
    assert unfilled["slot_return"].eq(0).all() and unfilled["net_return"].isna().all()
    assert panel[panel["fill_state"].isin(["partial", "pending"])]["slot_return"].isna().all()
    assert panel.loc[~panel["options_covered"], "implied_move"].isna().all()


def test_input_rejects_hash_tamper_and_future_quote_even_when_rehashed(tmp_path: Path) -> None:
    manifest = write_fixture(tmp_path, session_count=35)
    panel = tmp_path / "panel.jsonl"
    original = panel.read_bytes()
    panel.write_bytes(original + b" ")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_inputs(manifest)
    rows = [json.loads(line) for line in original.splitlines()]
    first_quote = next(row["fixture_straddle"] for row in rows if row["fixture_straddle"] is not None)
    first_quote["received_at"] = first_quote["release_at"]
    _write_rows(manifest, json.loads(manifest.read_bytes()), rows)
    with pytest.raises(ValueError, match="causal pre-release"):
        load_inputs(manifest)


def test_input_rejects_predecision_entry_and_unobserved_grid(tmp_path: Path) -> None:
    manifest = write_fixture(tmp_path, session_count=35)
    panel = tmp_path / "panel.jsonl"
    rows = [json.loads(line) for line in panel.read_bytes().splitlines()]
    spec = json.loads(manifest.read_bytes())
    original_observed_until = spec["observed_until"]
    spec["observed_until"] = rows[0]["decision_at"]
    _write_rows(manifest, spec, rows)
    with pytest.raises(ValueError, match="grid extends beyond observed"):
        load_inputs(manifest)
    spec["observed_until"] = original_observed_until
    filled = next(row for row in rows if row["outcome"]["state"] == "filled")
    filled["outcome"]["entry_at"] = datetime.fromisoformat(filled["decision_at"]) - timedelta(seconds=1)
    _write_rows(manifest, spec, rows)
    with pytest.raises(ValueError, match="Entry must execute after"):
        load_inputs(manifest)


def test_historical_native_warmup_and_daily_bar_outcome(tmp_path: Path) -> None:
    day = date(2019, 7, 9)
    row = {
        **dict.fromkeys(ARM_A_FEATURES, 0.05),
        "episode_id": "source-id",
        "ticker": "FXAL",
        "issuer_id": "fixture",
        "entry_session_date": day,
        "decision_cutoff_utc": resolve_overnight_window(day).decision_cutoff_utc,
        "decision_eligible": True,
        "outcome_matured_and_valued": True,
        "exit_session_date": "2019-07-23",
        "vix_term_ratio": 0.7,
        "future_excess_return_10d_vs_spy_20bps": 0.03,
        "log_trailing_dollar_volume_20d": None,
        "realized_vol_20d": None,
        "prior_return_20d_vs_spy": None,
    }
    manifest: dict[str, Any] = {
        "schema_version": INPUT_SCHEMA,
        "mode": "reconciled_historical",
        "start_session": "2019-07-09",
        "end_session": "2024-05-28",
    }
    manifest_path = tmp_path / "manifest.json"
    _write_rows(manifest_path, manifest, [row])
    report = {
        "schema_version": HISTORICAL_DEV_SCHEMA_VERSION,
        "episodes_jsonl_sha256": manifest["data"]["sha256"],
    }
    report["report_sha256"] = json_sha256(report)
    raw_report = canonical_json_bytes(report)
    (tmp_path / "report.json").write_bytes(raw_report)
    manifest["reconciliation_report"] = {"path": "report.json", "sha256": bytes_sha256(raw_report)}
    manifest_path.write_bytes(canonical_json_bytes(manifest))
    panel, _, metadata = load_inputs(manifest_path)
    assert not metadata["synthetic"]
    assert panel["log_trailing_dollar_volume_20d"].isna().all()
    assert panel["training_target"].tolist() == [0.03]
    assert panel["net_return"].isna().all() and panel["options_covered"].tolist() == [False]
    with pytest.raises(ValueError, match="frozen study episode digest"):
        load_universe_inputs(manifest_path, None)


def test_cash_swap_unknown_fill_and_complete_basket_denominators() -> None:
    day = "2021-01-05"
    rows = []
    for arm in ("A", "B"):
        for rank, (ticker, state, net, slot) in enumerate(
            (
                ("FXAL", "filled", 0.2, 0.1),
                ("FXBR", "no_fill", None, 0.0),
                ("FXCH", "partial", None, None),
            ),
            start=1,
        ):
            rows.append(
                {
                    "arm": arm,
                    "fold": 1,
                    "entry_session_date": day,
                    "episode_id": ticker,
                    "issuer_id": ticker,
                    "ticker": ticker,
                    "score": float(-rank),
                    "rank": rank,
                    "selected": ticker in ({"FXAL", "FXBR"} if arm == "A" else {"FXCH"}),
                    "fill_state": state,
                    "net_return": net,
                    "slot_return": slot,
                }
            )
    report = build_swap_report(
        rows,
        scored_sessions=[(1, day), (1, "2021-01-06")],
        base_arm="A",
        comparison_arm="B",
    )
    changed, empty = report["sessions"]
    assert changed["base_portfolio_return"] == pytest.approx(0.02)
    assert changed["comparison_portfolio_return"] is None
    assert changed["base_empty_slots"] == 3 and changed["comparison_empty_slots"] == 4
    first, second = changed["swaps"]
    assert first["entered"]["ticker"] == "FXCH" and first["displaced"]["ticker"] == "FXAL"
    assert first["net_pnl_diff_dollars"] is None
    assert second["entered"] is None and second["displaced"]["ticker"] == "FXBR"
    assert second["net_pnl_diff_dollars"] == 0
    assert empty["comparison_portfolio_return"] == 0 and not empty["swaps"]
    assert report["observed_swap_pair_contribution"] == {"observed_count": 1, "mean": 0.0}
    assert report["unresolved_full_basket_count"] == 1
    with pytest.raises(ValueError, match="identical scored candidates"):
        build_swap_report(rows[:-1], scored_sessions=[(1, day)], base_arm="A", comparison_arm="B")


def test_archived_route_replays_raw_options_and_ignores_submitted_features(tmp_path: Path) -> None:
    case = next(c for c in build_codex_acceptance_cases() if c.name == "valid_prospective_local_receipt_control")
    event = case.event
    assert case.prior_bar is not None
    assert case.entry_bar is not None
    assert case.vix_observation is not None
    day = event.entry_session_date
    decision = resolve_overnight_window(day).decision_cutoff_utc
    bundle: dict[str, Any] = {
        "config": case.config.to_dict(),
        "events": [event.to_dict()],
        "bars": [case.prior_bar.to_dict(), case.entry_bar.to_dict()],
        "option_quotes_by_event": {event.event_id: [quote.to_dict() for quote in case.option_quotes]},
        "spot_observations_by_event": {event.event_id: [spot.to_dict() for spot in case.spot_observations]},
        "vix_observations": [case.vix_observation.to_dict()],
    }
    manifest: dict[str, Any] = {
        "schema_version": INPUT_SCHEMA,
        "mode": "archived_replay",
        "start_session": day,
        "end_session": day,
        "observed_until": decision,
    }
    assert case.entry_bar.open_price is not None
    assert case.prior_bar.close_price is not None
    gap = (case.entry_bar.open_price / case.prior_bar.close_price) - 1
    row = {
        **dict.fromkeys(ARM_A_FEATURES, 0.05),
        "episode_id": event.event_id,
        "ticker": event.ticker,
        "issuer_id": event.issuer_id,
        "entry_session_date": day,
        "decision_at": decision,
        "baseline_available_at": decision,
        "signed_gap": gap,
        "abs_signed_gap": abs(gap),
        "implied_move": 99,
        "gap_in_implied_moves": 99,
        "log_trailing_dollar_volume_20d": None,
        "realized_vol_20d": None,
        "prior_return_20d_vs_spy": None,
    }
    manifest_path = tmp_path / "manifest.json"
    bundle_path = tmp_path / "native.json"
    coverage_path = tmp_path / "coverage.json"

    def update_coverage(sessions: list[dict[str, Any]]) -> None:
        raw = canonical_json_bytes({"decision_sessions": sessions})
        coverage_path.write_bytes(raw)
        manifest["session_coverage"] = {"path": "coverage.json", "sha256": bytes_sha256(raw)}

    def update_bundle() -> None:
        raw = canonical_json_bytes(bundle)
        bundle_path.write_bytes(raw)
        manifest["native_feature_bundle"] = {"path": "native.json", "sha256": bytes_sha256(raw)}
        _write_rows(manifest_path, manifest, [row])

    update_bundle()
    with pytest.raises(ValueError, match="Missing required archived_replay manifest fields: session_coverage"):
        load_inputs(manifest_path)
    update_coverage([])
    update_bundle()
    with pytest.raises(ValueError, match="complete capture attestations"):
        load_inputs(manifest_path)
    update_coverage([{"entry_session_date": day, "state": "complete"}])
    update_bundle()
    panel, _, _ = load_inputs(manifest_path)
    assert panel["options_covered"].tolist() == [True]
    assert panel["implied_move"].tolist() == pytest.approx([0.06])
    assert panel["gap_in_implied_moves"].tolist() == pytest.approx([0.09 / 0.06])
    assert panel[["log_trailing_dollar_volume_20d", "realized_vol_20d", "prior_return_20d_vs_spy"]].isna().all().all()
    assert panel["net_return"].isna().all()
    bundle["option_quotes_by_event"].clear()
    update_bundle()
    panel, _, _ = load_inputs(manifest_path)
    assert panel["options_covered"].tolist() == [False]
    assert panel["implied_move"].isna().all()
    row["signed_gap"] = None
    update_bundle()
    with pytest.raises(ValueError, match="Expected a finite numeric value"):
        load_inputs(manifest_path)
