"""Load offline, hash-bound four-arm panels; replay native feature evidence when supplied."""

from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import (
    get_xnys_calendar,
    parse_utc_timestamp,
    resolve_overnight_window,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import (
    HISTORICAL_DEV_SCHEMA_VERSION,
    INITIAL_FIT_END,
    INITIAL_FIT_START,
)
from market_predictor.catalyst_model_lab.historical_comparison import ARM_A_FEATURES
from market_predictor.catalyst_model_lab.schemas import (
    CorporateAction,
    EarningsEvent,
    EventFeatureRow,
    FeatureConfig,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
    VixObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_feature_rows

INPUT_SCHEMA = "catalyst_model_lab.four_way_input.v1"
TARGET = "training_target"
HISTORICAL_TARGET = "future_excess_return_10d_vs_spy_20bps"
HOLDING_SESSIONS = 10
TOP_SLOTS = 5
WARMUP_FEATURES = frozenset({"log_trailing_dollar_volume_20d", "realized_vol_20d", "prior_return_20d_vs_spy"})


def _object(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ValueError("Expected a JSON object")
    return raw


def _bound_file(root: Path, ref: Any) -> tuple[bytes, str]:
    spec = _object(ref)
    if not isinstance(spec.get("path"), str) or not isinstance(spec.get("sha256"), str):
        raise ValueError("File references require a path and SHA-256 digest")
    raw = (root / spec["path"]).read_bytes()
    digest = bytes_sha256(raw)
    if digest != spec.get("sha256"):
        raise ValueError(f"Input SHA-256 mismatch for {spec['path']}")
    return raw, digest


def _timestamp(raw: Any) -> datetime:
    if not isinstance(raw, str) or (value := parse_utc_timestamp(raw)) is None:
        raise ValueError("Expected a timezone-aware ISO timestamp")
    return value


def _number(raw: Any) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
        raise ValueError("Expected a finite numeric value")
    return float(raw)


def _baseline_features(row: dict[str, Any]) -> tuple[dict[str, float | None], float]:
    features: dict[str, float | None] = {}
    for name in ARM_A_FEATURES:
        if name not in row:
            raise ValueError(f"Missing required baseline feature {name!r}")
        value = row[name]
        if value is None and name in WARMUP_FEATURES:
            features[name] = None
        else:
            features[name] = _number(value)
    gap = features["signed_gap"]
    abs_gap = features["abs_signed_gap"]
    assert gap is not None and abs_gap is not None
    if not math.isclose(abs_gap, abs(gap), abs_tol=1e-12):
        raise ValueError("Absolute signed gap does not agree with the baseline gap")
    return features, gap


def _identity(row: dict[str, Any]) -> tuple[str, str, str]:
    values = (row["episode_id"], row["issuer_id"], row["ticker"])
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Episode ID, issuer ID and ticker are required")
    if row["ticker"] != row["ticker"].strip().upper():
        raise ValueError("Ticker must be uppercase and trimmed")
    return values


def _feature_evidence(bundle: dict[str, Any]) -> dict[str, EventFeatureRow]:
    """Rebuild the quote/spot evidence using the native straddle validator and frozen clocks."""
    config = FeatureConfig(require_prospective_local_receipt=True)
    if "config" in bundle and FeatureConfig(**_object(bundle["config"])) != config:
        raise ValueError("Archived replay requires the frozen feature config and local receipt clocks")
    events = [EarningsEvent.from_dict(row) for row in bundle["events"]]
    bars = [UnderlyingBar.from_dict(row) for row in bundle.get("bars", [])]
    vix = [VixObservation.from_dict(row) for row in bundle.get("vix_observations", [])]
    bar_index = {(bar.ticker.upper(), bar.session_date): bar for bar in bars}
    vix_index = {row.session_date: row for row in vix}
    if len(bar_index) != len(bars) or len(vix_index) != len(vix):
        raise ValueError("Duplicate archived underlying bars or VIX observations")
    rows = build_feature_rows(
        events,
        bars_by_ticker_date=bar_index,
        option_quotes_by_event={
            event: [OptionQuoteSnapshot.from_dict(quote) for quote in quotes]
            for event, quotes in _object(bundle.get("option_quotes_by_event", {})).items()
        },
        spot_observations_by_event={
            event: [UnderlyingSpotObservation.from_dict(spot) for spot in spots]
            for event, spots in _object(bundle.get("spot_observations_by_event", {})).items()
        },
        corporate_actions=[CorporateAction.from_dict(row) for row in bundle.get("corporate_actions", [])],
        vix_by_date=vix_index,
        config=config,
    )
    index = {row.event_id: row for row in rows}
    if len(index) != len(events):
        raise ValueError("Duplicate or omitted native event identity")
    return index


def _checked_fill(row: dict[str, Any], decision: datetime, exit_close: datetime, cutoff: datetime, slot: float) -> dict[str, Any]:
    outcome = _object(row.get("outcome", {}))
    status = outcome.get("state", "unknown")
    if status not in {"filled", "no_fill", "partial", "pending", "unknown"}:
        raise ValueError("Unknown fill state")
    available = _timestamp(outcome["available_at"]) if "available_at" in outcome else None
    if available is not None and (available < decision or available > cutoff):
        raise ValueError("Outcome availability is outside the observation window")

    if status == "no_fill":
        if (
            available is None
            or available < decision + timedelta(minutes=5)
            or {"entry_at", "exit_at", "entry_ask", "exit_bid"} & outcome.keys()
        ):
            raise ValueError("No-fill needs recorded entry-window expiration and no fill prices")
        return {"fill_state": status, "entry_at": None, "exit_at": None, "net_return": None, "slot_return": 0.0}

    entry = _timestamp(outcome["entry_at"]) if "entry_at" in outcome else None
    exit_at = _timestamp(outcome["exit_at"]) if "exit_at" in outcome else None
    if entry is not None and not decision < entry <= decision + timedelta(minutes=5):
        raise ValueError("Entry must execute after the decision and by open + 10 minutes")
    if exit_at is not None and (entry is None or exit_at != exit_close or available is None or exit_at > available):
        raise ValueError("Exit must reference the scheduled ten-session close and be observed")
    if entry is not None and (available is None or entry > available):
        raise ValueError("Entry has no observed outcome clock")
    out: dict[str, Any] = {
        "fill_state": status,
        "entry_at": entry,
        "exit_at": exit_at,
        "net_return": None,
        "slot_return": None,
        "label_available_at": None,
        TARGET: None,
    }
    if status != "filled":
        return out
    if exit_at is None or entry is None:
        raise ValueError("Realized outcome requires an observed entry and scheduled exit")
    shares = _number(outcome["shares"])
    adjusted_shares = _number(outcome.get("exit_shares", shares))
    ask = _number(outcome["entry_ask"])
    bid = _number(outcome["exit_bid"])
    entry_size = _number(outcome["entry_displayed_shares"])
    exit_size = _number(outcome["exit_displayed_shares"])
    entry_fee = _number(outcome["entry_fee"])
    exit_fee = _number(outcome["exit_fee"])
    holding_cash = _number(outcome.get("holding_cash", 0.0))
    if not (0 < shares <= entry_size and 0 < adjusted_shares <= exit_size and min(ask, bid) > 0):
        raise ValueError("Filled quantities must fit positive executable ask and bid observations")
    if min(entry_fee, exit_fee, holding_cash) < 0:
        raise ValueError("Fees and holding cash must be nonnegative")
    if (adjusted_shares != shares or holding_cash) and not outcome.get("corporate_action_evidence"):
        raise ValueError("Adjusted shares or holding cash require reconciled corporate-action evidence")
    entry_cost = ask * shares + entry_fee
    if entry_cost > slot:
        raise ValueError("Filled position exceeds fixed slot capital")
    pnl = bid * adjusted_shares + holding_cash - exit_fee - entry_cost
    net = _number(pnl / entry_cost)
    out.update(net_return=net, slot_return=_number(pnl / slot), label_available_at=available, entry_cost=entry_cost)
    if "spy_return" in outcome:
        if _timestamp(outcome["spy_entry_at"]) != entry or _timestamp(outcome["spy_exit_at"]) != exit_at:
            raise ValueError("SPY return must use the same executable holding interval")
        spy_return = _number(outcome["spy_return"])
        out[TARGET] = _number(net - spy_return)
    return out


def _historical_row(row: dict[str, Any], decision: datetime, scheduled_exit: date, exit_close: datetime, grid_end: date) -> dict[str, Any]:
    ratio = row.get("vix_term_ratio")
    ratio = _number(ratio) if ratio is not None else None
    if ratio is not None and ratio <= 0:
        raise ValueError("Native historical VIX ratio must be positive")
    target = None
    available = None
    if row.get("outcome_matured_and_valued") is True:
        if row.get("exit_session_date") != scheduled_exit.isoformat() or scheduled_exit > grid_end:
            raise ValueError("Native historical label has an inconsistent scheduled exit")
        target = _number(row[HISTORICAL_TARGET])
        available = exit_close
    feature_values, gap = _baseline_features(row)
    return {
        **feature_values,
        "decision_at": decision,
        "options_covered": False,
        "vix_covered": ratio is not None,
        "implied_move": None,
        "gap_in_implied_moves": None,
        "signed_gap_x_vix_term_ratio": None if ratio is None else gap * ratio,
        "label_available_at": available,
        TARGET: target,
        "fill_state": "unknown",
        "entry_at": None,
        "exit_at": None,
        "net_return": None,
        "slot_return": None,
    }


def _extra_features(row: dict[str, Any], features: dict[str, EventFeatureRow], day: date, decision: datetime, gap: float) -> dict[str, Any]:
    event = features.get(row["episode_id"])
    if event is None or (event.issuer_id, event.ticker, event.entry_session_date) != (row["issuer_id"], row["ticker"], day.isoformat()):
        raise ValueError("Archived baseline has no matching native event identity")
    if not event.eligible_arm_a or _timestamp(event.decision_cutoff_utc) != decision:
        raise ValueError("Archived baseline event is not natively eligible at the decision cutoff")
    if event.signed_gap is None or not math.isclose(event.signed_gap, gap, rel_tol=1e-8, abs_tol=1e-12):
        raise ValueError("Archived baseline gap disagrees with native causal feature replay")
    return {
        "options_covered": event.eligible_arm_b,
        "vix_covered": event.eligible_arm_c,
        "implied_move": event.implied_move if event.eligible_arm_b else None,
        "gap_in_implied_moves": event.gap_in_implied_moves if event.eligible_arm_b else None,
        "signed_gap_x_vix_term_ratio": event.signed_gap_x_vix_term_ratio if event.eligible_arm_c else None,
        "native_event_provenance_sha256": event.input_provenance_sha256,
    }


def _fixture_features(row: dict[str, Any], day: date, decision: datetime, gap: float) -> dict[str, Any]:
    window = resolve_overnight_window(day)
    move = None
    if (quote := row.get("fixture_straddle")) is not None:
        at = _timestamp(quote["quote_at"])
        release = _timestamp(quote["release_at"])
        if not (
            window.option_window_start_utc <= at < window.prior_session_close_utc <= release < window.entry_session_open_utc
            and at <= _timestamp(quote["received_at"]) < release
        ):
            raise ValueError("Fixture straddle quote is outside its causal pre-release window")
        call, put, spot = (_number(quote[k]) for k in ("call_mid", "put_mid", "spot"))
        if min(call, put, spot) <= 0:
            raise ValueError("Fixture straddle prices must be positive")
        move = (call + put) / spot
    ratio = None
    if (vix := row.get("fixture_vix")) is not None:
        observed = _timestamp(vix["available_at"])
        if not window.prior_session_close_utc <= observed <= decision:
            raise ValueError("Fixture VIX observation is outside its prior-session availability window")
        front, back = (_number(vix[name]) for name in ("vix", "vix3m"))
        if min(front, back) <= 0:
            raise ValueError("Fixture VIX settlements must be positive")
        ratio = front / back
    return {
        "options_covered": move is not None,
        "vix_covered": ratio is not None,
        "implied_move": move,
        "gap_in_implied_moves": None if move is None else gap / move,
        "signed_gap_x_vix_term_ratio": None if ratio is None else gap * ratio,
    }


def load_inputs(manifest_path: Path) -> tuple[pd.DataFrame, tuple[date, ...], dict[str, Any]]:
    """Read a manifest, validate causal row data, and retain every exchange session in its grid."""
    manifest_bytes = manifest_path.read_bytes()
    manifest = _object(json.loads(manifest_bytes))
    if missing := {"mode", "schema_version", "start_session", "end_session", "data"} - manifest.keys():
        missing_names = ", ".join(sorted(missing))
        raise ValueError(f"Missing required manifest fields: {missing_names}")
    mode = manifest["mode"]
    if (
        manifest["schema_version"] != INPUT_SCHEMA
        or not isinstance(mode, str)
        or mode not in {"synthetic_fixture", "reconciled_historical", "archived_replay"}
    ):
        raise ValueError("Unknown four-way input schema or evidence mode")
    required_by_mode = {
        "reconciled_historical": {"reconciliation_report"},
        "archived_replay": {"observed_until", "native_feature_bundle", "session_coverage"},
        "synthetic_fixture": {"observed_until"},
    }
    if missing := required_by_mode[mode] - manifest.keys():
        missing_names = ", ".join(sorted(missing))
        raise ValueError(f"Missing required {mode} manifest fields: {missing_names}")
    raw, data_sha = _bound_file(manifest_path.parent, manifest["data"])
    start = date.fromisoformat(manifest["start_session"])
    end = date.fromisoformat(manifest["end_session"])
    if start > end:
        raise ValueError("Input session grid starts after it ends")
    cal = get_xnys_calendar()
    all_sessions = cal.sessions_in_range(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=28))
    session_index = {pd.Timestamp(s).date(): i for i, s in enumerate(all_sessions)}
    if start not in session_index or end not in session_index:
        raise ValueError("Session grid endpoints must be XNYS sessions")
    grid = tuple(day for day in session_index if day <= end)
    feature_evidence: dict[str, EventFeatureRow] = {}
    metadata: dict[str, Any] = {
        "mode": mode,
        "synthetic": mode == "synthetic_fixture",
        "development_only": True,
        "manifest_sha256": bytes_sha256(manifest_bytes),
        "data_sha256": data_sha,
        "execution_basis": {
            "synthetic_fixture": "synthetic_execution_fixture",
            "reconciled_historical": "unavailable_daily_bar_diagnostic_labels_only",
            "archived_replay": "supplied_offline_fill_records_with_clock_and_price_checks",
        }[mode],
    }
    if mode == "reconciled_historical":
        report_bytes, report_digest = _bound_file(manifest_path.parent, manifest["reconciliation_report"])
        report = _object(json.loads(report_bytes))
        content_hash = report.pop("report_sha256", None)
        if (
            report.get("schema_version") != HISTORICAL_DEV_SCHEMA_VERSION
            or content_hash != json_sha256(report)
            or report.get("episodes_jsonl_sha256") != data_sha
        ):
            raise ValueError("Native reconciliation report does not bind these episode bytes")
        if start != INITIAL_FIT_START or end != INITIAL_FIT_END:
            raise ValueError("Reconciled historical input must use the native 2019–2024 decision grid")
        metadata["reconciliation_report_sha256"] = report_digest
    elif mode == "archived_replay":
        bundle_bytes, bundle_digest = _bound_file(manifest_path.parent, manifest["native_feature_bundle"])
        coverage_bytes, coverage_digest = _bound_file(manifest_path.parent, manifest["session_coverage"])
        coverage = _object(json.loads(coverage_bytes))
        expected = [{"entry_session_date": day.isoformat(), "state": "complete"} for day in grid]
        if coverage.get("decision_sessions") != expected:
            raise ValueError("Archived replay requires supplied complete capture attestations for every XNYS session")
        metadata["session_coverage_sha256"] = coverage_digest
        metadata["session_coverage_basis"] = "supplied_capture_attestations"
        bundle = _object(json.loads(bundle_bytes))
        grid_strings = {day.isoformat() for day in grid}
        if any(event.get("entry_session_date") not in grid_strings for event in bundle["events"]):
            raise ValueError("Archived bundle contains events outside the attested XNYS decision grid")
        feature_evidence = _feature_evidence(bundle)
        metadata["native_feature_bundle_sha256"] = bundle_digest

    slot = _number(manifest.get("slot_capital", 10_000))
    if slot <= 0:
        raise ValueError("Fixed slot capital must be positive")
    metadata["slot_capital"] = slot
    metadata["training_target_basis"] = (
        "daily_open_to_close_excess_vs_spy_with_20bps_nominal_cost"
        if mode == "reconciled_historical"
        else "net_execution_return_minus_matched_interval_spy_return"
    )
    observed_until = _timestamp(manifest["observed_until"]) if mode != "reconciled_historical" else None
    if observed_until is not None and observed_until < resolve_overnight_window(end).decision_cutoff_utc:
        raise ValueError("Decision grid extends beyond observed exchange sessions")
    rows = []
    seen: set[str] = set()
    for line in raw.splitlines():
        row = _object(json.loads(line))
        identity = _identity(row)
        if identity[0] in seen:
            raise ValueError(f"Duplicate episode {identity[0]}")
        seen.add(identity[0])
        day = date.fromisoformat(row["entry_session_date"])
        if day not in session_index or day > end:
            raise ValueError(f"Episode {identity[0]} is outside the XNYS decision grid")
        if mode == "reconciled_historical" and row.get("decision_eligible") is not True:
            continue
        scheduled_exit = all_sessions[session_index[day] + HOLDING_SESSIONS]
        exit_close = pd.Timestamp(cal.session_close(scheduled_exit)).to_pydatetime()
        window = resolve_overnight_window(day)
        decision = window.decision_cutoff_utc
        if mode == "reconciled_historical":
            if _timestamp(row["decision_cutoff_utc"]) != decision:
                raise ValueError("Native historical decision time disagrees with the XNYS cutoff")
            panel_row = _historical_row(row, decision, pd.Timestamp(scheduled_exit).date(), exit_close, end)
        else:
            assert observed_until is not None
            if decision > observed_until or _timestamp(row["decision_at"]) != decision:
                raise ValueError("Panel requires an observed XNYS open + 5 minute decision")
            if not window.entry_session_open_utc <= _timestamp(row["baseline_available_at"]) <= decision:
                raise ValueError("Baseline inputs were not available at the decision cutoff")
            baseline, gap = _baseline_features(row)
            extras = (
                _fixture_features(row, day, decision, gap)
                if mode == "synthetic_fixture"
                else _extra_features(row, feature_evidence, day, decision, gap)
            )
            panel_row = {
                "decision_at": decision,
                "label_available_at": None,
                TARGET: None,
                **baseline,
                **extras,
                **_checked_fill(row, decision, exit_close, observed_until, slot),
            }
        rows.append(
            dict(zip(("episode_id", "issuer_id", "ticker"), identity, strict=True))
            | {
                "entry_session_date": day.isoformat(),
                **panel_row,
            }
        )
    if mode == "archived_replay":
        omitted = {event_id for event_id, item in feature_evidence.items() if item.eligible_arm_a} - seen
        if omitted:
            raise ValueError("Archived baseline omitted eligible native events")
    metadata["source_rows"] = len(seen)
    metadata["decision_eligible_rows"] = len(rows)
    columns = [
        "episode_id",
        "issuer_id",
        "ticker",
        "entry_session_date",
        "decision_at",
        "label_available_at",
        TARGET,
        *ARM_A_FEATURES,
        "options_covered",
        "vix_covered",
        "implied_move",
        "gap_in_implied_moves",
        "signed_gap_x_vix_term_ratio",
        "fill_state",
        "entry_at",
        "exit_at",
        "net_return",
        "slot_return",
    ]
    if mode == "archived_replay":
        columns.append("native_event_provenance_sha256")
    panel = pd.DataFrame(rows, columns=columns).sort_values(["entry_session_date", "episode_id"]).reset_index(drop=True)
    for col in ("options_covered", "vix_covered"):
        panel[col] = panel[col].astype(bool)
    for col in ("decision_at", "label_available_at", "entry_at", "exit_at"):
        panel[col] = pd.to_datetime(panel[col], utc=True)
    return panel, grid, metadata


def load_universe_inputs(
    input_path: Path, universe_path: Path | None,
) -> tuple[pd.DataFrame, tuple[date, ...], dict[str, Any], pd.DataFrame]:
    """Keep the historical candidate denominator independent from the archive being tested."""
    panel, grid, metadata = load_inputs(input_path)
    if metadata["mode"] == "archived_replay":
        if universe_path is None:
            raise ValueError("Archived replay requires --universe pointing to the reconciled historical manifest")
        universe, session_grid, reference = load_inputs(universe_path)
        if reference["mode"] != "reconciled_historical" or not set(grid).issubset(session_grid):
            raise ValueError("Archive must fall within the independently reconciled historical universe")
    else:
        if universe_path is not None:
            raise ValueError("--universe is only used with archived replay")
        universe, session_grid, reference = panel, grid, metadata
    # This digest identifies the frozen study input in the tracked historical reconciliation report.
    # A rehashed one-ticker extract may be internally consistent but cannot replace that denominator.
    if reference["mode"] == "reconciled_historical" and reference["data_sha256"] != (
        "f1a7756338f564456484d0252e4a84d3e906edc46512bc691a3d506ef1d09479"
    ):
        raise ValueError("Historical universe does not match the frozen study episode digest")
    metadata["universe_manifest_sha256"] = reference["manifest_sha256"]
    metadata["universe_source_sha256"] = reference["data_sha256"]
    metadata["universe_calendar_basis"] = "all decision sessions of the reference universe"
    return panel, session_grid, metadata, universe
