"""Tests for offline CLI reproducibility, bundle round-trip, and PLAN.md integrity."""

from __future__ import annotations

import json
import math
import sqlite3
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.catalyst_model_lab.archive_audit import (
    discover_and_load_option_quote_archives,
    run_offline_archive_audit,
)
from market_predictor.catalyst_model_lab.cli import main
from market_predictor.catalyst_model_lab.fixtures import build_codex_acceptance_cases
from market_predictor.catalyst_model_lab.hashing import file_sha256
from market_predictor.catalyst_model_lab.schemas import (
    EarningsEvent,
    OptionContractSpec,
    OptionQuoteSnapshot,
    UnderlyingBar,
    UnderlyingSpotObservation,
)
from market_predictor.catalyst_model_lab.straddle_features import build_event_feature_row

EXPECTED_PLAN_SHA256 = "f5f10564047690f464aaa87e6d2306c98f4a1de1d47ad2be8b38f7a62044b7d2"


def test_plan_md_unchanged() -> None:
    plan_path = Path(__file__).resolve().parents[2] / "docs" / "catalyst_model_lab" / "PLAN.md"
    assert plan_path.exists()
    assert file_sha256(plan_path) == EXPECTED_PLAN_SHA256


def test_cli_verify_fixtures_is_byte_deterministic(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out1 = tmp_path / "fx1.json"
    out2 = tmp_path / "fx2.json"

    rc1 = main(["verify-fixtures", "--output", str(out1)])
    j1 = json.loads(capsys.readouterr().out)
    rc2 = main(["verify-fixtures", "--output", str(out2)])
    j2 = json.loads(capsys.readouterr().out)

    assert rc1 == 0 and rc2 == 0
    assert j1["output_sha256"] == j2["output_sha256"]
    assert out1.read_bytes() == out2.read_bytes()


def test_cli_build_features_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cases = build_codex_acceptance_cases()[:2]
    # Make unique tickers for the two numeric acceptance cases
    ev1 = cases[0].event.to_dict()
    ev1["ticker"] = "POS1"
    ev2 = cases[1].event.to_dict()
    ev2["ticker"] = "NEG1"

    assert cases[0].prior_bar is not None and cases[0].entry_bar is not None
    assert cases[1].prior_bar is not None and cases[1].entry_bar is not None
    assert cases[0].vix_observation is not None
    pb1 = {**cases[0].prior_bar.to_dict(), "ticker": "POS1"}
    eb1 = {**cases[0].entry_bar.to_dict(), "ticker": "POS1"}
    pb2 = {**cases[1].prior_bar.to_dict(), "ticker": "NEG1"}
    eb2 = {**cases[1].entry_bar.to_dict(), "ticker": "NEG1"}

    q1 = [{**q.to_dict(), "contract": {**q.contract.to_dict(), "underlying_ticker": "POS1"}} for q in cases[0].option_quotes]
    q2 = [{**q.to_dict(), "contract": {**q.contract.to_dict(), "underlying_ticker": "NEG1"}} for q in cases[1].option_quotes]
    s1 = [{**s.to_dict(), "ticker": "POS1"} for s in cases[0].spot_observations]
    s2 = [{**s.to_dict(), "ticker": "NEG1"} for s in cases[1].spot_observations]

    bundle = {
        "events": [ev2, ev1],  # intentionally reversed
        "bars": [pb1, eb1, pb2, eb2],
        "option_quotes_by_event": {ev1["event_id"]: q1, ev2["event_id"]: q2},
        "spot_observations_by_event": {ev1["event_id"]: s1, ev2["event_id"]: s2},
        "vix_observations": [cases[0].vix_observation.to_dict()],
    }
    in_file = tmp_path / "bundle.json"
    in_file.write_text(json.dumps(bundle, indent=2), encoding="utf-8")

    out1 = tmp_path / "rows1.jsonl"
    out2 = tmp_path / "rows2.jsonl"

    assert main(["build-features", "--input", str(in_file), "--output", str(out1)]) == 0
    res1 = json.loads(capsys.readouterr().out)
    assert main(["build-features", "--input", str(in_file), "--output", str(out2)]) == 0
    res2 = json.loads(capsys.readouterr().out)

    assert res1["row_count"] == 2
    assert res1["output_sha256"] == res2["output_sha256"]
    assert out1.read_bytes() == out2.read_bytes()
    parsed = [json.loads(line) for line in out1.read_text(encoding="utf-8").splitlines()]
    by_id = {r["event_id"]: r for r in parsed}
    assert math.isclose(by_id["fx_pos_1p50"]["gap_in_implied_moves"], 1.5, abs_tol=1e-12)
    assert math.isclose(by_id["fx_neg_0p50"]["gap_in_implied_moves"], -0.5, abs_tol=1e-12)


def test_scoped_option_quote_discovery_absent_derived_only_and_valid_raw(tmp_path: Path) -> None:
    """Codex finding (5): drive raw option quote coverage dynamically across absent, derived-only, and valid raw inputs."""
    # 1. Absent in surveyed root
    absent_root = tmp_path / "absent"
    absent_root.mkdir()
    q_map, s_map, prov, assess = discover_and_load_option_quote_archives([absent_root])
    assert assess["raw_two_sided_option_quote_archives_found"] == 0
    assert assess["quote_cohort_status"] == "BLOCKED_ABSENT_IN_SURVEYED_ROOTS"
    assert "Surveyed-only scope" in assess["scope_disclaimer"]
    assert len(q_map) == 0 and len(s_map) == 0

    # 2. Derived-only summary in surveyed root (e.g. option_chain.parquet without raw bid/ask)
    derived_root = tmp_path / "derived_only"
    dec_dir = derived_root / "decisions" / "2026-10-14"
    dec_dir.mkdir(parents=True)
    pd.DataFrame(
        [
            {
                "session_date": "2026-10-14",
                "ticker": "ACME",
                "option_observation_kind": "daily_vwap_proxy_only",
                "atm_straddle_pct": 0.06,
                "vwap_proxy_atm_straddle_pct": 0.06,
            }
        ]
    ).to_parquet(dec_dir / "option_chain.parquet", index=False)

    q_map_d, s_map_d, prov_d, assess_d = discover_and_load_option_quote_archives([derived_root])
    assert assess_d["raw_two_sided_option_quote_archives_found"] == 0
    assert assess_d["quote_cohort_status"] == "BLOCKED_DERIVED_ONLY_IN_SURVEYED_ROOTS"
    assert len(assess_d["non_qualifying_derived_archives"]) == 1
    assert "bid" in assess_d["non_qualifying_derived_archives"][0]["missing_required_raw_quote_columns"]
    assert len(q_map_d) == 0

    # 3. Valid raw two-sided option quote archive + synchronized spot archive -> loaded and produces eligible_arm_b=True!
    raw_root = tmp_path / "valid_raw"
    raw_root.mkdir()
    pd.DataFrame(
        [
            {
                "contract_symbol": "ACME261023C00100000",
                "underlying_ticker": "ACME",
                "underlying_issuer_id": "cik:0000000001",
                "expiration_date": "2026-10-23",
                "option_type": "call",
                "strike": 100.0,
                "multiplier": 100,
                "is_standard": True,
                "is_adjusted": False,
                "share_unit_basis": "raw_as_traded",
                "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
                "bid": 2.90,
                "ask": 3.10,
                "bid_size": 20,
                "ask_size": 20,
                "source_type": "raw_two_sided_quote",
                "clock_semantics": "historical_exchange_time_diagnostic",
                "quote_id": "raw_c1",
            },
            {
                "contract_symbol": "ACME261023P00100000",
                "underlying_ticker": "ACME",
                "underlying_issuer_id": "cik:0000000001",
                "expiration_date": "2026-10-23",
                "option_type": "put",
                "strike": 100.0,
                "multiplier": 100,
                "is_standard": True,
                "is_adjusted": False,
                "share_unit_basis": "raw_as_traded",
                "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
                "bid": 2.90,
                "ask": 3.10,
                "bid_size": 20,
                "ask_size": 20,
                "source_type": "raw_two_sided_quote",
                "clock_semantics": "historical_exchange_time_diagnostic",
                "quote_id": "raw_p1",
            },
        ]
    ).to_parquet(raw_root / "raw_option_quotes_20261014.parquet", index=False)

    pd.DataFrame(
        [
            {
                "ticker": "ACME",
                "issuer_id": "cik:0000000001",
                "spot_timestamp_utc": "2026-10-14T19:59:40+00:00",
                "spot_price": 100.0,
                "price_basis": "raw_as_traded",
                "source_type": "sip_spot_quote",
                "clock_semantics": "historical_exchange_time_diagnostic",
            }
        ]
    ).to_parquet(raw_root / "synchronized_spot_20261014.parquet", index=False)

    q_map_r, s_map_r, prov_r, assess_r = discover_and_load_option_quote_archives([raw_root])
    assert assess_r["raw_two_sided_option_quote_archives_found"] == 1
    assert assess_r["synchronized_spot_archives_found"] == 1
    assert assess_r["quote_cohort_status"] == "QUALIFIED_RAW_QUOTES_AVAILABLE_IN_SURVEYED_ROOTS"

    ev = EarningsEvent(
        event_id="dyn_raw_1",
        issuer_id="cik:0000000001",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=datetime(2026, 10, 14, 20, 5, tzinfo=UTC),
        issuer_confirmation_utc=datetime(2026, 10, 14, 20, 6, tzinfo=UTC),
        catalyst_source="synthetic_wire",
    )
    row = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.5, 100.0, issuer_id="cik:0000000001"),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0, issuer_id="cik:0000000001"),
        option_quotes=q_map_r[("ACME", date(2026, 10, 14))],
        spot_observations=s_map_r[("ACME", date(2026, 10, 14))],
    )
    assert row.options_status == "valid"
    assert row.eligible_arm_b is True
    assert row.implied_move is not None
    assert row.gap_in_implied_moves is not None
    assert math.isclose(row.implied_move, 0.06, abs_tol=1e-12)
    assert math.isclose(row.gap_in_implied_moves, 1.50, abs_tol=1e-12)


def test_run_offline_archive_audit_end_to_end_with_raw_quotes_and_membership_checks(tmp_path: Path) -> None:
    """Prove run_offline_archive_audit drives real row builders from discovered raw quotes and verified spans."""
    mp_root = tmp_path / "mp"
    tf_root = tmp_path / "tf"
    mp_data = mp_root / "data"
    tf_data = tf_root / "data"
    (mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2").mkdir(parents=True)
    (mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1").mkdir(parents=True)
    (mp_data / "research/research_lane/cboe_vol_indices").mkdir(parents=True)
    (mp_data / "raw/option_quotes").mkdir(parents=True)
    (tf_data / "research").mkdir(parents=True)

    # Verified CIK identity & S&P 500 membership covering 2026-06-16 (within snapshot end 2026-07-08)
    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "sec_cik": "0000000001",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            },
            {
                "security_id": "cik:0000000002:ticker:OLDX",
                "ticker": "OLDX",
                "sec_cik": "0000000002",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.Timestamp("2025-01-01T00:00:00Z"),
            },
        ]
    ).to_parquet(
        mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            },
            {
                "security_id": "cik:0000000002:ticker:OLDX",
                "ticker": "OLDX",
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.Timestamp("2025-01-01T00:00:00Z"),
            },
        ]
    ).to_parquet(
        mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet",
        index=False,
    )

    # SIP bars for 2026-06-16 (prior) and 2026-06-17 (entry)
    pd.DataFrame(
        [
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-16T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-16T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-16T20:05:00Z"),
                "open": 99.0,
                "close": 100.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-17T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-17T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-17T20:05:00Z"),
                "open": 109.0,
                "close": 110.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
        ]
    ).to_parquet(
        mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet",
        index=False,
    )

    # Prior-session CBOE VIX/VIX3M
    pd.DataFrame([{"session_date": "2026-06-16", "vix": 18.0, "vix3m": 20.0}]).to_parquet(
        mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet",
        index=False,
    )

    # Raw two-sided option quotes + synchronized spot on 2026-06-16 within 60s of 20:00Z close
    pd.DataFrame(
        [
            {
                "contract_symbol": "ACME260626C00100000",
                "underlying_ticker": "ACME",
                "underlying_issuer_id": "cik:0000000001",
                "expiration_date": "2026-06-26",
                "option_type": "call",
                "strike": 100.0,
                "multiplier": 100,
                "is_standard": True,
                "is_adjusted": False,
                "share_unit_basis": "raw_as_traded",
                "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
                "local_receipt_utc": "2026-06-16T19:59:31+00:00",
                "bid": 2.90,
                "ask": 3.10,
                "bid_size": 15,
                "ask_size": 15,
                "source_type": "raw_two_sided_quote",
                "clock_semantics": "prospective_local_receipt",
                "quote_id": "e2e_c",
            },
            {
                "contract_symbol": "ACME260626P00100000",
                "underlying_ticker": "ACME",
                "underlying_issuer_id": "cik:0000000001",
                "expiration_date": "2026-06-26",
                "option_type": "put",
                "strike": 100.0,
                "multiplier": 100,
                "is_standard": True,
                "is_adjusted": False,
                "share_unit_basis": "raw_as_traded",
                "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
                "local_receipt_utc": "2026-06-16T19:59:31+00:00",
                "bid": 2.90,
                "ask": 3.10,
                "bid_size": 15,
                "ask_size": 15,
                "source_type": "raw_two_sided_quote",
                "clock_semantics": "prospective_local_receipt",
                "quote_id": "e2e_p",
            },
        ]
    ).to_parquet(mp_data / "raw/option_quotes/raw_option_quotes.parquet", index=False)

    pd.DataFrame(
        [
            {
                "ticker": "ACME",
                "issuer_id": "cik:0000000001",
                "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
                "local_receipt_utc": "2026-06-16T19:59:41+00:00",
                "spot_price": 100.0,
                "price_basis": "raw_as_traded",
                "source_type": "sip_spot_quote",
                "clock_semantics": "prospective_local_receipt",
            }
        ]
    ).to_parquet(mp_data / "raw/option_quotes/spot_quotes.parquet", index=False)

    # TradingFlow SQLite with 3 events: ACME (verified, prospectively captured & reconciled -> Arm D!),
    # OLDX (expired membership span -> excluded), and MISSX (missing membership -> excluded)
    db_path = tf_data / "tradingflow.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE EarningsCalendarEvents (
            Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT,
            MarketCapMillions REAL, Provider TEXT, SourceArtifactSha256 TEXT,
            ProviderReceivedAtUtc TEXT, ResultFirstSeenAtUtc TEXT, FirstSeenAtUtc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE EarningsAnalysisSnapshots (
            Id TEXT, EarningsEventId TEXT, ResultNewsPublishedAtUtc TEXT, AnalyzedAtUtc TEXT,
            NewsProvider TEXT, ResultDataSource TEXT, NewsHeadline TEXT, NewsUrl TEXT
        )
        """
    )
    conn.executemany(
        "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "e_acme",
                "ACME",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "sha1",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
            (
                "e_oldx",
                "OLDX",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "sha2",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
            (
                "e_miss",
                "MISSX",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "sha3",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO EarningsAnalysisSnapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "s1",
                "e_acme",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "ACME Q2 8-K",
                "https://sec.gov/1",
            ),
            (
                "s2",
                "e_oldx",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "OLDX Q2 8-K",
                "https://sec.gov/2",
            ),
            (
                "s3",
                "e_miss",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "MISSX Q2 8-K",
                "https://sec.gov/3",
            ),
        ],
    )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "audit_out"
    report = run_offline_archive_audit(mp_root=mp_root, tf_root=tf_root, output_dir=out_dir)

    assert report["quote_cohort_assessment"]["raw_two_sided_option_quote_archives_found"] == 1
    assert report["quote_cohort_assessment"]["quote_cohort_status"] == "QUALIFIED_RAW_QUOTES_AVAILABLE_IN_SURVEYED_ROOTS"
    ix = report["cohorts"]["tradingflow_finviz_calendar_20260616_20261116"]["intersections"]
    assert ix["total_events"] == 3
    assert ix["eligible_arm_a_baseline"] == 1
    assert ix["eligible_arm_b_options_common"] == 1
    assert ix["eligible_arm_c_vix_common"] == 1
    assert ix["eligible_arm_d_four_arm_intersection"] == 1
    ev_counts = report["cohorts"]["tradingflow_finviz_calendar_20260616_20261116"]["status_counts"]["event_status"]
    assert ev_counts == {"eligible_window": 1, "expired_membership_span": 1, "unverified_membership": 1}


def test_external_deserialization_fails_closed_on_missing_verification_and_bad_booleans() -> None:
    """Codex residual (4): external serialized inputs must never default omitted verification fields to verified."""
    minimal_ev = EarningsEvent.from_dict(
        {
            "event_id": "ext_min",
            "issuer_id": "cik:0000000001",
            "ticker": "ACME",
            "entry_session_date": "2026-10-15",
            "first_public_release_utc": "2026-10-14T20:05:00+00:00",
            "issuer_confirmation_utc": "2026-10-14T20:06:00+00:00",
            "catalyst_source": "external_json",
        }
    )
    assert minimal_ev.is_xnys_member is False
    assert minimal_ev.is_confirmed_release is False
    assert minimal_ev.issuer_id_status == "missing_identity_mapping"
    assert minimal_ev.membership_status == "unverified_membership"
    assert minimal_ev.release_confirmation_basis == "calendar_only_unconfirmed"

    row = build_event_feature_row(
        minimal_ev,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.0, 100.0, issuer_id="cik:0000000001"),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0, issuer_id="cik:0000000001"),
    )
    assert row.event_status == "unverified_membership"
    assert row.eligible_arm_a is False

    # String "false" for boolean must raise ValueError instead of bool("false") -> True
    with pytest.raises(ValueError):
        OptionContractSpec.from_dict(
            {
                "contract_symbol": "ACME261023C00100000",
                "underlying_ticker": "ACME",
                "expiration_date": "2026-10-23",
                "option_type": "call",
                "strike": 100.0,
                "multiplier": 100,
                "is_standard": True,
                "is_adjusted": "false",
                "share_unit_basis": "raw_as_traded",
            }
        )
    # Missing required raw metadata must fail loudly
    with pytest.raises(KeyError):
        OptionContractSpec.from_dict(
            {
                "contract_symbol": "ACME261023C00100000",
                "underlying_ticker": "ACME",
                "expiration_date": "2026-10-23",
                "option_type": "call",
                "strike": 100.0,
            }
        )


def test_tradingflow_adapter_utc_cutoff_two_snapshots_and_third_party_news_proxy(tmp_path: Path) -> None:
    """Codex residual (4): UTC calendar cutoff, coherent two-snapshot handling, and third-party news proxy separation."""
    mp_root = tmp_path / "mp"
    tf_root = tmp_path / "tf"
    mp_data = mp_root / "data"
    tf_data = tf_root / "data"
    (mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2").mkdir(parents=True)
    (mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1").mkdir(parents=True)
    (mp_data / "research/research_lane/cboe_vol_indices").mkdir(parents=True)
    (tf_data / "research").mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "sec_cik": "0000000001",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
        ]
    ).to_parquet(
        mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
        ]
    ).to_parquet(
        mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-16T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-16T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-16T20:05:00Z"),
                "open": 99.0,
                "close": 100.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-17T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-17T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-17T20:05:00Z"),
                "open": 109.0,
                "close": 110.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
        ]
    ).to_parquet(
        mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet",
        index=False,
    )
    pd.DataFrame([{"session_date": "2026-06-16", "vix": 18.0, "vix3m": 20.0}]).to_parquet(
        mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet",
        index=False,
    )

    db_path = tf_data / "tradingflow.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE EarningsCalendarEvents (
            Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT,
            MarketCapMillions REAL, Provider TEXT, SourceArtifactSha256 TEXT,
            ProviderReceivedAtUtc TEXT, ResultFirstSeenAtUtc TEXT, FirstSeenAtUtc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE EarningsAnalysisSnapshots (
            Id TEXT, EarningsEventId TEXT, ResultNewsPublishedAtUtc TEXT, AnalyzedAtUtc TEXT,
            NewsProvider TEXT, ResultDataSource TEXT, NewsHeadline TEXT, NewsUrl TEXT
        )
        """
    )
    # 2026-06-17 decision cutoff is 2026-06-17T13:35:00Z (09:35 EDT).
    conn.executemany(
        "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            # 1. Same-date FirstSeenAtUtc BEFORE UTC cutoff (12:00Z <= 13:35Z) + independent issuer snapshot -> ELIGIBLE
            (
                "e_before_cutoff",
                "ACME",
                "2026-06-17",
                "2026-06-17 11:30:00+00:00",
                "BeforeMarketOpen",
                50000.0,
                "finviz",
                "s1",
                "2026-06-17 12:00:00+00:00",
                "2026-06-17 11:31:00+00:00",
                "2026-06-17 12:00:00+00:00",
            ),
            # 2. Same-date FirstSeenAtUtc AFTER UTC cutoff (14:00Z > 13:35Z) -> MUST BE REJECTED (delayed_receipt_after_cutoff)
            (
                "e_after_cutoff",
                "ACME",
                "2026-06-17",
                "2026-06-17 11:30:00+00:00",
                "BeforeMarketOpen",
                50000.0,
                "finviz",
                "s2",
                "2026-06-17 14:00:00+00:00",
                "2026-06-17 11:31:00+00:00",
                "2026-06-17 14:00:00+00:00",
            ),
            # 3. Two snapshots: Snap1 NULL news at 20:01Z, Snap2 news at 20:05Z analyzed AFTER cutoff 14:00Z -> MUST NOT MIX!
            (
                "e_two_snaps_mix",
                "ACME",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "s3",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:01:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
            # 4. Third-party Alpaca/Finviz news without independent primary issuer evidence -> news_proxy_only!
            (
                "e_third_party",
                "ACME",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "s4",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
            # 5. Two snapshots: Snap1 valid independent at 20:06Z, Snap2 late at 14:00Z -> earlier valid confirmation survives!
            (
                "e_two_snaps_ok",
                "ACME",
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                "s5",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
        ],
    )
    conn.executemany(
        "INSERT INTO EarningsAnalysisSnapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "sn_1",
                "e_before_cutoff",
                "2026-06-17 11:30:00+00:00",
                "2026-06-17 11:31:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "8-K Item 2.02",
                "https://sec.gov/a",
            ),
            (
                "sn_2",
                "e_after_cutoff",
                "2026-06-17 11:30:00+00:00",
                "2026-06-17 11:31:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "8-K Item 2.02",
                "https://sec.gov/b",
            ),
            # Two snapshots on e_two_snaps_mix: early NULL-news snapshot + post-cutoff news snapshot
            ("sn_3a", "e_two_snaps_mix", None, "2026-06-16 20:01:00+00:00", None, None, "", ""),
            (
                "sn_3b",
                "e_two_snaps_mix",
                "2026-06-16 20:05:00+00:00",
                "2026-06-17 14:00:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                "Late analyzed 8-K",
                "https://sec.gov/c",
            ),
            # Third-party news only (real tradingflow.db source values)
            (
                "sn_4",
                "e_third_party",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "alpaca",
                "alpaca structured headline",
                "ACME Q2 EPS Beat",
                "https://www.benzinga.com/x",
            ),
            # Earlier valid independent snapshot + later late snapshot
            (
                "sn_5a",
                "e_two_snaps_ok",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "issuer_ir",
                "issuer_press_release",
                "Official PR",
                "https://ir.acme.com/q2",
            ),
            (
                "sn_5b",
                "e_two_snaps_ok",
                "2026-06-16 20:05:00+00:00",
                "2026-06-17 14:00:00+00:00",
                "issuer_ir",
                "issuer_press_release",
                "Official PR re-analyzed",
                "https://ir.acme.com/q2",
            ),
        ],
    )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "tf_audit"
    report = run_offline_archive_audit(mp_root=mp_root, tf_root=tf_root, output_dir=out_dir)

    rows = [json.loads(line) for line in (out_dir / "event_feature_rows.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["event_id"]: r for r in rows}

    assert by_id["tf:e_before_cutoff"]["event_status"] == "eligible_window"
    assert by_id["tf:e_before_cutoff"]["eligible_arm_a"] is True

    assert by_id["tf:e_after_cutoff"]["event_status"] == "delayed_receipt_after_cutoff"
    assert by_id["tf:e_after_cutoff"]["eligible_arm_a"] is False

    assert by_id["tf:e_two_snaps_mix"]["event_status"] == "delayed_receipt_after_cutoff"
    assert by_id["tf:e_two_snaps_mix"]["eligible_arm_a"] is False

    assert by_id["tf:e_third_party"]["release_confirmation_basis"] == "news_proxy_only"
    assert by_id["tf:e_third_party"]["event_status"] == "unverified_news_proxy_only"
    assert by_id["tf:e_third_party"]["diagnostic_overnight_window"] is True
    assert by_id["tf:e_third_party"]["eligible_arm_a"] is False

    assert by_id["tf:e_two_snaps_ok"]["event_status"] == "eligible_window"
    assert by_id["tf:e_two_snaps_ok"]["confirmation_available_utc"] == "2026-06-16T20:06:00+00:00"
    assert by_id["tf:e_two_snaps_ok"]["eligible_arm_a"] is True

    tf_meta = report["cohort_metadata"]["tradingflow_finviz_calendar_20260616_20261116"]
    assert tf_meta["events_with_earlier_null_news_snapshot_than_first_news_snapshot"] == 1
    assert tf_meta["reconciled_with_independent_issuer_source_total"] == 4
    assert tf_meta["reconciled_third_party_news_proxy_only_total"] == 1


def test_scanner_neutral_partitions_absent_metadata_wrong_source_malformed_and_empty(tmp_path: Path) -> None:
    """Codex residual (5): neutral filenames, full raw metadata, strict booleans, wrong source, malformed/empty & unreadable files."""
    # 1. Neutral partition filenames (part-000.jsonl & part-001.jsonl) inside surveyed root -> discovered & eligible_arm_b=True!
    neutral_root = tmp_path / "neutral_partitions"
    part_dir = neutral_root / "2026-10-14"
    part_dir.mkdir(parents=True)
    valid_quotes_jsonl = [
        {
            "contract_symbol": "ACME261023C00100000",
            "underlying_ticker": "ACME",
            "underlying_issuer_id": "cik:0000000001",
            "expiration_date": "2026-10-23",
            "option_type": "call",
            "strike": 100.0,
            "multiplier": 100,
            "is_standard": True,
            "is_adjusted": False,
            "share_unit_basis": "raw_as_traded",
            "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
            "bid": 2.90,
            "ask": 3.10,
            "bid_size": 20,
            "ask_size": 20,
            "source_type": "raw_two_sided_quote",
            "clock_semantics": "historical_exchange_time_diagnostic",
            "quote_id": "neutral_c",
        },
        {
            "contract_symbol": "ACME261023P00100000",
            "underlying_ticker": "ACME",
            "underlying_issuer_id": "cik:0000000001",
            "expiration_date": "2026-10-23",
            "option_type": "put",
            "strike": 100.0,
            "multiplier": 100,
            "is_standard": True,
            "is_adjusted": False,
            "share_unit_basis": "raw_as_traded",
            "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
            "bid": 2.90,
            "ask": 3.10,
            "bid_size": 20,
            "ask_size": 20,
            "source_type": "raw_two_sided_quote",
            "clock_semantics": "historical_exchange_time_diagnostic",
            "quote_id": "neutral_p",
        },
    ]
    (part_dir / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in valid_quotes_jsonl) + "\n", encoding="utf-8")
    (part_dir / "part-001.jsonl").write_text(
        json.dumps(
            {
                "ticker": "ACME",
                "issuer_id": "cik:0000000001",
                "spot_timestamp_utc": "2026-10-14T19:59:40+00:00",
                "spot_price": 100.0,
                "price_basis": "raw_as_traded",
                "source_type": "sip_spot_quote",
                "clock_semantics": "historical_exchange_time_diagnostic",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    q_n, s_n, _, assess_n = discover_and_load_option_quote_archives([neutral_root])
    assert assess_n["raw_two_sided_option_quote_archives_found"] == 1
    assert assess_n["synchronized_spot_archives_found"] == 1
    assert assess_n["survey_completeness"] == "complete_within_surveyed_roots"
    assert assess_n["quote_cohort_status"] == "QUALIFIED_RAW_QUOTES_AVAILABLE_IN_SURVEYED_ROOTS"

    ev = EarningsEvent(
        event_id="neutral_ev",
        issuer_id="cik:0000000001",
        ticker="ACME",
        entry_session_date=date(2026, 10, 15),
        first_public_release_utc=datetime(2026, 10, 14, 20, 5, tzinfo=UTC),
        issuer_confirmation_utc=datetime(2026, 10, 14, 20, 6, tzinfo=UTC),
        catalyst_source="synthetic_wire",
    )
    row_n = build_event_feature_row(
        ev,
        prior_bar=UnderlyingBar("ACME", date(2026, 10, 14), 99.5, 100.0, issuer_id="cik:0000000001"),
        entry_bar=UnderlyingBar("ACME", date(2026, 10, 15), 109.0, 110.0, issuer_id="cik:0000000001"),
        option_quotes=q_n[("ACME", date(2026, 10, 14))],
        spot_observations=s_n[("ACME", date(2026, 10, 14))],
    )
    assert row_n.options_status == "valid"
    assert row_n.eligible_arm_b is True

    # 2. Absent raw metadata (omitting multiplier, is_standard, is_adjusted, share_unit_basis) -> NOT qualified!
    missing_meta_root = tmp_path / "missing_meta"
    missing_meta_root.mkdir()
    minimal_row = {
        k: v for k, v in valid_quotes_jsonl[0].items() if k not in ("multiplier", "is_standard", "is_adjusted", "share_unit_basis")
    }
    (missing_meta_root / "part-000.jsonl").write_text(json.dumps(minimal_row) + "\n", encoding="utf-8")
    q_m, _, _, assess_m = discover_and_load_option_quote_archives([missing_meta_root])
    assert assess_m["raw_two_sided_option_quote_archives_found"] == 0
    assert len(q_m) == 0
    assert len(assess_m["unsupported_archives"]) == 1
    assert set(assess_m["unsupported_archives"][0]["missing_required_raw_quote_columns"]) == {
        "is_adjusted",
        "is_standard",
        "multiplier",
        "share_unit_basis",
    }

    # 3. Bad boolean string ("false" instead of False) -> rejected, NOT qualified!
    bad_bool_root = tmp_path / "bad_bool"
    bad_bool_root.mkdir()
    bad_bool_row = {**valid_quotes_jsonl[0], "is_adjusted": "false"}
    (bad_bool_root / "part-000.jsonl").write_text(json.dumps(bad_bool_row) + "\n", encoding="utf-8")
    q_b, _, _, assess_b = discover_and_load_option_quote_archives([bad_bool_root])
    assert assess_b["raw_two_sided_option_quote_archives_found"] == 0
    assert len(q_b) == 0
    assert len(assess_b["malformed_or_empty_archives"]) == 1
    assert assess_b["malformed_or_empty_archives"][0]["reason"] == "all_rows_failed_strict_validation"

    # 4. Wrong source_type ("daily_option_vwap") with full 15 columns -> qualifying_raw_rows=0, NOT counted!
    wrong_src_root = tmp_path / "wrong_source"
    wrong_src_root.mkdir()
    wrong_src_rows = [{**r, "source_type": "daily_option_vwap"} for r in valid_quotes_jsonl]
    (wrong_src_root / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in wrong_src_rows) + "\n", encoding="utf-8")
    q_w, _, _, assess_w = discover_and_load_option_quote_archives([wrong_src_root])
    assert assess_w["raw_two_sided_option_quote_archives_found"] == 0
    assert len(q_w) == 0
    assert len(assess_w["unqualified_schema_archives"]) == 1
    assert assess_w["unqualified_schema_archives"][0]["qualifying_raw_rows"] == 0
    assert assess_w["unqualified_schema_archives"][0]["non_raw_source_rows"] == 2

    # 5. Empty archives (0-row parquet + 0-byte jsonl) -> NOT counted, recorded in malformed_or_empty_archives!
    empty_root = tmp_path / "empty_archives"
    empty_root.mkdir()
    pd.DataFrame(valid_quotes_jsonl).iloc[0:0].to_parquet(empty_root / "empty_quotes.parquet", index=False)
    (empty_root / "empty.jsonl").write_text("", encoding="utf-8")
    _, _, _, assess_e = discover_and_load_option_quote_archives([empty_root])
    assert assess_e["raw_two_sided_option_quote_archives_found"] == 0
    assert len(assess_e["malformed_or_empty_archives"]) == 2
    assert assess_e["survey_completeness"] == "complete_within_surveyed_roots"

    # 6. Corrupt/unreadable .jsonl and .parquet files -> explicit unreadable_files & incomplete status!
    corrupt_root = tmp_path / "corrupt_files"
    corrupt_root.mkdir()
    (corrupt_root / "broken.jsonl").write_text("{not valid json\n", encoding="utf-8")
    (corrupt_root / "broken.parquet").write_bytes(b"NOT_A_PARQUET_FILE")
    _, _, _, assess_c = discover_and_load_option_quote_archives([corrupt_root])
    assert assess_c["raw_two_sided_option_quote_archives_found"] == 0
    assert len(assess_c["unreadable_files"]) == 2
    assert assess_c["survey_completeness"] == "incomplete_unreadable_files_present"
    assert assess_c["quote_cohort_status"] == "INCOMPLETE_SURVEY_UNREADABLE_FILES_PRESENT"


def test_external_release_confirmation_basis_requires_explicit_independent_value(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Codex event 92 item 1 (P1): omitted, null, or unknown/typo release_confirmation_basis must fail closed."""
    pos_case = build_codex_acceptance_cases()[0]
    assert pos_case.prior_bar is not None and pos_case.entry_bar is not None and pos_case.vix_observation is not None
    base_ev_dict = pos_case.event.to_dict()

    # 1. Omitted -> unconfirmed_release
    ev_omitted_dict = {k: v for k, v in base_ev_dict.items() if k != "release_confirmation_basis"}
    row_omitted = build_event_feature_row(
        EarningsEvent.from_dict(ev_omitted_dict),
        prior_bar=pos_case.prior_bar,
        entry_bar=pos_case.entry_bar,
        option_quotes=pos_case.option_quotes,
        spot_observations=pos_case.spot_observations,
        vix_observation=pos_case.vix_observation,
    )
    assert row_omitted.event_status == "unconfirmed_release"
    assert row_omitted.eligible_arm_a is False
    assert row_omitted.eligible_arm_b is False

    # 2. Explicit null -> unconfirmed_release
    ev_null_dict = {**base_ev_dict, "release_confirmation_basis": None}
    row_null = build_event_feature_row(
        EarningsEvent.from_dict(ev_null_dict),
        prior_bar=pos_case.prior_bar,
        entry_bar=pos_case.entry_bar,
        option_quotes=pos_case.option_quotes,
        spot_observations=pos_case.spot_observations,
        vix_observation=pos_case.vix_observation,
    )
    assert row_null.event_status == "unconfirmed_release"
    assert row_null.eligible_arm_a is False
    assert row_null.eligible_arm_b is False

    # 3. Unknown / typo strings -> unverified_release_confirmation_basis
    for bad_val in ("unknown", "independent_issuer_conf", ""):
        ev_bad_dict = {**base_ev_dict, "release_confirmation_basis": bad_val}
        row_bad = build_event_feature_row(
            EarningsEvent.from_dict(ev_bad_dict),
            prior_bar=pos_case.prior_bar,
            entry_bar=pos_case.entry_bar,
            option_quotes=pos_case.option_quotes,
            spot_observations=pos_case.spot_observations,
            vix_observation=pos_case.vix_observation,
        )
        assert row_bad.event_status == "unverified_release_confirmation_basis"
        assert row_bad.eligible_arm_a is False
        assert row_bad.eligible_arm_b is False

    # 4. External CLI build-features round-trip comparing null, unknown, and valid values
    bundle = {
        "events": [
            {**base_ev_dict, "event_id": "ext_null", "release_confirmation_basis": None},
            {**base_ev_dict, "event_id": "ext_unknown", "release_confirmation_basis": "unknown"},
            {**base_ev_dict, "event_id": "ext_valid", "release_confirmation_basis": "independent_issuer_confirmation"},
        ],
        "bars": [pos_case.prior_bar.to_dict(), pos_case.entry_bar.to_dict()],
        "option_quotes_by_event": {eid: [q.to_dict() for q in pos_case.option_quotes] for eid in ("ext_null", "ext_unknown", "ext_valid")},
        "spot_observations_by_event": {
            eid: [s.to_dict() for s in pos_case.spot_observations] for eid in ("ext_null", "ext_unknown", "ext_valid")
        },
        "vix_observations": [pos_case.vix_observation.to_dict()],
    }
    in_file = tmp_path / "conf_bundle.json"
    out_file = tmp_path / "conf_out.jsonl"
    in_file.write_text(json.dumps(bundle), encoding="utf-8")
    assert main(["build-features", "--input", str(in_file), "--output", str(out_file)]) == 0
    _ = capsys.readouterr()
    parsed = {r["event_id"]: r for r in (json.loads(line) for line in out_file.read_text(encoding="utf-8").splitlines())}
    assert parsed["ext_null"]["eligible_arm_a"] is False and parsed["ext_null"]["eligible_arm_b"] is False
    assert parsed["ext_unknown"]["eligible_arm_a"] is False and parsed["ext_unknown"]["eligible_arm_b"] is False
    assert parsed["ext_valid"]["eligible_arm_a"] is True and parsed["ext_valid"]["eligible_arm_b"] is True


def test_audit_entry_point_handles_malformed_and_naive_timestamps_preserving_valid_rows(
    tmp_path: Path,
) -> None:
    """Codex event 92 item 2 (P1): malformed/naive quote, spot, and receipt timestamps reject only bad rows."""
    mp_root = tmp_path / "mp"
    tf_root = tmp_path / "tf"
    mp_data = mp_root / "data"
    tf_data = tf_root / "data"
    (mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2").mkdir(parents=True)
    (mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1").mkdir(parents=True)
    (mp_data / "research/research_lane/cboe_vol_indices").mkdir(parents=True)
    (mp_data / "raw/option_quotes").mkdir(parents=True)
    (tf_data / "research").mkdir(parents=True)

    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "sec_cik": "0000000001",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
        ]
    ).to_parquet(
        mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "security_id": "cik:0000000001:ticker:ACME",
                "ticker": "ACME",
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
        ]
    ).to_parquet(
        mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-16T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-16T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-16T20:05:00Z"),
                "open": 99.0,
                "close": 100.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
            {
                "ticker": "ACME",
                "bar_start_utc": pd.Timestamp("2026-06-17T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-17T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-17T20:05:00Z"),
                "open": 109.0,
                "close": 110.0,
                "price_feed": "sip",
                "adjustment": "raw",
            },
        ]
    ).to_parquet(
        mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet",
        index=False,
    )
    pd.DataFrame([{"session_date": "2026-06-16", "vix": 18.0, "vix3m": 20.0}]).to_parquet(
        mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet",
        index=False,
    )

    valid_call = {
        "contract_symbol": "ACME260626C00100000",
        "underlying_ticker": "ACME",
        "underlying_issuer_id": "cik:0000000001",
        "expiration_date": "2026-06-26",
        "option_type": "call",
        "strike": 100.0,
        "multiplier": 100,
        "is_standard": True,
        "is_adjusted": False,
        "share_unit_basis": "raw_as_traded",
        "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
        "local_receipt_utc": "2026-06-16T19:59:31+00:00",
        "bid": 2.90,
        "ask": 3.10,
        "bid_size": 15,
        "ask_size": 15,
        "source_type": "raw_two_sided_quote",
        "clock_semantics": "prospective_local_receipt",
        "quote_id": "ok_c",
    }
    valid_put = {
        **valid_call,
        "contract_symbol": "ACME260626P00100000",
        "option_type": "put",
        "quote_id": "ok_p",
    }
    quote_rows = [
        {**valid_call, "quote_timestamp_utc": "not-a-date", "quote_id": "bad_fmt"},
        {**valid_call, "quote_timestamp_utc": "2026-06-16T19:59:30", "quote_id": "bad_naive"},
        {**valid_call, "local_receipt_utc": "not-a-receipt", "quote_id": "bad_rcpt"},
        valid_call,
        valid_put,
    ]
    (mp_data / "raw/option_quotes/part-000.jsonl").write_text("\n".join(json.dumps(r) for r in quote_rows) + "\n", encoding="utf-8")

    valid_spot = {
        "ticker": "ACME",
        "issuer_id": "cik:0000000001",
        "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
        "local_receipt_utc": "2026-06-16T19:59:41+00:00",
        "spot_price": 100.0,
        "price_basis": "raw_as_traded",
        "source_type": "sip_spot_quote",
        "clock_semantics": "prospective_local_receipt",
    }
    spot_rows = [
        {**valid_spot, "spot_timestamp_utc": "not-a-date"},
        {**valid_spot, "spot_timestamp_utc": "2026-06-16T19:59:40"},
        {**valid_spot, "local_receipt_utc": "2026-06-16T19:59:41"},
        valid_spot,
    ]
    (mp_data / "raw/option_quotes/part-001.jsonl").write_text("\n".join(json.dumps(r) for r in spot_rows) + "\n", encoding="utf-8")

    db_path = tf_data / "tradingflow.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE EarningsCalendarEvents (
            Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT,
            MarketCapMillions REAL, Provider TEXT, SourceArtifactSha256 TEXT,
            ProviderReceivedAtUtc TEXT, ResultFirstSeenAtUtc TEXT, FirstSeenAtUtc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE EarningsAnalysisSnapshots (
            Id TEXT, EarningsEventId TEXT, ResultNewsPublishedAtUtc TEXT, AnalyzedAtUtc TEXT,
            NewsProvider TEXT, ResultDataSource TEXT, NewsHeadline TEXT, NewsUrl TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "e_ts",
            "ACME",
            "2026-06-16",
            "2026-06-16 20:05:00+00:00",
            "AfterMarketClose",
            50000.0,
            "finviz",
            "sha1",
            "2026-06-15 12:00:00+00:00",
            "2026-06-16 20:06:00+00:00",
            "2026-06-15 12:00:00+00:00",
        ),
    )
    conn.execute(
        "INSERT INTO EarningsAnalysisSnapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "s_ts",
            "e_ts",
            "2026-06-16 20:05:00+00:00",
            "2026-06-16 20:06:00+00:00",
            "sec_edgar",
            "sec_8k_item_2_02",
            "ACME 8-K",
            "https://sec.gov/1",
        ),
    )
    conn.commit()
    conn.close()

    report = run_offline_archive_audit(mp_root=mp_root, tf_root=tf_root)
    qa = report["quote_cohort_assessment"]
    assert qa["raw_two_sided_option_quote_archives_found"] == 1
    assert qa["synchronized_spot_archives_found"] == 1
    assert qa["qualified_raw_archives"][0]["invalid_rows"] == 3
    assert qa["qualified_raw_archives"][0]["qualifying_raw_rows"] == 2
    assert qa["qualified_spot_archives"][0]["invalid_rows"] == 3
    assert qa["qualified_spot_archives"][0]["qualifying_spot_rows"] == 1
    ix = report["cohorts"]["tradingflow_finviz_calendar_20260616_20261116"]["intersections"]
    assert ix["eligible_arm_b_options_common"] == 1
    assert ix["eligible_arm_d_four_arm_intersection"] == 1


def test_heterogeneous_jsonl_classification_is_order_invariant(tmp_path: Path) -> None:
    """Codex event 92 item 3 (P2): [{}, valid_quote] and [valid_quote, {}] must produce identical counts."""
    valid_quote = {
        "contract_symbol": "ACME261023C00100000",
        "underlying_ticker": "ACME",
        "underlying_issuer_id": "cik:0000000001",
        "expiration_date": "2026-10-23",
        "option_type": "call",
        "strike": 100.0,
        "multiplier": 100,
        "is_standard": True,
        "is_adjusted": False,
        "share_unit_basis": "raw_as_traded",
        "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
        "bid": 2.90,
        "ask": 3.10,
        "bid_size": 20,
        "ask_size": 20,
        "source_type": "raw_two_sided_quote",
        "clock_semantics": "historical_exchange_time_diagnostic",
        "quote_id": "ord_c",
    }
    valid_spot = {
        "ticker": "ACME",
        "issuer_id": "cik:0000000001",
        "spot_timestamp_utc": "2026-10-14T19:59:40+00:00",
        "spot_price": 100.0,
        "price_basis": "raw_as_traded",
        "source_type": "sip_spot_quote",
        "clock_semantics": "historical_exchange_time_diagnostic",
    }

    root_a = tmp_path / "order_a"
    root_b = tmp_path / "order_b"
    root_a.mkdir()
    root_b.mkdir()
    (root_a / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in [{}, valid_quote]) + "\n", encoding="utf-8")
    (root_b / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in [valid_quote, {}]) + "\n", encoding="utf-8")

    q_a, _, _, assess_a = discover_and_load_option_quote_archives([root_a])
    q_b, _, _, assess_b = discover_and_load_option_quote_archives([root_b])

    assert assess_a["raw_two_sided_option_quote_archives_found"] == 1
    assert assess_b["raw_two_sided_option_quote_archives_found"] == 1
    assert assess_a["qualified_raw_archives"][0]["qualifying_raw_rows"] == 1
    assert assess_b["qualified_raw_archives"][0]["qualifying_raw_rows"] == 1
    assert assess_a["qualified_raw_archives"][0]["invalid_rows"] == 1
    assert assess_b["qualified_raw_archives"][0]["invalid_rows"] == 1
    assert assess_a["qualified_raw_archives"][0]["total_rows"] == 2
    assert assess_b["qualified_raw_archives"][0]["total_rows"] == 2
    assert q_a == q_b

    # Mixed quote + spot + empty dict in both orders -> identical counts for both quotes and spots
    mix_a = tmp_path / "mix_a"
    mix_b = tmp_path / "mix_b"
    mix_a.mkdir()
    mix_b.mkdir()
    (mix_a / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in [{}, valid_spot, valid_quote]) + "\n", encoding="utf-8")
    (mix_b / "part-000.jsonl").write_text("\n".join(json.dumps(r) for r in [valid_quote, valid_spot, {}]) + "\n", encoding="utf-8")
    qm_a, sm_a, _, am_a = discover_and_load_option_quote_archives([mix_a])
    qm_b, sm_b, _, am_b = discover_and_load_option_quote_archives([mix_b])
    assert am_a["raw_two_sided_option_quote_archives_found"] == 1
    assert am_b["raw_two_sided_option_quote_archives_found"] == 1
    assert am_a["synchronized_spot_archives_found"] == 1
    assert am_b["synchronized_spot_archives_found"] == 1
    assert qm_a == qm_b and sm_a == sm_b


def test_prospective_quote_archive_requires_present_causal_local_receipt(tmp_path: Path) -> None:
    """Codex event 92 item 4 (P2): prospective_local_receipt requires non-null receipt >= exchange ts."""
    base_quote = {
        "contract_symbol": "ACME261023C00100000",
        "underlying_ticker": "ACME",
        "underlying_issuer_id": "cik:0000000001",
        "expiration_date": "2026-10-23",
        "option_type": "call",
        "strike": 100.0,
        "multiplier": 100,
        "is_standard": True,
        "is_adjusted": False,
        "share_unit_basis": "raw_as_traded",
        "quote_timestamp_utc": "2026-10-14T19:59:30+00:00",
        "bid": 2.90,
        "ask": 3.10,
        "bid_size": 20,
        "ask_size": 20,
        "source_type": "raw_two_sided_quote",
        "quote_id": "rcpt_case",
    }

    # 1. Prospective with missing (null) local_receipt_utc -> 0 qualifying archives!
    r_missing = tmp_path / "prosp_missing"
    r_missing.mkdir()
    (r_missing / "part-000.jsonl").write_text(
        json.dumps({**base_quote, "clock_semantics": "prospective_local_receipt", "local_receipt_utc": None}) + "\n",
        encoding="utf-8",
    )
    q_m, _, _, a_m = discover_and_load_option_quote_archives([r_missing])
    assert a_m["raw_two_sided_option_quote_archives_found"] == 0
    assert len(q_m) == 0
    assert len(a_m["unqualified_schema_archives"]) == 1
    assert a_m["unqualified_schema_archives"][0]["invalid_receipt_rows"] == 1

    # 2. Prospective with premature local_receipt_utc (< quote_timestamp_utc) -> 0 qualifying archives!
    r_premature = tmp_path / "prosp_premature"
    r_premature.mkdir()
    (r_premature / "part-000.jsonl").write_text(
        json.dumps(
            {
                **base_quote,
                "clock_semantics": "prospective_local_receipt",
                "local_receipt_utc": "2026-10-14T19:59:29+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    q_p, _, _, a_p = discover_and_load_option_quote_archives([r_premature])
    assert a_p["raw_two_sided_option_quote_archives_found"] == 0
    assert len(q_p) == 0
    assert len(a_p["unqualified_schema_archives"]) == 1
    assert a_p["unqualified_schema_archives"][0]["invalid_receipt_rows"] == 1

    # 3. Prospective with valid causal local_receipt_utc (>= quote_timestamp_utc) -> 1 qualifying archive!
    r_valid = tmp_path / "prosp_valid"
    r_valid.mkdir()
    (r_valid / "part-000.jsonl").write_text(
        json.dumps(
            {
                **base_quote,
                "clock_semantics": "prospective_local_receipt",
                "local_receipt_utc": "2026-10-14T19:59:31+00:00",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    q_v, _, _, a_v = discover_and_load_option_quote_archives([r_valid])
    assert a_v["raw_two_sided_option_quote_archives_found"] == 1
    assert a_v["qualified_raw_archives"][0]["qualifying_raw_rows"] == 1
    assert len(q_v) == 1

    # 4. Historical diagnostic quote with local_receipt_utc=None -> retained as 1 qualifying archive!
    r_hist = tmp_path / "hist_diag"
    r_hist.mkdir()
    (r_hist / "part-000.jsonl").write_text(
        json.dumps(
            {
                **base_quote,
                "clock_semantics": "historical_exchange_time_diagnostic",
                "local_receipt_utc": None,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    q_h, _, _, a_h = discover_and_load_option_quote_archives([r_hist])
    assert a_h["raw_two_sided_option_quote_archives_found"] == 1
    assert a_h["qualified_raw_archives"][0]["qualifying_raw_rows"] == 1
    assert len(q_h) == 1


def test_verified_sip_spot_source_required_standalone_and_in_mixed_archive(tmp_path: Path) -> None:
    """Codex event 95 item 1 (P1): daily_vwap_proxy, unknown, empty, and omitted spot sources must abstain."""
    pos_case = build_codex_acceptance_cases()[0]
    base_spot_dict = pos_case.spot_observations[0].to_dict()

    # 1. Direct feature path: omitted, null, empty, unknown, and daily_vwap_proxy all abstain; gap preserved
    for bad_payload in (
        {k: v for k, v in base_spot_dict.items() if k != "source_type"},
        {**base_spot_dict, "source_type": None},
        {**base_spot_dict, "source_type": ""},
        {**base_spot_dict, "source_type": "unknown"},
        {**base_spot_dict, "source_type": "daily_vwap_proxy"},
    ):
        spot_obj = UnderlyingSpotObservation.from_dict(bad_payload)
        row = build_event_feature_row(
            pos_case.event,
            prior_bar=pos_case.prior_bar,
            entry_bar=pos_case.entry_bar,
            option_quotes=pos_case.option_quotes,
            spot_observations=(spot_obj,),
            vix_observation=pos_case.vix_observation,
        )
        assert row.options_status == "unsupported_spot_source"
        assert row.eligible_arm_b is False
        assert row.gap_status == "valid"
        assert row.diagnostic_gap_covered is True
        assert row.eligible_arm_a is True

    # 2. Exact Codex standalone spot.jsonl probe with source_type="daily_vwap_proxy" -> 0 qualified spot archives!
    standalone_root = tmp_path / "standalone_vwap_spot"
    standalone_root.mkdir()
    (standalone_root / "spot.jsonl").write_text(
        json.dumps({**base_spot_dict, "source_type": "daily_vwap_proxy"}) + "\n",
        encoding="utf-8",
    )
    _, s_map_vwap, _, assess_vwap = discover_and_load_option_quote_archives([standalone_root])
    assert assess_vwap["synchronized_spot_archives_found"] == 0
    assert len(s_map_vwap) == 0
    assert assess_vwap["unqualified_schema_archives"][0]["non_sip_spot_source_rows"] == 1

    # 3. End-to-end mixed archive via run_offline_archive_audit:
    # ACME (genuine sip_spot_quote) passes Arm B/D; VWAP, UNKN, EMPT, OMIT all abstain on Arm B while preserving gap!
    mp_root = tmp_path / "mp_mix"
    tf_root = tmp_path / "tf_mix"
    mp_data = mp_root / "data"
    tf_data = tf_root / "data"
    (mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2").mkdir(parents=True)
    (mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1").mkdir(parents=True)
    (mp_data / "research/research_lane/cboe_vol_indices").mkdir(parents=True)
    (mp_data / "raw/option_quotes").mkdir(parents=True)
    (tf_data / "research").mkdir(parents=True)

    tickers = [("ACME", "0000000001"), ("VWAP", "0000000002"), ("UNKN", "0000000003"), ("EMPT", "0000000004"), ("OMIT", "0000000005")]
    pd.DataFrame(
        [
            {
                "security_id": f"cik:{cik}:ticker:{tkr}",
                "ticker": tkr,
                "sec_cik": cik,
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
            for tkr, cik in tickers
        ]
    ).to_parquet(
        mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "security_id": f"cik:{cik}:ticker:{tkr}",
                "ticker": tkr,
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
            for tkr, cik in tickers
        ]
    ).to_parquet(
        mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet",
        index=False,
    )
    bar_rows = []
    for tkr, _ in tickers:
        bar_rows.append(
            {
                "ticker": tkr,
                "bar_start_utc": pd.Timestamp("2026-06-16T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-16T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-16T20:05:00Z"),
                "open": 99.0,
                "close": 100.0,
                "price_feed": "sip",
                "adjustment": "raw",
            }
        )
        bar_rows.append(
            {
                "ticker": tkr,
                "bar_start_utc": pd.Timestamp("2026-06-17T13:30:00Z"),
                "bar_end_utc": pd.Timestamp("2026-06-17T20:00:00Z"),
                "available_at_utc": pd.Timestamp("2026-06-17T20:05:00Z"),
                "open": 109.0,
                "close": 110.0,
                "price_feed": "sip",
                "adjustment": "raw",
            }
        )
    pd.DataFrame(bar_rows).to_parquet(
        mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet",
        index=False,
    )
    pd.DataFrame([{"session_date": "2026-06-16", "vix": 18.0, "vix3m": 20.0}]).to_parquet(
        mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet",
        index=False,
    )

    quote_rows = []
    for tkr, cik in tickers:
        for opt_type, cp in (("call", "C"), ("put", "P")):
            quote_rows.append(
                {
                    "contract_symbol": f"{tkr}260626{cp}00100000",
                    "underlying_ticker": tkr,
                    "underlying_issuer_id": f"cik:{cik}",
                    "expiration_date": "2026-06-26",
                    "option_type": opt_type,
                    "strike": 100.0,
                    "multiplier": 100,
                    "is_standard": True,
                    "is_adjusted": False,
                    "share_unit_basis": "raw_as_traded",
                    "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
                    "local_receipt_utc": "2026-06-16T19:59:31+00:00",
                    "bid": 2.90,
                    "ask": 3.10,
                    "bid_size": 15,
                    "ask_size": 15,
                    "source_type": "raw_two_sided_quote",
                    "clock_semantics": "prospective_local_receipt",
                    "quote_id": f"{tkr}_{cp}",
                }
            )
    (mp_data / "raw/option_quotes/quotes.jsonl").write_text("\n".join(json.dumps(r) for r in quote_rows) + "\n", encoding="utf-8")

    mixed_spots = [
        {
            "ticker": "ACME",
            "issuer_id": "cik:0000000001",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "source_type": "sip_spot_quote",
            "clock_semantics": "prospective_local_receipt",
        },
        {
            "ticker": "VWAP",
            "issuer_id": "cik:0000000002",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "source_type": "daily_vwap_proxy",
            "clock_semantics": "prospective_local_receipt",
        },
        {
            "ticker": "UNKN",
            "issuer_id": "cik:0000000003",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "source_type": "unknown",
            "clock_semantics": "prospective_local_receipt",
        },
        {
            "ticker": "EMPT",
            "issuer_id": "cik:0000000004",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "source_type": "",
            "clock_semantics": "prospective_local_receipt",
        },
        {
            "ticker": "OMIT",
            "issuer_id": "cik:0000000005",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "clock_semantics": "prospective_local_receipt",
        },
    ]
    (mp_data / "raw/option_quotes/spot.jsonl").write_text("\n".join(json.dumps(r) for r in mixed_spots) + "\n", encoding="utf-8")

    db_path = tf_data / "tradingflow.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE EarningsCalendarEvents (
            Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT,
            MarketCapMillions REAL, Provider TEXT, SourceArtifactSha256 TEXT,
            ProviderReceivedAtUtc TEXT, ResultFirstSeenAtUtc TEXT, FirstSeenAtUtc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE EarningsAnalysisSnapshots (
            Id TEXT, EarningsEventId TEXT, ResultNewsPublishedAtUtc TEXT, AnalyzedAtUtc TEXT,
            NewsProvider TEXT, ResultDataSource TEXT, NewsHeadline TEXT, NewsUrl TEXT
        )
        """
    )
    for idx, (tkr, _) in enumerate(tickers, start=1):
        conn.execute(
            "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"e_{tkr}",
                tkr,
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                f"sha{idx}",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO EarningsAnalysisSnapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"s_{tkr}",
                f"e_{tkr}",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                f"{tkr} 8-K",
                f"https://sec.gov/{idx}",
            ),
        )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "mix_out"
    report = run_offline_archive_audit(mp_root=mp_root, tf_root=tf_root, output_dir=out_dir)
    rows = {
        r["ticker"]: r
        for r in (json.loads(line) for line in (out_dir / "event_feature_rows.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert rows["ACME"]["options_status"] == "valid" and rows["ACME"]["eligible_arm_b"] is True
    assert rows["VWAP"]["options_status"] == "unsupported_spot_source" and rows["VWAP"]["eligible_arm_b"] is False
    assert rows["UNKN"]["options_status"] == "unsupported_spot_source" and rows["UNKN"]["eligible_arm_b"] is False
    assert rows["EMPT"]["options_status"] == "missing_underlying_spot" and rows["EMPT"]["eligible_arm_b"] is False
    assert rows["OMIT"]["options_status"] == "missing_underlying_spot" and rows["OMIT"]["eligible_arm_b"] is False
    for bad_tkr in ("VWAP", "UNKN", "EMPT", "OMIT"):
        assert rows[bad_tkr]["gap_status"] == "valid"
        assert rows[bad_tkr]["diagnostic_gap_covered"] is True
        assert rows[bad_tkr]["eligible_arm_a"] is True

    qa = report["quote_cohort_assessment"]
    assert qa["qualified_spot_archives"][0]["qualifying_spot_rows"] == 1
    assert qa["qualified_spot_archives"][0]["non_sip_spot_source_rows"] == 2
    assert qa["qualified_spot_archives"][0]["invalid_rows"] == 2


def test_explicit_put_leg_required_in_deserialization_selection_and_end_to_end(tmp_path: Path) -> None:
    """Codex event 95 item 2 (P1): option_type='unknown' on put must never be treated as a put."""
    pos_case = build_codex_acceptance_cases()[0]
    call_q, put_q = pos_case.option_quotes

    # 1. Serialized OptionQuoteSnapshot.from_dict and CLI build-features explicitly reject option_type='unknown'
    bad_put_dict = {**put_q.to_dict(), "contract": {**put_q.contract.to_dict(), "option_type": "unknown"}}
    with pytest.raises(ValueError, match="option_type"):
        OptionQuoteSnapshot.from_dict(bad_put_dict)

    assert pos_case.prior_bar is not None and pos_case.entry_bar is not None
    bad_bundle = {
        "events": [pos_case.event.to_dict()],
        "bars": [pos_case.prior_bar.to_dict(), pos_case.entry_bar.to_dict()],
        "option_quotes_by_event": {pos_case.event.event_id: [call_q.to_dict(), bad_put_dict]},
        "spot_observations_by_event": {pos_case.event.event_id: [s.to_dict() for s in pos_case.spot_observations]},
    }
    bad_bundle_path = tmp_path / "bad_put_bundle.json"
    bad_bundle_path.write_text(json.dumps(bad_bundle), encoding="utf-8")
    with pytest.raises(ValueError, match="option_type"):
        main(["build-features", "--input", str(bad_bundle_path)])

    # 2. Direct selection path: malformed-only put rejected as missing_put_leg; valid pair preserved alongside bad quote
    bad_put_in_mem = OptionQuoteSnapshot(
        contract=OptionContractSpec(
            contract_symbol=put_q.contract.contract_symbol,
            underlying_ticker=put_q.contract.underlying_ticker,
            expiration_date=put_q.contract.expiration_date,
            option_type="unknown",  # type: ignore[arg-type]
            strike=put_q.contract.strike,
            multiplier=put_q.contract.multiplier,
            is_standard=put_q.contract.is_standard,
            is_adjusted=put_q.contract.is_adjusted,
            share_unit_basis=put_q.contract.share_unit_basis,
            underlying_issuer_id=put_q.contract.underlying_issuer_id,
        ),
        quote_timestamp_utc=put_q.quote_timestamp_utc,
        bid=put_q.bid,
        ask=put_q.ask,
        bid_size=put_q.bid_size,
        ask_size=put_q.ask_size,
        source_type=put_q.source_type,
        clock_semantics=put_q.clock_semantics,
        local_receipt_utc=put_q.local_receipt_utc,
        quote_id="bad_put_mem",
    )
    row_malformed_put = build_event_feature_row(
        pos_case.event,
        prior_bar=pos_case.prior_bar,
        entry_bar=pos_case.entry_bar,
        option_quotes=(call_q, bad_put_in_mem),
        spot_observations=pos_case.spot_observations,
        vix_observation=pos_case.vix_observation,
    )
    assert row_malformed_put.options_status == "missing_put_leg"
    assert row_malformed_put.eligible_arm_b is False

    row_valid_plus_bad = build_event_feature_row(
        pos_case.event,
        prior_bar=pos_case.prior_bar,
        entry_bar=pos_case.entry_bar,
        option_quotes=(call_q, put_q, bad_put_in_mem),
        spot_observations=pos_case.spot_observations,
        vix_observation=pos_case.vix_observation,
    )
    assert row_valid_plus_bad.options_status == "valid"
    assert row_valid_plus_bad.eligible_arm_b is True

    # 3. End-to-end archive audit: BADP has call + unknown put -> missing_put_leg; ACME has valid pair + unknown extra -> valid!
    mp_root = tmp_path / "mp_put"
    tf_root = tmp_path / "tf_put"
    mp_data = mp_root / "data"
    tf_data = tf_root / "data"
    (mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2").mkdir(parents=True)
    (mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1").mkdir(parents=True)
    (mp_data / "research/research_lane/cboe_vol_indices").mkdir(parents=True)
    (mp_data / "raw/option_quotes").mkdir(parents=True)
    (tf_data / "research").mkdir(parents=True)

    tickers = [("ACME", "0000000001"), ("BADP", "0000000002")]
    pd.DataFrame(
        [
            {
                "security_id": f"cik:{cik}:ticker:{tkr}",
                "ticker": tkr,
                "sec_cik": cik,
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
            for tkr, cik in tickers
        ]
    ).to_parquet(
        mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "security_id": f"cik:{cik}:ticker:{tkr}",
                "ticker": tkr,
                "liquidity_bucket": "sp500_constituent",
                "market_cap_bucket": "large_cap_sp500",
                "sector": "Tech",
                "effective_from_utc": pd.Timestamp("2020-01-01T00:00:00Z"),
                "effective_to_utc": pd.NaT,
            }
            for tkr, cik in tickers
        ]
    ).to_parquet(
        mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet",
        index=False,
    )
    pd.DataFrame(
        [
            {
                "ticker": tkr,
                "bar_start_utc": pd.Timestamp(f"{day}T13:30:00Z"),
                "bar_end_utc": pd.Timestamp(f"{day}T20:00:00Z"),
                "available_at_utc": pd.Timestamp(f"{day}T20:05:00Z"),
                "open": 99.0 if day == "2026-06-16" else 109.0,
                "close": 100.0 if day == "2026-06-16" else 110.0,
                "price_feed": "sip",
                "adjustment": "raw",
            }
            for tkr, _ in tickers
            for day in ("2026-06-16", "2026-06-17")
        ]
    ).to_parquet(
        mp_data / "artifacts/swing_market_panel_inputs_20190709_20260708_v1/stock_bars.parquet",
        index=False,
    )
    pd.DataFrame([{"session_date": "2026-06-16", "vix": 18.0, "vix3m": 20.0}]).to_parquet(
        mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet",
        index=False,
    )

    def _mk_q(tkr: str, cik: str, opt_type: str, sym_cp: str, qid: str) -> dict[str, object]:
        return {
            "contract_symbol": f"{tkr}260626{sym_cp}00100000",
            "underlying_ticker": tkr,
            "underlying_issuer_id": f"cik:{cik}",
            "expiration_date": "2026-06-26",
            "option_type": opt_type,
            "strike": 100.0,
            "multiplier": 100,
            "is_standard": True,
            "is_adjusted": False,
            "share_unit_basis": "raw_as_traded",
            "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
            "local_receipt_utc": "2026-06-16T19:59:31+00:00",
            "bid": 2.90,
            "ask": 3.10,
            "bid_size": 15,
            "ask_size": 15,
            "source_type": "raw_two_sided_quote",
            "clock_semantics": "prospective_local_receipt",
            "quote_id": qid,
        }

    q_archive = [
        _mk_q("ACME", "0000000001", "call", "C", "acme_c"),
        _mk_q("ACME", "0000000001", "put", "P", "acme_p"),
        _mk_q("ACME", "0000000001", "unknown", "X", "acme_bad_extra"),
        _mk_q("BADP", "0000000002", "call", "C", "badp_c"),
        _mk_q("BADP", "0000000002", "unknown", "P", "badp_unknown_put"),
    ]
    (mp_data / "raw/option_quotes/quotes.jsonl").write_text("\n".join(json.dumps(r) for r in q_archive) + "\n", encoding="utf-8")
    s_archive = [
        {
            "ticker": tkr,
            "issuer_id": f"cik:{cik}",
            "spot_timestamp_utc": "2026-06-16T19:59:40+00:00",
            "local_receipt_utc": "2026-06-16T19:59:41+00:00",
            "spot_price": 100.0,
            "price_basis": "raw_as_traded",
            "source_type": "sip_spot_quote",
            "clock_semantics": "prospective_local_receipt",
        }
        for tkr, cik in tickers
    ]
    (mp_data / "raw/option_quotes/spot.jsonl").write_text("\n".join(json.dumps(r) for r in s_archive) + "\n", encoding="utf-8")

    db_path = tf_data / "tradingflow.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE EarningsCalendarEvents (
            Id TEXT, Ticker TEXT, ReportDateExchange TEXT, ScheduledAtUtc TEXT, ReleaseWindow TEXT,
            MarketCapMillions REAL, Provider TEXT, SourceArtifactSha256 TEXT,
            ProviderReceivedAtUtc TEXT, ResultFirstSeenAtUtc TEXT, FirstSeenAtUtc TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE EarningsAnalysisSnapshots (
            Id TEXT, EarningsEventId TEXT, ResultNewsPublishedAtUtc TEXT, AnalyzedAtUtc TEXT,
            NewsProvider TEXT, ResultDataSource TEXT, NewsHeadline TEXT, NewsUrl TEXT
        )
        """
    )
    for idx, (tkr, _) in enumerate(tickers, start=1):
        conn.execute(
            "INSERT INTO EarningsCalendarEvents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"e_{tkr}",
                tkr,
                "2026-06-16",
                "2026-06-16 20:05:00+00:00",
                "AfterMarketClose",
                50000.0,
                "finviz",
                f"sha{idx}",
                "2026-06-15 12:00:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "2026-06-15 12:00:00+00:00",
            ),
        )
        conn.execute(
            "INSERT INTO EarningsAnalysisSnapshots VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                f"s_{tkr}",
                f"e_{tkr}",
                "2026-06-16 20:05:00+00:00",
                "2026-06-16 20:06:00+00:00",
                "sec_edgar",
                "sec_8k_item_2_02",
                f"{tkr} 8-K",
                f"https://sec.gov/{idx}",
            ),
        )
    conn.commit()
    conn.close()

    out_dir = tmp_path / "put_out"
    run_offline_archive_audit(mp_root=mp_root, tf_root=tf_root, output_dir=out_dir)
    rows = {
        r["ticker"]: r
        for r in (json.loads(line) for line in (out_dir / "event_feature_rows.jsonl").read_text(encoding="utf-8").splitlines())
    }
    assert rows["ACME"]["options_status"] == "valid" and rows["ACME"]["eligible_arm_b"] is True
    assert rows["BADP"]["options_status"] == "missing_put_leg" and rows["BADP"]["eligible_arm_b"] is False


def test_duplicate_quote_archive_jsonl_row_order_selects_earliest_valid_receipt(tmp_path: Path) -> None:
    """Codex P2: archive-loaded duplicate call and put quotes produce byte-identical feature rows in both orders."""
    q_call_early = {
        "contract_symbol": "ACME260626C00100000",
        "underlying_ticker": "ACME",
        "underlying_issuer_id": "cik:0000000001",
        "expiration_date": "2026-06-26",
        "option_type": "call",
        "strike": 100.0,
        "multiplier": 100,
        "is_standard": True,
        "is_adjusted": False,
        "share_unit_basis": "raw_as_traded",
        "quote_timestamp_utc": "2026-06-16T19:59:30+00:00",
        "local_receipt_utc": "2026-06-16T19:59:31+00:00",
        "bid": 2.90,
        "ask": 3.10,
        "bid_size": 15,
        "ask_size": 15,
        "source_type": "raw_two_sided_quote",
        "clock_semantics": "prospective_local_receipt",
        "quote_id": "acme_c_dup",
    }
    q_call_late = {**q_call_early, "local_receipt_utc": "2026-06-16T19:59:37+00:00"}
    q_put_early = {
        **q_call_early,
        "contract_symbol": "ACME260626P00100000",
        "option_type": "put",
        "local_receipt_utc": "2026-06-16T19:59:32+00:00",
        "quote_id": "acme_p_dup",
    }
    q_put_late = {**q_put_early, "local_receipt_utc": "2026-06-16T19:59:39+00:00"}

    root_fwd = tmp_path / "fwd"
    root_rev = tmp_path / "rev"
    root_fwd.mkdir()
    root_rev.mkdir()
    fwd_rows = [q_call_early, q_call_late, q_put_early, q_put_late]
    rev_rows = list(reversed(fwd_rows))
    (root_fwd / "quotes.jsonl").write_text("\n".join(json.dumps(r) for r in fwd_rows) + "\n", encoding="utf-8")
    (root_rev / "quotes.jsonl").write_text("\n".join(json.dumps(r) for r in rev_rows) + "\n", encoding="utf-8")

    q_fwd, _, _, _ = discover_and_load_option_quote_archives([root_fwd])
    q_rev, _, _, _ = discover_and_load_option_quote_archives([root_rev])
    key = ("ACME", date(2026, 6, 16))
    assert [s.to_dict() for s in q_fwd[key]] == [s.to_dict() for s in q_rev[key]]


def test_market_predictor_research_cli_verify_and_build_features(tmp_path: Path) -> None:
    """Verify Market Predictor's normal research_cli exposes verify-catalyst-lab-fixtures and build-catalyst-lab-features."""
    from typer.testing import CliRunner

    from market_predictor.research_cli import app as research_app

    fx_out = tmp_path / "mp_fx.json"
    res = CliRunner().invoke(research_app, ["verify-catalyst-lab-fixtures", "--output", str(fx_out)])
    assert res.exit_code == 0, res.output
    parsed = json.loads(res.stdout)
    assert parsed["fixture_count"] == 21
    assert parsed["output_sha256"] == "f0029cdf584dc09b5b5000a6b849d83a3f0c520f6f5d1414ad8bbf91f68ed3fa"
