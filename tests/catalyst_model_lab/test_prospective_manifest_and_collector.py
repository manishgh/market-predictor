"""Offline unit & synthetic 20-session tests for W5a S&P 500 PIT manifest and W5b broker-disabled collector."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import subprocess
import sys
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import exchange_calendars as xcals
import pandas as pd
import pytest

from market_predictor.catalyst_model_lab.cli import main as cli_main
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, json_sha256
from market_predictor.catalyst_model_lab.prospective_collector import (
    BROKER_ENABLED,
    BrokerDisabledError,
    LiveCaptureBlockedError,
    OutcomeBlindnessViolationError,
    archive_raw_capture_payload,
    assert_broker_disabled_endpoint,
    assert_live_capture_authorized,
    evaluate_d3_signoff,
    evaluate_prospective_capture_check,
    parse_alpaca_opra_snapshot_payload,
    parse_alpaca_sip_quotes_payload,
    parse_occ_contract_symbol,
)
from market_predictor.catalyst_model_lab.prospective_manifest import build_sp500_prospective_manifest

CANONICAL_BASELINE_MANIFEST_SHA256 = "e8acb23da0a17bc04c19ea9ccd0a7fe49a2d33b6354f4ce6e9399292558c9bc9"
CANONICAL_BASELINE_CONSTITUENTS_SHA256 = "6fb0c5cbaa2cc74b8cf2216c2c2119ad606f73806a81320b21c987f619b428b6"
CHECKOUT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_SP500_MANIFEST_PATH = CHECKOUT_ROOT / "docs/catalyst_model_lab/baselines/sp500_manifest_20260708.json"


def _materialize_manifest_archive_fixture(mp_root: Path, tf_root: Path | None = None) -> tuple[Path, Path]:
    """Materialize deterministic S&P 500 membership, SEC identity, and security_master fixtures from baseline."""
    baseline = json.loads(BASELINE_SP500_MANIFEST_PATH.read_text(encoding="utf-8"))
    mem_rows: list[dict[str, Any]] = []
    id_rows: list[dict[str, Any]] = []
    sm_rows: list[dict[str, Any]] = []

    for c in baseline["constituents"]:
        mem_eff = pd.Timestamp(c["membership_effective_from_utc"])
        id_eff = pd.Timestamp(c["identity_effective_from_utc"])
        tickers = [str(c["primary_ticker"]), *[str(st) for st in c["secondary_tickers"]]]
        for tkr in tickers:
            mem_rows.append(
                {
                    "security_id": f"{c['issuer_id']}:ticker:{tkr}",
                    "ticker": tkr,
                    "effective_from_utc": mem_eff,
                    "effective_to_utc": pd.NaT,
                    "available_at_utc": mem_eff,
                    "sector": str(c["sector"]),
                    "primary_benchmark": str(c["sector_etf"]),
                    "liquidity_bucket": str(c["liquidity_bucket"]),
                    "market_cap_bucket": str(c["market_cap_bucket"]),
                }
            )
            id_rows.append(
                {
                    "security_id": str(c["issuer_id"]),
                    "ticker": tkr,
                    "sec_cik": str(c["sec_cik"]),
                    "proof_company_name": str(c["company_name"]),
                    "effective_from_utc": id_eff,
                    "effective_to_utc": pd.NaT,
                    "available_at_utc": id_eff,
                }
            )
            if c["tradable_in_security_master"] is not None:
                sm_rows.append(
                    {
                        "symbol": tkr,
                        "asset_class": "us_equity",
                        "currency": "USD",
                        "status": "active",
                        "tradable": bool(c["tradable_in_security_master"]),
                        "symbol_ambiguous_in_snapshot": False,
                    }
                )

    mem_path = mp_root / "data/canonical/swing_memberships_verified_20190709_20260708_v2.parquet"
    id_path = mp_root / "data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
    mem_path.parent.mkdir(parents=True, exist_ok=True)
    id_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mem_rows).to_parquet(mem_path, index=False)
    pd.DataFrame(id_rows).to_parquet(id_path, index=False)

    resolved_tf = tf_root if tf_root is not None else (mp_root.parent / "trading_flow")
    cat_path = resolved_tf / "data/research/evidence/catalog.db"
    if not cat_path.exists():
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        sm_tmp = resolved_tf / "data/research/evidence/_tmp_sm.parquet"
        pd.DataFrame(sm_rows).to_parquet(sm_tmp, index=False)
        sm_bytes = sm_tmp.read_bytes()
        sm_tmp.unlink()
        part_sha = bytes_sha256(sm_bytes)
        ns = "security_master"
        blob_path = resolved_tf / "data/research/evidence/objects" / ns / part_sha[:2] / part_sha / "content.bin"
        blob_path.parent.mkdir(parents=True, exist_ok=True)
        blob_path.write_bytes(sm_bytes)
        dataset_id = "6720a7d927" + ("0" * 54)
        cj = json.dumps(
            {
                "partitions": [
                    {
                        "artifact": {
                            "content": {"sha256": part_sha},
                            "objectNamespace": {"value": ns},
                        }
                    }
                ]
            }
        )
        conn = sqlite3.connect(cat_path)
        try:
            conn.execute("CREATE TABLE datasets (dataset_id TEXT PRIMARY KEY, canonical_json TEXT NOT NULL)")
            conn.execute("INSERT INTO datasets (dataset_id, canonical_json) VALUES (?, ?)", (dataset_id, cj))
            conn.commit()
        finally:
            conn.close()

    return mp_root, resolved_tf


@pytest.fixture(scope="session")
def _generated_manifest_archive_roots(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = tmp_path_factory.mktemp("portable_sp500_archive")
    return _materialize_manifest_archive_fixture(base / "market-predictor", base / "trading_flow")


@pytest.fixture(autouse=True)
def _configure_portable_manifest_archive_roots(
    monkeypatch: pytest.MonkeyPatch,
    _generated_manifest_archive_roots: tuple[Path, Path],
) -> None:
    """Use configured external archive roots orcheckout data when present; otherwise use generated fixtures."""
    gen_mp, gen_tf = _generated_manifest_archive_roots
    env_mp = os.environ.get("MARKET_PREDICTOR_ROOT")
    if env_mp:
        active_mp = Path(env_mp).resolve()
    elif (CHECKOUT_ROOT / "data/canonical/swing_memberships_verified_20190709_20260708_v2.parquet").is_file():
        active_mp = CHECKOUT_ROOT
    else:
        active_mp = gen_mp
        monkeypatch.setenv("MARKET_PREDICTOR_ROOT", str(gen_mp))

    if not os.environ.get("TRADING_FLOW_ROOT"):
        default_tf_cat = active_mp.parent / "trading_flow/data/research/evidence/catalog.db"
        if not default_tf_cat.is_file():
            monkeypatch.setenv("TRADING_FLOW_ROOT", str(gen_tf))


def test_occ_symbol_parser_handles_standard_padded_fractional_and_adjusted_roots() -> None:
    """Verify OCC standard 21-char, compact fractional, and corporate-action-adjusted option roots."""
    std = parse_occ_contract_symbol("AAPL  261016C00200000", underlying_issuer_id="cik:0000320193")
    assert std is not None
    assert std.contract_symbol == "AAPL261016C00200000"
    assert std.underlying_ticker == "AAPL"
    assert std.expiration_date == date(2026, 10, 16)
    assert std.option_type == "call"
    assert std.strike == 200.0
    assert std.is_standard is True
    assert std.is_adjusted is False

    frac = parse_occ_contract_symbol("BRK.B261016P00450500")
    assert frac is not None
    assert frac.underlying_ticker == "BRK.B"
    assert frac.option_type == "put"
    assert frac.strike == 450.5

    # Trailing root digit ("O1") denotes an adjusted spin-off deliverable -> non-standard / adjusted!
    adj = parse_occ_contract_symbol("O1261016C00070000")
    assert adj is not None
    assert adj.underlying_ticker == "O"
    assert adj.is_adjusted is True
    assert adj.is_standard is False


def test_broker_disabled_and_d3_entitlement_gates_enforce_hard_boundaries() -> None:
    """Verify zero broker/order/competing-WS endpoints and independent Gate D3-1 + D3-2 verification."""
    assert BROKER_ENABLED is False

    for forbidden_url in (
        "https://paper-api.alpaca.markets/v2/orders",
        "https://api.alpaca.markets/v2/positions",
        "https://data.alpaca.markets/v2/account",
        "wss://stream.data.alpaca.markets/v1beta1/news",
    ):
        with pytest.raises(BrokerDisabledError):
            assert_broker_disabled_endpoint(forbidden_url)

    # Read-only market data endpoints pass broker guard, but STILL block live capture until D3 clears
    opra_url = "https://data.alpaca.markets/v1beta1/options/snapshots/AAPL?feed=opra"
    assert_broker_disabled_endpoint(opra_url)

    with pytest.raises(LiveCaptureBlockedError):
        assert_live_capture_authorized(None, target_url=opra_url)

    # Disqualified `feed="indicative"` fails Gate D3-1
    indicative_d3 = {
        "gate_d3_1": {
            "opra_http_status": 200,
            "opra_feed_returned": "indicative",
            "opra_two_sided_quote_verified": True,
            "verified_at_utc": "2026-12-01T15:00:00Z",
            "sip_http_status": 200,
            "sip_feed_returned": "sip",
            "sip_nbbo_verified": True,
        },
        "gate_d3_2": {
            "automated_local_retention_permitted": True,
            "research_replay_permitted": True,
            "storage_boundary": "local_workstation_only",
            "retention_limit_days": 365,
            "agreement_version": "alpaca-mda-2026-v1",
        },
    }
    eval_ind = evaluate_d3_signoff(indicative_d3)
    assert eval_ind.gate_d3_1_technical_entitlement_passed is False
    assert eval_ind.gate_d3_2_retention_terms_passed is True
    assert eval_ind.live_capture_authorized is False

    # Valid D3-1 (`feed="opra"` + `feed="sip"`) and D3-2 (`local_workstation_only`, explicit retention) passes
    valid_d3 = {
        **indicative_d3,
        "gate_d3_1": {**indicative_d3["gate_d3_1"], "opra_feed_returned": "opra"},
    }
    eval_ok = assert_live_capture_authorized(valid_d3, target_url=opra_url)
    assert eval_ok.live_capture_authorized is True
    assert eval_ok.retention_limit_days == 365


def test_sp500_prospective_manifest_archive_deduplication_and_post_archive_delta_guards(tmp_path: Path) -> None:
    """Verify W5a S&P 500 PIT manifest: dual-class deduplication, post-2026-07-08 gap block, and causal deltas."""
    # 1. Inside verified archive (`<= 2026-07-08`): deterministic & deduplicates GOOGL/GOOG, FOXA/FOX, NWSA/NWS
    m1 = build_sp500_prospective_manifest(entry_session_date=date(2026, 7, 8))
    m2 = build_sp500_prospective_manifest(entry_session_date=date(2026, 7, 8))
    assert m1.eligible_for_live_capture is True
    assert m1.manifest_status == "VERIFIED_PIT_MANIFEST"
    assert m1.manifest_sha256 == m2.manifest_sha256
    assert m1.total_active_share_lines == 500
    assert m1.constituent_issuer_count == 497  # 500 share lines minus 3 dual-class secondaries (GOOG, FOX, NWS)

    goog_c, id_st, mem_st = m1.resolve_ticker("GOOG")
    googl_c, _, _ = m1.resolve_ticker("GOOGL")
    assert goog_c is not None and goog_c == googl_c
    assert goog_c.primary_ticker == "GOOGL"
    assert "GOOG" in goog_c.secondary_tickers
    assert id_st == "verified_permanent_id" and mem_st == "verified_member"

    # 2. Beyond 2026-07-08 without constituent delta file -> MUST fail closed (`D2`)
    m_gap = build_sp500_prospective_manifest(entry_session_date=date(2026, 10, 8))
    assert m_gap.eligible_for_live_capture is False
    assert m_gap.manifest_status == "BLOCKED_POST_ARCHIVE_GAP_REQUIRES_DATED_DELTA"
    assert m_gap.constituent_issuer_count == 0

    # 2b. Codex P1 (#2): End-date-only delta (`{"coverage_through_date": "2026-12-01"}`) MUST fail closed!
    end_only_delta = tmp_path / "end_only_delta.json"
    end_only_delta.write_text(json.dumps({"coverage_through_date": "2026-12-01"}), encoding="utf-8")
    m_end_only = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 12, 1),
        constituent_changes_path=end_only_delta,
    )
    assert m_end_only.eligible_for_live_capture is False
    assert m_end_only.manifest_status == "BLOCKED_MISSING_DELTA_CHANGES_LIST"

    # 2c. Interval gap after archive (`coverage_from_date > 2026-07-09`) MUST fail closed!
    gap_after_archive = tmp_path / "gap_after_archive.json"
    gap_after_archive.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-08-01",
                "coverage_through_date": "2026-12-01",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-press-archive-2026q3q4",
                "verified_at_utc": "2026-12-01T12:00:00Z",
                "zero_changes_verified": True,
                "changes": [],
            }
        ),
        encoding="utf-8",
    )
    m_interval_gap = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 12, 1),
        constituent_changes_path=gap_after_archive,
    )
    assert m_interval_gap.eligible_for_live_capture is False
    assert m_interval_gap.manifest_status == "BLOCKED_DELTA_INTERVAL_GAP_AFTER_ARCHIVE"

    # 2d. Unattested empty change list (`changes: []` without `zero_changes_verified: True`) vs explicit sourced zero-change record
    unattested_empty = tmp_path / "unattested_empty.json"
    unattested_empty.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-07-15",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-announcements-2026-07-09-to-2026-07-15",
                "verified_at_utc": "2026-07-14T19:00:00Z",
                "changes": [],
            }
        ),
        encoding="utf-8",
    )
    m_unattested = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 7, 15),
        constituent_changes_path=unattested_empty,
    )
    assert m_unattested.eligible_for_live_capture is False
    assert m_unattested.manifest_status == "BLOCKED_UNATTESTED_EMPTY_CHANGE_LIST"

    sourced_zero = tmp_path / "sourced_zero.json"
    sourced_zero.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-07-15",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-announcements-2026-07-09-to-2026-07-15",
                "verified_at_utc": "2026-07-14T19:00:00Z",
                "zero_changes_verified": True,
                "changes": [],
            }
        ),
        encoding="utf-8",
    )
    m_zero = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 7, 15),
        constituent_changes_path=sourced_zero,
    )
    assert m_zero.eligible_for_live_capture is True
    assert m_zero.manifest_status == "VERIFIED_PIT_MANIFEST_WITH_SOURCED_ZERO_CHANGES"
    assert m_zero.constituent_issuer_count == 497

    # 3. Causal announcement guard: effective before cutoff but announced AFTER freeze_cutoff_utc -> blocked!
    bad_delta_path = tmp_path / "bad_delta.json"
    bad_delta_path.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-10-31",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-announcements-2026-07-09-to-2026-10-31",
                "verified_at_utc": "2026-10-07T19:00:00Z",
                "changes": [
                    {
                        "action": "add",
                        "ticker": "PLTR",
                        "sec_cik": "0001321655",
                        "company_name": "Palantir Technologies Inc.",
                        "sector": "Information Technology",
                        "announced_at_utc": "2026-10-07T19:50:00Z",  # After 19:40Z freeze!
                        "effective_from_utc": "2026-10-08T04:00:00Z",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    m_lookahead = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 10, 8),
        constituent_changes_path=bad_delta_path,
    )
    assert m_lookahead.eligible_for_live_capture is False
    assert m_lookahead.manifest_status == "BLOCKED_UNANNOUNCED_EFFECTIVE_CHANGE_AT_FREEZE"

    # 4. Valid causally announced delta (`add` + `remove`) -> verified post-archive manifest distinct from zero-change status
    good_delta_path = tmp_path / "good_delta.json"
    good_delta_path.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-10-31",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-announcements-2026-07-09-to-2026-10-31",
                "verified_at_utc": "2026-10-07T19:00:00Z",
                "changes": [
                    {
                        "action": "remove",
                        "ticker": "IBM",
                        "announced_at_utc": "2026-09-05T21:15:00Z",
                        "effective_from_utc": "2026-09-21T04:00:00Z",
                    },
                    {
                        "action": "add",
                        "ticker": "NEWX",
                        "sec_cik": "0001999999",
                        "company_name": "NewCorp Holdings Inc.",
                        "sector": "Information Technology",
                        "announced_at_utc": "2026-09-05T21:15:00Z",
                        "effective_from_utc": "2026-09-21T04:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m_ext = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 10, 8),
        constituent_changes_path=good_delta_path,
    )
    assert m_ext.eligible_for_live_capture is True
    assert m_ext.manifest_status == "VERIFIED_PIT_MANIFEST_WITH_DATED_DELTAS"
    new_c, _, _ = m_ext.resolve_ticker("NEWX")
    assert new_c is not None and new_c.issuer_id == "cik:0001999999"
    assert m_ext.resolve_ticker("IBM")[0] is None


def test_raw_archiver_opra_sip_parsers_and_20_session_synthetic_coverage_check(tmp_path: Path) -> None:
    """End-to-end offline test of raw payload archiving, indicative rejection, reconnect duplicates, and 20-session D2 check."""
    cal = xcals.get_calendar("XNYS")
    sessions_20 = [s.date() for s in cal.sessions_in_range("2026-06-08", "2026-07-08")][:20]
    assert len(sessions_20) == 20

    entry_day_1 = sessions_20[2]  # Peak day with 5 eligible Arm D stocks (>= 5 eligible threshold!)
    prior_day_1 = cal.previous_session(entry_day_1).date()
    entry_day_2 = sessions_20[7]  # Mixed day: indicative feed, unconfirmed calendar, news-only, pre-close wire
    prior_day_2 = cal.previous_session(entry_day_2).date()

    manifest = build_sp500_prospective_manifest(entry_session_date=sessions_20[-1])
    assert manifest.eligible_for_live_capture is True

    # Verify raw payload archiver writes bytes + SHA-256 receipt cleanly
    sample_raw = json.dumps({"feed": "opra", "snapshots": {}}).encode("utf-8")
    rec_meta = archive_raw_capture_payload(
        archive_dir=tmp_path / "raw_archive",
        category="opra_snapshots",
        record_id="AAPL-closing-p1",
        raw_bytes=sample_raw,
        local_receipt_utc=datetime(2026, 6, 9, 19, 59, 50, tzinfo=UTC),
        request_uri="https://data.alpaca.markets/v1beta1/options/snapshots/AAPL?feed=opra",
    )
    assert len(rec_meta["payload_sha256"]) == 64

    # Verify `feed="indicative"` OPRA payload is strictly disqualified (`0` quotes emitted)
    ind_qs, ind_diag = parse_alpaca_opra_snapshot_payload(
        json.dumps(
            {
                "feed": "indicative",
                "snapshots": {
                    "AAPL260619C00200000": {"latestQuote": {"bp": 3.0, "ap": 3.2, "bs": 10, "as": 12, "t": "2026-06-09T19:59:30Z"}}
                },
            }
        ).encode("utf-8"),
        expected_underlying="AAPL",
        underlying_issuer_id="cik:0000320193",
        local_receipt_utc=datetime(2026, 6, 9, 19, 59, 31, tzinfo=UTC),
    )
    assert ind_qs == []
    assert ind_diag["status"] == "disqualified_non_opra_feed"

    # Verify `feed="iex"` SIP payload is strictly disqualified
    iex_sp, iex_diag = parse_alpaca_sip_quotes_payload(
        json.dumps({"feed": "iex", "quotes": {"AAPL": {"bp": 199.9, "ap": 200.1, "bs": 5, "as": 5, "t": "2026-06-09T19:59:30Z"}}}).encode(
            "utf-8"
        ),
        issuer_id_by_ticker={"AAPL": "cik:0000320193"},
        local_receipt_utc=datetime(2026, 6, 9, 19, 59, 31, tzinfo=UTC),
    )
    assert iex_sp == []
    assert iex_diag["status"] == "disqualified_non_sip_feed"

    # Pick 5 verified S&P 500 constituents for Session 1 (`>= 5` eligible stocks in Arm A/B/C/D)
    five_tickers = ("AAPL", "MSFT", "AMZN", "NVDA", "META")
    for t in five_tickers:
        assert manifest.resolve_ticker(t)[0] is not None, t

    exp_1 = entry_day_1 + timedelta(days=7)  # 7 calendar days DTE (`1 <= DTE <= 14`)
    exp_1_yy = exp_1.strftime("%y%m%d")
    p1_close_str = f"{prior_day_1.isoformat()}T19:59:40Z"
    p1_rec_early = f"{prior_day_1.isoformat()}T19:59:41Z"
    p1_rec_late = f"{prior_day_1.isoformat()}T19:59:49Z"
    p1_rel_str = f"{prior_day_1.isoformat()}T20:15:00Z"
    p1_8k_rec = f"{prior_day_1.isoformat()}T20:16:00Z"

    scheduled_calendar = []
    sec_8k_filings = []
    tf_news_relay = []
    raw_opra_captures = []
    raw_sip_captures = []
    bars = []

    for idx_t, tkr in enumerate(five_tickers, start=1):
        c_obj = manifest.resolve_ticker(tkr)[0]
        assert c_obj is not None
        scheduled_calendar.append(
            {
                "event_id": f"cal:{tkr}:{entry_day_1.isoformat()}",
                "ticker": tkr,
                "entry_session_date": entry_day_1.isoformat(),
                "calendar_first_seen_utc": f"{prior_day_1.isoformat()}T14:00:00Z",
                "scheduled_release_utc": p1_rel_str,
            }
        )
        sec_8k_filings.append(
            {
                "ticker": tkr,
                "entry_session_date": entry_day_1.isoformat(),
                "item_codes": "2.02,9.01",
                "accepted_at_utc": p1_rel_str,
                "local_receipt_utc": p1_8k_rec,
            }
        )
        tf_news_relay.append(
            {
                "event_id": f"news:{tkr}:1",
                "ticker": tkr,
                "entry_session_date": entry_day_1.isoformat(),
                "published_at_utc": p1_rel_str,
                "local_receipt_utc": p1_8k_rec,
                "headline": f"{tkr} Reports Q2 Earnings Beat",
            }
        )
        opra_payload = {
            "feed": "opra",
            "snapshots": {
                f"{tkr}{exp_1_yy}C00100000": {
                    "multiplier": 100,
                    "is_standard": True,
                    "is_adjusted": False,
                    "latestQuote": {"bp": 2.90, "ap": 3.10, "bs": 15, "as": 20, "t": p1_close_str, "qid": f"c-{tkr}"},
                },
                f"{tkr}{exp_1_yy}P00100000": {
                    "multiplier": 100,
                    "is_standard": True,
                    "is_adjusted": False,
                    "latestQuote": {"bp": 2.90, "ap": 3.10, "bs": 12, "as": 18, "t": p1_close_str, "qid": f"p-{tkr}"},
                },
                "BAD_OCC_SYMBOL": {"latestQuote": {"bp": 1.0, "ap": 1.1, "bs": 1, "as": 1, "t": "not-a-timestamp"}},
            },
        }
        # Simulate reconnect duplicate capture (late receipt pushed BEFORE early receipt -> earliest must win!)
        raw_opra_captures.append({"underlying_ticker": tkr, "local_receipt_utc": p1_rec_late, "payload": opra_payload})
        raw_opra_captures.append({"underlying_ticker": tkr, "local_receipt_utc": p1_rec_early, "payload": opra_payload})

        raw_sip_captures.append(
            {
                "local_receipt_utc": p1_rec_early,
                "payload": {
                    "feed": "sip",
                    "quotes": {tkr: {"bp": 99.95, "ap": 100.05, "bs": 10, "as": 10, "t": p1_close_str}},
                },
            }
        )
        bars.extend(
            [
                {
                    "ticker": tkr,
                    "session_date": prior_day_1.isoformat(),
                    "open_price": 99.0,
                    "close_price": 100.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": f"{prior_day_1.isoformat()}T13:31:00Z",
                    "close_available_at_utc": f"{prior_day_1.isoformat()}T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
                {
                    "ticker": tkr,
                    "session_date": entry_day_1.isoformat(),
                    "open_price": 100.0 + idx_t * 2.0,
                    "close_price": 101.0 + idx_t * 2.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": f"{entry_day_1.isoformat()}T13:31:00Z",
                    "close_available_at_utc": f"{entry_day_1.isoformat()}T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
            ]
        )

    # Add Session 2 edge cases to verify complete denominator preservation (`D2`):
    # (a) ORCL: scheduled calendar only, unconfirmed -> kept in denominator (`calendar_only_unconfirmed`)
    # (b) CRM: confirmed 8-K + bars, but OPRA returned `feed="indicative"` -> Arm A/C eligible, Arm B/D ineligible!
    scheduled_calendar.extend(
        [
            {
                "event_id": f"cal:ORCL:{entry_day_2.isoformat()}",
                "ticker": "ORCL",
                "entry_session_date": entry_day_2.isoformat(),
                "calendar_first_seen_utc": f"{prior_day_2.isoformat()}T14:00:00Z",
                "scheduled_release_utc": f"{prior_day_2.isoformat()}T20:10:00Z",
            },
            {
                "event_id": f"cal:CRM:{entry_day_2.isoformat()}",
                "ticker": "CRM",
                "entry_session_date": entry_day_2.isoformat(),
                "calendar_first_seen_utc": f"{prior_day_2.isoformat()}T14:00:00Z",
                "scheduled_release_utc": f"{prior_day_2.isoformat()}T20:10:00Z",
            },
        ]
    )
    crm_c = manifest.resolve_ticker("CRM")[0]
    assert crm_c is not None
    sec_8k_filings.append(
        {
            "ticker": "CRM",
            "entry_session_date": entry_day_2.isoformat(),
            "item_codes": "2.02",
            "accepted_at_utc": f"{prior_day_2.isoformat()}T20:10:00Z",
            "local_receipt_utc": f"{prior_day_2.isoformat()}T20:11:00Z",
        }
    )
    raw_opra_captures.append(
        {
            "underlying_ticker": "CRM",
            "local_receipt_utc": f"{prior_day_2.isoformat()}T19:59:45Z",
            "payload": {"feed": "indicative", "snapshots": {}},
        }
    )
    bars.extend(
        [
            {
                "ticker": "CRM",
                "session_date": prior_day_2.isoformat(),
                "open_price": 250.0,
                "close_price": 250.0,
                "price_basis": "raw_as_traded",
                "issuer_id": crm_c.issuer_id,
                "open_available_at_utc": f"{prior_day_2.isoformat()}T13:31:00Z",
                "close_available_at_utc": f"{prior_day_2.isoformat()}T20:15:00Z",
                "clock_semantics": "prospective_local_receipt",
            },
            {
                "ticker": "CRM",
                "session_date": entry_day_2.isoformat(),
                "open_price": 260.0,
                "close_price": 261.0,
                "price_basis": "raw_as_traded",
                "issuer_id": crm_c.issuer_id,
                "open_available_at_utc": f"{entry_day_2.isoformat()}T13:31:00Z",
                "close_available_at_utc": f"{entry_day_2.isoformat()}T20:15:00Z",
                "clock_semantics": "prospective_local_receipt",
            },
        ]
    )

    vix_observations = [
        {
            "session_date": prior_day_1.isoformat(),
            "vix_close": 16.0,
            "vix3m_close": 18.0,
            "available_at_utc": f"{prior_day_1.isoformat()}T20:30:00Z",
            "clock_semantics": "prospective_local_receipt",
        },
        {
            "session_date": prior_day_2.isoformat(),
            "vix_close": 17.0,
            "vix3m_close": 18.5,
            "available_at_utc": f"{prior_day_2.isoformat()}T20:30:00Z",
            "clock_semantics": "prospective_local_receipt",
        },
    ]

    bundle = {
        "decision_sessions": [d.isoformat() for d in sessions_20],
        "scheduled_calendar": scheduled_calendar,
        "sec_8k_filings": sec_8k_filings,
        "tf_news_relay": tf_news_relay,
        "raw_opra_captures": raw_opra_captures,
        "raw_sip_captures": raw_sip_captures,
        "bars": bars,
        "corporate_actions": [],
        "vix_observations": vix_observations,
    }

    # Verify OutcomeBlindnessViolationError if someone passes return outcomes into D2 coverage check!
    with pytest.raises(OutcomeBlindnessViolationError):
        evaluate_prospective_capture_check(bundle={**bundle, "outcomes": []})

    # Verify passing a single manifest to a 20-session grid is strictly rejected (P1 #1)
    with pytest.raises(ValueError, match="Single manifest"):
        evaluate_prospective_capture_check(bundle=bundle, manifest=manifest)

    out_dir_1 = tmp_path / "cov1"
    rep1 = evaluate_prospective_capture_check(
        bundle=bundle,
        expected_session_count=20,
        output_dir=out_dir_1,
    )

    assert rep1["outcomes_read"] is False
    assert rep1["broker_enabled"] is False
    assert rep1["n1_first_captured_event_verification"]["verified"] is True
    assert len(rep1["manifests_by_session_sha256"]) == 20

    ds = rep1["decision_session_summary"]
    ev = rep1["event_denominator_and_quote_coverage"]
    assert ds["total_decision_sessions"] == 20
    assert ds["sessions_ge_5_eligible_arm_a"] == 1
    assert ds["sessions_1_to_4_eligible_arm_a"] == 1  # CRM on Session 2
    assert ds["sessions_0_eligible_arm_a"] == 18
    assert ds["sessions_ge_5_eligible_arm_b_options"] == 1
    assert ds["sessions_0_eligible_arm_b_options"] == 19

    # Complete denominator: all 7 scheduled events (5 full + 1 CRM missing OPRA + 1 ORCL unconfirmed) preserved!
    assert ev["total_scheduled_and_captured_events"] == 7
    assert ev["confirmed_overnight_events"] == 6
    assert ev["events_with_usable_straddle_quotes"] == 5
    assert ev["confirmed_events_with_usable_straddle_quotes"] == 5
    assert math.isclose(ev["usable_quote_pct_of_confirmed_overnight"], 500.0 / 6.0, abs_tol=1e-9)
    assert ev["eligible_arm_a_count"] == 6
    assert ev["eligible_arm_b_count"] == 5
    assert ev["eligible_arm_c_count"] == 6
    assert ev["eligible_arm_d_count"] == 5
    assert rep1["capture_feed_diagnostics"]["opra_disqualified_non_opra_pages"] == 1

    # Verify reconnect duplicate selected earliest valid local_receipt_utc (`p1_rec_early`)
    saved_rows = [
        json.loads(line) for line in (out_dir_1 / "prospective_feature_rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    aapl_row = next(r for r in saved_rows if r["ticker"] == "AAPL")
    assert aapl_row["call_receipt_utc"].startswith(prior_day_1.isoformat() + "T19:59:41")
    assert aapl_row["put_receipt_utc"].startswith(prior_day_1.isoformat() + "T19:59:41")

    # Verify CLI `replay-prospective` produces byte-identical SHA-256 digests
    bundle_path = tmp_path / "bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    out_dir_2 = tmp_path / "cov2"
    rc = cli_main(
        [
            "replay-prospective",
            "--input",
            str(bundle_path),
            "--entry-session-date",
            sessions_20[-1].isoformat(),
            "--output-dir",
            str(out_dir_2),
        ]
    )
    assert rc == 0
    rep2 = json.loads((out_dir_2 / "prospective_coverage_check_report.json").read_text(encoding="utf-8"))
    assert rep2["report_sha256"] == rep1["report_sha256"]
    assert rep2["feature_rows_jsonl_sha256"] == rep1["feature_rows_jsonl_sha256"]

    # Verify full input-order invariance across reversed arrays
    reversed_bundle = {
        **bundle,
        "scheduled_calendar": list(reversed(scheduled_calendar)),
        "sec_8k_filings": list(reversed(sec_8k_filings)),
        "tf_news_relay": list(reversed(tf_news_relay)),
        "raw_opra_captures": list(reversed(raw_opra_captures)),
        "raw_sip_captures": list(reversed(raw_sip_captures)),
    }
    rep_rev = evaluate_prospective_capture_check(bundle=reversed_bundle, expected_session_count=20)
    assert rep_rev["feature_rows_jsonl_sha256"] == rep1["feature_rows_jsonl_sha256"]
    assert rep_rev["report_sha256"] == rep1["report_sha256"]


def test_prospective_relay_wire_vs_8k_causality_dual_class_isolation_and_redaction(tmp_path: Path) -> None:
    """Verify wire receipts never mask missing/delayed 8-Ks, commentary wires don't block valid 8-Ks, and GOOG != GOOGL."""
    manifest = build_sp500_prospective_manifest(entry_session_date=date(2026, 7, 8))
    assert manifest.eligible_for_live_capture is True

    # 1. Credential redaction on archive receipt sidecar
    rec = archive_raw_capture_payload(
        archive_dir=tmp_path / "redact_check",
        category="opra_snapshots",
        record_id="r1",
        raw_bytes=b"{}",
        local_receipt_utc=datetime(2026, 7, 7, 19, 59, 0, tzinfo=UTC),
        request_uri="https://user:secretpass@data.alpaca.markets/v1beta1/options/snapshots/AAPL?feed=opra&api_key=TOPSECRET",
    )
    assert "secretpass" not in rec["request_uri"]
    assert "TOPSECRET" not in rec["request_uri"]
    assert "feed=opra" in rec["request_uri"]
    assert "api_key=REDACTED" in rec["request_uri"]

    # 2. Causal separation of wire timing vs SEC 8-K confirmation on 2026-07-08 (prior session 2026-07-07):
    # - AAPL: timely wire at 20:05Z, but 8-K accepted at 14:00Z AFTER 09:35 EDT (13:35Z) -> delayed_receipt_after_cutoff!
    # - MSFT: timely wire at 20:05Z, 8-K at 20:30Z with missing local_receipt_utc=None -> missing_prospective_local_receipt!
    # - NVDA: non-confirming commentary wire + valid overnight 8-K at 20:30Z -> eligible_window!
    # - GOOGL: dual-class issuer with GOOG calendar duplicate (missing seen_utc) + GOOG-only OPRA quotes -> GOOGL has no_quotes!
    aapl_c = manifest.resolve_ticker("AAPL")[0]
    msft_c = manifest.resolve_ticker("MSFT")[0]
    nvda_c = manifest.resolve_ticker("NVDA")[0]
    googl_c = manifest.resolve_ticker("GOOGL")[0]
    assert aapl_c and msft_c and nvda_c and googl_c

    bars = []
    for tkr, c_obj in (("AAPL", aapl_c), ("MSFT", msft_c), ("NVDA", nvda_c), ("GOOGL", googl_c)):
        bars.extend(
            [
                {
                    "ticker": tkr,
                    "session_date": "2026-07-07",
                    "open_price": 100.0,
                    "close_price": 100.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": "2026-07-07T13:31:00Z",
                    "close_available_at_utc": "2026-07-07T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
                {
                    "ticker": tkr,
                    "session_date": "2026-07-08",
                    "open_price": 105.0,
                    "close_price": 106.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": "2026-07-08T13:31:00Z",
                    "close_available_at_utc": "2026-07-08T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
            ]
        )

    bundle = {
        "decision_sessions": ["2026-07-08"],
        "scheduled_calendar": [
            # Duplicate GOOG row with None calendar_first_seen_utc MUST NOT overwrite valid GOOGL timestamp!
            {"event_id": "cal:GOOG", "ticker": "GOOG", "entry_session_date": "2026-07-08", "calendar_first_seen_utc": None},
            {
                "event_id": "cal:GOOGL",
                "ticker": "GOOGL",
                "entry_session_date": "2026-07-08",
                "calendar_first_seen_utc": "2026-07-07T14:00:00Z",
            },
            {
                "event_id": "cal:AAPL",
                "ticker": "AAPL",
                "entry_session_date": "2026-07-08",
                "calendar_first_seen_utc": "2026-07-07T14:00:00Z",
            },
            {
                "event_id": "cal:MSFT",
                "ticker": "MSFT",
                "entry_session_date": "2026-07-08",
                "calendar_first_seen_utc": "2026-07-07T14:00:00Z",
            },
            {
                "event_id": "cal:NVDA",
                "ticker": "NVDA",
                "entry_session_date": "2026-07-08",
                "calendar_first_seen_utc": "2026-07-07T14:00:00Z",
            },
        ],
        "sec_8k_filings": [
            {
                "ticker": "AAPL",
                "entry_session_date": "2026-07-08",
                "item_codes": "2.02",
                "accepted_at_utc": "2026-07-08T14:00:00Z",  # After 13:35Z cutoff!
                "local_receipt_utc": "2026-07-08T14:00:02Z",
            },
            {
                "ticker": "MSFT",
                "entry_session_date": "2026-07-08",
                "item_codes": "2.02",
                "accepted_at_utc": "2026-07-07T20:30:00Z",
                "local_receipt_utc": None,  # Missing local receipt!
            },
            {
                "ticker": "NVDA",
                "entry_session_date": "2026-07-08",
                "item_codes": "2.02",
                "accepted_at_utc": "2026-07-07T20:30:00Z",
                "local_receipt_utc": "2026-07-07T20:30:02Z",
            },
            {
                "ticker": "GOOGL",
                "entry_session_date": "2026-07-08",
                "item_codes": "2.02",
                "accepted_at_utc": "2026-07-07T20:30:00Z",
                "local_receipt_utc": "2026-07-07T20:30:02Z",
            },
        ],
        "tf_news_relay": [
            {
                "event_id": "w-aapl",
                "ticker": "AAPL",
                "entry_session_date": "2026-07-08",
                "published_at_utc": "2026-07-07T20:05:00Z",
                "local_receipt_utc": "2026-07-07T20:05:01Z",
                "headline": "AAPL Reports Q3 Earnings Beat",
            },
            {
                "event_id": "w-msft",
                "ticker": "MSFT",
                "entry_session_date": "2026-07-08",
                "published_at_utc": "2026-07-07T20:05:00Z",
                "local_receipt_utc": "2026-07-07T20:05:01Z",
                "headline": "MSFT Reports Q4 Earnings Beat",
            },
            {
                "event_id": "w-nvda-commentary",
                "ticker": "NVDA",
                "entry_session_date": "2026-07-08",
                "published_at_utc": "2026-07-07T20:01:00Z",
                "local_receipt_utc": "2026-07-07T20:01:01Z",
                "headline": "3 Things To Look For In Nvidia's Upcoming Earnings Report",
            },
        ],
        # Supply GOOG (Class C) option quotes & spot; must NOT cross-contaminate GOOGL (Class A)!
        "raw_opra_captures": [
            {
                "underlying_ticker": "GOOG",
                "local_receipt_utc": "2026-07-07T19:59:45Z",
                "payload": {
                    "feed": "opra",
                    "snapshots": {
                        "GOOG260717C00180000": {"latestQuote": {"bp": 3.0, "ap": 3.2, "bs": 10, "as": 10, "t": "2026-07-07T19:59:40Z"}},
                        "GOOG260717P00180000": {"latestQuote": {"bp": 3.0, "ap": 3.2, "bs": 10, "as": 10, "t": "2026-07-07T19:59:40Z"}},
                    },
                },
            }
        ],
        "raw_sip_captures": [
            {
                "local_receipt_utc": "2026-07-07T19:59:45Z",
                "payload": {"feed": "sip", "quotes": {"GOOG": {"bp": 179.9, "ap": 180.1, "bs": 5, "as": 5, "t": "2026-07-07T19:59:40Z"}}},
            }
        ],
        "bars": bars,
        "corporate_actions": [],
        "vix_observations": [],
    }

    out_c = tmp_path / "causal_out"
    evaluate_prospective_capture_check(bundle=bundle, manifest=manifest, output_dir=out_c)
    rows_by_tkr = {
        r["ticker"]: r
        for r in (
            json.loads(line) for line in (out_c / "prospective_feature_rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
        )
    }

    assert rows_by_tkr["AAPL"]["event_status"] == "delayed_receipt_after_cutoff"
    assert rows_by_tkr["AAPL"]["eligible_arm_a"] is False

    assert rows_by_tkr["MSFT"]["event_status"] == "missing_prospective_local_receipt"
    assert rows_by_tkr["MSFT"]["eligible_arm_a"] is False

    assert rows_by_tkr["NVDA"]["event_status"] == "eligible_window"
    assert rows_by_tkr["NVDA"]["eligible_arm_a"] is True

    assert rows_by_tkr["GOOGL"]["event_id"] == "cal:GOOGL"
    assert rows_by_tkr["GOOGL"]["event_status"] == "eligible_window"
    assert rows_by_tkr["GOOGL"]["options_status"] == "no_option_quotes"
    assert rows_by_tkr["GOOGL"]["eligible_arm_b"] is False


def _build_five_stock_single_session_bundle(entry_day: date, prior_day: date) -> dict[str, Any]:
    """Helper constructing a 5-stock S&P 500 single-session prospective bundle (`AAPL`, `MSFT`, `AMZN`, `NVDA`, `META`)."""
    man = build_sp500_prospective_manifest(entry_session_date=entry_day)
    assert man.eligible_for_live_capture is True
    exp_d = entry_day + timedelta(days=7)
    exp_yy = exp_d.strftime("%y%m%d")
    close_str = f"{prior_day.isoformat()}T19:59:40Z"
    rec_str = f"{prior_day.isoformat()}T19:59:41Z"
    rel_str = f"{prior_day.isoformat()}T20:15:00Z"
    rel_rec_str = f"{prior_day.isoformat()}T20:16:00Z"

    sched = []
    filings = []
    opra_caps = []
    sip_caps = []
    bars = []

    for idx, tkr in enumerate(("AAPL", "MSFT", "AMZN", "NVDA", "META"), start=1):
        c_obj = man.resolve_ticker(tkr)[0]
        assert c_obj is not None
        sched.append(
            {
                "event_id": f"cal:{tkr}:{entry_day.isoformat()}",
                "ticker": tkr,
                "entry_session_date": entry_day.isoformat(),
                "calendar_first_seen_utc": f"{prior_day.isoformat()}T14:00:00Z",
                "scheduled_release_utc": rel_str,
            }
        )
        filings.append(
            {
                "ticker": tkr,
                "entry_session_date": entry_day.isoformat(),
                "item_codes": "2.02,9.01",
                "accepted_at_utc": rel_str,
                "local_receipt_utc": rel_rec_str,
            }
        )
        opra_caps.append(
            {
                "underlying_ticker": tkr,
                "local_receipt_utc": rec_str,
                "payload": {
                    "feed": "opra",
                    "snapshots": {
                        f"{tkr}{exp_yy}C00100000": {
                            "multiplier": 100,
                            "is_standard": True,
                            "is_adjusted": False,
                            "latestQuote": {"bp": 2.90, "ap": 3.10, "bs": 15, "as": 20, "t": close_str, "qid": f"c-{tkr}"},
                        },
                        f"{tkr}{exp_yy}P00100000": {
                            "multiplier": 100,
                            "is_standard": True,
                            "is_adjusted": False,
                            "latestQuote": {"bp": 2.90, "ap": 3.10, "bs": 12, "as": 18, "t": close_str, "qid": f"p-{tkr}"},
                        },
                    },
                },
            }
        )
        sip_caps.append(
            {
                "local_receipt_utc": rec_str,
                "payload": {
                    "feed": "sip",
                    "quotes": {tkr: {"bp": 99.95, "ap": 100.05, "bs": 10, "as": 10, "t": close_str}},
                },
            }
        )
        bars.extend(
            [
                {
                    "ticker": tkr,
                    "session_date": prior_day.isoformat(),
                    "open_price": 99.0,
                    "close_price": 100.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": f"{prior_day.isoformat()}T13:31:00Z",
                    "close_available_at_utc": f"{prior_day.isoformat()}T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
                {
                    "ticker": tkr,
                    "session_date": entry_day.isoformat(),
                    "open_price": 100.0 + idx * 2.0,
                    "close_price": 101.0 + idx * 2.0,
                    "price_basis": "raw_as_traded",
                    "issuer_id": c_obj.issuer_id,
                    "open_available_at_utc": f"{entry_day.isoformat()}T13:31:00Z",
                    "close_available_at_utc": f"{entry_day.isoformat()}T20:15:00Z",
                    "clock_semantics": "prospective_local_receipt",
                },
            ]
        )

    return {
        "decision_sessions": [entry_day.isoformat()],
        "scheduled_calendar": sched,
        "sec_8k_filings": filings,
        "tf_news_relay": [],
        "raw_opra_captures": opra_caps,
        "raw_sip_captures": sip_caps,
        "bars": bars,
        "corporate_actions": [],
        "vix_observations": [
            {
                "session_date": prior_day.isoformat(),
                "vix_close": 16.0,
                "vix3m_close": 18.0,
                "available_at_utc": f"{prior_day.isoformat()}T20:30:00Z",
                "clock_semantics": "prospective_local_receipt",
            }
        ],
    }


def test_codex_p1_session_bound_manifests_xnys_grid_and_out_of_grid_rejection(tmp_path: Path) -> None:
    """Codex P1 (#1): Bind each event to its own session's frozen manifest; validate full XNYS grid and reject out-of-grid events."""
    m_jul8 = build_sp500_prospective_manifest(entry_session_date=date(2026, 7, 8))
    assert m_jul8.eligible_for_live_capture is True

    # 1. July 8 roster MUST NOT confirm a December 1 AAPL event
    dec1_bundle = {
        "decision_sessions": ["2026-12-01"],
        "scheduled_calendar": [
            {
                "event_id": "cal:AAPL:2026-12-01",
                "ticker": "AAPL",
                "entry_session_date": "2026-12-01",
                "calendar_first_seen_utc": "2026-11-30T14:00:00Z",
            }
        ],
        "sec_8k_filings": [
            {
                "ticker": "AAPL",
                "entry_session_date": "2026-12-01",
                "item_codes": "2.02",
                "accepted_at_utc": "2026-11-30T21:15:00Z",
                "local_receipt_utc": "2026-11-30T21:15:02Z",
            }
        ],
        "tf_news_relay": [],
        "raw_opra_captures": [],
        "raw_sip_captures": [],
        "bars": [],
        "corporate_actions": [],
        "vix_observations": [],
    }
    with pytest.raises(ValueError, match="Single manifest for 2026-07-08"):
        evaluate_prospective_capture_check(bundle=dec1_bundle, manifest=m_jul8)

    # Automatic per-session manifest construction also blocks Dec 1 without a verified post-July delta!
    with pytest.raises(ValueError, match="BLOCKED_POST_ARCHIVE_GAP_REQUIRES_DATED_DELTA"):
        evaluate_prospective_capture_check(bundle=dec1_bundle)

    # 2. One-day reporting grid (`2026-07-08`) MUST reject out-of-grid events (`2026-12-01` or `2026-07-07`)
    mixed_grid_bundle = {
        **dec1_bundle,
        "decision_sessions": ["2026-07-08"],
    }
    with pytest.raises(ValueError, match="falls outside declared session grid"):
        evaluate_prospective_capture_check(bundle=mixed_grid_bundle, manifest=m_jul8)

    # 3. Gapped XNYS grid (`2026-06-08` and `2026-07-08` skipping 18 sessions) MUST be rejected
    with pytest.raises(ValueError, match="skips XNYS trading sessions"):
        evaluate_prospective_capture_check(
            bundle={**dec1_bundle, "decision_sessions": ["2026-06-08", "2026-07-08"], "scheduled_calendar": [], "sec_8k_filings": []}
        )

    # 4. CLI `replay-prospective` defaults to 20-session XNYS grid and rejects a 1-day grid unless `--expected-sessions 1`
    one_day_bundle = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))
    one_day_path = tmp_path / "one_day.json"
    one_day_path.write_text(json.dumps(one_day_bundle), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 20-session XNYS decision grid"):
        cli_main(["replay-prospective", "--input", str(one_day_path), "--entry-session-date", "2026-07-08"])
    assert (
        cli_main(["replay-prospective", "--input", str(one_day_path), "--expected-sessions", "1", "--entry-session-date", "2026-07-08"])
        == 0
    )

    # 5. Per-session manifest binding across a mid-window constituent change (`2026-09-18` Fri -> `2026-09-21` Mon)
    delta_path = tmp_path / "sep_delta.json"
    delta_path.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-09-30",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-rebalance-2026q3",
                "verified_at_utc": "2026-09-17T19:00:00Z",
                "changes": [
                    {
                        "action": "remove",
                        "ticker": "IBM",
                        "announced_at_utc": "2026-09-05T21:15:00Z",
                        "effective_from_utc": "2026-09-21T04:00:00Z",
                    },
                    {
                        "action": "add",
                        "ticker": "NEWX",
                        "sec_cik": "0001999999",
                        "company_name": "NewCorp Holdings Inc.",
                        "sector": "Information Technology",
                        "announced_at_utc": "2026-09-05T21:15:00Z",
                        "effective_from_utc": "2026-09-21T04:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    rebalance_bundle = {
        "decision_sessions": ["2026-09-18", "2026-09-21"],
        "scheduled_calendar": [
            {"event_id": "ibm-fri", "ticker": "IBM", "entry_session_date": "2026-09-18", "calendar_first_seen_utc": "2026-09-17T14:00:00Z"},
            {
                "event_id": "newx-fri",
                "ticker": "NEWX",
                "entry_session_date": "2026-09-18",
                "calendar_first_seen_utc": "2026-09-17T14:00:00Z",
            },
            {"event_id": "ibm-mon", "ticker": "IBM", "entry_session_date": "2026-09-21", "calendar_first_seen_utc": "2026-09-18T14:00:00Z"},
            {
                "event_id": "newx-mon",
                "ticker": "NEWX",
                "entry_session_date": "2026-09-21",
                "calendar_first_seen_utc": "2026-09-18T14:00:00Z",
            },
        ],
        "sec_8k_filings": [],
        "tf_news_relay": [],
        "raw_opra_captures": [],
        "raw_sip_captures": [],
        "bars": [],
        "corporate_actions": [],
        "vix_observations": [],
    }
    out_reb = tmp_path / "reb_out"
    rep_reb = evaluate_prospective_capture_check(
        bundle=rebalance_bundle,
        constituent_changes_path=delta_path,
        output_dir=out_reb,
    )
    reb_rows = [
        json.loads(line) for line in (out_reb / "prospective_feature_rows.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    # On 2026-09-18 only IBM is in S&P 500; on 2026-09-21 only NEWX is in S&P 500!
    assert [(r["entry_session_date"], r["ticker"]) for r in reb_rows] == [
        ("2026-09-18", "IBM"),
        ("2026-09-21", "NEWX"),
    ]
    assert rep_reb["manifests_by_session_sha256"]["2026-09-18"] != rep_reb["manifests_by_session_sha256"]["2026-09-21"]


def test_codex_p1_explicit_sec_item_202_and_strict_opra_contract_metadata(tmp_path: Path) -> None:
    """Codex P1 (#3 & #4): Require explicit parsed SEC Item 2.02 and verified strict-type OPRA contract metadata."""
    base = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))
    # Add ORCL unconfirmed + CRM 8-K without quotes (matching 7-event layout)
    base_sched = list(base["scheduled_calendar"])
    base_sched.extend(
        [
            {
                "event_id": "cal:ORCL",
                "ticker": "ORCL",
                "entry_session_date": "2026-07-08",
                "calendar_first_seen_utc": "2026-07-07T14:00:00Z",
            },
            {"event_id": "cal:CRM", "ticker": "CRM", "entry_session_date": "2026-07-08", "calendar_first_seen_utc": "2026-07-07T14:00:00Z"},
        ]
    )
    base_8k = list(base["sec_8k_filings"])
    base_8k.append(
        {
            "ticker": "CRM",
            "entry_session_date": "2026-07-08",
            "item_codes": "2.02",
            "accepted_at_utc": "2026-07-07T20:15:00Z",
            "local_receipt_utc": "2026-07-07T20:16:00Z",
        }
    )

    # 1. Remove `item_codes` (or supply null, empty, non-2.02, substring "12.02", float 2.02, non-8K form_type) across all 6 filings
    bad_variants: list[dict[str, Any]] = [
        {},  # omitted item_codes
        {"item_codes": None},
        {"item_codes": ""},
        {"item_codes": "5.02,9.01"},
        {"item_codes": "12.02"},
        {"item_codes": 2.02},  # non-string float
    ]
    stripped_filings = []
    for idx, f_orig in enumerate(base_8k):
        f_copy = {k: v for k, v in f_orig.items() if k != "item_codes"}
        f_copy.update(bad_variants[idx % len(bad_variants)])
        stripped_filings.append(f_copy)

    rep_no_202 = evaluate_prospective_capture_check(bundle={**base, "scheduled_calendar": base_sched, "sec_8k_filings": stripped_filings})
    ev_no_202 = rep_no_202["event_denominator_and_quote_coverage"]
    # All 7 scheduled events stay in denominator, 0 confirmed, 0 eligible in every arm!
    assert ev_no_202["total_scheduled_and_captured_events"] == 7
    assert ev_no_202["confirmed_overnight_events"] == 0
    assert ev_no_202["eligible_arm_a_count"] == 0
    assert ev_no_202["eligible_arm_b_count"] == 0
    assert ev_no_202["eligible_arm_c_count"] == 0
    assert ev_no_202["eligible_arm_d_count"] == 0
    assert rep_no_202["capture_feed_diagnostics"]["rejected_missing_or_non_202_sec_filings"] == 6

    # 2. Malformed contract metadata: string multiplier "10" and string is_adjusted "true" MUST reject all 5 options!
    bad_meta_caps = []
    for cap in base["raw_opra_captures"]:
        snaps = {}
        for k, node in cap["payload"]["snapshots"].items():
            snaps[k] = {
                "multiplier": "10",
                "is_standard": True,
                "is_adjusted": "true",
                "latestQuote": node["latestQuote"],
            }
        bad_meta_caps.append({**cap, "payload": {"feed": "opra", "snapshots": snaps}})

    rep_bad_meta = evaluate_prospective_capture_check(bundle={**base, "raw_opra_captures": bad_meta_caps})
    ev_bad_meta = rep_bad_meta["event_denominator_and_quote_coverage"]
    assert ev_bad_meta["eligible_arm_b_count"] == 0
    assert ev_bad_meta["eligible_arm_d_count"] == 0
    assert ev_bad_meta["events_with_usable_straddle_quotes"] == 0
    assert rep_bad_meta["capture_feed_diagnostics"]["opra_malformed_contracts"] == 10

    # 3. Missing/unverified contract metadata (omitting multiplier/is_standard/is_adjusted without option_contracts) -> 0 qualified!
    unverified_caps = []
    contract_master = []
    for cap in base["raw_opra_captures"]:
        snaps = {}
        for k, node in cap["payload"]["snapshots"].items():
            snaps[k] = {"latestQuote": node["latestQuote"]}
            spec_parsed = parse_occ_contract_symbol(k)
            assert spec_parsed is not None
            contract_master.append(spec_parsed.to_dict())
        unverified_caps.append({**cap, "payload": {"feed": "opra", "snapshots": snaps}})

    rep_unver = evaluate_prospective_capture_check(bundle={**base, "raw_opra_captures": unverified_caps})
    assert rep_unver["event_denominator_and_quote_coverage"]["eligible_arm_b_count"] == 0
    assert rep_unver["capture_feed_diagnostics"]["opra_unverified_contract_metadata"] == 10

    # Supplying verified `option_contracts` metadata restores all 5 standard 100-share events cleanly!
    rep_with_master = evaluate_prospective_capture_check(
        bundle={**base, "raw_opra_captures": unverified_caps, "option_contracts": contract_master}
    )
    assert rep_with_master["event_denominator_and_quote_coverage"]["eligible_arm_b_count"] == 5
    assert rep_with_master["event_denominator_and_quote_coverage"]["eligible_arm_d_count"] == 5


def test_codex_p1_conference_notice_vs_pre_close_earnings_and_p2_confirmed_quote_overlap(tmp_path: Path) -> None:
    """Codex P1 (#5) & P2 (#6): Conference notice preserves 5/5 events; pre-close earnings drops to 4/5; overlap stays in [0, 100]%."""
    base = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))

    # 1a. Pre-close investor-conference notice (`19:40Z < 20:00Z`) preserved for audit, does NOT suppress AAPL!
    conf_notice_bundle = {
        **base,
        "tf_news_relay": [
            {
                "event_id": "conf-notice-1",
                "ticker": "AAPL",
                "entry_session_date": "2026-07-08",
                "published_at_utc": "2026-07-07T19:40:00Z",
                "local_receipt_utc": "2026-07-07T19:40:01Z",
                "headline": "AAPL Announces Participation at Morgan Stanley Technology Investor Conference",
            }
        ],
    }
    rep_conf = evaluate_prospective_capture_check(bundle=conf_notice_bundle)
    assert rep_conf["event_denominator_and_quote_coverage"]["eligible_arm_d_count"] == 5
    assert rep_conf["capture_feed_diagnostics"]["unrelated_relay_headlines_preserved_for_audit"] == 1

    # 1b. Genuine pre-close earnings release (`19:40Z < 20:00Z`) sets release clock and reduces eligible events from 5 to 4!
    pre_close_rel_bundle = {
        **base,
        "tf_news_relay": [
            {
                "event_id": "pre-close-rel-1",
                "ticker": "AAPL",
                "entry_session_date": "2026-07-08",
                "published_at_utc": "2026-07-07T19:40:00Z",
                "local_receipt_utc": "2026-07-07T19:40:01Z",
                "headline": "AAPL Reports Q3 EPS $1.55 Beats $1.48 Estimate, Revenue $94.8B",
            }
        ],
    }
    out_pre = tmp_path / "pre_out"
    rep_pre = evaluate_prospective_capture_check(bundle=pre_close_rel_bundle, output_dir=out_pre)
    assert rep_pre["event_denominator_and_quote_coverage"]["eligible_arm_d_count"] == 4
    pre_rows = {
        r["ticker"]: r
        for r in (
            json.loads(line)
            for line in (out_pre / "prospective_feature_rows.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    assert pre_rows["AAPL"]["event_status"] == "release_before_prior_close"
    assert pre_rows["AAPL"]["options_status"] == "post_release_quote"

    # 2. P2 (#6): Confirmed-event quote coverage overlap (never > 100%!)
    # (a) Exact Codex repro: 1 confirmed event (AAPL) and 5 events carrying usable quotes -> 1 / 1 = 100.0% (NOT 500%!)
    only_aapl_8k = [f for f in base["sec_8k_filings"] if f["ticker"] == "AAPL"]
    rep_codex_500 = evaluate_prospective_capture_check(bundle={**base, "sec_8k_filings": only_aapl_8k})
    ev_500 = rep_codex_500["event_denominator_and_quote_coverage"]
    assert ev_500["confirmed_overnight_events"] == 1
    assert ev_500["events_with_usable_straddle_quotes"] == 5
    assert ev_500["confirmed_events_with_usable_straddle_quotes"] == 1
    assert math.isclose(ev_500["usable_quote_pct_of_confirmed_overnight"], 100.0, abs_tol=1e-9)

    # (b) Zero overlap: 2 confirmed events WITHOUT quotes (AAPL, MSFT) + 3 unconfirmed WITH quotes (AMZN, NVDA, META) -> 0.0%
    two_8k = [f for f in base["sec_8k_filings"] if f["ticker"] in ("AAPL", "MSFT")]
    three_other_opra = [c for c in base["raw_opra_captures"] if c["underlying_ticker"] in ("AMZN", "NVDA", "META")]
    rep_zero = evaluate_prospective_capture_check(bundle={**base, "sec_8k_filings": two_8k, "raw_opra_captures": three_other_opra})
    ev_zero = rep_zero["event_denominator_and_quote_coverage"]
    assert ev_zero["confirmed_overnight_events"] == 2
    assert ev_zero["events_with_usable_straddle_quotes"] == 3
    assert ev_zero["confirmed_events_with_usable_straddle_quotes"] == 0
    assert math.isclose(ev_zero["usable_quote_pct_of_confirmed_overnight"], 0.0, abs_tol=1e-9)

    # (c) Partial overlap: 2 confirmed (AAPL with quotes, MSFT without quotes) + 3 unconfirmed with quotes -> 1 / 2 = 50.0%
    four_opra_no_msft = [c for c in base["raw_opra_captures"] if c["underlying_ticker"] != "MSFT"]
    rep_partial = evaluate_prospective_capture_check(bundle={**base, "sec_8k_filings": two_8k, "raw_opra_captures": four_opra_no_msft})
    ev_part = rep_partial["event_denominator_and_quote_coverage"]
    assert ev_part["confirmed_overnight_events"] == 2
    assert ev_part["events_with_usable_straddle_quotes"] == 4
    assert ev_part["confirmed_events_with_usable_straddle_quotes"] == 1
    assert math.isclose(ev_part["usable_quote_pct_of_confirmed_overnight"], 50.0, abs_tol=1e-9)

    # (d) Full overlap: 5 confirmed, all 5 with quotes -> 5 / 5 = 100.0%
    rep_full = evaluate_prospective_capture_check(bundle=base)
    ev_full = rep_full["event_denominator_and_quote_coverage"]
    assert ev_full["confirmed_overnight_events"] == 5
    assert ev_full["confirmed_events_with_usable_straddle_quotes"] == 5
    assert math.isclose(ev_full["usable_quote_pct_of_confirmed_overnight"], 100.0, abs_tol=1e-9)


def test_cli_lazy_modeling_imports_and_pyproject_declared_dependencies() -> None:
    """Verify Catalyst Lab CLI registration/startup is lazy and pyproject.toml declares modeling dependencies."""
    repo_root = Path(__file__).resolve().parents[2]
    pyproj = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    deps_joined = " ".join(pyproj["project"]["dependencies"]).lower()
    research_deps_joined = " ".join(pyproj["project"]["optional-dependencies"]["research"]).lower()
    assert "scikit-learn" in deps_joined
    assert "threadpoolctl" in deps_joined
    assert "xgboost" in research_deps_joined

    clean_env = {k: v for k, v in os.environ.items() if k.upper() != "PYTHONPATH"}
    clean_env["PYTHONPATH"] = str(repo_root / "src")
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import importlib.abc, sys, typer\n"
                "class BlockLegacyLab(importlib.abc.MetaPathFinder):\n"
                "    def find_spec(self, fullname, path, target=None):\n"
                "        if fullname == 'catalyst_model_lab' or fullname.startswith('catalyst_model_lab.'):\n"
                "            raise ModuleNotFoundError('legacy catalyst_model_lab blocked')\n"
                "        return None\n"
                "sys.meta_path.insert(0, BlockLegacyLab())\n"
                "from market_predictor.commands.catalyst_model_lab import register_catalyst_model_lab_commands\n"
                "import market_predictor.catalyst_model_lab.cli as cli\n"
                "app = typer.Typer()\n"
                "register_catalyst_model_lab_commands(app)\n"
                "cli.build_parser()\n"
                "loaded = [m for m in ('sklearn', 'xgboost', 'threadpoolctl') if m in sys.modules]\n"
                "assert not loaded, f'Eager modeling imports at Catalyst Lab CLI startup: {loaded}'\n"
                "import market_predictor.production_cli, market_predictor.collection_cli\n"
                "assert 'xgboost' not in sys.modules\n"
            ),
        ],
        cwd=str(repo_root),
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert probe.returncode == 0, f"CLI lazy-import check failed: {probe.stderr or probe.stdout}"


def test_defect1_late_roster_evidence_blocked_for_zero_change_and_nonempty_deltas(tmp_path: Path) -> None:
    """Defect 1: Require delta `verified_at_utc <= freeze_cutoff_utc` for both zero-change and nonempty deltas."""
    target_session = date(2026, 12, 1)  # Prior XNYS session 2026-11-30 closes 21:00Z -> freeze_cutoff_utc = 2026-11-30T20:40:00Z
    freeze_utc = datetime(2026, 11, 30, 20, 40, 0, tzinfo=UTC)

    nonempty_changes = [
        {
            "action": "add",
            "ticker": "NEWX",
            "sec_cik": "0001999999",
            "company_name": "NewCorp Holdings Inc.",
            "sector": "Information Technology",
            "announced_at_utc": "2026-11-20T21:15:00Z",
            "effective_from_utc": "2026-11-25T05:00:00Z",
        }
    ]

    for delta_kind, extra_fields, expected_ok_status in (
        ("zero_change", {"zero_changes_verified": True, "changes": []}, "VERIFIED_PIT_MANIFEST_WITH_SOURCED_ZERO_CHANGES"),
        ("nonempty", {"changes": nonempty_changes}, "VERIFIED_PIT_MANIFEST_WITH_DATED_DELTAS"),
    ):
        for label, ver_ts, expect_elig in (
            ("minus_1s", freeze_utc - timedelta(seconds=1), True),
            ("exact_freeze", freeze_utc, True),
            ("plus_1s", freeze_utc + timedelta(seconds=1), False),
            ("dec2_late", datetime(2026, 12, 2, 12, 0, 0, tzinfo=UTC), False),
        ):
            p = tmp_path / f"d1_{delta_kind}_{label}.json"
            p.write_text(
                json.dumps(
                    {
                        "coverage_from_date": "2026-07-09",
                        "coverage_through_date": "2026-12-31",
                        "source": "sp_dow_jones_indices",
                        "source_reference": f"sp500-audit-{delta_kind}-{label}",
                        "verified_at_utc": ver_ts.isoformat(),
                        **extra_fields,
                    }
                ),
                encoding="utf-8",
            )
            man = build_sp500_prospective_manifest(entry_session_date=target_session, constituent_changes_path=p)
            assert man.freeze_cutoff_utc == freeze_utc.isoformat()
            if expect_elig:
                assert man.eligible_for_live_capture is True, (delta_kind, label)
                assert man.manifest_status == expected_ok_status
            else:
                assert man.eligible_for_live_capture is False, (delta_kind, label)
                assert man.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"
                assert man.status_reason is not None and ver_ts.isoformat() in man.status_reason


def test_defect2_missing_zero_nonnumeric_or_overlong_sec_cik_blocks_and_320193_normalizes(tmp_path: Path) -> None:
    """Defect 2: Validate positive numeric SEC CIK (<= 10 digits) before zero-padding; normalize '320193' -> '0000320193'."""
    target_session = date(2026, 10, 8)  # freeze_cutoff_utc = 2026-10-07T19:40:00Z
    ver_ts = "2026-10-07T19:00:00Z"

    invalid_cases: list[tuple[str, dict[str, object]]] = [
        ("absent_key", {}),
        ("null", {"sec_cik": None}),
        ("blank", {"sec_cik": ""}),
        ("whitespace", {"sec_cik": "   "}),
        ("zero_short", {"sec_cik": "0"}),
        ("zero_padded", {"sec_cik": "0000000000"}),
        ("nonnumeric_alpha", {"sec_cik": "ABC123"}),
        ("nonnumeric_prefix", {"sec_cik": "cik:0000320193"}),
        ("negative", {"sec_cik": "-320193"}),
        ("more_than_10_digits", {"sec_cik": "12345678901"}),
        ("more_than_10_leading_zeros", {"sec_cik": "00000320193"}),
        ("boolean_true", {"sec_cik": True}),
    ]

    for label, cik_patch in invalid_cases:
        add_rec: dict[str, object] = {
            "action": "add",
            "ticker": "BADX",
            "company_name": "Bad CIK Corp.",
            "sector": "Information Technology",
            "announced_at_utc": "2026-09-10T21:00:00Z",
            "effective_from_utc": "2026-09-21T04:00:00Z",
            **cik_patch,
        }
        p = tmp_path / f"d2_bad_{label}.json"
        p.write_text(
            json.dumps(
                {
                    "coverage_from_date": "2026-07-09",
                    "coverage_through_date": "2026-10-31",
                    "source": "sp_dow_jones_indices",
                    "source_reference": f"sp500-cik-{label}",
                    "verified_at_utc": ver_ts,
                    "changes": [add_rec],
                }
            ),
            encoding="utf-8",
        )
        man = build_sp500_prospective_manifest(entry_session_date=target_session, constituent_changes_path=p)
        assert man.eligible_for_live_capture is False, label
        assert man.manifest_status == "BLOCKED_INVALID_ADDITION_RECORD", label
        assert man.status_reason is not None
        assert "Change index 0" in man.status_reason and "BADX" in man.status_reason

    # Isolated normalization fixture: remove AAPL first so CIK 320193 can be added cleanly as "320193" -> "0000320193"
    norm_path = tmp_path / "d2_norm_320193.json"
    norm_path.write_text(
        json.dumps(
            {
                "coverage_from_date": "2026-07-09",
                "coverage_through_date": "2026-10-31",
                "source": "sp_dow_jones_indices",
                "source_reference": "sp500-cik-norm-320193",
                "verified_at_utc": ver_ts,
                "changes": [
                    {
                        "action": "remove",
                        "ticker": "AAPL",
                        "announced_at_utc": "2026-09-01T21:00:00Z",
                        "effective_from_utc": "2026-09-10T04:00:00Z",
                    },
                    {
                        "action": "add",
                        "ticker": "APPLX",
                        "sec_cik": "320193",
                        "company_name": "Normalized CIK Fixture Inc.",
                        "sector": "Information Technology",
                        "announced_at_utc": "2026-09-11T21:00:00Z",
                        "effective_from_utc": "2026-09-21T04:00:00Z",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    m_norm = build_sp500_prospective_manifest(entry_session_date=target_session, constituent_changes_path=norm_path)
    assert m_norm.eligible_for_live_capture is True
    c_norm, id_st, mem_st = m_norm.resolve_ticker("APPLX")
    assert c_norm is not None
    assert c_norm.sec_cik == "0000320193"
    assert c_norm.issuer_id == "cik:0000320193"
    assert id_st == "verified_permanent_id" and mem_st == "verified_member"


def test_defect3_conflicting_opra_contract_metadata_across_outer_nested_and_master() -> None:
    """Defect 3: Validate every supplied multiplier/is_standard/is_adjusted across outer, nested, and contract master."""
    base = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))
    std_meta = {"multiplier": 100, "is_standard": True, "is_adjusted": False}

    # Build full matching `option_contracts` master for all 10 contracts (5 stocks * 2 legs)
    master_all: list[dict[str, Any]] = []
    for cap in base["raw_opra_captures"]:
        for sym_k in cap["payload"]["snapshots"]:
            sp = parse_occ_contract_symbol(sym_k)
            assert sp is not None
            master_all.append(sp.to_dict())

    # 1. Matching metadata across outer + nested `contract` + `option_contracts` -> 5 scheduled, 5 options-eligible
    matching_caps = []
    for cap in base["raw_opra_captures"]:
        snaps = {}
        for sym_k, node in cap["payload"]["snapshots"].items():
            snaps[sym_k] = {**std_meta, "contract": dict(std_meta), "latestQuote": node["latestQuote"]}
        matching_caps.append({**cap, "payload": {"feed": "opra", "snapshots": snaps}})

    rep_match = evaluate_prospective_capture_check(bundle={**base, "raw_opra_captures": matching_caps, "option_contracts": master_all})
    ev_match = rep_match["event_denominator_and_quote_coverage"]
    assert ev_match["total_scheduled_and_captured_events"] == 5
    assert ev_match["eligible_arm_b_count"] == 5
    assert ev_match["events_with_usable_straddle_quotes"] == 5
    assert rep_match["capture_feed_diagnostics"]["opra_conflicting_contract_metadata"] == 0

    def _run_with_aapl_leg_override(
        leg_cp: str,
        outer_fields: dict[str, Any],
        nested_fields: dict[str, Any] | None,
        master_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        caps_mod = []
        target_sym: str | None = None
        for cap in base["raw_opra_captures"]:
            if cap["underlying_ticker"] != "AAPL":
                caps_mod.append(cap)
                continue
            snaps_mod = {}
            for sym_k, node in cap["payload"]["snapshots"].items():
                if f"{leg_cp}00100000" in sym_k:
                    target_sym = sym_k
                    new_node: dict[str, Any] = {**outer_fields, "latestQuote": node["latestQuote"]}
                    if nested_fields is not None:
                        new_node["contract"] = dict(nested_fields)
                    snaps_mod[sym_k] = new_node
                else:
                    snaps_mod[sym_k] = node
            caps_mod.append({**cap, "payload": {"feed": "opra", "snapshots": snaps_mod}})

        assert target_sym is not None
        master_mod = [dict(m) for m in master_all]
        if master_override is not None:
            for m in master_mod:
                if m["contract_symbol"] == target_sym:
                    m.update(master_override)
        return evaluate_prospective_capture_check(
            bundle={
                **base,
                "raw_opra_captures": caps_mod,
                **({"option_contracts": master_mod} if master_override is not None else {}),
            }
        )

    # 2. One disagreement at a time in BOTH directions (outer vs nested `contract`) on call leg and put leg
    field_disagreements: list[tuple[str, Any]] = [
        ("multiplier", 10),
        ("is_standard", False),
        ("is_adjusted", True),
    ]
    for leg_cp in ("C", "P"):
        for fname, bad_val in field_disagreements:
            # Direction A: outer standard, nested disagrees on `fname`
            rep_a = _run_with_aapl_leg_override(leg_cp, std_meta, {**std_meta, fname: bad_val})
            ev_a = rep_a["event_denominator_and_quote_coverage"]
            diag_a = rep_a["capture_feed_diagnostics"]
            assert ev_a["total_scheduled_and_captured_events"] == 5, (leg_cp, fname, "outer_std_nested_bad")
            assert ev_a["eligible_arm_b_count"] == 4, (leg_cp, fname, "outer_std_nested_bad")
            assert diag_a["opra_conflicting_contract_metadata"] == 1
            assert diag_a["opra_contract_rejection_reasons"]["conflicting_contract_metadata"] == 1

            # Direction B: outer disagrees on `fname`, nested standard (the exact direction previously masked!)
            rep_b = _run_with_aapl_leg_override(leg_cp, {**std_meta, fname: bad_val}, std_meta)
            ev_b = rep_b["event_denominator_and_quote_coverage"]
            diag_b = rep_b["capture_feed_diagnostics"]
            assert ev_b["total_scheduled_and_captured_events"] == 5, (leg_cp, fname, "outer_bad_nested_std")
            assert ev_b["eligible_arm_b_count"] == 4, (leg_cp, fname, "outer_bad_nested_std")
            assert diag_b["opra_conflicting_contract_metadata"] == 1
            assert diag_b["opra_contract_rejection_reasons"]["conflicting_contract_metadata"] == 1

            # 3. Contract-master conflict (snapshot standard vs contract master disagreeing on `fname`)
            master_bad: dict[str, Any] = {"multiplier": 100, "is_standard": False, "is_adjusted": False}
            if fname == "multiplier":
                master_bad = {"multiplier": 10, "is_standard": False, "is_adjusted": True}
            elif fname == "is_adjusted":
                master_bad = {"multiplier": 100, "is_standard": False, "is_adjusted": True}
            rep_m = _run_with_aapl_leg_override(leg_cp, {fname: std_meta[fname]}, None, master_override=master_bad)
            ev_m = rep_m["event_denominator_and_quote_coverage"]
            diag_m = rep_m["capture_feed_diagnostics"]
            assert ev_m["total_scheduled_and_captured_events"] == 5, (leg_cp, fname, "master_conflict")
            assert ev_m["eligible_arm_b_count"] == 4, (leg_cp, fname, "master_conflict")
            assert diag_m["opra_conflicting_contract_metadata"] == 1
            assert diag_m["opra_contract_rejection_reasons"]["conflicting_contract_metadata"] == 1

    # 4. Invalid outer type alongside valid nested `contract` must ALSO fail validation & preserve 4 siblings
    rep_bad_outer_type = _run_with_aapl_leg_override("C", {"multiplier": "10"}, std_meta)
    assert rep_bad_outer_type["event_denominator_and_quote_coverage"]["total_scheduled_and_captured_events"] == 5
    assert rep_bad_outer_type["event_denominator_and_quote_coverage"]["eligible_arm_b_count"] == 4
    assert rep_bad_outer_type["capture_feed_diagnostics"]["opra_contract_rejection_reasons"]["invalid_contract_metadata_type"] == 1


def test_market_predictor_research_cli_manifest_and_prospective_replay(tmp_path: Path) -> None:
    """Verify canonical baseline pin, portable research_cli manifest build, and prospective replay."""
    from typer.testing import CliRunner

    from market_predictor.research_cli import app as research_app

    # 1. Verify committed canonical baseline manifest pin and internal content hash
    baseline = json.loads(BASELINE_SP500_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert baseline["manifest_sha256"] == CANONICAL_BASELINE_MANIFEST_SHA256
    assert baseline["constituents_sha256"] == CANONICAL_BASELINE_CONSTITUENTS_SHA256
    assert baseline["constituent_issuer_count"] == 497
    assert baseline["total_active_share_lines"] == 500
    assert json_sha256({k: v for k, v in baseline.items() if k != "manifest_sha256"}) == CANONICAL_BASELINE_MANIFEST_SHA256
    assert bytes_sha256(canonical_json_bytes(baseline["constituents"])) == CANONICAL_BASELINE_CONSTITUENTS_SHA256

    # 2. Build manifest via destination research_cli (portable across relocated checkouts & configured roots)
    runner = CliRunner()
    man_out = tmp_path / "mp_sp500_20260708.json"
    r_man = runner.invoke(
        research_app,
        ["build-catalyst-lab-sp500-manifest", "--entry-session-date", "2026-07-08", "--output", str(man_out)],
    )
    assert r_man.exit_code == 0, r_man.output
    j_man = json.loads(r_man.stdout)
    written_man = json.loads(man_out.read_text(encoding="utf-8"))

    assert j_man["constituents_sha256"] == CANONICAL_BASELINE_CONSTITUENTS_SHA256
    assert j_man["constituent_issuer_count"] == 497
    assert j_man["total_active_share_lines"] == 500
    assert written_man["constituents"] == baseline["constituents"]
    assert written_man["manifest_sha256"] == j_man["manifest_sha256"]
    assert written_man["manifest_sha256"] == json_sha256({k: v for k, v in written_man.items() if k != "manifest_sha256"})
    if written_man["input_provenance"] == baseline["input_provenance"]:
        assert j_man["manifest_sha256"] == CANONICAL_BASELINE_MANIFEST_SHA256
    else:
        assert j_man["manifest_sha256"] != CANONICAL_BASELINE_MANIFEST_SHA256

    one_day = _build_five_stock_single_session_bundle(date(2026, 7, 8), date(2026, 7, 7))
    b_path = tmp_path / "mp_one_day_bundle.json"
    b_path.write_text(json.dumps(one_day), encoding="utf-8")
    r_fail_20 = runner.invoke(
        research_app,
        ["replay-catalyst-lab-prospective", "--input", str(b_path), "--entry-session-date", "2026-07-08"],
    )
    assert r_fail_20.exit_code == 2
    r_ok_1 = runner.invoke(
        research_app,
        [
            "replay-catalyst-lab-prospective",
            "--input",
            str(b_path),
            "--expected-sessions",
            "1",
            "--entry-session-date",
            "2026-07-08",
        ],
    )
    assert r_ok_1.exit_code == 0, r_ok_1.output
    j_rep = json.loads(r_ok_1.stdout)
    assert j_rep["usable_straddle_events"] == 5
    assert j_rep["confirmed_usable_straddle_events"] == 5


def test_sp500_manifest_relocation_across_two_roots_preserves_constituents_and_nonpath_evidence(tmp_path: Path) -> None:
    """Verify relocating Market Predictor across two roots preserves constituents_sha256, non-path evidence, and self-hashes."""
    from typer.testing import CliRunner

    from market_predictor.research_cli import app as research_app

    shared_tf = tmp_path / "shared" / "trading_flow"
    root_a, _ = _materialize_manifest_archive_fixture(tmp_path / "checkout_a" / "market-predictor", shared_tf)
    root_b, _ = _materialize_manifest_archive_fixture(tmp_path / "relocated" / "nested" / "market-predictor-copy", shared_tf)

    runner = CliRunner()
    out_a = tmp_path / "manifest_a.json"
    out_b = tmp_path / "manifest_b.json"

    res_a = runner.invoke(
        research_app,
        [
            "build-catalyst-lab-sp500-manifest",
            "--root",
            str(root_a),
            "--trading-flow-root",
            str(shared_tf),
            "--entry-session-date",
            "2026-07-08",
            "--output",
            str(out_a),
        ],
    )
    res_b = runner.invoke(
        research_app,
        [
            "build-catalyst-lab-sp500-manifest",
            "--root",
            str(root_b),
            "--trading-flow-root",
            str(shared_tf),
            "--entry-session-date",
            "2026-07-08",
            "--output",
            str(out_b),
        ],
    )
    assert res_a.exit_code == 0, res_a.output
    assert res_b.exit_code == 0, res_b.output

    man_a = json.loads(out_a.read_text(encoding="utf-8"))
    man_b = json.loads(out_b.read_text(encoding="utf-8"))

    # 1. Constituent hashes, counts, and all 497 issuers / 500 share lines match identically
    assert man_a["constituents_sha256"] == CANONICAL_BASELINE_CONSTITUENTS_SHA256
    assert man_b["constituents_sha256"] == CANONICAL_BASELINE_CONSTITUENTS_SHA256
    assert man_a["constituent_issuer_count"] == man_b["constituent_issuer_count"] == 497
    assert man_a["total_active_share_lines"] == man_b["total_active_share_lines"] == 500
    assert man_a["constituents"] == man_b["constituents"]

    # 2. Every non-path field and every non-path provenance digest/count matches identically
    strip_top = {"input_provenance", "manifest_sha256"}
    assert {k: v for k, v in man_a.items() if k not in strip_top} == {k: v for k, v in man_b.items() if k not in strip_top}
    nonpath_prov_a = [{k: v for k, v in p.items() if k != "path"} for p in man_a["input_provenance"]]
    nonpath_prov_b = [{k: v for k, v in p.items() if k != "path"} for p in man_b["input_provenance"]]
    assert nonpath_prov_a == nonpath_prov_b

    # 3. Relocating only Market Predictor changes the exact two MP provenance paths and therefore full manifest_sha256
    changed_categories = [
        pa["category"]
        for pa, pb in zip(man_a["input_provenance"], man_b["input_provenance"], strict=True)
        if pa["path"] != pb["path"]
    ]
    assert changed_categories == ["sp500_pit_membership_archive", "sec_permanent_identity_archive"]
    assert man_a["manifest_sha256"] != man_b["manifest_sha256"]

    # 4. Each full manifest verifies deterministically against its own contents
    for man in (man_a, man_b):
        assert man["constituents_sha256"] == bytes_sha256(canonical_json_bytes(man["constituents"]))
        assert man["manifest_sha256"] == json_sha256({k: v for k, v in man.items() if k != "manifest_sha256"})
