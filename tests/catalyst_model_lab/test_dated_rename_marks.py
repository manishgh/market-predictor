"""Unit, fail-closed, causality, and real-data tests for dated rename-safe mark resolution."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.catalyst_model_lab.dated_marks import (
    DEFAULT_ADJUSTED_BARS_ROOT,
    DEFAULT_SEC_IDENTITY_PATH,
    resolve_dated_ticker,
    resolve_entry_exit_marks,
    resolve_holding_mark_series,
)


def _sample_identity_spans() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "security_id": "cik:0000813828",
                "ticker": "CBS",
                "sec_cik": "0000813828",
                "effective_from_utc": "2019-07-09T04:00:00Z",
                "effective_to_utc": "2019-12-05T05:00:00Z",
                "available_at_utc": "2019-07-09T04:00:00Z",
            },
            {
                "security_id": "cik:0000813828",
                "ticker": "VIAC",
                "sec_cik": "0000813828",
                "effective_from_utc": "2019-12-05T05:00:00Z",
                "effective_to_utc": "2022-02-17T05:00:00Z",
                "available_at_utc": "2019-12-05T05:00:00Z",
            },
            {
                "security_id": "cik:0000813828",
                "ticker": "PARA",
                "sec_cik": "0000813828",
                "effective_from_utc": "2022-02-17T05:00:00Z",
                "effective_to_utc": "2025-08-07T04:00:00Z",
                "available_at_utc": "2022-02-17T05:00:00Z",
            },
            # Dual-class issuer (two active tickers under one CIK simultaneously)
            {
                "security_id": "cik:0001652044:ticker:GOOG",
                "ticker": "GOOG",
                "sec_cik": "0001652044",
                "effective_from_utc": "2019-07-09T04:00:00Z",
                "effective_to_utc": "2026-07-09T04:00:00Z",
                "available_at_utc": "2019-07-09T04:00:00Z",
            },
            {
                "security_id": "cik:0001652044:ticker:GOOGL",
                "ticker": "GOOGL",
                "sec_cik": "0001652044",
                "effective_from_utc": "2019-07-09T04:00:00Z",
                "effective_to_utc": "2026-07-09T04:00:00Z",
                "available_at_utc": "2019-07-09T04:00:00Z",
            },
            # Overlapping corrupt spans for same bare security_id
            {
                "security_id": "cik:0009999999",
                "ticker": "OLDX",
                "sec_cik": "0009999999",
                "effective_from_utc": "2020-01-01T05:00:00Z",
                "effective_to_utc": "2022-06-01T04:00:00Z",
                "available_at_utc": "2020-01-01T05:00:00Z",
            },
            {
                "security_id": "cik:0009999999",
                "ticker": "NEWX",
                "sec_cik": "0009999999",
                "effective_from_utc": "2022-01-01T05:00:00Z",
                "effective_to_utc": "2025-01-01T05:00:00Z",
                "available_at_utc": "2022-01-01T05:00:00Z",
            },
        ]
    )


def _viac_para_adjusted_bars() -> dict[str, pd.DataFrame]:
    """Synthetic bars mirroring the real Alpaca SIP dividend-adjustment divergence on VIAC vs PARA."""
    viac = pd.DataFrame(
        [
            {"ticker": "VIAC", "session_date": "2022-02-15", "close": 35.99, "volume": 14723186, "adjustment": "all"},
            {"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "volume": 89683238, "adjustment": "all"},
        ]
    )
    para = pd.DataFrame(
        [
            {"ticker": "PARA", "session_date": "2022-02-15", "close": 32.94, "volume": 14723186, "adjustment": "all"},
            {"ticker": "PARA", "session_date": "2022-02-16", "close": 27.07, "volume": 89683238, "adjustment": "all"},
            {"ticker": "PARA", "session_date": "2022-02-17", "close": 26.86, "volume": 12424217, "adjustment": "all"},
            {"ticker": "PARA", "session_date": "2022-02-18", "close": 25.97, "volume": 18336145, "adjustment": "all"},
            {"ticker": "PARA", "session_date": "2022-03-03", "close": 32.43, "volume": 17052350, "adjustment": "all"},
        ]
    )
    return {"VIAC": viac, "PARA": para}


class TestDatedIdentityResolution:
    """Point-in-time ticker resolution and fail-closed missing/ambiguous checks."""

    def test_viac_to_para_boundary_dates(self) -> None:
        spans = _sample_identity_spans()
        r_before = resolve_dated_ticker("cik:0000813828", date(2022, 2, 16), spans)
        assert r_before.status == "resolved"
        assert r_before.ticker == "VIAC"
        assert r_before.sec_cik == "0000813828"

        r_on = resolve_dated_ticker("cik:0000813828", date(2022, 2, 17), spans)
        assert r_on.status == "resolved"
        assert r_on.ticker == "PARA"

        r_exit = resolve_dated_ticker("0000813828", "2022-03-03", spans)
        assert r_exit.status == "resolved"
        assert r_exit.ticker == "PARA"

    def test_missing_span_fails_closed(self) -> None:
        spans = _sample_identity_spans()
        r_unknown = resolve_dated_ticker("cik:0001111111", "2022-02-16", spans)
        assert r_unknown.status == "missing_identity_span"
        assert r_unknown.ticker is None

        r_after_end = resolve_dated_ticker("cik:0000813828", "2025-08-08", spans)
        assert r_after_end.status == "missing_identity_span"
        assert r_after_end.ticker is None

    def test_ambiguous_span_fails_closed(self) -> None:
        spans = _sample_identity_spans()
        # Dual-class bare CIK
        r_dual = resolve_dated_ticker("cik:0001652044", "2022-02-16", spans)
        assert r_dual.status == "ambiguous_identity_span"
        assert r_dual.ticker is None
        assert r_dual.candidate_tickers == ("GOOG", "GOOGL")

        # Share-class qualified ID resolves cleanly
        r_goog = resolve_dated_ticker("cik:0001652044:ticker:GOOG", "2022-02-16", spans)
        assert r_goog.status == "resolved"
        assert r_goog.ticker == "GOOG"

        # Overlapping corrupt spans for same bare CIK
        r_overlap = resolve_dated_ticker("cik:0009999999", "2022-03-01", spans)
        assert r_overlap.status == "ambiguous_identity_span"
        assert r_overlap.candidate_tickers == ("NEWX", "OLDX")

    def test_point_in_time_available_at_utc_filter(self) -> None:
        spans = _sample_identity_spans()
        # Asking as of 2022-02-16 UTC cannot see the PARA span (available 2022-02-17T05:00Z)
        r_future_hidden = resolve_dated_ticker(
            "cik:0000813828",
            "2022-02-17",
            spans,
            as_of_utc=datetime(2022, 2, 16, 21, 0, tzinfo=UTC),
        )
        assert r_future_hidden.status == "missing_identity_span"
        assert r_future_hidden.ticker is None


class TestRenameSafeMarkResolution:
    """Entry/exit and daily-series mark resolution across ticker renames."""

    def test_viac_to_para_rebased_onto_consistent_adjustment_basis(self) -> None:
        res = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=_viac_para_adjusted_bars(),
        )
        assert res.status == "resolved"
        assert res.entry_ticker == "VIAC"
        assert res.exit_ticker == "PARA"
        assert res.renamed_during_holding is True
        assert res.entry_close_observed == pytest.approx(29.58)
        assert res.entry_close == pytest.approx(27.07)
        assert res.exit_close == pytest.approx(32.43)
        assert res.adjustment_bridge_factor == pytest.approx(27.07 / 29.58)
        assert res.bridge_link_date == date(2022, 2, 16)
        assert res.price_basis == "rebased_via_continuous_exit_adjusted_series"
        # True dividend-consistent return (+19.80%), NOT naive cross-unit 32.43/29.58 - 1 (+9.63%)
        assert res.gross_return == pytest.approx(32.43 / 27.07 - 1.0)

    def test_viac_to_para_disjoint_raw_bars_resolve_directly(self) -> None:
        bars_raw = {
            "VIAC": pd.DataFrame(
                [{"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "volume": 89683238, "adjustment": "raw"}]
            ),
            "PARA": pd.DataFrame(
                [{"ticker": "PARA", "session_date": "2022-03-03", "close": 35.44, "volume": 17052350, "adjustment": "raw"}]
            ),
        }
        res = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=bars_raw,
        )
        assert res.status == "resolved"
        assert res.price_basis == "cross_ticker_raw_unadjusted"
        assert res.entry_close == pytest.approx(29.58)
        assert res.exit_close == pytest.approx(35.44)
        assert res.gross_return == pytest.approx(35.44 / 29.58 - 1.0)

    def test_disjoint_adjusted_bars_fail_closed_by_default(self) -> None:
        # No overlap date between adjusted VIAC and adjusted PARA -> cannot verify post-rename dividend factor
        bars_disjoint_adj = {
            "VIAC": pd.DataFrame(
                [{"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "volume": 89683238, "adjustment": "all"}]
            ),
            "PARA": pd.DataFrame(
                [{"ticker": "PARA", "session_date": "2022-03-03", "close": 32.43, "volume": 17052350, "adjustment": "all"}]
            ),
        }
        res = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=bars_disjoint_adj,
        )
        assert res.status == "unbridgeable_adjustment_basis"
        assert res.gross_return is None
        assert res.price_basis == "unresolved"

    def test_overlap_volume_mismatch_fails_closed(self) -> None:
        # Spin-off / when-issued overlap where volumes diverge sharply
        bars_mismatch = {
            "VIAC": pd.DataFrame(
                [{"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "volume": 89683238, "adjustment": "all"}]
            ),
            "PARA": pd.DataFrame(
                [
                    {"ticker": "PARA", "session_date": "2022-02-16", "close": 15.00, "volume": 1000000, "adjustment": "all"},
                    {"ticker": "PARA", "session_date": "2022-03-03", "close": 32.43, "volume": 17052350, "adjustment": "all"},
                ]
            ),
        }
        res = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=bars_mismatch,
        )
        assert res.status == "unverified_overlap_volume_mismatch"
        assert res.gross_return is None

    def test_overlap_on_intermediate_link_date_rebases_cleanly(self) -> None:
        bars_mid_link = {
            "VIAC": pd.DataFrame(
                [
                    {"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "volume": 89683238, "adjustment": "all"},
                    {"ticker": "VIAC", "session_date": "2022-02-17", "close": 29.35, "volume": 12424217, "adjustment": "all"},
                ]
            ),
            "PARA": pd.DataFrame(
                [
                    {"ticker": "PARA", "session_date": "2022-02-17", "close": 26.86, "volume": 12424217, "adjustment": "all"},
                    {"ticker": "PARA", "session_date": "2022-03-03", "close": 32.43, "volume": 17052350, "adjustment": "all"},
                ]
            ),
        }
        res = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=bars_mid_link,
        )
        assert res.status == "resolved"
        assert res.price_basis == "rebased_via_overlap_link_date"
        assert res.bridge_link_date == date(2022, 2, 17)
        expected_bridge = 26.86 / 29.35
        assert res.adjustment_bridge_factor == pytest.approx(expected_bridge)
        assert res.entry_close == pytest.approx(29.58 * expected_bridge)
        assert res.gross_return == pytest.approx(32.43 / (29.58 * expected_bridge) - 1.0)

    def test_fail_closed_edge_cases(self) -> None:
        spans = _sample_identity_spans()
        bars = _viac_para_adjusted_bars()

        # Reversed dates
        r_rev = resolve_entry_exit_marks("cik:0000813828", "2022-03-03", "2022-02-16", identity_spans=spans, bars_by_ticker=bars)
        assert r_rev.status == "invalid_date_order"
        assert r_rev.gross_return is None

        # Missing entry identity span
        r_miss_in = resolve_entry_exit_marks("cik:0000000001", "2022-02-16", "2022-03-03", identity_spans=spans, bars_by_ticker=bars)
        assert r_miss_in.status == "missing_entry_identity_span"
        assert r_miss_in.gross_return is None

        # Missing exit identity span
        r_miss_out = resolve_entry_exit_marks("cik:0000813828", "2022-02-16", "2025-09-01", identity_spans=spans, bars_by_ticker=bars)
        assert r_miss_out.status == "missing_exit_identity_span"
        assert r_miss_out.gross_return is None

        # Ambiguous entry identity span (dual-class bare CIK)
        r_ambig = resolve_entry_exit_marks("cik:0001652044", "2022-02-16", "2022-03-03", identity_spans=spans, bars_by_ticker=bars)
        assert r_ambig.status == "ambiguous_entry_identity_span"
        assert r_ambig.gross_return is None

        # Missing exit bar
        bars_no_exit = {"VIAC": bars["VIAC"], "PARA": bars["PARA"][bars["PARA"]["session_date"] != "2022-03-03"]}
        r_no_exit = resolve_entry_exit_marks(
            "cik:0000813828", "2022-02-16", "2022-03-03", identity_spans=spans, bars_by_ticker=bars_no_exit
        )
        assert r_no_exit.status == "missing_exit_bar"
        assert r_no_exit.gross_return is None

        # Conflicting duplicate closes
        bars_conflict = {
            "VIAC": pd.DataFrame(
                [
                    {"ticker": "VIAC", "session_date": "2022-02-16", "close": 29.58, "adjustment": "all"},
                    {"ticker": "VIAC", "session_date": "2022-02-16", "close": 30.00, "adjustment": "all"},
                ]
            ),
            "PARA": bars["PARA"],
        }
        r_conf = resolve_entry_exit_marks("cik:0000813828", "2022-02-16", "2022-03-03", identity_spans=spans, bars_by_ticker=bars_conflict)
        assert r_conf.status == "conflicting_bars"
        assert r_conf.gross_return is None

        # Non-positive price
        bars_zero = {
            "VIAC": pd.DataFrame([{"ticker": "VIAC", "session_date": "2022-02-16", "close": 0.0, "adjustment": "raw"}]),
            "PARA": pd.DataFrame([{"ticker": "PARA", "session_date": "2022-03-03", "close": 35.44, "adjustment": "raw"}]),
        }
        r_zero = resolve_entry_exit_marks("cik:0000813828", "2022-02-16", "2022-03-03", identity_spans=spans, bars_by_ticker=bars_zero)
        assert r_zero.status == "invalid_entry_price"
        assert r_zero.gross_return is None

    def test_holding_mark_series_switches_ticker_on_rename_boundary(self) -> None:
        ser = resolve_holding_mark_series(
            "cik:0000813828",
            ["2022-02-16", "2022-02-17", "2022-02-18", "2022-03-03"],
            identity_spans=_sample_identity_spans(),
            bars_by_ticker=_viac_para_adjusted_bars(),
        )
        assert ser.status == "resolved"
        assert ser.tickers == ("VIAC", "PARA", "PARA", "PARA")
        assert ser.closes == pytest.approx((27.07, 26.86, 25.97, 32.43))
        assert ser.gross_return == pytest.approx(32.43 / 27.07 - 1.0)
        assert ser.price_basis == "rebased_via_continuous_exit_adjusted_series"


class TestRealRetainedRenameVerification:
    """Read-only verification against real retained canonical SEC identity and adjusted SIP bars."""

    def test_real_viac_to_para_adjusted_and_raw_marks(self) -> None:
        if not DEFAULT_SEC_IDENTITY_PATH.exists() or not DEFAULT_ADJUSTED_BARS_ROOT.exists():
            pytest.skip("Retained canonical identity or adjusted bar archive not present")

        res_adj = resolve_entry_exit_marks(
            "cik:0000813828",
            "2022-02-16",
            "2022-03-03",
            identity_path=DEFAULT_SEC_IDENTITY_PATH,
            bars_root=DEFAULT_ADJUSTED_BARS_ROOT,
        )
        assert res_adj.status == "resolved"
        assert res_adj.entry_ticker == "VIAC"
        assert res_adj.exit_ticker == "PARA"
        assert res_adj.renamed_during_holding is True
        assert res_adj.entry_close_observed == pytest.approx(29.58)
        assert res_adj.entry_close == pytest.approx(27.07)
        assert res_adj.exit_close == pytest.approx(32.43)
        assert res_adj.price_basis == "rebased_via_continuous_exit_adjusted_series"
        assert res_adj.gross_return == pytest.approx(32.43 / 27.07 - 1.0)

        # Also verify spin-off overlap (ARNC -> HWM) and dual-class bare CIK (0001652044) fail closed
        res_arnc = resolve_entry_exit_marks(
            "cik:0000004281",
            "2020-03-31",
            "2020-04-15",
            identity_path=DEFAULT_SEC_IDENTITY_PATH,
            bars_root=DEFAULT_ADJUSTED_BARS_ROOT,
        )
        assert res_arnc.status == "unverified_overlap_volume_mismatch"
        assert res_arnc.gross_return is None

        res_dual = resolve_entry_exit_marks(
            "cik:0001652044",
            "2022-02-16",
            "2022-03-03",
            identity_path=DEFAULT_SEC_IDENTITY_PATH,
            bars_root=DEFAULT_ADJUSTED_BARS_ROOT,
        )
        assert res_dual.status == "ambiguous_entry_identity_span"
        assert res_dual.gross_return is None

        raw_root = Path("data/raw/swing_initial_fit_raw_share_canonical")
        if raw_root.exists():
            res_raw = resolve_entry_exit_marks(
                "cik:0000813828",
                "2022-02-16",
                "2022-03-03",
                identity_path=DEFAULT_SEC_IDENTITY_PATH,
                bars_root=raw_root,
            )
            assert res_raw.status == "resolved"
            assert res_raw.entry_close == pytest.approx(29.58)
            assert res_raw.exit_close == pytest.approx(35.44)
            assert res_raw.gross_return == pytest.approx(35.44 / 29.58 - 1.0)
            # Adjusted and raw returns agree within 2-decimal rounding (0.015 pp)
            assert res_adj.gross_return == pytest.approx(res_raw.gross_return, abs=2e-4)
