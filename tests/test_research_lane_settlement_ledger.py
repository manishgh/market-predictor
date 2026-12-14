from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from market_predictor.modeling.portfolio.contracts import ContinuousWindows
from market_predictor.modeling.portfolio.settlement_ledger import (
    DocumentarySettlement,
    apply_documentary_settlements_to_windows,
    build_alpaca_cash_merger_settlements,
    load_verified_settlement_ledger,
)

VALID_SHA = "a" * 64


def _make_windows(stock_returns: np.ndarray, tradable: np.ndarray) -> ContinuousWindows:
    k_len = stock_returns.shape[0]
    return ContinuousWindows(
        horizon=5,
        decision_rows=np.array([0] * k_len, dtype=np.int64),
        entry_rows=np.array([1] * k_len, dtype=np.int64),
        exit_rows=np.array([6] * k_len, dtype=np.int64),
        years=np.array([2026] * k_len, dtype=np.int64),
        tradable=tradable,
        stock_returns=stock_returns,
        spy_returns=np.array([0.01] * k_len, dtype=np.float64),
        unfilled_eligible_entries=0,
        missing_exit_fallbacks=int((tradable & ~np.isfinite(stock_returns)).sum()),
    )


def test_settlement_resolves_only_missing_exit_within_window_and_preserves_observed() -> None:
    sessions = [f"2026-10-{d:02d}" for d in range(14, 22)]
    security_ids = ["cik:0000000001", "cik:0000000002", "cik:0000000003"]
    tradable = np.array([[True, True, True]], dtype=bool)
    stock_returns = np.array([[0.05, np.nan, np.nan]], dtype=np.float64)
    raw_opens = np.full((len(sessions), 3), 100.0, dtype=np.float64)
    raw_opens[1, 1] = 80.0
    raw_opens[1, 2] = 10.0

    settlements = [
        # Observed cell should NEVER be overwritten even if a record matches.
        DocumentarySettlement(
            security_id="cik:0000000001",
            ticker="AAA",
            effective_date="2026-10-19",
            action_type="cash_merger",
            cash_per_share_usd=150.0,
            source_reference="sec://8k/1",
            source_sha256=VALID_SHA,
        ),
        # Valid cash merger within (2026-10-15, 2026-10-20]: 95 / 80 - 1 = +0.1875.
        DocumentarySettlement(
            security_id="cik:0000000002",
            ticker="ATKR",
            effective_date="2026-10-19",
            action_type="cash_merger",
            cash_per_share_usd=95.0,
            source_reference="alpaca://ca/atkr",
            source_sha256=VALID_SHA,
        ),
        # Valid worthless removal: 0 / 10 - 1 = -1.0.
        DocumentarySettlement(
            security_id="cik:0000000003",
            ticker="ZERO",
            effective_date="2026-10-20",
            action_type="worthless_removal",
            cash_per_share_usd=0.0,
            source_reference="sec://form25/zero",
            source_sha256=VALID_SHA,
        ),
    ]

    updated, summary = apply_documentary_settlements_to_windows(
        _make_windows(stock_returns, tradable),
        sessions=sessions,
        security_ids=security_ids,
        entry_unadjusted_opens=raw_opens,
        settlements=settlements,
    )
    assert summary.initial_unresolved_cells == 2
    assert summary.resolved_cells == 2
    assert summary.remaining_unresolved_cells == 0
    assert updated.missing_exit_fallbacks == 0
    assert updated.stock_returns[0, 0] == pytest.approx(0.05)
    assert updated.stock_returns[0, 1] == pytest.approx(95.0 / 80.0 - 1.0)
    assert updated.stock_returns[0, 2] == pytest.approx(-1.0)


def test_settlement_fails_closed_on_out_of_window_ambiguous_or_unverified_records() -> None:
    sessions = [f"2026-10-{d:02d}" for d in range(14, 22)]
    security_ids = ["cik:0000000001", "cik:0000000002"]
    tradable = np.array([[True, True]], dtype=bool)
    stock_returns = np.array([[np.nan, np.nan]], dtype=np.float64)
    raw_opens = np.full((len(sessions), 2), 50.0, dtype=np.float64)

    settlements = [
        # Effective date on entry date (not strictly after entry) -> must NOT resolve.
        DocumentarySettlement(
            security_id="cik:0000000001",
            ticker="EARLY",
            effective_date="2026-10-15",
            action_type="cash_merger",
            cash_per_share_usd=55.0,
            source_reference="sec://1",
            source_sha256=VALID_SHA,
        ),
        # Two competing settlements in same window -> ambiguous, must stay NaN.
        DocumentarySettlement(
            security_id="cik:0000000002",
            ticker="AMBIG",
            effective_date="2026-10-17",
            action_type="cash_merger",
            cash_per_share_usd=55.0,
            source_reference="sec://2a",
            source_sha256=VALID_SHA,
        ),
        DocumentarySettlement(
            security_id="cik:0000000002",
            ticker="AMBIG",
            effective_date="2026-10-18",
            action_type="cash_merger",
            cash_per_share_usd=56.0,
            source_reference="sec://2b",
            source_sha256=VALID_SHA,
        ),
        # Invalid action_type (stock_merger without cash valuation) -> rejected.
        DocumentarySettlement(
            security_id="cik:0000000001",
            ticker="EARLY",
            effective_date="2026-10-18",
            action_type="stock_merger",
            cash_per_share_usd=55.0,
            source_reference="sec://bad",
            source_sha256=VALID_SHA,
        ),
    ]

    updated, summary = apply_documentary_settlements_to_windows(
        _make_windows(stock_returns, tradable),
        sessions=sessions,
        security_ids=security_ids,
        entry_unadjusted_opens=raw_opens,
        settlements=settlements,
    )
    assert summary.resolved_cells == 0
    assert summary.remaining_unresolved_cells == 2
    assert summary.rejected_invalid_records == 1
    assert np.isnan(updated.stock_returns[0, 0])
    assert np.isnan(updated.stock_returns[0, 1])


def test_load_verified_settlement_ledger_and_alpaca_extractor(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    ledger_path.write_text(
        json.dumps(
            {
                "schema": "market_predictor.research_lane.settlement_ledger.v1",
                "settlements": [
                    {
                        "security_id": "cik:0001666134",
                        "ticker": "ATKR",
                        "effective_date": "2026-10-19",
                        "payable_date": "2026-10-20",
                        "action_type": "cash_merger",
                        "cash_per_share_usd": 95.0,
                        "source_reference": "alpaca://ca/db83d5b0",
                        "source_sha256": VALID_SHA,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_verified_settlement_ledger(ledger_path)
    assert len(loaded) == 1 and loaded[0].ticker == "ATKR"

    extracted = build_alpaca_cash_merger_settlements(
        [
            {
                "announcements": {
                    "cash_mergers": [
                        {
                            "id": "m1",
                            "acquiree_symbol": "ATKR",
                            "effective_date": "2026-10-19",
                            "payable_date": "2026-10-20",
                            "rate": 95.0,
                        }
                    ],
                    "worthless_removals": [
                        {
                            "id": "w1",
                            "symbol": "GONE",
                            "effective_date": "2026-10-19",
                        }
                    ],
                }
            }
        ],
        ticker_to_security_id={"ATKR": "cik:0001666134", "GONE": "cik:0000000099"},
        source_reference="corporate_actions.json",
        source_sha256=VALID_SHA,
    )
    assert len(extracted) == 2
    assert {r.action_type for r in extracted} == {"cash_merger", "worthless_removal"}


def test_cash_and_stock_merger_settlement_and_repo_sec_settlement_ledger() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ledger_path = repo_root / "configs" / "runs" / "sec_documentary_settlements.json"
    records = load_verified_settlement_ledger(ledger_path)
    by_tk = {r.ticker: r for r in records}
    assert {"CTB", "PLAN", "ONEM", "IAA"}.issubset(by_tk.keys())
    assert by_tk["CTB"].action_type == "cash_and_stock_merger"
    assert by_tk["IAA"].action_type == "cash_and_stock_merger"
    assert by_tk["PLAN"].cash_per_share_usd == pytest.approx(63.75)
    assert by_tk["ONEM"].cash_per_share_usd == pytest.approx(18.0)

    # Verify stock-leg liquidation cost accounting on cash_and_stock_merger.
    val_gross = by_tk["CTB"].resolve_per_share_value_usd(stock_liquidation_cost_rate=0.0)
    val_net = by_tk["CTB"].resolve_per_share_value_usd(stock_liquidation_cost_rate=0.0025)
    assert val_gross is not None and val_net is not None
    assert val_gross[0] == pytest.approx(41.75 + 0.907 * 19.39)
    assert val_net[2] == pytest.approx((0.907 * 19.39) * 0.0025)
    assert val_net[0] == pytest.approx(val_gross[0] - val_net[2])
