import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from market_predictor.research_lane import paper_entry_audit as audit

ENTRY = datetime(2026, 11, 30, 14, 30, tzinfo=UTC)


def broker_order(order_id, status="filled", qty="100", price="20"):
    return dict(
        id=order_id,
        symbol="CXW",
        side="buy",
        client_order_id="trial-cxw",
        notional="2000",
        filled_qty=qty,
        filled_avg_price=price,
        status=status,
    )


def test_multiple_receipts_and_partial_fills_do_not_double_count(tmp_path):
    uri = "https://paper-api.alpaca.markets/v2/orders"

    def receipt(seq, kind, method, endpoint, body, code=200):
        path = tmp_path / f"20261130T14300{seq}Z-example.json"
        path.write_text(
            json.dumps(
                dict(
                    Kind=kind,
                    Method=method,
                    Uri=endpoint,
                    Body=json.dumps(body),
                    RequestedAtUtc=(ENTRY + timedelta(seconds=seq)).isoformat(),
                    StatusCode=code,
                )
            )
        )

    receipt(0, "request", "POST", uri, dict(side="buy", symbol="CXW"))
    receipt(1, "response", "POST", uri, broker_order("one", "partially_filled", "25"), 201)
    receipt(2, "response", "GET", uri + ":by_client_order_id?client_order_id=trial-cxw", broker_order("one"))
    receipt(3, "response", "GET", uri + ":by_client_order_id?client_order_id=trial-cxw", broker_order("one"))
    attempts, orders, issues = audit.order_evidence(tmp_path, ENTRY, ENTRY + timedelta(hours=1))
    assert issues == [] and attempts["CXW"] == len(orders) == 1
    row = audit.audit_pick("CXW", 1, orders, ENTRY, ENTRY, Decimal(2000), {"open_usd": 16}, 19.9)
    assert row["status"] == "filled" and row["flags"] == [] and row["filled_usd"] == 2000
    assert row["buy_fill_minus_open_bps"] == pytest.approx((20 / 19.9 - 1) * 10000)
    assert row["buy_fill_minus_open_usd_total"] == pytest.approx(10)
    assert row["research_adjusted_open_usd"] == 16


def test_reports_missing_partial_duplicate_and_uncertain_attempt():
    def grade(attempts, orders, now=ENTRY + timedelta(hours=1)):
        return audit.audit_pick("CXW", attempts, orders, ENTRY, now, Decimal(2000), {}, None)

    assert grade(0, {}, ENTRY - timedelta(seconds=1))["status"] == "pending_open"
    assert grade(0, {})["status"] == "missing_order"
    assert grade(1, {})["status"] == "unconfirmed_submission"
    partial = grade(1, {"one": broker_order("one", "canceled", "10")})
    assert partial["status"] == "partial" and partial["filled_usd"] == 200
    assert "missing_verified_entry_open" in partial["flags"] and partial["buy_fill_minus_open_bps"] is None
    duplicate = grade(2, {k: broker_order(k) for k in ("one", "two")})
    assert duplicate["accepted_orders"] == 2 and duplicate["status"] == "duplicate"
    assert "duplicate_accepted_orders" in duplicate["flags"]
    retry = grade(2, {"one": broker_order("one")})
    assert retry["status"] == "filled" and retry["accepted_orders"] == 1
    assert "multiple_submission_attempts" in retry["flags"]


def test_exit_reconciles_only_owned_fills_and_carries_matched_research():
    row = audit.audit_pick("CXW", 1, {"a": broker_order("a")}, ENTRY, ENTRY, Decimal(2000), {}, 20)
    deadline = ENTRY + timedelta(days=14)
    first = dict(Id="b", Symbol="CXW", Side="sell", FilledQuantity=30, FilledAveragePrice=21)
    result = audit.exit_reconciliation([row], [first], deadline, deadline, {}, False)
    assert result["picks"][0]["remaining_shares"] == "70" and result["picks"][0]["status"] == "partial_exit"
    assert result["realized_order_pnl_before_fees_usd"] is None
    second = {**first, "Id": "c", "FilledQuantity": 70}
    period = {"arms": {"sector": {"net": 0.04}, "unfiltered": {"net": 0.02}}, "spy": 0.01}
    closed = audit.exit_reconciliation([row], [first, first, second], deadline, deadline, period, True)
    assert closed["broker_reconciled_flat"] and closed["realized_order_pnl_before_fees_usd"] == 100
    assert closed["matched_research_net"] == {"sector": 0.04, "unfiltered": 0.02} and closed["matched_spy"] == 0.01


def test_execution_parity_flags_nov30_partial_fills_and_passes_equal_full_fills():
    nov30_rows = [
        {"symbol": "CXW", "filled_usd": 751.20},
        {"symbol": "VAC", "filled_usd": 984.69},
        {"symbol": "URBN", "filled_usd": 1799.97},
        {"symbol": "BHC", "filled_usd": 756.90},
        {"symbol": "BFH", "filled_usd": 1999.99},
    ]
    parity = audit.execution_parity_summary(nov30_rows, Decimal(10000))
    assert parity["parity_gradeable"] is False
    assert parity["deployed_usd"] == pytest.approx(6292.75)
    assert parity["deployed_share"] == pytest.approx(0.629275)
    assert parity["idle_unfilled_usd"] == pytest.approx(3707.25)
    assert parity["actual_weights_pct"]["BFH"] == pytest.approx(100.0 * 1999.99 / 6292.75)
    assert parity["max_weight_distortion_pp"] == pytest.approx(100.0 * 1999.99 / 6292.75 - 20.0)
    assert any(i.startswith("deployed_capital_below_threshold:") for i in parity["parity_issues"])
    assert any(i.startswith("weight_distortion_exceeds_threshold:") for i in parity["parity_issues"])

    full_rows = [{"symbol": s, "filled_usd": 2000.0} for s in ("CXW", "VAC", "URBN", "BHC", "BFH")]
    full_parity = audit.execution_parity_summary(full_rows, Decimal(10000))
    assert full_parity["parity_gradeable"] is True
    assert full_parity["parity_issues"] == []
    assert full_parity["max_weight_distortion_pp"] == pytest.approx(0.0)
