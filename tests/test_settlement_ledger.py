from __future__ import annotations

from pathlib import Path

import pytest

from market_predictor.modeling.portfolio.settlement_ledger import load_verified_settlement_ledger

VALID_SHA = "a" * 64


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
