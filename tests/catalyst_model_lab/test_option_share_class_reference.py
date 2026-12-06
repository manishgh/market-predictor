import json
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from market_predictor.catalyst_model_lab.option_contract_reference import standard_reference_spec
from market_predictor.catalyst_model_lab.prospective_collector import parse_alpaca_opra_snapshot_payload


@pytest.mark.parametrize(("ticker", "root"), [("BRK.B", "BRKB"), ("BF.B", "BFB")])
def test_share_class_root_requires_verified_issuer_and_deliverable(ticker: str, root: str) -> None:
    symbol = f"{root}261218C00065000"
    asset = "1b26d9ac-bb89-4073-99d7-0fe7e39654cb"
    issuer = "cik:0000000001"
    contract = {
        "id": "93ea2f50-9446-4c28-9a58-97feafc4639b", "symbol": symbol, "underlying_asset_id": asset,
        "root_symbol": root, "underlying_symbol": ticker, "strike_price": "65", "status": "active",
        "expiration_date": "2026-12-18", "type": "call", "multiplier": "100", "size": "100",
        "deliverables": [{"type": "equity", "symbol": ticker, "asset_id": asset, "amount": "100",
                          "allocation_percentage": "100", "delayed_settlement": False, "settlement_method": "CCC"}],
    }
    spec = standard_reference_spec(contract, ticker, issuer)
    assert spec is not None
    assert spec.underlying_ticker == ticker
    assert standard_reference_spec({**contract, "root_symbol": root + "1"}, ticker, issuer) is None
    now = datetime(2026, 12, 7, 20, 59, tzinfo=UTC)
    raw = json.dumps({"snapshots": {symbol: {"latestQuote": {
        "t": now.isoformat(), "bp": 1.0, "ap": 1.1, "bs": 2, "as": 3,
    }}}}).encode()
    for master, expected in ((None, 0), (replace(spec, underlying_issuer_id="other"), 0), (spec, 1)):
        quotes, _ = parse_alpaca_opra_snapshot_payload(
            raw, expected_underlying=ticker, underlying_issuer_id=issuer, local_receipt_utc=now,
            explicit_feed="opra", verified_contracts_by_symbol={symbol: master} if master else None,
        )
        assert len(quotes) == expected
