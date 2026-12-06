"""Date-fresh issuer identity renewal must preserve the reviewed ownership."""

from datetime import UTC, date, datetime
from unittest.mock import patch

import pytest
from pydantic import SecretStr

from market_predictor.config import Settings
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import json_sha256
from market_predictor.research_lane import live_cohort
from market_predictor.sources.sec import SecSource

SUBMISSIONS = {"cik": "0001124804", "name": "Veradigm Inc.", "tickers": [], "exchanges": []}
ASSET = {
    "id": "8df729b2-2345-460d-809c-59f6c7980c17", "class": "us_equity", "symbol": "MDRX",
    "name": "VERADIGM INC COM", "exchange": "OTC", "status": "active", "tradable": False,
}


@pytest.mark.parametrize("change", [{}, {"id": "new-owner"}, {"symbol": "OTHER"}, {"name": "OTHER INC COM"},
                                   {"status": "inactive"}, {"exchange": "NASDAQ"}, {"class": "crypto"}])
def test_fresh_identity_renews_only_exact_reviewed_asset(change):
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"),
                   SEC_USER_AGENT="MarketPredictor ops@marketpredictor.io")
    owner = {"cik": "0001124804", "ticker": "MDRX", "verified_through": "2026-11-27",
             "submissions_sha256": json_sha256(SUBMISSIONS)}
    observed = datetime(2026, 11, 30, 22, tzinfo=UTC)
    with patch.object(live_cohort.HttpClient, "get_json", side_effect=[SUBMISSIONS, {**ASSET, **change}]):
        if change:
            with pytest.raises(DataReadinessError, match="identity differs"):
                live_cohort._fresh_supplemental_owner(cfg, SecSource(cfg), owner, date(2026, 11, 30), observed)
        else:
            result = live_cohort._fresh_supplemental_owner(cfg, SecSource(cfg), owner, date(2026, 11, 30), observed)
            assert result["verified_through"] == "2026-11-30"
            assert result["asset"]["tradable"] is False
            assert result["asset_sha256"] == json_sha256(ASSET)
            assert owner["verified_through"] == "2026-11-27"


def test_future_session_and_changed_sec_issuer_do_not_renew():
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"),
                   SEC_USER_AGENT="MarketPredictor ops@marketpredictor.io")
    owner = {"cik": "0001124804", "ticker": "MDRX", "submissions_sha256": json_sha256(SUBMISSIONS)}
    observed = datetime(2026, 11, 29, 22, tzinfo=UTC)
    with patch.object(live_cohort.HttpClient, "get_json") as fetch:
        with pytest.raises(DataReadinessError, match="future session"):
            live_cohort._fresh_supplemental_owner(cfg, SecSource(cfg), owner, date(2026, 11, 30), observed)
        fetch.assert_not_called()
    for poison in ({"name": "Different Inc."}, {"cik": "0001000001"}, {"filings": {"recent": {}}}):
        with patch.object(live_cohort.HttpClient, "get_json", return_value={**SUBMISSIONS, **poison}) as fetch:
            with pytest.raises(DataReadinessError, match="another ownership review"):
                live_cohort._fresh_supplemental_owner(cfg, SecSource(cfg), owner, date(2026, 11, 27), observed)
            assert fetch.call_count == 1
