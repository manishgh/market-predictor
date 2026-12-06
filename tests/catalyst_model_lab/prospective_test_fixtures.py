"""Synthetic, offline D3 evidence for prospective collector tests."""

from typing import Any


def d3_signoff_fixture() -> dict[str, Any]:
    contract = "AAPL260717C00230000"
    stamped = {
        "request_utc": "2026-07-07T19:58:00Z",
        "receipt_utc": "2026-07-07T19:58:01Z",
        "http_status": 200,
    }
    quote = {"bp": 4.10, "ap": 4.25, "bs": 15, "as": 20, "t": "2026-07-07T19:58:00Z"}
    return {
        "gate_d3_1": {
            "opra_probe": {
                **stamped,
                "occ_symbol": contract,
                "request_url": f"https://data.alpaca.markets/v1beta1/options/quotes/latest?symbols={contract}&feed=opra",
                "contract_listing": {
                    "symbol": contract,
                    "status": "active",
                    "expiration_date": "2026-07-17",
                    "observed_at_utc": "2026-07-07T19:57:00Z",
                },
                "payload": {"feed": "opra", "quotes": {contract: dict(quote)}},
            },
            "sip_probe": {
                **stamped,
                "request_url": "https://data.alpaca.markets/v2/stocks/quotes/latest?symbols=SPY,AAPL&feed=sip",
                "payload": {"feed": "sip", "quotes": {"SPY": dict(quote), "AAPL": dict(quote)}},
            },
        },
        "gate_d3_2": {
            "owner_approved": True,
            "feeds": ["opra", "sip"],
            "subscriber_class": "synthetic nonprofessional account fixture",
            "permitted_users": ["synthetic account owner"],
            "automated_local_retention_permitted": True,
            "research_replay_permitted": True,
            "storage_boundary": "local_workstation_only",
            "retention_limit_days": 365,
            "agreement_version": "synthetic-data-agreement",
            "deletion_obligations": "Delete expired data and purge on termination.",
        },
    }
