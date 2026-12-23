"""Download what holders were paid when a company was bought or its shares were removed.

``python -m market_predictor.collection.merger_payouts``. The broker (Alpaca) records the cash and shares per old share and
the day it processed them. Records are complete from about mid-2020; earlier payouts come from the SEC documents listed in
``configs/runs/sec_documentary_settlements.json``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.io import write_json_atomic
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.alpaca_opra_snapshots import build_alpaca_source_if_configured

OUTPUT: Final = Path("data/raw/free_feeds/alpaca_corporate_actions/merger_payouts.json")
KINDS: Final = ("cash_mergers", "stock_mergers", "stock_and_cash_mergers", "redemptions", "worthless_removals")
REQUESTED: Final = "cash_merger,stock_merger,stock_and_cash_merger,redemption,worthless_removal"
Page = Mapping[str, Any]


def fetch_page(first: date, last: date, token: str | None, types: str = REQUESTED) -> Page:
    source = build_alpaca_source_if_configured()
    if source is None:
        raise DataReadinessError("Alpaca keys are missing from .env")
    params: dict[str, Any] = {
        "types": types, "start": first.isoformat(), "end": last.isoformat(), "limit": 1000, "sort": "asc",
    }
    if token:
        params["page_token"] = token
    payload, _ = source.client.get_json_with_headers(
        AlpacaSource.corporate_actions_url, headers=source.headers, params=params, retries=5
    )
    return cast(Page, payload)


def collect_merger_payouts(
    output: Path, *, first: date, last: date, fetch: Callable[[date, date, str | None], Page] = fetch_page,
) -> list[dict[str, Any]]:
    """Save every record of the period with its kind. Nothing is filled in or corrected."""
    records: list[dict[str, Any]] = []
    for year in range(first.year, last.year + 1):
        token: str | None = None
        while True:
            page = fetch(max(first, date(year, 1, 1)), min(last, date(year, 12, 31)), token)
            actions = cast(Mapping[str, Sequence[Mapping[str, Any]]], page.get("corporate_actions") or {})
            records.extend({"kind": kind, **row} for kind in KINDS for row in actions.get(kind, ()))
            token = page.get("next_page_token")
            if not token:
                break
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output, {
        "schema": "market_predictor.merger_payouts.v1", "source": AlpacaSource.corporate_actions_url,
        "retrieved_at_utc": datetime.now(UTC).isoformat(), "first": first.isoformat(), "last": last.isoformat(), "records": records,
    })
    return records


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    records = collect_merger_payouts(OUTPUT, first=date(2018, 1, 1), last=date(2024, 5, 28))
    print(f"{len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
