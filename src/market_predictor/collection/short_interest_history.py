"""Download every published short-interest report of the test period, for companies that later delisted too.

``python -m market_predictor.collection.short_interest_history``. The older saved files list only 1,108 symbols chosen
in advance, which left out more of the companies that later disappeared than of those that survived.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    file_artifact_record,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.core.calendar import get_xnys_calendar
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.finra_short import FinraShortSource

OUTPUT: Final = Path("data/raw/free_feeds/finra_short/historical_consolidated_si/midcap_consolidated_si_2018_2024.parquet")
ROSTER: Final = Path("data/research/research_lane/wider_us_universe/roster_spans.parquet")
FIRST_DAY: Final = date(2018, 1, 1)
LAST_DAY: Final = date(2024, 5, 28)
PARALLEL_REPORTS: Final = 4


def settlement_days(first: date, last: date) -> list[date]:
    """FINRA's two settlement days a month: the last session up to the 15th and the last session of the month."""
    found: dict[tuple[int, int, bool], date] = {}
    for session in get_xnys_calendar().sessions_in_range(pd.Timestamp(first), pd.Timestamp(last) + pd.offsets.MonthEnd(0)):
        found[(session.year, session.month, session.day > 15)] = date(session.year, session.month, session.day)
    return [day for day in sorted(found.values()) if day <= last]


def collect_short_interest_history(
    symbols: frozenset[str], output: Path, *, first: date = FIRST_DAY, last: date = LAST_DAY, source: FinraShortSource | None = None,
) -> pd.DataFrame:
    finra = source or FinraShortSource()

    def report(day: date) -> list[dict[str, Any]]:
        rows = [r.to_dict() for r in finra.fetch_short_interest(settlement_date=day).records if r.symbol in symbols]
        if not rows:
            raise DataReadinessError(f"FINRA returned no short interest for settlement day {day.isoformat()}")
        print(f"{day.isoformat()}: {len(rows)} companies", file=sys.stderr, flush=True)
        return rows

    days = settlement_days(first, last)
    with ThreadPoolExecutor(PARALLEL_REPORTS) as pool:
        frame = pd.DataFrame([row for rows in pool.map(report, days) for row in rows])
    write_parquet_atomic(output, frame)
    write_manifest_atomic(output.with_suffix(".manifest.json"), {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "finra_short_interest_history",
        "observed_at_utc": datetime.now(UTC).isoformat(),
        "availability_rule": "dissemination_date = settlement_date + 9 sessions",
        "settlement_date_count": len(days),
        "ticker_count": int(frame["symbol"].nunique()),
        "files": [file_artifact_record(output, output.parent, row_count=len(frame))],
    })
    return frame


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    tickers = cast(Any, pq).read_table(ROSTER, columns=["ticker"]).to_pandas()["ticker"]
    collect_short_interest_history(frozenset(str(t).upper() for t in tickers), OUTPUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
