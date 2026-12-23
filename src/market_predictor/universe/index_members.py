"""The nightly S&P 500 list: where it is saved, and how old it may be."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd
import pyarrow.parquet as pq

from market_predictor.core.calendar import get_xnys_calendar

INDEX_MEMBERS_FOLDER: Final = "sp500_members"
INDEX_MEMBERS_FILE: Final = "members.parquet"


@dataclass(frozen=True, slots=True)
class IndexMembers:
    tickers: frozenset[str]
    as_of: date | None
    companies: tuple[tuple[str, ...], ...] = ()
    """The tickers of each company, so that two share classes are not counted as two companies."""

    def problem(self, session: date) -> str | None:
        """Why this list must not be used on ``session``, in plain words."""
        if not self.tickers or self.as_of is None:
            return "the S&P 500 list is missing, so large companies cannot be left out"
        if self.as_of < oldest_usable_day(session):
            return f"the S&P 500 list is from {self.as_of}, older than {oldest_usable_day(session)}"
        return None


def oldest_usable_day(session: date) -> date:
    """The fund publishes each evening's holdings the next morning, so the session before is the newest there is."""
    return cast(date, pd.Timestamp(get_xnys_calendar().previous_session(pd.Timestamp(session))).date())


def load_index_members(free_feeds: Path, session: date, *, known_before: datetime) -> IndexMembers:
    """The newest list saved for ``session`` or earlier and downloaded before ``known_before``."""
    for folder in sorted((free_feeds / INDEX_MEMBERS_FOLDER).glob("????-??-??"), reverse=True):
        path = folder / INDEX_MEMBERS_FILE
        if folder.name > session.isoformat() or not path.is_file():
            continue
        frame: pd.DataFrame = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
        observed = pd.to_datetime(frame["observed_at_utc"], utc=True).max()
        as_of = date.fromisoformat(str(frame["as_of_date"].max()))
        if observed < pd.Timestamp(known_before) and as_of <= session:
            companies = tuple(tuple(sorted(group.astype(str))) for _, group in frame.groupby("issuer")["ticker"])
            return IndexMembers(frozenset(frame["ticker"].astype(str)), as_of, companies)
    return IndexMembers(frozenset(), None)


__all__ = ["INDEX_MEMBERS_FILE", "INDEX_MEMBERS_FOLDER", "IndexMembers", "load_index_members", "oldest_usable_day"]
