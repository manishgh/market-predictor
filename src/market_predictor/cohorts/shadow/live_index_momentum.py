"""Tonight's S&P 500 momentum picks, scored exactly as in the judge. Research only, no orders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import date
from typing import Final

import numpy as np
import pandas as pd

from market_predictor.core.errors import DataReadinessError
from market_predictor.core.symbols import company_symbol
from market_predictor.features.technical.index_momentum import SESSIONS_NEEDED, sp500_momentum_scores

MINIMUM_FRESH_SHARE: Final = 0.95


def rank_index_momentum(
    bars: pd.DataFrame, *, decision_date: date, entry_date: date, companies: Sequence[Sequence[str]], ticker_to_cik: Mapping[str, str],
    top_k: int,
) -> pd.DataFrame:
    """One row per member company. ``picked`` marks the stocks an account starting tonight would buy.

    ``may_buy``: a new purchase is allowed. ``keep_only``: an owned stock stays. ``sell``: it is sold at the next rebalance.
    ``no_data``: prices of the last 253 sessions are incomplete, so it has no score.
    """
    by_company = {company_symbol(t): cik for t, cik in ticker_to_cik.items() if "-" in t}
    cik_of = {
        min(own): next((cik for t in own if (cik := ticker_to_cik.get(t) or by_company.get(company_symbol(t)))), None)
        for own in companies if own
    }
    tickers = sorted(cik_of)  # one share class per company, as in the judge
    listed = {min(own): ",".join(sorted(own)) for own in companies if own}
    frame = bars.assign(_day=pd.to_datetime(bars["date"]).dt.date, _ticker=bars["symbol"].astype(str).str.upper())
    frame = frame.loc[frame["_day"] <= decision_date].drop_duplicates(["_ticker", "_day"], keep="last")
    days = sorted(frame.loc[frame["_ticker"] == "SPY", "_day"])
    if len(days) < SESSIONS_NEEDED or days[-1] != decision_date:
        raise DataReadinessError(f"momentum needs {SESSIONS_NEEDED} sessions of prices up to {decision_date}")
    close = frame.pivot(index="_day", columns="_ticker", values="close").reindex(index=days, columns=tickers).to_numpy(np.float64)
    fresh = int(np.isfinite(close[-1]).sum())
    if fresh < MINIMUM_FRESH_SHARE * len(tickers) or not tickers:
        raise DataReadinessError(f"only {fresh} of {len(tickers)} S&P 500 companies have a price for {decision_date}")
    scores = sp500_momentum_scores(close, np.asarray([len(days) - 1], dtype=np.int64), np.ones((1, len(tickers)), dtype=np.bool_))[0]
    table = pd.DataFrame({
        "decision_date": decision_date.isoformat(), "intended_entry_date": entry_date.isoformat(), "ticker": tickers,
        "security_id": [f"cik:{cik_of[t]}" if cik_of[t] else None for t in tickers],
        "share_classes": [listed[t] for t in tickers], "score": scores, "ref_close_usd": close[-1],
        "rule": np.select(
            [np.isnan(close[-SESSIONS_NEEDED:]).any(axis=0), scores >= 1.0, np.isfinite(scores)],
            ["no_data", "may_buy", "keep_only"], default="sell",
        ),
    }).sort_values(["score", "ticker"], ascending=[False, True], ignore_index=True)
    table["picked"] = (table["rule"] == "may_buy") & (table.index < top_k)
    return table.assign(research_only=True, actionable=False)


__all__ = ["rank_index_momentum"]
