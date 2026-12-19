"""Point-in-time research signals. Keep a session's observed move separate from a forward prediction."""
from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from statistics import median
from typing import Any

import pandas as pd

from market_predictor.catalysts.issuer_events.catalyst_decay import SOFT_NEGATIVE_SELL_THRESHOLD
from market_predictor.catalysts.issuer_events.news_classifier import NewsArticleRecord
from market_predictor.cohorts.shadow.live_market_metrics import LiveNewsSummary, summarize_causal_news_by_ticker
from market_predictor.core.calendar import get_xnys_calendar, resolve_xnys_session_clock

PriceSeries = Sequence[tuple[datetime, float]]


def downgrade_reaction(
    prices: PriceSeries, benchmark: PriceSeries, *, event: datetime, cutoff: datetime, interval: timedelta,
) -> dict[str, Any] | None:
    """Compare completed, time-aligned bars around provider availability. Skip the event bar."""
    def clean(series: PriceSeries) -> dict[datetime, float]:
        return {t: p for t, p in series if t <= cutoff and math.isfinite(p) and p > 0}
    stock, index = clean(prices), clean(benchmark)
    shared = sorted(stock.keys() & index.keys())
    anchor = max((t for t in shared if t <= event), default=None)
    after = [t for t in shared if (t > event if interval == timedelta(days=1) else t - interval >= event)]
    if (interval <= timedelta(0) or anchor is None or event - anchor > interval * 2 or len(after) < 2
            or cutoff - after[-1] > interval * 2 or after[0] - event > interval * 3):
        return None
    last = after[-1]
    low = min(after, key=stock.__getitem__)
    move = stock[last] / stock[anchor] - 1
    relative = move - (index[last] / index[anchor] - 1)
    dipped = stock[low] < stock[anchor]
    return {
        "anchor_at": anchor.isoformat(), "anchor": stock[anchor], "low_close": stock[low],
        "last_at": last.isoformat(), "last": stock[last], "return": move, "excess": relative,
        "recovered": dipped and move >= 0, "relative_recovery": dipped and move >= 0 and relative >= 0,
    }


def observed_industries(screener: pd.DataFrame, cutoff: datetime) -> dict[str, str]:
    if not {"ticker", "industry", "observed_at_utc"}.issubset(screener.columns):
        return {}
    observed = pd.to_datetime(screener["observed_at_utc"], utc=True, errors="coerce")
    valid = (observed <= cutoff) & (observed >= cutoff - timedelta(days=7))
    rows = screener.loc[valid, ["ticker", "industry"]].dropna()
    return {str(t).strip().upper(): str(i).strip().casefold() for t, i in rows.itertuples(index=False, name=None)
            if str(i).strip().casefold() not in {"", "unknown", "none", "-", "n/a", "nan"}}


def session_returns(bars: pd.DataFrame, *, prior: date, session: date) -> dict[str, float]:
    """Only the exact consecutive pair of completed exchange sessions is eligible."""
    symbol = "symbol" if "symbol" in bars else "ticker"
    day = "date" if "date" in bars else "session_date"
    if not {symbol, day, "close"}.issubset(bars.columns):
        return {}
    dates = pd.to_datetime(bars[day], errors="coerce").dt.date
    eligible = dates.isin([prior, session])
    if "available_at_utc" in bars:
        times = pd.to_datetime(bars["available_at_utc"], utc=True, errors="coerce")
        eligible &= times <= resolve_xnys_session_clock(session).session_close_utc
    pairs = bars.loc[eligible, [symbol, "close"]].copy()
    pairs["session"] = dates[eligible]
    pairs[symbol] = pairs[symbol].astype(str).str.strip().str.upper()
    pairs = pairs.drop_duplicates([symbol, "session"], keep=False)
    pairs["close"] = pd.to_numeric(pairs.close, errors="coerce")
    grouped = pairs.pivot(index=symbol, columns="session", values="close")
    if prior not in grouped or session not in grouped:
        return {}
    return {str(t): float(b / a - 1) for t, a, b in grouped[[prior, session]].itertuples(name=None)
            if math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0}


def nightly_context(
    bars: pd.DataFrame, industries: Mapping[str, str], news: Mapping[str, LiveNewsSummary], *, prior: date, session: date,
) -> dict[str, dict[str, Any]]:
    """Track multi-session recoveries against SPY. Same-day intraday paths require minute evidence."""
    cutoff = resolve_xnys_session_clock(session).session_close_utc
    returns = session_returns(bars, prior=prior, session=session)
    ratings = {t: n.events.last_downgrade for t, n in news.items()
               if t in returns and n.events and n.events.last_downgrade}
    reactions: dict[str, dict[str, Any]] = {}
    if ratings and "SPY" in returns:
        sym = "symbol" if "symbol" in bars else "ticker"
        day = "date" if "date" in bars else "session_date"
        subset = bars.loc[bars[sym].isin([*ratings, "SPY"])].copy()
        if "available_at_utc" in subset:
            subset = subset[pd.to_datetime(subset["available_at_utc"], utc=True, errors="coerce") <= cutoff]
        subset["_day"] = pd.to_datetime(subset[day], errors="coerce").dt.date
        subset = subset[subset["_day"].between(session - timedelta(days=8), session)]
        subset = subset.drop_duplicates([sym, "_day"], keep=False)
        subset["close"] = pd.to_numeric(subset["close"], errors="coerce")
        series: dict[str, list[tuple[datetime, float]]] = defaultdict(list)
        calendar = get_xnys_calendar()
        closes = {d: resolve_xnys_session_clock(d).session_close_utc for d in subset["_day"].unique()
                  if calendar.is_session(pd.Timestamp(d))}
        for ticker, d, price in subset[[sym, "_day", "close"]].dropna().itertuples(index=False, name=None):
            if d in closes:
                series[ticker].append((closes[d], float(price)))
        for ticker, event in ratings.items():
            r = downgrade_reaction(series[ticker], series["SPY"], event=event, cutoff=cutoff, interval=timedelta(days=1))
            if r:
                reactions[ticker] = {**r, "benchmark": "SPY"}
    return market_context(returns, industries, news, cutoff=cutoff, reactions=reactions)


def market_context(
    returns: Mapping[str, float], industries: Mapping[str, str], news: Mapping[str, LiveNewsSummary],
    *, cutoff: datetime, reactions: Mapping[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Leave the subject out of its peer benchmark. Do not treat reports as company orders."""
    groups: dict[str, set[str]] = defaultdict(set)
    for symbol, group in industries.items():
        groups[group].add(symbol)
    spy = returns.get("SPY")
    result: dict[str, dict[str, Any]] = {}
    for symbol in sorted(set(returns) | set(news)):
        industry = industries.get(symbol)
        peers = groups[industry] - {symbol} if industry else set()
        moves = [returns[t] for t in peers if t in returns and math.isfinite(returns[t])]
        sufficient = len(moves) >= 3 and len(moves) * 2 >= len(peers)
        center = median(moves) if sufficient else None
        breadth = sum(x > 0 for x in moves) / len(moves) if sufficient else None
        reports = sorted({(at, kind, event_id, peer) for peer in peers
                          if (data := news.get(peer)) and data.events
                          for at, kind, event_id in data.events.policy if cutoff - timedelta(days=1) <= at <= cutoff})
        policy = sorted({r[1] for r in reports})
        own = returns.get(symbol)
        summary = news.get(symbol)
        events = summary.events if summary else None
        decay = summary.decay_summary if summary else None
        positive = bool(events and events.positives) or bool(decay and decay.decayed_positive_weight > 0.0)
        concerns = set(events.negatives) if events else set()
        if decay is not None:
            hard = bool(decay.hard_negative_catalyst_active or (summary and summary.guidance_cut_or_miss))
            active_soft_neg = bool(decay.soft_negative_weight >= SOFT_NEGATIVE_SELL_THRESHOLD)
        else:
            hard = bool(concerns - {"analyst_downgrade"}) or bool(summary and summary.guidance_cut_or_miss)
            active_soft_neg = bool(concerns)
        reaction = (reactions or {}).get(symbol) if events and events.last_downgrade else None
        if hard:
            signal = "adverse_company_event"
        elif own is None or spy is None or center is None or breadth is None:
            signal = "insufficient_market_data"
        elif own > 0 and spy > 0 and center > 0 and breadth > 0.5:
            supportive = positive or policy == ["easing_report"]
            if "restriction_report" in policy or (active_soft_neg and not (reaction and reaction["relative_recovery"])):
                signal = "positive_market_mixed_news"
            elif supportive and own > spy:
                signal = "positive_market_and_catalysts"
            else:
                signal = "positive_market"
        elif own < 0 and spy < 0 and center < 0 and breadth < 0.5:
            signal = "negative_market"
        else:
            signal = "mixed_market"
        result[symbol] = {
            "as_of_utc": cutoff.isoformat(), "research_only": True, "actionable": False, "signal": signal,
            "return": own, "spy_return": spy, "industry": industry, "peer_count": len(moves),
            "peer_universe": len(peers), "peer_median": center, "peer_fraction_up": breadth,
            "vs_spy": own - spy if own is not None and spy is not None else None,
            "vs_industry": own - center if own is not None and center is not None else None,
            "peer_policy_reports_24h": [{"observed": at.isoformat(), "type": kind, "id": key, "ticker": tk}
                                        for at, kind, key, tk in reports],
            "positive_events": list(events.positives) if events else None,
            "negative_events": list(events.negatives) if events else None,
            "target_only_ids": list(events.target_only_ids) if events else None,
            "speculative_earnings_ids": list(events.speculative_earnings_ids) if events else None,
            "last_downgrade": events.last_downgrade.isoformat() if events and events.last_downgrade else None,
            "downgrade_reaction": reaction,
            "catalyst_decay": decay.to_dict() if decay is not None else None,
        }
    return result


def intraday_market_context(
    *, prior_close: Mapping[str, float], prior_session: date, completed_minutes: Mapping[str, PriceSeries],
    screener: pd.DataFrame, articles: Sequence[NewsArticleRecord], cutoff: datetime,
    benchmarks: Mapping[str, str],
) -> dict[str, dict[str, Any]]:
    """Use only the last *completed* minute common to all comparisons. Never write a nightly snapshot."""
    if cutoff.tzinfo is None or cutoff.utcoffset() != timedelta(0):
        raise ValueError("An explicit UTC cutoff is required")
    clock = resolve_xnys_session_clock(prior_session)
    session = resolve_xnys_session_clock(clock.next_tradable_session)
    if not session.session_open_utc < cutoff <= session.session_close_utc:
        raise ValueError("The reference close must be from the previous exchange session")
    minute = timedelta(minutes=1)
    mark = cutoff.replace(second=0, microsecond=0)
    news = summarize_causal_news_by_ticker(articles, decision_cutoff_utc=cutoff)
    returns: dict[str, float] = {}
    reactions: dict[str, dict[str, Any]] = {}
    for ticker, series in completed_minutes.items():
        prior_price = prior_close.get(ticker)
        prices = [v for t, v in series if t == mark and t > session.session_open_utc]
        if (len(prices) != 1 or prior_price is None or not math.isfinite(prior_price) or prior_price <= 0
                or not math.isfinite(prices[0]) or prices[0] <= 0):
            continue
        returns[ticker] = prices[0] / prior_price - 1
        events = news[ticker].events if ticker in news else None
        benchmark = benchmarks.get(ticker)
        if events and events.last_downgrade and benchmark and benchmark != ticker:
            response = downgrade_reaction(
                series, completed_minutes.get(benchmark, ()), event=events.last_downgrade,
                cutoff=cutoff, interval=minute,
            )
            if response:
                reactions[ticker] = {**response, "benchmark": benchmark}
    return market_context(returns, observed_industries(screener, cutoff), news, cutoff=cutoff, reactions=reactions)
