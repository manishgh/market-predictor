"""Regression tests for historical 8-K Item 2.02 pre-close release headline classification."""

from __future__ import annotations

from market_predictor.catalyst_model_lab.historical_cohort import (
    _is_direct_issuer_actual_release_headline,
)


def test_pre_close_headline_classifier_distinguishes_actual_releases_from_previews_and_peers() -> None:
    """Ensure genuine pre-close issuer earnings headlines are flagged while previews and peer mentions are ignored."""
    aapl_tokens = frozenset({"APPLE"})
    schw_tokens = frozenset({"CHARLES", "SCHWAB"})
    hal_tokens = frozenset({"HALLIBURTON"})
    nflx_tokens = frozenset({"NETFLIX"})
    ea_tokens = frozenset({"ELECTRONIC", "ARTS"})

    assert _is_direct_issuer_actual_release_headline(
        "Charles Schwab Ticks Higher On Q2 Earnings Beat",
        ticker="SCHW",
        issuer_tokens=schw_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "From Halliburton Q3 Earnings Conference Call: Will Keep Cutting Costs",
        ticker="HAL",
        issuer_tokens=hal_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "Recap: Charles Schwab Q1 Earnings",
        ticker="SCHW",
        issuer_tokens=schw_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        "Halliburton: Q1 Earnings Insights",
        ticker="HAL",
        issuer_tokens=hal_tokens,
    )

    assert not _is_direct_issuer_actual_release_headline(
        "PayPal Likely To Post Rise In Q2 Earnings; Here's A Look At Recent Price Target Changes",
        ticker="PYPL",
        issuer_tokens=frozenset({"PAYPAL"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Microsoft Reports Q1 Earnings Tuesday: What This Analyst Says Is The Linchpin",
        ticker="MSFT",
        issuer_tokens=frozenset({"MICROSOFT"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "3 Things To Look For In Apple's Q3 Earnings Report",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Why Wedbush Sees Tesla Reporting 'Beat Across The Board' With Q3 Earnings",
        ticker="TSLA",
        issuer_tokens=frozenset({"TESLA"}),
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Cathie Wood Mops Up $8.1M Worth Of Zoom Stock After Q2 Earnings Beat, Sells Nvidia Shares In Excess Of $1M",
        ticker="NVDA",
        issuer_tokens=frozenset({"NVIDIA"}),
    )

    assert not _is_direct_issuer_actual_release_headline(
        "Electronic Arts Reports To Report Q1 Earnings After The Closing Bell",
        ticker="EA",
        issuer_tokens=ea_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "KeyBanc Previews Netflix Q2 Earnings, Sees Modest Upside",
        ticker="NFLX",
        issuer_tokens=nflx_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "Netflix Faces Content Shakeup As It Reports Q2 Earnings",
        ticker="NFLX",
        issuer_tokens=nflx_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "At Your Service(s): Apple Q3 Results Loom Amid Services, China Concerns",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert not _is_direct_issuer_actual_release_headline(
        "How Apple Shares Typically Trade Following Q4 Earnings",
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )

    peer_headline = "Spotify Reports Q3 Earnings Beat, Throws Some Shade at Apple And Amazon"
    assert not _is_direct_issuer_actual_release_headline(
        peer_headline,
        ticker="AAPL",
        issuer_tokens=aapl_tokens,
    )
    assert _is_direct_issuer_actual_release_headline(
        peer_headline,
        ticker="SPOT",
        issuer_tokens=frozenset({"SPOTIFY"}),
    )
