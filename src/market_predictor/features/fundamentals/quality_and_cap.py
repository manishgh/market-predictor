"""Point-in-time composite quality and split-checked unadjusted market-capitalization builders."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Final

import numpy as np
import numpy.typing as npt
import pandas as pd

from market_predictor.features.fundamentals.sec_company_facts import (
    COMPONENTS,
    INCOMPLETE_HISTORY,
    ISSUER_SHARED_BY_SECURITIES,
    NO_COMPANY_FACTS,
    NO_DAY,
    NO_UNADJUSTED_CLOSE,
    NONPOSITIVE_DENOMINATOR,
    PRESENT,
    SPLIT_AFTER_SHARE_COUNT,
    SPLIT_CHECK_NOT_POSSIBLE,
    IssuerFacts,
    ReasonArray,
    day_numbers,
    evaluate_issuer,
)
from market_predictor.features.panel import ResearchPanel
from market_predictor.features.technical.predictors import centered_rank, minimum_present

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

SPLIT_RETURN_GAP: Final = 0.15

QUALITY_EXPECTED_SIGNS: Final[Mapping[str, int]] = MappingProxyType(
    {
        "gross_profit_to_assets": 1,
        "operating_profitability": 1,
        "accruals": -1,
        "asset_growth": -1,
        "net_share_issuance": -1,
    }
)
QUALITY_MEMBERS: Final[tuple[str, ...]] = tuple(QUALITY_EXPECTED_SIGNS)


@dataclass(frozen=True)
class QualityAndCapResult:
    """Point-in-time ``quality_slow`` composite and unadjusted-price ``market_value`` matrix."""

    quality_slow: FloatArray  # sessions x securities, centered-rank mean (-0.5..+0.5)
    market_value: FloatArray  # sessions x securities, USD (unadjusted_close * shares), NaN when unavailable
    market_value_reason: ReasonArray
    split_blanked: BoolArray
    report: dict[str, Any] = field(default_factory=dict)


def first_reason(*reasons: ReasonArray) -> ReasonArray:
    """Elementwise first non-zero missingness reason code in argument order."""
    result = np.zeros(reasons[0].shape, dtype=np.int8)
    for reason in reasons:
        result = np.where(result == PRESENT, reason, result).astype(np.int8)
    return result


def split_events(unadjusted: FloatArray, adjusted: FloatArray) -> BoolArray:
    """True at session b when unadjusted vs adjusted close-to-close return gap exceeds 15%."""
    comparable = np.isfinite(unadjusted) & np.isfinite(adjusted) & (unadjusted > 0) & (adjusted > 0)
    events = np.zeros(unadjusted.shape, dtype=bool)
    for column in range(unadjusted.shape[1]):
        rows = np.flatnonzero(comparable[:, column])
        if rows.size < 2:
            continue
        raw = unadjusted[rows, column]
        adj = adjusted[rows, column]
        gap = np.abs((raw[1:] / raw[:-1]) - (adj[1:] / adj[:-1]))
        events[rows[1:][gap > SPLIT_RETURN_GAP], column] = True
    return events


def market_value(
    unadjusted: FloatArray,
    adjusted: FloatArray,
    shares: FloatArray,
    share_reason: ReasonArray,
    share_as_of: npt.NDArray[np.int64],
    sessions: npt.NDArray[np.datetime64],
) -> tuple[FloatArray, ReasonArray, BoolArray, BoolArray]:
    """Unadjusted close x share count, blanked across detected splits until a post-split share filing arrives."""
    rows, columns = unadjusted.shape
    session_days = day_numbers(sessions)
    comparable = np.isfinite(unadjusted) & np.isfinite(adjusted) & (unadjusted > 0) & (adjusted > 0)
    events = split_events(unadjusted, adjusted)
    cumulative = np.cumsum(events, axis=0)
    has_share = share_as_of != NO_DAY
    as_of_row = (
        np.searchsorted(session_days, np.where(has_share, share_as_of, 0).ravel(), side="right").reshape(
            rows, columns
        )
        - 1
    )
    column_ids = np.broadcast_to(np.arange(columns), (rows, columns))
    count_at_as_of = np.where(as_of_row >= 0, cumulative[np.maximum(as_of_row, 0), column_ids], 0)
    split_after = has_share & (cumulative - count_at_as_of > 0)
    first_comparable = np.where(comparable.any(axis=0), comparable.argmax(axis=0), rows)
    checkable = has_share & (as_of_row >= first_comparable[None, :])
    raw_ok = np.isfinite(unadjusted) & (unadjusted > 0)
    reason = share_reason.copy()
    reason = np.where((reason == PRESENT) & ~raw_ok, NO_UNADJUSTED_CLOSE, reason)
    reason = np.where((reason == PRESENT) & ~(comparable & checkable), SPLIT_CHECK_NOT_POSSIBLE, reason)
    blanked = (reason == PRESENT) & split_after
    reason = np.where(blanked, SPLIT_AFTER_SHARE_COUNT, reason).astype(np.int8)
    value = np.where(reason == PRESENT, unadjusted * shares, np.nan)
    return value, reason, blanked, events


def map_security_ciks(
    security_ids: tuple[str, ...],
    recorded_ciks: Mapping[str, tuple[str, ...]],
    has_facts: Callable[[str], bool],
) -> tuple[dict[str, str], dict[str, Any]]:
    """Map panel ``security_id`` to 10-digit CIK when a ``company_facts.json`` file exists."""
    mapping: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for security in security_ids:
        parts = security.split(":")
        kind = parts[0]
        if kind == "cik" and len(parts) >= 2:
            cik, source = parts[1], "cik_security_id"
        else:
            ciks = recorded_ciks.get(security, ())
            if len(ciks) != 1:
                counts[f"{kind}:no_single_recorded_cik"] += 1
                continue
            cik, source = ciks[0], "filing_inventory_recorded_cik"
        if not has_facts(cik):
            counts[f"{kind}:{source}:no_company_facts_file"] += 1
            continue
        counts[f"{kind}:{source}:mapped"] += 1
        mapping[security] = cik
    return mapping, {
        "panel_securities": len(security_ids),
        "mapped_securities": len(mapping),
        "by_id_kind_and_source": dict(sorted(counts.items())),
    }


def _ratio_checked(
    numerator: FloatArray,
    denominator: FloatArray,
    reason: ReasonArray,
) -> tuple[FloatArray, ReasonArray]:
    positive = np.isfinite(denominator) & (denominator > 0.0)
    out_reason = np.where((reason == PRESENT) & ~positive, NONPOSITIVE_DENOMINATOR, reason).astype(np.int8)
    with np.errstate(invalid="ignore", divide="ignore"):
        value = np.where(out_reason == PRESENT, numerator / np.where(positive, denominator, 1.0), np.nan)
    finite = np.isfinite(value)
    if bool(np.any(finite != (out_reason == PRESENT))):
        value = np.where(out_reason == PRESENT, value, np.nan)
        out_reason = np.where((out_reason == PRESENT) & ~np.isfinite(value), INCOMPLETE_HISTORY, out_reason).astype(
            np.int8
        )
    return value, out_reason


def build_quality_and_market_cap(
    panel: ResearchPanel,
    unadjusted_close: FloatArray,
    security_issuer: Mapping[str, str],
    load_issuer: Callable[[str], IssuerFacts | None],
) -> QualityAndCapResult:
    """Compute causal ``quality_slow`` composite and split-checked ``market_value`` in one pass."""
    rows, columns = len(panel.sessions), len(panel.security_ids)
    shape = (rows, columns)
    if unadjusted_close.shape != shape:
        raise ValueError("unadjusted_close shape differs from panel shape")

    column_index = pd.Index(panel.security_ids)
    needed_components = (
        "gross_profit_ttm",
        "operating_income_ttm",
        "net_income_ttm",
        "operating_cash_flow_ttm",
        "total_assets",
        "stockholders_equity",
        "asset_growth",
        "share_issuance",
        "shares",
    )
    comp = {name: np.full(shape, np.nan, dtype=np.float64) for name in needed_components}
    comp_reason = {name: np.full(shape, NO_COMPANY_FACTS, dtype=np.int8) for name in needed_components}
    share_as_of = np.full(shape, NO_DAY, dtype=np.int64)

    issuers: dict[str, list[int]] = {}
    for security, cik in security_issuer.items():
        pos = int(column_index.get_indexer([security])[0])
        if pos >= 0:
            issuers.setdefault(cik, []).append(pos)

    issuers_without_facts: list[str] = []
    for cik in sorted(issuers):
        facts = load_issuer(cik)
        if facts is None:
            issuers_without_facts.append(cik)
            continue
        series = evaluate_issuer(facts, panel.sessions)
        del facts
        for pos in issuers[cik]:
            for name in COMPONENTS:
                if name in comp:
                    comp[name][:, pos] = series.values[name]
                    comp_reason[name][:, pos] = series.reasons[name]
            share_as_of[:, pos] = series.share_as_of

    shared = np.zeros(columns, dtype=bool)
    for positions in issuers.values():
        if len(positions) > 1:
            shared[positions] = True
    shared_reason = np.where(np.broadcast_to(shared, shape), ISSUER_SHARED_BY_SECURITIES, PRESENT).astype(np.int8)
    share_reason = first_reason(comp_reason["shares"], shared_reason)

    adjusted_close = panel.close.astype(np.float64)
    mv, mv_reason, blanked, split_ev = market_value(
        unadjusted_close,
        adjusted_close,
        comp["shares"],
        share_reason,
        share_as_of,
        panel.sessions,
    )

    equity_reason = first_reason(
        comp_reason["stockholders_equity"],
        np.where(
            (comp_reason["stockholders_equity"] == PRESENT) & ~(comp["stockholders_equity"] > 0.0),
            NONPOSITIVE_DENOMINATOR,
            PRESENT,
        ).astype(np.int8),
    )

    quality_raw: dict[str, FloatArray] = {}
    quality_raw["gross_profit_to_assets"], _ = _ratio_checked(
        comp["gross_profit_ttm"],
        comp["total_assets"],
        first_reason(comp_reason["gross_profit_ttm"], comp_reason["total_assets"]),
    )
    quality_raw["operating_profitability"], _ = _ratio_checked(
        comp["operating_income_ttm"],
        comp["stockholders_equity"],
        first_reason(comp_reason["operating_income_ttm"], equity_reason),
    )
    quality_raw["accruals"], _ = _ratio_checked(
        comp["net_income_ttm"] - comp["operating_cash_flow_ttm"],
        comp["total_assets"],
        first_reason(
            comp_reason["net_income_ttm"],
            comp_reason["operating_cash_flow_ttm"],
            comp_reason["total_assets"],
        ),
    )
    ag_ok = (comp_reason["asset_growth"] == PRESENT) & np.isfinite(comp["asset_growth"])
    quality_raw["asset_growth"] = np.where(ag_ok, comp["asset_growth"], np.nan)

    issuance_reason = first_reason(comp_reason["share_issuance"], shared_reason)
    iss_ok = (issuance_reason == PRESENT) & np.isfinite(comp["share_issuance"])
    quality_raw["net_share_issuance"] = np.where(iss_ok, comp["share_issuance"], np.nan)

    signed_ranks = np.stack(
        [QUALITY_EXPECTED_SIGNS[name] * centered_rank(quality_raw[name], panel.eligible) for name in QUALITY_MEMBERS]
    )
    present = np.isfinite(signed_ranks).sum(axis=0)
    total = np.where(np.isfinite(signed_ranks), signed_ranks, 0.0).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_rank = total / np.maximum(present, 1)
    quality_slow = np.where(present >= minimum_present(len(QUALITY_MEMBERS)), mean_rank, np.nan)

    report = {
        "issuers_mapped": len(issuers),
        "issuers_without_facts": issuers_without_facts,
        "panel_securities_sharing_an_issuer": int(shared.sum()),
        "split_events_detected": int(split_ev.sum()),
        "split_blanked_cells": int(blanked.sum()),
        "securities_with_any_market_value": int(np.isfinite(mv).any(axis=0).sum()),
        "securities_with_any_quality_slow": int(np.isfinite(quality_slow).any(axis=0).sum()),
    }
    return QualityAndCapResult(
        quality_slow=quality_slow,
        market_value=mv,
        market_value_reason=mv_reason,
        split_blanked=blanked,
        report=report,
    )


__all__ = [
    "QUALITY_EXPECTED_SIGNS",
    "QUALITY_MEMBERS",
    "SPLIT_RETURN_GAP",
    "QualityAndCapResult",
    "build_quality_and_market_cap",
    "first_reason",
    "map_security_ciks",
    "market_value",
    "split_events",
]
