"""Causal SEC XBRL share-count extraction with plausibility bounds and scaling-spike guards."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Any, Final, Literal

from market_predictor.universe.operating_stocks.sec_screen import (
    normalize_positive_float,
    parse_iso_date,
)

MIN_PLAUSIBLE_COMMON_SHARES: Final[float] = 10_000.0
MAX_PLAUSIBLE_COMMON_SHARES: Final[float] = 100_000_000_000.0
MAX_SHARE_COUNT_SPIKE_RATIO: Final[float] = 25.0
MAX_UNTAGGED_SPLIT_CORROBORATION_RATIO: Final[float] = 200.0
CROSS_TAG_CORROBORATION_REL_TOL: Final[float] = 0.15
MAX_PLAUSIBLE_MARKET_CAP_USD: Final[float] = 20_000_000_000_000.0
TRAILING_SHARE_HISTORY_WINDOW: Final[int] = 8
WAVG_REFERENCE_MAX_GAP_DAYS: Final[int] = 400

SPLIT_RATIO_TAG: Final = ("us-gaap", "StockholdersEquityNoteStockSplitConversionRatio1")
PRIMARY_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)
FALLBACK_SHARE_TAGS: Final[tuple[tuple[str, str], ...]] = (
    ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
)


@dataclass(frozen=True)
class CausalShareCount:
    """Point-in-time common share count verified from SEC ``company_facts``."""

    shares: float
    tag: str
    filed_date: date
    period_end_date: date
    form: str | None
    accession: str | None


def is_plausible_share_count(shares: float | None) -> bool:
    """Return True iff ``shares`` is finite and within ``[MIN_PLAUSIBLE_COMMON_SHARES, MAX_PLAUSIBLE_COMMON_SHARES]``."""
    return (
        shares is not None
        and math.isfinite(shares)
        and MIN_PLAUSIBLE_COMMON_SHARES <= shares <= MAX_PLAUSIBLE_COMMON_SHARES
    )


def _is_spike_ratio(
    candidate_val: float,
    reference_val: float,
    *,
    limit: float = MAX_SHARE_COUNT_SPIKE_RATIO,
) -> bool:
    return candidate_val >= reference_val * limit or candidate_val * limit <= reference_val


def _collect_causal_tag_candidates(
    facts: Mapping[str, Any],
    taxonomy: str,
    concept: str,
    as_of: date,
) -> dict[tuple[date, date, date], list[CausalShareCount]]:
    tax_obj = facts.get(taxonomy)
    if not isinstance(tax_obj, Mapping):
        return {}
    concept_obj = tax_obj.get(concept)
    if not isinstance(concept_obj, Mapping):
        return {}
    units = concept_obj.get("units")
    if not isinstance(units, Mapping):
        return {}
    rows = units.get("shares")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        return {}

    grouped: dict[tuple[date, date, date], list[CausalShareCount]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        filed_day = parse_iso_date(row.get("filed"))
        end_day = parse_iso_date(row.get("end"))
        if filed_day is None or end_day is None or filed_day > as_of or end_day > as_of:
            continue
        start_day = parse_iso_date(row.get("start"))
        if start_day is not None and start_day > end_day:
            continue
        val = normalize_positive_float(row.get("val"))
        if val is None:
            continue
        raw_form = row.get("form")
        form_str = raw_form.strip().upper() if isinstance(raw_form, str) and raw_form.strip() else None
        raw_acc = row.get("accn")
        acc_str = raw_acc.strip() if isinstance(raw_acc, str) and raw_acc.strip() else None
        key = (end_day, filed_day, start_day or date.min)
        grouped.setdefault(key, []).append(
            CausalShareCount(
                shares=val,
                tag=f"{taxonomy}:{concept}",
                filed_date=filed_day,
                period_end_date=end_day,
                form=form_str,
                accession=acc_str,
            )
        )
    return grouped


def _filed_splits(facts: Mapping[str, Any], as_of: date) -> dict[date, float]:
    """Use only dated, unambiguous non-trivial split ratios disclosed by ``as_of``."""
    node: Any = facts
    for key in (*SPLIT_RATIO_TAG, "units", "pure"):
        if not isinstance(node, Mapping):
            return {}
        node = node.get(key)
    if not isinstance(node, list):
        return {}
    ratios: dict[date, set[float]] = {}
    for row in node:
        if not isinstance(row, Mapping):
            continue
        filed = parse_iso_date(row.get("filed"))
        end = parse_iso_date(row.get("end"))
        ratio = normalize_positive_float(row.get("val"))
        if filed and end and filed <= as_of and end <= as_of and ratio is not None:
            if math.isclose(ratio, 1.0, rel_tol=1e-6):
                continue
            canon = round(ratio if ratio >= 1.0 else (1.0 / ratio), 6)
            ratios.setdefault(end, set()).add(canon)
    return {day: next(iter(vals)) for day, vals in ratios.items() if len(vals) == 1}


def _evaluate_tag_candidate(
    facts: Mapping[str, Any],
    taxonomy: str,
    concept: str,
    as_of: date,
    *,
    cross_tag_reference: CausalShareCount | None = None,
    cross_tag_is_verified_clean: bool = False,
    primary_trail_reference: float | None = None,
) -> tuple[Literal["ok", "empty", "ambiguous", "rejected"], CausalShareCount | None, float | None]:
    grouped = _collect_causal_tag_candidates(facts, taxonomy, concept, as_of)
    if not grouped:
        return "empty", None, None

    latest_key = max(grouped)
    at_latest = grouped[latest_key]
    if len({c.shares for c in at_latest}) != 1:
        return "ambiguous", None, None

    candidate = at_latest[0]

    latest_key_by_end: dict[date, tuple[date, date, date]] = {}
    for key in sorted(grouped):
        end_d = key[0]
        if end_d < candidate.period_end_date:
            latest_key_by_end[end_d] = key

    prior_vals: list[tuple[date, float]] = []
    for end_d in sorted(latest_key_by_end):
        items = grouped[latest_key_by_end[end_d]]
        if len({c.shares for c in items}) == 1:
            v = items[0].shares
            if is_plausible_share_count(v):
                prior_vals.append((end_d, v))

    # Rebase historical comparisons only (forward ratio or 1/ratio reverse split).
    splits = _filed_splits(facts, as_of)
    if splits:
        if any(candidate.period_end_date < day for day in splits):
            return "rejected", None, None
        for day, ratio in sorted(splits.items()):
            before = [v for end, v in prior_vals if end < day]
            if not before:
                continue
            after = next((v for end, v in prior_vals if end >= day), candidate.shares)
            for factor in (ratio, 1.0 / ratio):
                if math.isclose(after / before[-1], factor, rel_tol=0.10):
                    prior_vals = [(end, v * factor if end < day else v) for end, v in prior_vals]
                    break

    start_idx = 0
    if len(prior_vals) >= 3:
        overall_med = float(median(v for _, v in prior_vals))
        while start_idx < len(prior_vals) and _is_spike_ratio(prior_vals[start_idx][1], overall_med):
            start_idx += 1

    clean_window: list[float] = []
    for _, v in prior_vals[start_idx:]:
        if not clean_window:
            clean_window.append(v)
        else:
            trail_med = float(median(clean_window[-TRAILING_SHARE_HISTORY_WINDOW:]))
            if not _is_spike_ratio(v, trail_med):
                clean_window.append(v)

    trail_ref = float(median(clean_window[-TRAILING_SHARE_HISTORY_WINDOW:])) if clean_window else None
    if not is_plausible_share_count(candidate.shares):
        return "rejected", None, trail_ref

    if trail_ref is not None:
        if _is_spike_ratio(candidate.shares, trail_ref):
            corroborated = (
                cross_tag_reference is not None
                and abs((candidate.period_end_date - cross_tag_reference.period_end_date).days)
                <= WAVG_REFERENCE_MAX_GAP_DAYS
                and math.isclose(
                    candidate.shares,
                    cross_tag_reference.shares,
                    rel_tol=CROSS_TAG_CORROBORATION_REL_TOL,
                )
                and (
                    cross_tag_is_verified_clean
                    or not _is_spike_ratio(
                        candidate.shares,
                        trail_ref,
                        limit=MAX_UNTAGGED_SPLIT_CORROBORATION_RATIO,
                    )
                )
            )
            if not corroborated:
                return "rejected", None, trail_ref
    elif cross_tag_reference is not None:
        gap_days = abs((candidate.period_end_date - cross_tag_reference.period_end_date).days)
        if gap_days <= WAVG_REFERENCE_MAX_GAP_DAYS and _is_spike_ratio(
            candidate.shares, cross_tag_reference.shares
        ):
            return "rejected", None, None

    if (
        trail_ref is None
        and primary_trail_reference is not None
        and _is_spike_ratio(candidate.shares, primary_trail_reference)
    ):
        return "rejected", None, trail_ref

    return "ok", candidate, trail_ref


def latest_causal_common_shares_record(
    company_facts_payload: Mapping[str, Any] | None,
    as_of_date: date,
    *,
    allow_weighted_average_fallback: bool = True,
) -> CausalShareCount | None:
    """Return the latest causal common share-count record filed on or before ``as_of_date``.

    Fails closed (``None``) when ``filed`` is missing or future, when no plausible observation
    exists, when the latest ``(end_date, filed_date)`` reports conflicting share counts, or when
    all causal tags exhibit XBRL scaling spikes (``>= 25x`` or ``<= 1/25x``).
    """
    as_of = parse_iso_date(as_of_date)
    if as_of is None or not isinstance(company_facts_payload, Mapping):
        return None
    facts = company_facts_payload.get("facts")
    if not isinstance(facts, Mapping):
        return None

    wavg_ref: CausalShareCount | None = None
    wavg_verified_clean = False
    wavg_ambiguous = False
    for taxonomy, concept in FALLBACK_SHARE_TAGS:
        status, rec, w_trail = _evaluate_tag_candidate(facts, taxonomy, concept, as_of)
        if status == "ambiguous":
            wavg_ambiguous = True
            break
        if status == "ok" and rec is not None:
            wavg_ref = rec
            # A first weighted-average observation has no history to distinguish
            # a real corporate action from a filing-wide unit error.
            wavg_verified_clean = w_trail is not None
            break
        if status == "rejected" and wavg_ref is None:
            grouped_w = _collect_causal_tag_candidates(facts, taxonomy, concept, as_of)
            if grouped_w:
                at_latest_w = grouped_w[max(grouped_w)]
                if len({c.shares for c in at_latest_w}) == 1 and is_plausible_share_count(at_latest_w[0].shares):
                    cand_w = at_latest_w[0]
                    if w_trail is not None and not _is_spike_ratio(
                        cand_w.shares, w_trail, limit=MAX_UNTAGGED_SPLIT_CORROBORATION_RATIO
                    ):
                        wavg_ref = cand_w

    primary_trail_ref: float | None = None
    for taxonomy, concept in PRIMARY_SHARE_TAGS:
        status, rec, trail_ref = _evaluate_tag_candidate(
            facts,
            taxonomy,
            concept,
            as_of,
            cross_tag_reference=wavg_ref,
            cross_tag_is_verified_clean=wavg_verified_clean,
            primary_trail_reference=primary_trail_ref,
        )
        if status == "ambiguous":
            return None
        if primary_trail_ref is None and trail_ref is not None:
            primary_trail_ref = trail_ref
        if status == "ok" and rec is not None:
            return rec

    if allow_weighted_average_fallback:
        if wavg_ambiguous:
            return None
        for taxonomy, concept in FALLBACK_SHARE_TAGS:
            status, rec, _ = _evaluate_tag_candidate(
                facts,
                taxonomy,
                concept,
                as_of,
                primary_trail_reference=primary_trail_ref,
            )
            if status == "ambiguous":
                return None
            if status == "ok" and rec is not None:
                return rec
    return None


__all__ = [
    "CROSS_TAG_CORROBORATION_REL_TOL",
    "CausalShareCount",
    "FALLBACK_SHARE_TAGS",
    "MAX_PLAUSIBLE_COMMON_SHARES",
    "MAX_PLAUSIBLE_MARKET_CAP_USD",
    "MAX_SHARE_COUNT_SPIKE_RATIO",
    "MAX_UNTAGGED_SPLIT_CORROBORATION_RATIO",
    "MIN_PLAUSIBLE_COMMON_SHARES",
    "PRIMARY_SHARE_TAGS",
    "SPLIT_RATIO_TAG",
    "TRAILING_SHARE_HISTORY_WINDOW",
    "WAVG_REFERENCE_MAX_GAP_DAYS",
    "is_plausible_share_count",
    "latest_causal_common_shares_record",
]
