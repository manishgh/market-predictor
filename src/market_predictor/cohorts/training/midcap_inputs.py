"""Mid-cap inputs shared by historical judging and live scoring."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from market_predictor.catalysts.issuer_events.news_classifier import BINARY_BIOTECH_PHARMA_SICS
from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.cohorts.training.contracts import (
    DEFAULT_MIN_REALIZED_VOL_20D,
    PRIMARY_DECISION_START,
    SEC_CROSS_SECTIONAL_FEATURE_NAMES,
    AuxiliaryRatePanel,
    BoolArray,
    FloatArray,
    IntArray,
    WiderUniverseData,
    _decision_cutoff_for_session,
    _session_date_objects,
)
from market_predictor.cohorts.training.cross_sectional_enrichment import _compute_sec_event_matrices, compute_stage1_scores
from market_predictor.cohorts.training.midcap_eligibility import _evaluate_midcap_eligibility_matrices
from market_predictor.cohorts.training.panel_sector_enrichment import (
    _extract_issuer_company_facts_features,
    _prepare_verified_panel_and_liquidity,
)
from market_predictor.cohorts.training.rate_panel_builder import build_auxiliary_rate_transmission_panel
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.universe.operating_stocks import (
    DEFAULT_MIN_ADV_USD,
    DEFAULT_MIN_MARKET_CAP_USD,
    DEFAULT_MIN_PRICE_USD,
)
from market_predictor.universe.sectors import parse_sic_code


@dataclass(frozen=True)
class MidcapInputs:
    """Decision sessions x stocks. ``rows[d]`` is the panel row whose close decision ``d`` is made at."""

    rows: IntArray
    eligible: BoolArray
    stage1: FloatArray
    catalysts: npt.NDArray[np.float32]  # d x stocks x SEC features
    rates: npt.NDArray[np.float32]  # d x stocks x rate features
    beta: FloatArray
    idio_vol: FloatArray
    sector: npt.NDArray[np.int16]
    sector_names: tuple[str, ...]
    dollar_volume_20d: FloatArray  # all panel sessions
    volatility_20d: FloatArray  # all panel sessions
    rate_history: AuxiliaryRatePanel | None
    company_measures: Mapping[str, npt.NDArray[np.float32]] = field(default_factory=dict)  # name -> d x stocks
    index_members: BoolArray | None = None  # S&P 500 stocks on each decision day: training rows only, never bought
    biotech_midcaps: BoolArray | None = None  # would be eligible but for the clinical-trial risk rule: training rows only


def build_midcap_inputs(
    data: WiderUniverseData,
    *,
    submissions_meta: Mapping[str, Mapping[str, Any]],
    filings_by_sid: Mapping[str, Sequence[SecFilingRecord]],
    events_8k_by_sid: Mapping[str, Sequence[tuple[datetime, str]]],
    company_facts_loader: Callable[[str], Mapping[str, Any] | None],
    fred_dir: Path | None,
    decision_start: date = PRIMARY_DECISION_START,
    sec_queried_sids: frozenset[str] | None = None,
    include_training_rows: bool = True,
) -> MidcapInputs:
    """Build the inputs for every session from ``decision_start``. Live scoring passes only the decision day.

    History and live use this one function, so a live score cannot drift from what was tested.
    """
    panel = data.panel
    session_dates = _session_date_objects(panel.sessions)
    first = int(np.searchsorted(panel.sessions, np.datetime64(decision_start, "D")))
    rows: IntArray = np.arange(first, len(panel.sessions), dtype=np.int64)
    cache: dict[str, Any] = {}
    ciks, sics, names, sector_names, verified, dollar_volume, _, volatility = _prepare_verified_panel_and_liquidity(
        panel, session_dates=session_dates, unadjusted_close=data.unadjusted_close, unadjusted_volume=None,
        submissions_meta=submissions_meta, precomputed_panel_cache=cache,
    )
    shares, sue, acceleration, margin, is_common, _, quality, rates = _extract_issuer_company_facts_features(
        panel, verified, sample_rows=rows, session_dates=session_dates, unadjusted_close=data.unadjusted_close,
        cik_per_col=ciks, sic_per_col=sics, name_per_col=names, sec_filings_by_sid=filings_by_sid,
        company_facts_loader=company_facts_loader, precomputed_panel_cache=cache, fred_dir=fred_dir,
    )
    midcap = _evaluate_midcap_eligibility_matrices(
        panel, sample_rows=rows, unadjusted_close=data.unadjusted_close, causal_shares_samp=shares,
        sp500_member_mask=data.sp500_member_mask, median_dv_20d=dollar_volume, realized_vol_20d_mat=volatility,
        is_us_common_samp=is_common, min_price_usd=DEFAULT_MIN_PRICE_USD,
        min_adv_usd=DEFAULT_MIN_ADV_USD, min_market_cap_usd=DEFAULT_MIN_MARKET_CAP_USD,
        min_realized_vol_20d=DEFAULT_MIN_REALIZED_VOL_20D,
    )
    index_members = panel.eligible[rows] & data.sp500_member_mask[rows] if include_training_rows else np.zeros_like(midcap)
    stage1 = compute_stage1_scores(panel, verified, quality)
    count, recency, reaction, dilution, dilution_count, distress, activist = _compute_sec_event_matrices(
        panel, close_f64=panel.close.astype(np.float64), spy_f64=panel.spy_close.astype(np.float64),
        sample_rows=rows, sample_cutoffs=[_decision_cutoff_for_session(session_dates[int(r)]) for r in rows],
        session_close_utcs=[_decision_cutoff_for_session(day) for day in session_dates],
        midcap_2b_samp=midcap | index_members, sec_filings_by_sid=filings_by_sid, sec_8k_events_by_sid=events_8k_by_sid,
        sec_queried_sids=sec_queried_sids,
    )
    columns = dict(zip(
        SEC_CROSS_SECTIONAL_FEATURE_NAMES,
        (dilution, dilution_count, distress, activist, sue, acceleration, margin, count, recency, reaction), strict=True,
    ))
    biotech = np.asarray([parse_sic_code(sic) in BINARY_BIOTECH_PHARMA_SICS for sic in sics], dtype=bool)
    cache.update(beta_252d_mat=stage1.beta_252d, idio_vol_60d_mat=stage1.idio_vol_60d)
    history = build_auxiliary_rate_transmission_panel(
        panel, unadjusted_close=data.unadjusted_close, sp500_member_mask=data.sp500_member_mask,
        company_facts_loader=company_facts_loader, fred_dir=fred_dir, precomputed_panel_cache=cache,
    ) if include_training_rows else None
    if rates is None:
        rates = np.full((rows.size, len(panel.security_ids), len(RATE_TRANSMISSION_FEATURE_NAMES)), np.nan)
    return MidcapInputs(
        rows=rows, eligible=midcap & ~biotech, stage1=stage1.score[rows],
        catalysts=np.stack([columns[n].astype(np.float32) for n in SEC_CROSS_SECTIONAL_FEATURE_NAMES], axis=2),
        rates=rates.astype(np.float32), beta=stage1.beta_252d[rows], idio_vol=stage1.idio_vol_60d[rows],
        sector=verified.sector[rows], sector_names=verified.sector_names,
        dollar_volume_20d=dollar_volume, volatility_20d=volatility, rate_history=history,
        company_measures=cache.get("quality_members_samp", {}), index_members=index_members, biotech_midcaps=midcap & biotech,
    )


__all__ = ["MidcapInputs", "build_midcap_inputs"]
