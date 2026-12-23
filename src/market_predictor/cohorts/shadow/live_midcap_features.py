"""Turn tonight's bars and SEC facts into the exact inputs the historical judging uses."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Final

import numpy as np
import pandas as pd

from market_predictor.cohorts.shadow.live_panel import panel_from_bars
from market_predictor.cohorts.training.contracts import SEC_CROSS_SECTIONAL_FEATURE_NAMES, FloatArray, WiderUniverseData
from market_predictor.cohorts.training.midcap_inputs import build_midcap_inputs
from market_predictor.core.symbols import company_symbol
from market_predictor.features.macro_regime import RATE_TRANSMISSION_FEATURE_NAMES
from market_predictor.features.sec_live_store import LiveSecCorpus
from market_predictor.universe.sectors import UNKNOWN_SECTOR

LIVE_FEATURE_NAMES: Final[tuple[str, ...]] = (
    "stage1_beta_neutral", *SEC_CROSS_SECTIONAL_FEATURE_NAMES, *RATE_TRANSMISSION_FEATURE_NAMES,
)
_BIOTECH_WORDS: Final = ("biotech", "pharmaceutical", "drug manufacturers")


@dataclass(frozen=True)
class LiveMidcapSlice:
    """Eligible mid-caps on the decision day, with one feature row each in ``LIVE_FEATURE_NAMES`` order."""

    tickers: tuple[str, ...]
    security_ids: tuple[str, ...]
    sectors: tuple[str, ...]
    features: FloatArray


def build_live_midcap_slice(
    bars: pd.DataFrame, *, decision_date: date, sp500_tickers: Collection[str], corpus: LiveSecCorpus,
    industries: Mapping[str, str], excluded_tickers: Collection[str] = (),
) -> LiveMidcapSlice:
    # A stock without a known SEC company cannot be checked for filings, so it is not scored.
    panel, unadjusted, tickers = panel_from_bars(
        bars, decision_date=decision_date, security_id_of={t: f"cik:{cik}" for t, cik in corpus.ticker_to_cik.items()},
    )
    security_ids, shape = panel.security_ids, panel.close.shape
    members = {company_symbol(t) for t in sp500_tickers}  # BRK-A belongs to the index company BRK-B
    inputs = build_midcap_inputs(
        WiderUniverseData(
            panel=panel, unadjusted_close=unadjusted, releases_202=pd.DataFrame(), all_8k_events=pd.DataFrame(),
            security_cik_map={}, company_facts_paths={}, input_sha256={}, report={},
            sp500_member_mask=np.broadcast_to(np.asarray([company_symbol(t) in members for t in tickers], dtype=np.bool_), shape).copy(),
        ),
        submissions_meta=corpus.submissions_meta, filings_by_sid=corpus.sec_filings_by_sid,
        events_8k_by_sid=corpus.sec_8k_events_by_sid, company_facts_loader=corpus.company_facts_loader,
        fred_dir=corpus.fred_dir, decision_start=decision_date, sec_queried_sids=corpus.sec_queried_sids,
        include_training_rows=False,
    )
    blocked = {t.strip().upper() for t in excluded_tickers} | {
        t for t, industry in industries.items() if any(word in industry.lower() for word in _BIOTECH_WORDS)
    }
    keep = [i for i in np.flatnonzero(inputs.eligible[-1]) if tickers[i] not in blocked]
    features = np.column_stack([inputs.stage1[-1, keep], inputs.catalysts[-1, keep], inputs.rates[-1, keep]])
    return LiveMidcapSlice(
        tickers=tuple(tickers[i] for i in keep), security_ids=tuple(security_ids[i] for i in keep),
        sectors=tuple(
            inputs.sector_names[code] if (code := int(inputs.sector[-1, i])) >= 0 else UNKNOWN_SECTOR for i in keep
        ),
        features=features.astype(np.float64),
    )


__all__ = ["LIVE_FEATURE_NAMES", "LiveMidcapSlice", "build_live_midcap_slice"]
