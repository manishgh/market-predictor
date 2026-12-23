"""Everything the judge needs before any strategy is scored: prices, spreads, eligible stocks and market stress."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.catalysts.sec_filings.content_features import SecFilingRecord
from market_predictor.cohorts.training.contracts import (
    CBOE_VOL_INDICES_PATH,
    BoolArray,
    FloatArray,
    WiderUniverseData,
    _session_date_objects,
    _session_iso_strings,
)
from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_FRED_DIR,
    load_macro_2of3_stress_dates,
)
from market_predictor.cohorts.training.midcap_inputs import MidcapInputs, build_midcap_inputs
from market_predictor.cohorts.training.midcap_risk_overlays import (
    build_causal_adverse_filing_exit_keys,
    compute_causal_atr14_pct_matrix,
)
from market_predictor.cohorts.training.short_interest_guard_loader import load_causal_midcap_dtc_guard_sets
from market_predictor.cohorts.training.source_loaders import (
    _build_pit_ticker_lookup,
    _load_sec_filings_and_8k_maps,
    _load_submissions_meta_map,
    _make_company_facts_loader,
)
from market_predictor.cohorts.training.wider_panel_loader import WIDER_UNIVERSE_DIRECTORY, load_wider_universe_data, universe_folders
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import StrategyJudgingRunConfig
from market_predictor.core.runtime_memory import guard
from market_predictor.evaluation.settlements import (
    PriceHistory,
    Settlement,
    broker_payouts,
    completed_takeovers,
    continued_companies,
    documented_payouts,
    load_merger_payouts,
)
from market_predictor.evaluation.simulator import Market
from market_predictor.evaluation.spreads import trailing_half_spreads
from market_predictor.evaluation.strategies import ShortInterestHistory, TradeTime
from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import EvidencePaths, resolve_relocatable_path
from market_predictor.features.panel import SEALED_PERIOD_START, ResearchPanel
from market_predictor.modeling.portfolio.settlement_ledger import load_verified_settlement_ledger
from market_predictor.process_memory import release_unused_process_memory

IDENTITY_BLOCK_SESSIONS: Final = 21
PAYOUT_RECORDS: Final = Path("data/raw/free_feeds/alpaca_corporate_actions/merger_payouts.json")
FIRST_SHORT_INTEREST: Final = Path(
    "data/raw/free_feeds/finra_short/historical_consolidated_si/midcap_consolidated_si_2019_2026.parquet"
)
IDENTITY_GAP: Final = 0.10
SESSIONS_AFTER_LEAVING: Final = 30
# AYI, BHF, FLR, GT, MAT, NAVI, RRC left the index in 2018 or 2019; the saved membership has no company number for them.
UNMATCHED_INDEX_MEMBERS: Final = frozenset({
    "cik:0001144215", "cik:0001685040", "cik:0001124198", "cik:0000042582", "cik:0000063276", "cik:0001593538", "cik:0000315852",
})


@dataclass(frozen=True)
class NoonTable:
    """What each stock traded at from 12:00, unadjusted. ``spy`` holds the same for SPY."""

    price: FloatArray  # sessions x stocks
    dollar_volume: FloatArray  # dollars traded in that five-minute bar
    delay_minutes: FloatArray  # minutes from 12:00 to the start of the bar
    spy: FloatArray


def load_noon_prices(folders: Sequence[Path], sessions: tuple[str, ...], stock_of: Mapping[str, int]) -> NoonTable:
    files = [path for folder in folders for path in sorted(folder.glob("20*.parquet"))]
    if not files:
        raise DataReadinessError("noon prices are missing; run python -m market_predictor.collection.noon_prices")
    row_of = {day: row for row, day in enumerate(sessions)}
    shape = (len(sessions), len(stock_of))
    out = NoonTable(np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape[0], np.nan))
    for path in files:
        frame = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
        frame = frame.loc[frame["session_date"].isin(row_of)]
        rows = frame["session_date"].map(row_of).to_numpy(dtype=np.int64)
        market = (frame["cik"] == "SPY").to_numpy()
        out.spy[rows[market]] = frame["price"].to_numpy(dtype=np.float64)[market]
        stocks = ("cik:" + frame["cik"]).map(stock_of)
        known = stocks.notna().to_numpy()
        cell = (rows[known], stocks[known].to_numpy(dtype=np.int64))
        price = frame["price"].to_numpy(dtype=np.float64)[known]
        out.price[cell] = price
        out.dollar_volume[cell] = price * frame["volume"].to_numpy(dtype=np.float64)[known]
        out.delay_minutes[cell] = frame["delay_minutes"].to_numpy(dtype=np.float64)[known]
    return out


def prices_of_another_company(noon: FloatArray, unadjusted_close: FloatArray) -> BoolArray:
    """Months in which the saved daily prices belong to a later owner of the same ticker, such as FI or RBC.

    The noon prices were requested by ticker and date, so they follow the company that held the ticker on that day.
    A typical gap above 10% between noon and close for a whole month cannot be one company's trading.
    """
    out = np.zeros(noon.shape, dtype=bool)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = pd.DataFrame(np.abs(noon / unadjusted_close - 1.0))
    typical = gap.groupby(np.arange(len(gap)) // IDENTITY_BLOCK_SESSIONS).median()
    for block, wrong in enumerate((typical > IDENTITY_GAP).to_numpy()):
        out[block * IDENTITY_BLOCK_SESSIONS : (block + 1) * IDENTITY_BLOCK_SESSIONS] = wrong
    return out


def prices_lost_after_leaving_the_index(
    close: FloatArray, member: BoolArray, paid_out: set[int], security_ids: Sequence[str],
) -> BoolArray:
    """Companies whose saved prices stop within weeks of leaving the S&P 500 although no takeover or delisting is known.

    The company went on trading; only our prices are missing. They are left out of the strategies and the benchmark.
    A company that was delisted while it was a mid-cap is never dropped, because that would hide losses.
    """
    out = np.zeros(close.shape[1], dtype=bool)
    known = np.isfinite(close)
    for stock in np.flatnonzero(known.any(axis=0) & ~known[-1]):
        last = int(np.flatnonzero(known[:, stock])[-1])
        recently = bool(member[max(0, last - SESSIONS_AFTER_LEAVING) : last + 1, stock].any())
        out[stock] = stock not in paid_out and (recently or security_ids[int(stock)] in UNMATCHED_INDEX_MEMBERS)
    return out


def noon_market(market: Market, noon: NoonTable, spy_unadjusted_close: FloatArray) -> Market:
    """The same market with every order filled at 12:00, on the adjusted price scale. No trade means no fill."""
    with np.errstate(invalid="ignore", divide="ignore"):
        fills = noon.price * market.close / market.unadjusted_close
        spy_fills = noon.spy * market.spy_close / spy_unadjusted_close
    return replace(market, open=fills, spy_open=spy_fills)


def ended_company_payouts(
    data: WiderUniverseData, *, sec_ledger: Path, broker_records: Path, roster: pd.DataFrame,
    events: Mapping[str, Sequence[tuple[datetime, str]]], ticker_of: Callable[[str, date], str],
) -> dict[int, Settlement]:
    """Best evidence first: SEC document, broker record, the ticker trading on, and last the 8-K without an amount."""
    panel, stock_of = data.panel, {sid: i for i, sid in enumerate(data.panel.security_ids)}
    close = panel.close.astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        unadjusted_open = panel.open.astype(np.float64) * data.unadjusted_close / close
    history = PriceHistory(close, data.unadjusted_close, unadjusted_open, _session_date_objects(panel.sessions), panel.security_ids)
    spans = roster.sort_values("valid_from")
    owners = {str(ticker).replace("-", "."): list(rows.itertuples(index=False)) for ticker, rows in spans.groupby("ticker")}

    def stock_with_ticker(ticker: str, day: date) -> int | None:
        for span in owners.get(ticker, ()):
            if span.valid_from <= day <= span.valid_to:
                return stock_of.get(f"cik:{span.cik}")
        return None

    return {
        **completed_takeovers(history, events),
        **continued_companies(history, stock_of, roster),
        **broker_payouts(history, load_merger_payouts(broker_records), ticker_of, stock_with_ticker),
        **documented_payouts(history, load_verified_settlement_ledger(sec_ledger), stock_of),
    }


def build_market(data: WiderUniverseData, inputs: MidcapInputs, settlements: Mapping[int, Settlement]) -> Market:
    """The market at the open, with spreads estimated from past daily prices."""
    panel = data.panel
    prices = {name: getattr(panel, name).astype(np.float64) for name in ("open", "high", "low", "close")}
    return Market(
        sessions=_session_iso_strings(panel.sessions), open=prices["open"], close=prices["close"],
        unadjusted_close=data.unadjusted_close, spy_open=panel.spy_open.astype(np.float64),
        spy_close=panel.spy_close.astype(np.float64),
        half_spread=trailing_half_spreads(
            prices["open"], prices["high"], prices["low"], prices["close"], data.unadjusted_close
        ),
        dollar_volume=inputs.dollar_volume_20d, volatility=inputs.volatility_20d,
        atr_pct=compute_causal_atr14_pct_matrix(prices["high"], prices["low"], prices["close"]), settlements=settlements,
    )


def borrowable_stocks(
    project: Path, inputs: MidcapInputs, decision_days: Sequence[date], security_ids: tuple[str, ...],
    ticker_of: Callable[[str, date], str], *, max_days_to_cover: float, data_root: Path | None, history: Path | None = None,
) -> tuple[BoolArray, dict[str, str]]:
    """Eligible stocks with a fresh short-interest report below the days-to-cover limit, and the hashes of the reports."""
    cells = [(int(d), int(stock)) for d, stock in zip(*np.nonzero(inputs.eligible), strict=True)]
    tickers = [ticker_of(security_ids[stock], decision_days[d]) for d, stock in cells]
    allowed, _, audit = load_causal_midcap_dtc_guard_sets(
        project, decision_dates=decision_days, max_days_to_cover=max_days_to_cover, data_root=data_root, symbols=set(tickers),
        short_interest_parquet=history,
    )
    if not audit.get("available"):
        raise DataReadinessError("short-interest history is missing; the strategies cannot be judged fairly")
    iso = [day.isoformat() for day in decision_days]
    out = np.zeros(inputs.eligible.shape, dtype=bool)
    for (d, stock), ticker in zip(cells, tickers, strict=True):
        out[d, stock] = (iso[d], ticker) in allowed
    return out, cast(dict[str, str], audit["input_sha256"])


@dataclass(frozen=True)
class JudgingInputs:
    panel: ResearchPanel
    company: MidcapInputs
    markets: dict[TradeTime, Market]
    noon: NoonTable
    borrowable: dict[ShortInterestHistory, BoolArray]  # decisions x stocks
    parked: BoolArray  # sessions on which the market-stress rule holds SPY only
    adverse: BoolArray  # sessions x stocks with a filing that forces a sale
    input_sha256: dict[str, str]
    dropped_companies: tuple[str, ...] = ()  # company numbers left out because their prices are missing


def load_roster(path: Path) -> pd.DataFrame:
    roster = cast(Any, pq).read_table(path, use_threads=False).to_pandas()
    return cast(pd.DataFrame, roster.assign(**{name: pd.to_datetime(roster[name]).dt.date for name in ("valid_from", "valid_to")}))


def saved_folders(paths: EvidencePaths, config: StrategyJudgingRunConfig) -> list[Path]:
    return universe_folders(
        paths.directory(WIDER_UNIVERSE_DIRECTORY), development_end=config.development_end,
        with_index_companies=config.with_index_companies,
    )


def load_company_details(folders: Sequence[Path]) -> dict[str, dict[str, Any]]:
    return {cik: row for folder in folders for cik, row in _load_submissions_meta_map(folder / "submissions_meta.jsonl").items()}


def load_ticker_lookup(paths: EvidencePaths, config: StrategyJudgingRunConfig) -> Callable[[str, date], str]:
    folders = saved_folders(paths, config)
    return _build_pit_ticker_lookup(base_folder(folders, config) / "roster_spans.parquet", load_company_details(folders))


def base_folder(folders: Sequence[Path], config: StrategyJudgingRunConfig) -> Path:
    """Where the roster, payouts, volatility indexes and SPY closes of the whole tested period are."""
    return folders[-1] if config.development_end >= SEALED_PERIOD_START else folders[0]


def load_judging_inputs(paths: EvidencePaths, config: StrategyJudgingRunConfig) -> JudgingInputs:
    project, data_root = paths.project_root, paths.data_root
    data = load_wider_universe_data(
        paths, development_end=config.development_end, with_index_companies=config.with_index_companies,
        unseal_final_test_period=config.purpose == "reserved_period",
    )
    folders = saved_folders(paths, config)
    filings, events = _load_sec_filings_and_8k_maps(
        data.all_8k_events, [folders[0] / "wider_non8k_catalysts.parquet", *(f / "non8k_catalysts.parquet" for f in folders[1:])],
        development_end=config.development_end,
    )
    fred = resolve_relocatable_path(project, FREE_FEEDS_MACRO_FRED_DIR, data_root=data_root)
    company = build_midcap_inputs(
        data, submissions_meta=load_company_details(folders), filings_by_sid=filings,
        events_8k_by_sid=events, company_facts_loader=_make_company_facts_loader(data.company_facts_paths),
        fred_dir=fred if fred.is_dir() else None, decision_start=config.decision_start,
    )
    release_unused_process_memory()
    guard("after building every-session inputs")
    return assemble_judging_inputs(paths, config, data, company, filings, events)


def assemble_judging_inputs(
    paths: EvidencePaths, config: StrategyJudgingRunConfig, data: WiderUniverseData, company: MidcapInputs,
    filings: Mapping[str, Sequence[SecFilingRecord]], events: Mapping[str, Sequence[tuple[datetime, str]]],
) -> JudgingInputs:
    project, data_root, folders = paths.project_root, paths.data_root, saved_folders(paths, config)
    base, later = base_folder(folders, config), config.development_end >= SEALED_PERIOD_START
    panel, sessions, ticker_of = data.panel, _session_iso_strings(data.panel.sessions), load_ticker_lookup(paths, config)
    stock_of = {sid: i for i, sid in enumerate(panel.security_ids)}
    ledger, broker_records = project / config.settlement_ledger, base / "merger_payouts.json" if later else project / PAYOUT_RECORDS
    noon_folders = [folder / "noon_prices" for folder in folders]
    market = build_market(data, company, ended_company_payouts(
        data, sec_ledger=ledger, broker_records=broker_records, events=events, ticker_of=ticker_of,
        roster=load_roster(base / "roster_spans.parquet"),
    ))
    noon = load_noon_prices(noon_folders, sessions, stock_of)
    spy_close = cast(Any, pq).read_table(base / "noon_prices" / "spy_unadjusted_close.parquet").to_pandas()
    wrong = prices_of_another_company(noon.price, data.unadjusted_close)
    noon.price[wrong] = np.nan
    dropped = (
        prices_lost_after_leaving_the_index(market.close, data.sp500_member_mask, set(market.settlements), panel.security_ids)
        if config.with_index_companies else np.zeros(market.close.shape[1], dtype=bool)
    )
    right = ~wrong[company.rows] & ~dropped
    company = replace(
        company, eligible=company.eligible & right,
        index_members=None if company.index_members is None else company.index_members & right,
        biotech_midcaps=None if company.biotech_midcaps is None else company.biotech_midcaps & right,
    )
    markets: dict[TradeTime, Market] = {
        "open": market,
        "noon": noon_market(
            market, noon, spy_close.set_index("session_date")["close"].reindex(list(sessions)).to_numpy(dtype=np.float64)
        ),
    }

    days = _session_date_objects(panel.sessions)
    decision_days = [days[int(r)] for r in company.rows]
    stress_days, macro_audit = load_macro_2of3_stress_dates(
        project, decision_days, data_root=data_root,
        vix_parquet=base / "cboe_daily.parquet" if later
        else resolve_relocatable_path(project, CBOE_VOL_INDICES_PATH, data_root=data_root),
    )
    if not macro_audit.get("available"):
        raise DataReadinessError("macro history is missing; the strategies cannot be judged fairly")
    adverse = np.zeros(market.close.shape, dtype=bool)
    row_of = {day: row for row, day in enumerate(sessions)}
    for sid, known_on in build_causal_adverse_filing_exit_keys(
        panel.sessions, sec_filings_by_sid=filings, sec_8k_events_by_sid=events
    ):
        if sid in stock_of:
            adverse[row_of[known_on], stock_of[sid]] = True

    hashes = dict(data.input_sha256) | cast(dict[str, str], macro_audit.get("input_sha256", {}))
    borrowable: dict[ShortInterestHistory, BoolArray] = {}
    sources: tuple[tuple[ShortInterestHistory, Path | None], ...] = (("all", None), ("first_download", FIRST_SHORT_INTEREST))
    for name, history in sources:
        borrowable[name], used = borrowable_stocks(
            project, company, decision_days, panel.security_ids, ticker_of, max_days_to_cover=config.max_days_to_cover,
            data_root=data_root, history=history,
        )
        hashes |= {f"short_interest_{name}:{key}": value for key, value in used.items()}
    for path in (ledger, broker_records, *(path for folder in noon_folders for path in sorted(folder.glob("*.parquet")))):
        hashes[path.relative_to(project).as_posix() if path.is_relative_to(project) else path.name] = file_sha256(path)
    return JudgingInputs(
        panel=panel, company=company, markets=markets, noon=noon, borrowable=borrowable,
        parked=np.asarray([day in stress_days for day in sessions], dtype=bool), adverse=adverse, input_sha256=hashes,
        dropped_companies=tuple(panel.security_ids[i] for i in np.flatnonzero(dropped)),
    )


__all__ = [
    "JudgingInputs", "NoonTable", "assemble_judging_inputs", "ended_company_payouts", "load_judging_inputs", "load_noon_prices",
    "load_ticker_lookup", "noon_market", "prices_lost_after_leaving_the_index", "prices_of_another_company",
]
