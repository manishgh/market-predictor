"""Read-only historical corporate-action normalizer and 2019-2024 S&P 500 8-K cohort builder (W2-W3).

Reproduces the reported 3,545 candidate S&P 500 overnight SEC Form 8-K Item 2.02 episodes across
696 XNYS entry sessions (2019-07-09 .. 2024-05-28), distinguishes verified pre-close public releases
from untimestamped earlier 8-K report dates, separates causal decision-time eligibility (`09:35 NY`)
from post-entry 10-session outcome maturation/valuation, reconciles corporate actions consistently
across stocks, SPY, QQQ, and sector ETFs, and emits a SHA-256-bound exclusion waterfall and dataset.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import exchange_calendars as xcals
import numpy as np
import pandas as pd

from market_predictor.catalyst_model_lab.archive_audit import (
    resolve_default_mp_root,
    resolve_default_tf_root,
)
from market_predictor.catalyst_model_lab.calendar_clock import MARKET_TIMEZONE, ensure_utc
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, file_sha256, json_sha256

HISTORICAL_DEV_SCHEMA_VERSION: Final = "catalyst_model_lab.historical_dev_cohort.v2"
INITIAL_FIT_START: Final = date(2019, 7, 9)
INITIAL_FIT_END: Final = date(2024, 5, 28)
HOLDING_HORIZON_SESSIONS: Final = 10

SECTOR_TO_ETF: Final[dict[str, str]] = {
    "Communication Services": "XLC",
    "Consumer Discretionary": "XLY",
    "Consumer Staples": "XLP",
    "Energy": "XLE",
    "Financials": "XLF",
    "Health Care": "XLV",
    "Industrials": "XLI",
    "Information Technology": "XLK",
    "Materials": "XLB",
    "Real Estate": "XLRE",
    "Utilities": "XLU",
}

ALPACA_ACTION_TYPE_NAMES: Final[dict[int, str]] = {
    1: "reverse_split",
    2: "forward_split",
    3: "unit_split",
    4: "cash_dividend",
    5: "stock_dividend",
    6: "spin_off",
    7: "cash_merger",
    8: "stock_merger",
    9: "cash_and_stock_merger",
    10: "redemption",
    11: "name_or_cusip_change",
    12: "worthless_removal",
    13: "rights_distribution",
    14: "partial_call",
    15: "stock_distribution",
}

# Headlines in family_events that reflect scheduling, previews, analyst target notes, or commentary rather than an actual release
_PREVIEW_OR_COMMENTARY_HEADLINE_RE: Final = re.compile(
    r"\b(?:"
    r"to\s+report|will\s+report|set\s+to\s+report|scheduled\s+to\s+report|expected\s+to\s+report|"
    r"likely\s+to\s+(?:post|report|beat|miss)|poised\s+to\s+(?:rise|fall|beat|move)|"
    r"prepares?\s+(?:to|for)|readies\s+for|imminent|anticipation|clues\s+before|"
    r"ahead\s+of|previews?|before\s+(?:and\s+after\s+)?(?:q[1-4]|quarterly|earnings|the\s+bell|open|close)|"
    r"into\s+(?:the\s+)?(?:q[1-4]|earnings)|what\s+.{0,30}(?:watch|expect|know)|analysts?\s+(?:are\s+)?(?:watching|expect)|"
    r"how\s+to\s+(?:attend|trade|play)|what\s+to\s+do\s+if|things?\s+.{0,25}to\s+(?:look|watch)\s+for|"
    r"numbers?\s+to\s+look\s+for|catalysts?\s+to\s+watch|"
    r"reports\s+q[1-4]\s+(?:[0-9]{4}\s+)?(?:earnings|results)\s+(?:monday|tuesday|wednesday|thursday|friday|today|tonight|tomorrow|this\s+week|next\s+week)|"
    r"options?\s+market|sneak\s+peek|countdown\s+to|earnings\s+calendar|earnings\s+watch|"
    r"results?\s+loom|earnings\s+loom|as\s+it\s+reports|when\s+.{1,35}\s+reports|if\s+.{1,25}\s+reports|"
    r"sees\s+.{1,35}\s+reporting|all\s+eyes\s+on|gears?\s+up\s+for|braces?\s+for|on\s+deck|"
    r"typically\s+trades?\s+following|how\s+.{1,40}\s+shares?\s+typically|"
    r"(?:raises?|lowers?|cuts?|hikes?|maintains?|reiterates?|initiates?|upgrades?|downgrades?)\b.{0,50}"
    r"\b(?:price\s+target|pt|target|buy|neutral|overweight|underweight|outperform)|"
    r"expects?\b.{0,35}\bfollowing\s+q[1-4]|top\s+(?:financial\s+)?stories"
    r")\b",
    re.IGNORECASE,
)

_REPORTING_CLAUSE_RE: Final = re.compile(
    r"(?:"
    r"^recap\s*:|"
    r":\s*q[1-4]\s+(?:[0-9]{4}\s+)?earnings\s+insights\b|"
    r"\b(?:reports|reported|announces|announced|posts|posted|delivers|delivered|"
    r"beats?|misses?|ticks?\s+(?:higher|lower)|trades?\s+(?:higher|lower|up|down))\b|"
    r"\b(?:shares?|stock)\s+(?:are\s+trading\s+(?:higher|lower)|were\s+trading\s+(?:higher|lower)|"
    r"rise|rises|fall|falls|gain|gains|drop|drops|jump|jumps|slide|slides|slip|slips|surge|surges|plunge|plunges|up|down)\b|"
    r"\b(?:falls?|rises?|gains?|drops?|jumps?|slides?|slips?|surges?|plunges?)\s+(?:on|after|following)\s+"
    r"(?:mixed\s+|upbeat\s+|weak\s+|strong\s+)?q[1-4]\s+(?:earnings|results|eps)\b"
    r")",
    re.IGNORECASE,
)

_CORP_STOPWORDS: Final = frozenset(
    {
        "INC",
        "INCORPORATED",
        "CORP",
        "CORPORATION",
        "CO",
        "COMPANY",
        "COMPANIES",
        "LTD",
        "LIMITED",
        "PLC",
        "GROUP",
        "HOLDINGS",
        "HOLDING",
        "THE",
        "AND",
        "OF",
        "INTL",
        "INTERNATIONAL",
        "NEW",
        "DE",
        "NV",
        "SA",
        "CLASS",
        "COM",
        "COMMON",
    }
)


@dataclass(frozen=True, slots=True)
class NormalizedCorporateAction:
    """One normalized corporate-action record bound to TradingFlow catalog.db (864016f2b8)."""

    provider_action_id: str
    symbol: str
    action_code: int
    action_name: str
    effective_date: str
    ex_date: str | None
    process_date: str | None
    payable_date: str | None
    split_ratio: float | None
    cash_amount: float | None
    is_special_dividend: bool
    raw_fields_sha256: str
    has_due_bill: bool = False
    is_identity_reorg: bool = False
    spinoff_new_symbol: str | None = None
    spinoff_new_per_source: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class IntervalReturnValuation:
    """Corporate-action-adjusted total return over `(start_date, end_date]` under raw share entitlements."""

    unreconciled: bool
    cum_split: float
    cum_cash_dividend: float
    spinoff_value_per_initial_share: float
    gross_return: float | None


@dataclass(frozen=True, slots=True)
class HistoricalEpisodeRow:
    """Reconciled historical 2019-2024 S&P 500 Form 8-K Item 2.02 candidate episode."""

    episode_id: str
    issuer_id: str
    sec_cik: str
    ticker: str
    sector: str
    sector_etf: str
    liquidity_bucket: str
    market_cap_bucket: str
    prior_session_date: str
    entry_session_date: str
    exit_session_date: str | None
    prior_session_close_utc: str
    entry_session_open_utc: str
    decision_cutoff_utc: str
    accession_number: str
    item_codes: str
    report_date: str | None
    wider_8k_accepted_at_utc: str
    sec_accepted_at_utc: str
    sec_available_at_utc: str
    sec_acceptance_clock: str
    sec_acceptance_session_position: str
    sec_report_timing: str
    earliest_pre_close_wire_utc: str | None
    earliest_pre_close_wire_headline: str | None
    earliest_overnight_wire_utc: str | None
    earlier_pre_close_8k_utc: str | None
    first_public_release_utc: str
    public_release_preceded_prior_close: bool
    pre_close_release_flag: str | None
    timing_status: str
    identity_status: str
    corporate_action_status: str
    overnight_corporate_actions: tuple[str, ...]
    holding_corporate_actions: tuple[str, ...]
    price_status: str
    survives_all_checks: bool
    primary_exclusion_reason: str | None
    prior_close_raw: float | None
    entry_open_raw: float | None
    exit_10d_close_raw: float | None
    overnight_split_ratio: float
    overnight_cash_dividend: float
    holding_split_ratio: float
    holding_cash_dividend: float
    signed_gap: float | None
    abs_signed_gap: float | None
    spy_overnight_gap: float | None
    sector_overnight_gap: float | None
    spy_relative_gap: float | None
    sector_relative_gap: float | None
    log_trailing_dollar_volume_20d: float | None
    realized_vol_20d: float | None
    prior_return_20d_vs_spy: float | None
    vix_close: float | None
    vix3m_close: float | None
    vix_term_ratio: float | None
    signed_gap_x_vix_term_ratio: float | None
    stock_gross_10d_return: float | None
    stock_net_10d_return_20bps: float | None
    stock_net_10d_return_40bps: float | None
    spy_10d_return: float | None
    qqq_10d_return: float | None
    sector_10d_return: float | None
    future_excess_return_10d_vs_spy_20bps: float | None
    future_excess_return_10d_vs_spy_40bps: float | None
    unseen_issuer_holdout: bool
    earlier_report_date_flag: str | None = None
    overnight_corporate_action_status: str = "valid_no_overnight_actions"
    holding_corporate_action_status: str = "valid_no_holding_actions"
    decision_price_status: str = "valid_decision_time_inputs"
    outcome_price_status: str = "valid_matured_10d_outcomes"
    decision_eligible: bool = True
    decision_exclusion_reason: str | None = None
    outcome_matured_and_valued: bool = True
    holding_spinoff_value_per_share: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["overnight_corporate_actions"] = list(self.overnight_corporate_actions)
        payload["holding_corporate_actions"] = list(self.holding_corporate_actions)
        return payload


def _unseen_issuer_holdout(issuer_id: str, fraction: float = 0.20) -> bool:
    """Reuse Market Predictor's canonical security_transfer_mask directly."""
    from market_predictor.swing.training.return_validation import security_transfer_mask

    return bool(security_transfer_mask(pd.Series([issuer_id]), fraction=fraction)[0])


def _tokens_from_company_name(company_name: object) -> frozenset[str]:
    """Extract uppercase distinctive tokens (2+ chars, e.g. HP, 3M, GM) strictly from a dated SEC identity span."""
    if company_name is None or pd.isna(company_name):
        return frozenset()
    return frozenset(tok for tok in re.findall(r"[A-Z0-9]{2,}", str(company_name).upper()) if tok not in _CORP_STOPWORDS)


def _is_direct_issuer_actual_release_headline(
    title: str,
    *,
    ticker: str,
    issuer_tokens: frozenset[str],
) -> bool:
    """Return True iff `title` is a genuine earnings release/call headline for `ticker` (not a preview or peer story)."""
    text = title.strip()
    if not text:
        return False
    if _PREVIEW_OR_COMMENTARY_HEADLINE_RE.search(text):
        return False

    upper = text.upper()
    tkr_up = ticker.upper()

    # Conference call headlines ("From Halliburton Q3 Earnings Conference Call: ...") prove earnings are already public
    if upper.startswith("FROM ") and "EARNINGS CONFERENCE CALL" in upper:
        prefix = upper.split("EARNINGS CONFERENCE CALL", 1)[0]
        if re.search(rf"\b{re.escape(tkr_up)}\b", prefix):
            return True
        if any(re.search(rf"\b{re.escape(tok)}\b", prefix) for tok in issuer_tokens):
            return True
        return False

    # Require the target ticker or an issuer name token in the subject before the verb (or right after 'Recap:')
    m_verb = _REPORTING_CLAUSE_RE.search(text)
    if m_verb is None:
        return False
    if upper.startswith("RECAP:"):
        subject_window = upper[m_verb.end() : min(len(upper), m_verb.end() + 45)]
    else:
        subject_window = upper[: m_verb.start()]
    if re.search(rf"\b{re.escape(tkr_up)}\b", subject_window):
        return True
    if any(re.search(rf"\b{re.escape(tok)}\b", subject_window) for tok in issuer_tokens):
        return True
    return False


def evaluate_interval_return(
    *,
    start_price: float | None,
    end_price: float | None,
    start_date_exclusive: str,
    end_date_inclusive: str,
    actions: list[NormalizedCorporateAction],
    daughter_bars_by_sym: dict[str, dict[str, tuple[float, float]]] | None = None,
    use_end_open_for_spinoff: bool = False,
) -> IntervalReturnValuation:
    """Compute unified split + cash-dividend + spin-off total return over `(start_date_exclusive, end_date_inclusive]`.

    Uses raw share entitlements with cash retained at 0% yield (`retain_cash_no_automatic_reinvestment`),
    identically across stocks, SPY, QQQ, and sector ETFs.
    """
    cum_split = 1.0
    cum_div = 0.0
    daughters: list[tuple[str, float]] = []
    unreconciled = False
    d_bars = daughter_bars_by_sym or {}

    for a in actions:
        act_d = a.ex_date or a.effective_date
        if not (start_date_exclusive < act_d <= end_date_inclusive):
            continue
        if a.action_code in (1, 2) and a.split_ratio is not None and a.split_ratio > 0.0:
            cum_split *= a.split_ratio
        elif a.action_code == 4 and not a.has_due_bill and a.cash_amount is not None:
            cum_div += a.cash_amount * cum_split
        elif a.action_code == 11 or a.is_identity_reorg:
            continue
        elif a.action_code == 6 and a.spinoff_new_symbol and a.spinoff_new_per_source is not None and a.spinoff_new_per_source > 0.0:
            bar_end = d_bars.get(a.spinoff_new_symbol, {}).get(end_date_inclusive)
            px_end = (bar_end[0] if use_end_open_for_spinoff else bar_end[1]) if bar_end is not None else None
            if px_end is not None and px_end > 0.0:
                daughters.append((a.spinoff_new_symbol, a.spinoff_new_per_source * cum_split))
            else:
                unreconciled = True
        else:
            unreconciled = True

    spinoff_val = 0.0
    if not unreconciled and daughters:
        for dsym, units in daughters:
            bar_end = d_bars[dsym][end_date_inclusive]
            px_end = bar_end[0] if use_end_open_for_spinoff else bar_end[1]
            spinoff_val += units * px_end

    gross_ret: float | None = None
    if not unreconciled and start_price is not None and end_price is not None and start_price > 0.0 and end_price > 0.0:
        terminal_val = end_price * cum_split + cum_div + spinoff_val
        gross_ret = float(terminal_val / start_price - 1.0)

    return IntervalReturnValuation(
        unreconciled=unreconciled,
        cum_split=float(cum_split),
        cum_cash_dividend=float(cum_div),
        spinoff_value_per_initial_share=float(spinoff_val),
        gross_return=gross_ret,
    )


def load_reconciled_corporate_actions(
    *,
    tf_root: Path | None = None,
    mp_root: Path | None = None,
    target_symbols: set[str] | None = None,
) -> tuple[dict[str, list[NormalizedCorporateAction]], list[dict[str, Any]], dict[str, Any]]:
    """Normalize corporate actions read-only from TradingFlow catalog.db (864016f2b8) + MP reviewed dispositions."""
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    provenance: list[dict[str, Any]] = []
    catalog_path = resolved_tf / "data/research/evidence/catalog.db"
    obj_root = resolved_tf / "data/research/evidence/objects"

    refuted_ids: set[str] = set()
    disp_path = resolved_mp / "data/research/swing_backtest_reviewed_action_record_dispositions.json"
    if disp_path.exists():
        disp_raw = json.loads(disp_path.read_text(encoding="utf-8"))
        provenance.append(
            {
                "category": "corporate_actions_reviewed_dispositions",
                "path": str(disp_path),
                "sha256": file_sha256(disp_path),
                "record_count": len(disp_raw.get("records", [])),
            }
        )
        for rec in disp_raw.get("records", []):
            if isinstance(rec, dict) and str(rec.get("disposition") or "").startswith("refuted_"):
                aid = rec.get("action_id") or rec.get("provider_action_id")
                if aid:
                    refuted_ids.add(str(aid))

    reviewed_spinoff_ratios: dict[str, tuple[str, float]] = {}
    spin_candidates = [
        resolved_mp / "data/research/swing_backtest_reviewed_documented_spin_offs_remaining_request_bound_20261025.json",
        resolved_mp / "data/research/swing_backtest_reviewed_documented_spin_offs.json",
    ]
    for spin_path in spin_candidates:
        if spin_path.exists():
            spin_raw = json.loads(spin_path.read_text(encoding="utf-8"))
            provenance.append(
                {
                    "category": "corporate_actions_reviewed_spin_offs",
                    "path": str(spin_path),
                    "sha256": file_sha256(spin_path),
                    "record_count": len(spin_raw.get("records", [])),
                }
            )
            for rec in spin_raw.get("records", []):
                if not isinstance(rec, dict):
                    continue
                aid = str(rec.get("action_id") or "")
                dsym = str(rec.get("daughter_symbol") or "").strip().upper()
                ir = rec.get("issuer_ratio")
                if isinstance(ir, dict) and ir.get("daughter_units") and ir.get("parent_units"):
                    ratio = float(ir["daughter_units"]) / float(ir["parent_units"])
                elif rec.get("daughter_units_per_parent") is not None:
                    ratio = float(rec["daughter_units_per_parent"])
                else:
                    continue
                if aid and dsym and math.isfinite(ratio) and ratio > 0.0:
                    reviewed_spinoff_ratios[aid] = (dsym, ratio)
            break

    conn = sqlite3.connect(f"file:{catalog_path.as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        row = conn.execute(
            "SELECT dataset_id, canonical_json FROM datasets WHERE substr(dataset_id, 1, 10) = ?",
            ("864016f2b8",),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise FileNotFoundError(f"Corporate actions dataset 864016f2b8 not found in {catalog_path}")

    dataset_id, canonical_json_str = str(row[0]), str(row[1])
    cj = json.loads(canonical_json_str)
    partitions = cj.get("partitions", [])

    actions_by_symbol: dict[str, list[NormalizedCorporateAction]] = defaultdict(list)
    seen_symbol_action: set[tuple[str, str]] = set()
    partition_digests: list[dict[str, Any]] = []
    total_raw_rows = 0
    action_type_counts: Counter[str] = Counter()

    sym_filter = {s.upper() for s in target_symbols} if target_symbols is not None else None

    for part in partitions:
        sha = str(part["artifact"]["content"]["sha256"])
        ns = str(part["artifact"]["objectNamespace"]["value"])
        blob_path = obj_root / ns / sha[:2] / sha / "content.bin"
        partition_digests.append({"partition_id": part.get("partitionId"), "sha256": sha})
        df_p = pd.read_parquet(
            blob_path,
            columns=["action_type", "provider_action_id", "primary_symbol", "provider_fields_json"],
        )
        total_raw_rows += int(len(df_p))
        if sym_filter is not None:
            df_p = df_p[df_p["primary_symbol"].isin(sym_filter) | (df_p["action_type"] != 4)]

        for r in df_p.itertuples(index=False):
            aid = str(r.provider_action_id)
            if aid in refuted_ids:
                continue
            acode = int(r.action_type)
            aname = ALPACA_ACTION_TYPE_NAMES.get(acode, f"unknown_{acode}")
            pf_str = str(r.provider_fields_json)
            pf = json.loads(pf_str)
            ex_d = str(pf["ex_date"]) if pf.get("ex_date") else None
            proc_d = str(pf["process_date"]) if pf.get("process_date") else None
            eff_d = str(pf.get("effective_date") or ex_d or proc_d or pf.get("payable_date") or "")
            if not eff_d:
                continue
            pay_d = str(pf["payable_date"]) if pf.get("payable_date") else None

            split_ratio: float | None = None
            if acode in (1, 2):
                try:
                    new_r = float(pf["new_rate"])
                    old_r = float(pf["old_rate"])
                    if math.isfinite(new_r) and math.isfinite(old_r) and new_r > 0.0 and old_r > 0.0:
                        split_ratio = new_r / old_r
                except (KeyError, TypeError, ValueError):
                    split_ratio = None

            cash_amt: float | None = None
            is_special = str(pf.get("special", "false")).lower() == "true"
            has_due_bill = any(bool(pf.get(k)) for k in ("due_bill_on_date", "due_bill_off_date", "due_bill_redemption_date"))
            if acode == 4:
                try:
                    rv = float(pf["rate"])
                    if math.isfinite(rv) and rv >= 0.0:
                        cash_amt = rv
                except (KeyError, TypeError, ValueError):
                    cash_amt = None

            # Parse 1:1 same-symbol, same-CUSIP identity reorganizations (e.g., WELL 2022-04-01, PSA 2023-08-14)
            acq_ee_sym = str(pf.get("acquiree_symbol") or "").strip().upper()
            acq_er_sym = str(pf.get("acquirer_symbol") or "").strip().upper()
            acq_ee_cusip = str(pf.get("acquiree_cusip") or "").strip().upper()
            acq_er_cusip = str(pf.get("acquirer_cusip") or "").strip().upper()
            reorg_same_1to1 = False
            if acode == 8 and acq_ee_sym and acq_ee_sym == acq_er_sym:
                if not acq_ee_cusip or not acq_er_cusip or acq_ee_cusip == acq_er_cusip:
                    try:
                        r_ee = float(pf["acquiree_rate"])
                        r_er = float(pf["acquirer_rate"])
                        reorg_same_1to1 = math.isclose(r_ee, 1.0, abs_tol=1e-12) and math.isclose(r_er, 1.0, abs_tol=1e-12)
                    except (KeyError, TypeError, ValueError):
                        reorg_same_1to1 = False

            # Parse parent->daughter spin-off entitlement (attached strictly to source_symbol)
            spin_src_sym = str(pf.get("source_symbol") or "").strip().upper()
            spin_new_sym = str(pf.get("new_symbol") or "").strip().upper()
            spin_ratio: float | None = None
            if acode == 6 and spin_src_sym:
                if aid in reviewed_spinoff_ratios:
                    spin_new_sym, spin_ratio = reviewed_spinoff_ratios[aid]
                elif spin_new_sym:
                    try:
                        nr = float(pf["new_rate"])
                        sr = float(pf["source_rate"])
                        if math.isfinite(nr) and math.isfinite(sr) and nr > 0.0 and sr > 0.0:
                            spin_ratio = nr / sr
                    except (KeyError, TypeError, ValueError):
                        spin_ratio = None

            if acode == 6 and spin_src_sym:
                # Index spin-offs strictly on the parent source_symbol (not the newly listed daughter symbol)
                candidate_syms = {spin_src_sym}
            else:
                candidate_syms = {str(r.primary_symbol).upper()}
                for alt_key in ("symbol", "source_symbol", "acquiree_symbol", "old_symbol"):
                    val = str(pf.get(alt_key) or "").strip().upper()
                    if val:
                        candidate_syms.add(val)

            raw_sha = bytes_sha256(pf_str.encode("utf-8"))
            for sym in sorted(candidate_syms):
                if sym_filter is not None and sym not in sym_filter:
                    continue
                if (sym, aid) in seen_symbol_action:
                    continue
                seen_symbol_action.add((sym, aid))
                norm = NormalizedCorporateAction(
                    provider_action_id=aid,
                    symbol=sym,
                    action_code=acode,
                    action_name=aname,
                    effective_date=eff_d,
                    ex_date=ex_d,
                    process_date=proc_d,
                    payable_date=pay_d,
                    split_ratio=split_ratio,
                    cash_amount=cash_amt,
                    is_special_dividend=is_special,
                    raw_fields_sha256=raw_sha,
                    has_due_bill=has_due_bill if acode == 4 else False,
                    is_identity_reorg=(reorg_same_1to1 and sym == acq_ee_sym),
                    spinoff_new_symbol=(spin_new_sym if acode == 6 and sym == spin_src_sym and spin_ratio else None),
                    spinoff_new_per_source=(spin_ratio if acode == 6 and sym == spin_src_sym else None),
                )
                actions_by_symbol[sym].append(norm)
                action_type_counts[aname] += 1

    for sym in actions_by_symbol:
        actions_by_symbol[sym].sort(key=lambda a: (a.ex_date or a.effective_date, a.action_code, a.provider_action_id))

    provenance.append(
        {
            "category": "corporate_actions",
            "path": str(catalog_path),
            "dataset_id": dataset_id,
            "partition_count": len(partitions),
            "partitions_manifest_sha256": json_sha256(partition_digests),
            "total_raw_rows_in_catalog": total_raw_rows,
            "normalized_target_rows": int(sum(action_type_counts.values())),
        }
    )
    summary = {
        "dataset_id": dataset_id,
        "partition_count": len(partitions),
        "total_raw_rows_in_catalog": total_raw_rows,
        "normalized_symbol_count": len(actions_by_symbol),
        "normalized_action_counts": dict(sorted(action_type_counts.items())),
        "refuted_action_ids_excluded": sorted(refuted_ids),
    }
    return actions_by_symbol, provenance, summary


def _load_spinoff_daughter_bars_from_tf_catalog(
    *,
    tf_root: Path,
    daughter_date_ranges: dict[str, tuple[str, str]],
) -> tuple[dict[str, dict[str, tuple[float, float]]], dict[str, Any] | None]:
    """Load read-only raw SIP daily OHLC bars for spin-off daughter symbols from TradingFlow catalog.db (64ac6058b5)."""
    if not daughter_date_ranges:
        return {}, None

    catalog_path = tf_root / "data/research/evidence/catalog.db"
    obj_root = tf_root / "data/research/evidence/objects"
    if not catalog_path.exists():
        return {}, None

    conn = sqlite3.connect(f"file:{catalog_path.as_posix()}?mode=ro&immutable=1", uri=True)
    try:
        row = conn.execute(
            "SELECT dataset_id, canonical_json FROM datasets WHERE substr(dataset_id, 1, 10) = ?",
            ("64ac6058b5",),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return {}, None

    dataset_id, canonical_json_str = str(row[0]), str(row[1])
    partitions = json.loads(canonical_json_str).get("partitions", [])
    global_min = min(lo for lo, _ in daughter_date_ranges.values())
    global_max = max(hi for _, hi in daughter_date_ranges.values())
    needed_syms = {s.upper() for s in daughter_date_ranges}

    bars_by_sym: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
    accessed_digests: list[dict[str, Any]] = []

    for part in partitions:
        min_ts = str(part.get("minimumSourceTimestampUtc") or "")[:10]
        max_ts = str(part.get("maximumSourceTimestampUtc") or "")[:10]
        if min_ts and max_ts and (max_ts < global_min or min_ts > global_max):
            continue
        sha = str(part["artifact"]["content"]["sha256"])
        ns = str(part["artifact"]["objectNamespace"]["value"])
        blob_path = obj_root / ns / sha[:2] / sha / "content.bin"
        if not blob_path.exists():
            continue
        df_b = pd.read_parquet(
            blob_path,
            columns=[
                "symbol",
                "bar_start_utc_us",
                "price_scale",
                "open_price_units",
                "close_price_units",
                "data_feed",
                "adjustment",
                "currency",
            ],
        )
        sub = df_b[
            df_b["symbol"].isin(needed_syms) & (df_b["data_feed"] == "sip") & (df_b["adjustment"] == "raw") & (df_b["currency"] == "USD")
        ]
        if sub.empty:
            continue
        accessed_digests.append({"partition_id": part.get("partitionId"), "sha256": sha})
        dates_ny = pd.to_datetime(sub["bar_start_utc_us"], unit="us", utc=True).dt.tz_convert(MARKET_TIMEZONE).dt.date.astype(str)
        for sym, d_str, scale, op_u, cl_u in zip(
            sub["symbol"],
            dates_ny,
            sub["price_scale"],
            sub["open_price_units"],
            sub["close_price_units"],
            strict=True,
        ):
            sym_u = str(sym).upper()
            lo_d, hi_d = daughter_date_ranges[sym_u]
            if lo_d <= d_str <= hi_d:
                denom = float(10 ** int(scale))
                op_px = float(op_u) / denom
                cl_px = float(cl_u) / denom
                if op_px > 0.0 and cl_px > 0.0:
                    bars_by_sym[sym_u][d_str] = (op_px, cl_px)

    prov = {
        "category": "spinoff_daughter_raw_sip_daily_bars",
        "path": str(catalog_path),
        "dataset_id": dataset_id,
        "daughter_symbols": sorted(bars_by_sym.keys()),
        "accessed_partition_count": len(accessed_digests),
        "accessed_partitions_sha256": json_sha256(accessed_digests),
    }
    return dict(bars_by_sym), prov


def build_reconciled_historical_cohort(
    *,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Reproduce the 3,545 / 696-session historical cohort and execute full timing, CA, identity, and price checks."""
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    mp_data = resolved_mp / "data"
    cal = xcals.get_calendar("XNYS")
    provenance: list[dict[str, Any]] = []

    # 1. XNYS session calendar & predeclared 10-session maturation boundary inside 2019-07-09 .. 2024-05-28
    sessions_ts = cal.sessions_in_range("2018-07-01", "2024-05-28")
    all_sessions = [s.date() for s in sessions_ts]
    all_session_strs = [d.isoformat() for d in all_sessions]
    session_idx_map = {s: idx for idx, s in enumerate(all_session_strs)}
    fit_sessions = [d for d in all_sessions if INITIAL_FIT_START <= d <= INITIAL_FIT_END]
    last_matured_entry_date = fit_sessions[-(HOLDING_HORIZON_SESSIONS + 1)]  # 2024-05-13 (10 sessions before 2024-05-28)

    # 2. Load permanent SEC CIK identity & S&P 500 PIT membership (strictly dated; no 2026 profile snapshot)
    id_path = mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
    mem_path = mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet"
    id_df = pd.read_parquet(id_path)
    mem_df = pd.read_parquet(mem_path)
    provenance.append({"category": "permanent_issuer_ids", "path": str(id_path), "sha256": file_sha256(id_path), "rows": int(len(id_df))})
    provenance.append(
        {"category": "sp500_pit_membership", "path": str(mem_path), "sha256": file_sha256(mem_path), "rows": int(len(mem_df))}
    )

    id_by_cik: dict[str, list[Any]] = defaultdict(list)
    sp_symbols: set[str] = set()
    for r in id_df.itertuples(index=False):
        id_by_cik[str(r.sec_cik).zfill(10)].append(r)
        sp_symbols.add(str(r.ticker).upper())

    mem_by_sec_id: dict[str, list[Any]] = defaultdict(list)
    for r in mem_df.itertuples(index=False):
        mem_by_sec_id[str(r.security_id)].append(r)
        sp_symbols.add(str(r.ticker).upper())
    sp_symbols.update({"SPY", "QQQ", *SECTOR_TO_ETF.values()})

    # 3. Load normalized corporate actions (W2)
    ca_by_symbol, ca_prov, ca_summary = load_reconciled_corporate_actions(
        tf_root=resolved_tf,
        mp_root=resolved_mp,
        target_symbols=sp_symbols,
    )
    provenance.extend(ca_prov)

    # 4. Load raw as-traded SIP daily bars (preserving multi-ticker security_id transitions cleanly)
    raw_dir = mp_data / "raw/swing_initial_fit_raw_share_daily"
    raw_manifest_path = raw_dir / "_manifest.json"
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    provenance.append(
        {
            "category": "raw_sip_daily_bars_manifest",
            "path": str(raw_manifest_path),
            "sha256": file_sha256(raw_manifest_path),
            "unit_count": len(raw_manifest.get("unit_artifacts", [])),
        }
    )

    stock_bars_by_sid_tkr: dict[tuple[str, str], dict[str, tuple[float, float, float]]] = defaultdict(dict)
    stock_bars_by_sid_any: dict[str, dict[str, tuple[str, float, float, float]]] = defaultdict(dict)
    observed_stock_sids: set[str] = set()
    bench_bars: dict[str, dict[str, tuple[float, float]]] = {}

    for u in sorted(raw_manifest["unit_artifacts"], key=lambda x: (str(x["security_id"]), str(x["ticker"]), str(x["start_date"]))):
        bpath = raw_dir / str(u["bars_path"])
        bdf = pd.read_parquet(bpath, columns=["session_date", "open", "close", "volume"])
        role = str(u["role"])
        tkr_up = str(u["ticker"]).upper()
        sid = str(u["security_id"])
        if role == "stock":
            observed_stock_sids.add(sid)
            for sd, op, cl, vol in zip(bdf["session_date"], bdf["open"], bdf["close"], bdf["volume"], strict=True):
                sd_s = str(sd)
                val = (float(op), float(cl), float(vol))
                stock_bars_by_sid_tkr[(sid, tkr_up)][sd_s] = val
                if sd_s not in stock_bars_by_sid_any[sid] or tkr_up == str(u["provider_symbol"]).upper():
                    stock_bars_by_sid_any[sid][sd_s] = (tkr_up, float(op), float(cl), float(vol))
        else:
            bench_bars[tkr_up] = {
                str(sd): (float(op), float(cl))
                for sd, op, cl in zip(bdf["session_date"], bdf["open"], bdf["close"], strict=True)
            }

    spy_series = bench_bars["SPY"]
    spy_actions = ca_by_symbol.get("SPY", [])
    qqq_actions = ca_by_symbol.get("QQQ", [])

    # 5. Load CBOE VIX & VIX3M daily closes
    cboe_path = mp_data / "research/research_lane/cboe_vol_indices/cboe_daily.parquet"
    cboe_df = pd.read_parquet(cboe_path)
    provenance.append({"category": "cboe_vix_vix3m", "path": str(cboe_path), "sha256": file_sha256(cboe_path), "rows": int(len(cboe_df))})
    vix_by_day: dict[str, tuple[float | None, float | None]] = {}
    for r in cboe_df.itertuples(index=False):
        vx = float(r.vix) if pd.notna(r.vix) and math.isfinite(float(r.vix)) and float(r.vix) > 0.0 else None
        vx3 = float(r.vix3m) if pd.notna(r.vix3m) and math.isfinite(float(r.vix3m)) and float(r.vix3m) > 0.0 else None
        vix_by_day[str(r.session_date)] = (vx, vx3)

    # 6. Load wider_8k_events.parquet AND corrected_clock filings.parquet + family_events headlines
    w8k_path = mp_data / "research/research_lane/wider_us_universe/wider_8k_events.parquet"
    corr_path = mp_data / "research/swing_initial_fit_sec_form_inventory_corrected_clock/filings.parquet"
    fam1_path = mp_data / "research/issuer_event_family_20190709_20210708_v2/family_events.parquet"
    fam2_path = mp_data / "research/issuer_event_family_20210709_20260708_v2/family_events.parquet"

    w8k_df = pd.read_parquet(w8k_path)
    corr_df = pd.read_parquet(corr_path)
    fam_df = pd.concat([pd.read_parquet(fam1_path), pd.read_parquet(fam2_path)], ignore_index=True)

    for cat, p, df_obj in [
        ("wider_8k_events", w8k_path, w8k_df),
        ("sec_corrected_clock_filings", corr_path, corr_df),
        ("issuer_event_family_early", fam1_path, None),
        ("issuer_event_family_later", fam2_path, None),
    ]:
        provenance.append(
            {
                "category": cat,
                "path": str(p),
                "sha256": file_sha256(p),
                "rows": int(len(df_obj)) if df_obj is not None else None,
            }
        )

    corr_by_acc: dict[str, Any] = {str(r.accession_number): r for r in corr_df.itertuples(index=False)}
    corr_202_df = corr_df[corr_df["item_codes"].astype(str).str.contains("2.02", na=False)].copy()
    corr_202_by_cik: dict[str, list[Any]] = defaultdict(list)
    for r in corr_202_df.itertuples(index=False):
        corr_202_by_cik[str(r.sec_cik).zfill(10)].append(r)

    fam_earn = fam_df[fam_df["event_family"] == "earnings"].copy()
    fam_by_cik: dict[str, list[Any]] = defaultdict(list)
    for r in fam_earn.itertuples(index=False):
        sid = str(r.security_id)
        if sid.startswith("cik:"):
            fam_by_cik[sid.split(":")[1].zfill(10)].append(r)

    # 7. Step-by-step upstream funnel to reproduce the exact 3,585 -> 3,545 (696 entry sessions) candidate cohort
    total_wider_8k_rows = int(len(w8k_df))
    w202_all = w8k_df[w8k_df["item_codes"].astype(str).str.contains("2.02", na=False)].copy()
    total_item_202_rows = int(len(w202_all))
    w202_window = w202_all[
        (w202_all["accepted_at_utc"] >= pd.Timestamp("2019-07-09T00:00:00Z"))
        & (w202_all["accepted_at_utc"] <= pd.Timestamp("2024-05-28T23:59:59Z"))
    ].sort_values(["accepted_at_utc", "accession_number"])
    total_item_202_in_fit_dates = int(len(w202_window))

    upstream_drop_counts: Counter[str] = Counter()
    pit_overnight_rows = 0
    seen_episodes: set[tuple[str, str]] = set()
    deduped_3585: list[tuple[Any, Any, Any, pd.Timestamp, pd.Timestamp]] = []

    for r in w202_window.itertuples(index=False):
        cik = str(r.sec_cik).zfill(10)
        acc = r.accepted_at_utc
        avail = r.available_at_utc
        active_id = next(
            (
                sp
                for sp in id_by_cik.get(cik, [])
                if acc >= sp.effective_from_utc and (pd.isna(sp.effective_to_utc) or acc < sp.effective_to_utc)
            ),
            None,
        )
        if active_id is None:
            upstream_drop_counts["not_sp500_sec_identity_at_filing"] += 1
            continue

        comp_id = f"{active_id.security_id}:ticker:{active_id.ticker}"
        m_spans = mem_by_sec_id.get(comp_id, []) or mem_by_sec_id.get(str(active_id.security_id), [])
        active_mem = next(
            (ms for ms in m_spans if acc >= ms.effective_from_utc and (pd.isna(ms.effective_to_utc) or acc < ms.effective_to_utc)),
            None,
        )
        if active_mem is None:
            upstream_drop_counts["not_active_sp500_member_at_filing"] += 1
            continue

        ny_day = pd.Timestamp(acc.tz_convert(MARKET_TIMEZONE).date())
        if cal.is_session(ny_day):
            if acc < cal.session_open(ny_day):
                entry_ts = ny_day
            elif acc >= cal.session_close(ny_day):
                entry_ts = cal.next_session(ny_day)
            else:
                upstream_drop_counts["intraday_regular_session_on_wider_8k_clock"] += 1
                continue
        else:
            entry_ts = cal.date_to_session(ny_day, direction="next")

        if entry_ts > pd.Timestamp("2024-05-28"):
            upstream_drop_counts["entry_session_after_2024_05_28"] += 1
            continue

        cutoff_ts = cal.session_open(entry_ts) + pd.Timedelta(minutes=5)
        if avail > cutoff_ts:
            upstream_drop_counts["available_after_decision_cutoff"] += 1
            continue

        pit_overnight_rows += 1
        ep_key = (cik, str(entry_ts.date()))
        if ep_key in seen_episodes:
            upstream_drop_counts["duplicate_same_cik_entry_session_8k"] += 1
            continue
        seen_episodes.add(ep_key)
        prior_ts = cal.previous_session(entry_ts)
        deduped_3585.append((r, active_id, active_mem, prior_ts, entry_ts))

    candidate_3545: list[tuple[Any, Any, Any, pd.Timestamp, pd.Timestamp]] = []
    dropped_3585_no_raw_unit = 0
    dropped_3585_no_vix = 0
    for item in deduped_3585:
        r, active_id, active_mem, prior_ts, entry_ts = item
        has_unit = str(active_id.security_id) in observed_stock_sids
        vx_pair = vix_by_day.get(str(prior_ts.date()), (None, None))
        has_vix = vx_pair[0] is not None and vx_pair[1] is not None
        if not has_unit:
            dropped_3585_no_raw_unit += 1
            continue
        if not has_vix:
            dropped_3585_no_vix += 1
            continue
        candidate_3545.append(item)

    # Load daughter raw SIP daily bars for any spin-off touching [prior-20d, exit+10d] of the 3,545 candidates
    daughter_ranges: dict[str, tuple[str, str]] = {}
    for _, active_id, _, prior_ts, entry_ts in candidate_3545:
        tkr_u = str(active_id.ticker).upper()
        p_idx = session_idx_map[prior_ts.date().isoformat()]
        e_idx = session_idx_map[entry_ts.date().isoformat()]
        win_lo = all_session_strs[max(0, p_idx - 20)]
        win_hi = (
            all_session_strs[e_idx + HOLDING_HORIZON_SESSIONS]
            if (e_idx + HOLDING_HORIZON_SESSIONS) < len(all_session_strs)
            else INITIAL_FIT_END.isoformat()
        )
        for a in ca_by_symbol.get(tkr_u, []):
            act_d = a.ex_date or a.effective_date
            if a.action_code == 6 and a.spinoff_new_symbol and win_lo < act_d <= win_hi:
                dsym = a.spinoff_new_symbol
                if dsym in daughter_ranges:
                    cur_lo, cur_hi = daughter_ranges[dsym]
                    daughter_ranges[dsym] = (min(cur_lo, act_d), max(cur_hi, win_hi))
                else:
                    daughter_ranges[dsym] = (act_d, win_hi)

    daughter_bars, daughter_prov = _load_spinoff_daughter_bars_from_tf_catalog(
        tf_root=resolved_tf,
        daughter_date_ranges=daughter_ranges,
    )
    if daughter_prov is not None:
        provenance.append(daughter_prov)

    # 8. Resolve exact full titles for BOTH pre-close AND overnight candidate wire headlines ([prior_close-7d, entry_open))
    candidate_wire_eids: set[str] = set()
    for r, _, _, prior_ts, entry_ts in candidate_3545:
        cik = str(r.sec_cik).zfill(10)
        p_close = cal.session_close(prior_ts)
        e_open = cal.session_open(entry_ts)
        for fe_row in fam_by_cik.get(cik, []):
            if (p_close - pd.Timedelta(days=7)) <= fe_row.published_at_utc < e_open:
                candidate_wire_eids.add(str(fe_row.source_event_id))

    archive_dirs = {
        "early": mp_data / "raw/alpaca_news_20190709_20210708_v1",
        "later": mp_data / "raw/alpaca_news_20210709_20260708_v1",
        "corrected": mp_data / "raw/swing_issuer_news_corrections",
    }
    eid_to_chunk: dict[str, tuple[str, str]] = {}
    parts_dir = mp_data / "research/swing_initial_fit_issuer_content_inventory/parts"
    if candidate_wire_eids and parts_dir.exists():
        for part_pq in sorted(parts_dir.glob("*.parquet")):
            pdf = pd.read_parquet(part_pq, columns=["event_id", "archive", "chunk_id"])
            sub = pdf[pdf["event_id"].isin(candidate_wire_eids)]
            for eid, arch, cid in zip(sub["event_id"], sub["archive"], sub["chunk_id"], strict=True):
                if pd.notna(arch) and pd.notna(cid):
                    eid_to_chunk[str(eid)] = (str(arch), str(cid))

    chunks_needed: dict[tuple[str, str], set[str]] = defaultdict(set)
    for eid, loc in eid_to_chunk.items():
        chunks_needed[loc].add(eid)

    resolved_titles: dict[str, str] = {}
    for (arch, cid), eids in sorted(chunks_needed.items()):
        base = archive_dirs.get(arch)
        if base is None:
            continue
        chunk_path = base / "events" / f"{cid}.parquet"
        if chunk_path.exists():
            cdf = pd.read_parquet(chunk_path, columns=["event_id", "title"])
            sub = cdf[cdf["event_id"].isin(eids)]
            for eid, ttl in zip(sub["event_id"], sub["title"], strict=True):
                resolved_titles[str(eid)] = str(ttl)

    # 9. Evaluate every one of the 3,545 candidate episodes across Timing, Identity, Corporate-Action, and Price checks
    episodes: list[HistoricalEpisodeRow] = []
    for r, active_id, active_mem, prior_ts, entry_ts in candidate_3545:
        cik = str(r.sec_cik).zfill(10)
        sid = str(active_id.security_id)
        tkr = str(active_id.ticker).upper()
        sector = str(active_mem.sector)
        sector_etf = SECTOR_TO_ETF.get(sector, "SPY")
        prior_d = prior_ts.date()
        entry_d = entry_ts.date()
        prior_str = prior_d.isoformat()
        entry_str = entry_d.isoformat()

        prior_close_utc = ensure_utc(cal.session_close(prior_ts).to_pydatetime())
        entry_open_utc = ensure_utc(cal.session_open(entry_ts).to_pydatetime())
        cutoff_utc = ensure_utc((cal.session_open(entry_ts) + pd.Timedelta(minutes=5)).to_pydatetime())
        w8k_acc_utc = ensure_utc(r.accepted_at_utc.to_pydatetime())

        e_idx = session_idx_map[entry_str]
        exit_str = (
            all_session_strs[e_idx + HOLDING_HORIZON_SESSIONS] if (e_idx + HOLDING_HORIZON_SESSIONS) < len(all_session_strs) else None
        )

        # --- Check A: SEC Corrected Clock & Verified Public Release vs Untimestamped Report Date ---
        cf = corr_by_acc.get(str(r.accession_number))
        if cf is not None:
            sec_acc_utc = ensure_utc(cf.accepted_at_utc.to_pydatetime())
            sec_avail_utc = ensure_utc(cf.available_at_utc.to_pydatetime())
            sec_clock_kind = str(cf.acceptance_clock)
            sec_pos = str(cf.acceptance_session_position)
            sec_rep_timing = str(cf.report_timing)
            rep_date_str = str(cf.report_date) if pd.notna(cf.report_date) else None
        else:
            sec_acc_utc = w8k_acc_utc
            sec_avail_utc = ensure_utc(r.available_at_utc.to_pydatetime())
            sec_clock_kind = "unverified_wider_8k_fallback"
            sec_pos = "after_close"
            sec_rep_timing = "unknown"
            rep_date_str = None

        # Point-in-time issuer tokens strictly from the active SEC identity span (never undated/2026 profiles)
        issuer_toks = _tokens_from_company_name(getattr(active_id, "proof_company_name", None))
        pre_close_actual_wires: list[tuple[datetime, str]] = []
        overnight_actual_wires: list[datetime] = []
        for fe_row in fam_by_cik.get(cik, []):
            pub_utc = ensure_utc(fe_row.published_at_utc.to_pydatetime())
            if (prior_close_utc - pd.Timedelta(days=7)) <= pub_utc < prior_close_utc:
                full_ttl = resolved_titles.get(str(fe_row.source_event_id), str(fe_row.matched_text or ""))
                if _is_direct_issuer_actual_release_headline(full_ttl, ticker=tkr, issuer_tokens=issuer_toks):
                    pre_close_actual_wires.append((pub_utc, full_ttl))
            elif prior_close_utc <= pub_utc < entry_open_utc:
                full_ttl_ov = resolved_titles.get(str(fe_row.source_event_id), str(fe_row.matched_text or ""))
                if _is_direct_issuer_actual_release_headline(full_ttl_ov, ticker=tkr, issuer_tokens=issuer_toks):
                    overnight_actual_wires.append(pub_utc)

        pre_close_actual_wires.sort(key=lambda x: x[0])
        overnight_actual_wires.sort()

        earlier_202 = [
            ensure_utc(k.accepted_at_utc.to_pydatetime())
            for k in corr_202_by_cik.get(cik, [])
            if str(k.accession_number) != str(r.accession_number)
            and (prior_close_utc - pd.Timedelta(days=14)) <= ensure_utc(k.accepted_at_utc.to_pydatetime()) < prior_close_utc
        ]
        earlier_202.sort()

        earliest_pre_wire_utc = pre_close_actual_wires[0][0] if pre_close_actual_wires else None
        earliest_pre_wire_ttl = pre_close_actual_wires[0][1] if pre_close_actual_wires else None
        earliest_ov_wire_utc = overnight_actual_wires[0] if overnight_actual_wires else None
        earlier_8k_utc = earlier_202[0] if earlier_202 else None

        # Determine earliest verified timestamped public release across wire, earlier 8-K, and current 8-K
        release_candidates = [sec_acc_utc]
        if earliest_pre_wire_utc is not None:
            release_candidates.append(earliest_pre_wire_utc)
        if earlier_8k_utc is not None:
            release_candidates.append(earlier_8k_utc)
        if earliest_ov_wire_utc is not None:
            release_candidates.append(earliest_ov_wire_utc)
        first_public_utc = min(release_candidates)

        sec_in_overnight = (prior_close_utc <= sec_acc_utc < entry_open_utc) and (sec_avail_utc <= cutoff_utc)
        pre_close_flag: str | None = None
        earlier_rep_flag: str | None = None
        public_preceded_close = False

        # Distinguish verified timestamped pre-close public releases from untimestamped earlier 8-K report_date rows (P2)
        if not sec_in_overnight:
            timing_status = "excluded_sec_clock_not_overnight"
        elif earliest_pre_wire_utc is not None:
            timing_status = "excluded_pre_close_public_release"
            pre_close_flag = "pre_close_public_wire_headline"
            public_preceded_close = True
        elif earlier_8k_utc is not None:
            timing_status = "excluded_pre_close_public_release"
            pre_close_flag = "earlier_pre_close_8k_item_2_02"
            public_preceded_close = True
        elif sec_rep_timing == "post_report_sessions_precede_sec" and earliest_ov_wire_utc is None:
            # Untimestamped earlier report_date without corroborating overnight release wire: public release time is unverified
            timing_status = "excluded_unverified_earlier_report_date"
            earlier_rep_flag = "post_report_sessions_precede_sec_without_overnight_wire"
            public_preceded_close = False
        elif earliest_ov_wire_utc is not None:
            timing_status = "valid_overnight_wire_and_8k"
            if sec_rep_timing == "post_report_sessions_precede_sec":
                earlier_rep_flag = "post_report_sessions_precede_sec_confirmed_by_overnight_wire"
        else:
            timing_status = "valid_overnight_8k_only"

        if public_preceded_close and not (first_public_utc < prior_close_utc):
            raise AssertionError("Verified pre-close public release must satisfy first_public_release_utc < prior_close_utc")

        # --- Check B: Identity & Point-in-Time Membership Across [first_public_utc, cutoff_utc] ---
        id_ok_at_cutoff = any(
            sp.ticker.upper() == tkr
            and sp.security_id == sid
            and ensure_utc(sp.effective_from_utc.to_pydatetime()) <= first_public_utc
            and (pd.isna(sp.effective_to_utc) or cutoff_utc < ensure_utc(sp.effective_to_utc.to_pydatetime()))
            for sp in id_by_cik.get(cik, [])
        )
        comp_id = f"{sid}:ticker:{tkr}"
        m_spans = mem_by_sec_id.get(comp_id, []) or mem_by_sec_id.get(sid, [])
        mem_ok_at_cutoff = any(
            ensure_utc(ms.effective_from_utc.to_pydatetime()) <= first_public_utc
            and (pd.isna(ms.effective_to_utc) or cutoff_utc < ensure_utc(ms.effective_to_utc.to_pydatetime()))
            for ms in m_spans
        )
        if not id_ok_at_cutoff:
            identity_status = "excluded_identity_span_boundary_mismatch"
        elif not mem_ok_at_cutoff:
            identity_status = "excluded_membership_span_boundary_mismatch"
        else:
            identity_status = "valid_pit_sp500_and_cik"

        # --- Check C & D: Separate Causal Decision-Time Inputs (<= 09:35 NY) From Post-Entry 10-Session Outcomes (P1) ---
        sym_actions = ca_by_symbol.get(tkr, [])
        sec_actions = ca_by_symbol.get(sector_etf, [])
        ov_actions = [a for a in sym_actions if prior_str < (a.ex_date or a.effective_date) <= entry_str]
        hold_end_for_ca = exit_str or INITIAL_FIT_END.isoformat()
        hd_actions = [a for a in sym_actions if entry_str < (a.ex_date or a.effective_date) <= hold_end_for_ca]

        tkr_bars = stock_bars_by_sid_tkr.get((sid, tkr), {})
        any_bars = stock_bars_by_sid_any.get(sid, {})

        def _get_bar(
            d_s: str,
            _tb: dict[str, tuple[float, float, float]] = tkr_bars,
            _ab: dict[str, tuple[str, float, float, float]] = any_bars,
        ) -> tuple[float, float, float] | None:
            if d_s in _tb:
                return _tb[d_s]
            if d_s in _ab:
                _, o_v, c_v, v_v = _ab[d_s]
                return (o_v, c_v, v_v)
            return None

        pb = _get_bar(prior_str)
        eb = _get_bar(entry_str)
        xb = _get_bar(exit_str) if exit_str is not None else None
        spy_pb = spy_series.get(prior_str)
        spy_eb = spy_series.get(entry_str)
        spy_xb = spy_series.get(exit_str) if exit_str is not None else None
        qqq_eb = bench_bars.get("QQQ", {}).get(entry_str)
        qqq_xb = bench_bars.get("QQQ", {}).get(exit_str) if exit_str is not None else None
        sec_pb = bench_bars.get(sector_etf, {}).get(prior_str)
        sec_eb = bench_bars.get(sector_etf, {}).get(entry_str)
        sec_xb = bench_bars.get(sector_etf, {}).get(exit_str) if exit_str is not None else None
        vx_close, vx3_close = vix_by_day.get(prior_str, (None, None))

        # Causal overnight valuation (prior_close -> entry_open, strictly <= entry_str)
        ov_val = evaluate_interval_return(
            start_price=pb[1] if pb is not None else None,
            end_price=eb[0] if eb is not None else None,
            start_date_exclusive=prior_str,
            end_date_inclusive=entry_str,
            actions=ov_actions,
            daughter_bars_by_sym=daughter_bars,
            use_end_open_for_spinoff=True,
        )
        spy_ov_val = evaluate_interval_return(
            start_price=spy_pb[1] if spy_pb is not None else None,
            end_price=spy_eb[0] if spy_eb is not None else None,
            start_date_exclusive=prior_str,
            end_date_inclusive=entry_str,
            actions=spy_actions,
        )
        sec_ov_val = evaluate_interval_return(
            start_price=sec_pb[1] if sec_pb is not None else None,
            end_price=sec_eb[0] if sec_eb is not None else None,
            start_date_exclusive=prior_str,
            end_date_inclusive=entry_str,
            actions=sec_actions,
        )

        # Post-entry 10-session holding valuation (entry_open -> exit_10d_close, strictly post-decision!)
        hd_val = evaluate_interval_return(
            start_price=eb[0] if eb is not None else None,
            end_price=xb[1] if xb is not None else None,
            start_date_exclusive=entry_str,
            end_date_inclusive=hold_end_for_ca,
            actions=hd_actions,
            daughter_bars_by_sym=daughter_bars,
            use_end_open_for_spinoff=False,
        )
        spy_hd_val = (
            evaluate_interval_return(
                start_price=spy_eb[0] if spy_eb is not None else None,
                end_price=spy_xb[1] if spy_xb is not None else None,
                start_date_exclusive=entry_str,
                end_date_inclusive=exit_str,
                actions=spy_actions,
            )
            if exit_str is not None
            else None
        )
        qqq_hd_val = (
            evaluate_interval_return(
                start_price=qqq_eb[0] if qqq_eb is not None else None,
                end_price=qqq_xb[1] if qqq_xb is not None else None,
                start_date_exclusive=entry_str,
                end_date_inclusive=exit_str,
                actions=qqq_actions,
            )
            if exit_str is not None
            else None
        )
        sec_hd_val = (
            evaluate_interval_return(
                start_price=sec_eb[0] if sec_eb is not None else None,
                end_price=sec_xb[1] if sec_xb is not None else None,
                start_date_exclusive=entry_str,
                end_date_inclusive=exit_str,
                actions=sec_actions,
            )
            if exit_str is not None
            else None
        )

        if ov_val.unreconciled or spy_ov_val.unreconciled or sec_ov_val.unreconciled:
            ov_ca_status = "excluded_unreconciled_overnight_corporate_action"
        elif ov_actions:
            ov_ca_status = "valid_reconciled_overnight_actions"
        else:
            ov_ca_status = "valid_no_overnight_actions"

        if hd_val.unreconciled or (spy_hd_val is not None and spy_hd_val.unreconciled):
            hd_ca_status = "excluded_unvalued_holding_corporate_action"
        elif hd_actions:
            hd_ca_status = "valid_reconciled_holding_actions"
        else:
            hd_ca_status = "valid_no_holding_actions"

        if ov_ca_status.startswith("excluded_"):
            ca_status = ov_ca_status
        elif hd_ca_status.startswith("excluded_"):
            ca_status = hd_ca_status
        elif ov_actions or hd_actions:
            ca_status = "valid_reconciled_corporate_actions"
        else:
            ca_status = "valid_no_intervening_corporate_actions"

        # Compute causal 20-session trailing liquidity, volatility, and SPY-relative pre-return ending at prior_str
        p_idx = session_idx_map[prior_str]
        trail_20_dates = all_session_strs[max(0, p_idx - 20) : p_idx + 1]
        trail_bars = [_get_bar(ds) for ds in trail_20_dates]
        trail_complete = len(trail_20_dates) == 21 and all(b is not None and b[1] > 0.0 and b[2] >= 0.0 for b in trail_bars)
        trail_start_str = trail_20_dates[0]

        log_dvol_20d: float | None = None
        rvol_20d: float | None = None
        prior_ret_20d_vs_spy: float | None = None
        if trail_complete:
            dvols = [b[1] * b[2] for b in trail_bars[1:] if b is not None]
            log_dvol_20d = float(math.log1p(float(np.median(dvols))))
            daily_rets: list[float] = []
            for idx_t in range(1, len(trail_bars)):
                prev_c = trail_bars[idx_t - 1][1]  # type: ignore[index]
                curr_c = trail_bars[idx_t][1]  # type: ignore[index]
                step_val = evaluate_interval_return(
                    start_price=prev_c,
                    end_price=curr_c,
                    start_date_exclusive=trail_20_dates[idx_t - 1],
                    end_date_inclusive=trail_20_dates[idx_t],
                    actions=sym_actions,
                    daughter_bars_by_sym=daughter_bars,
                )
                r_1d = step_val.gross_return if step_val.gross_return is not None else (curr_c / prev_c - 1.0)
                daily_rets.append(r_1d)
            rvol_20d = float(np.std(daily_rets, ddof=1))

            stock_20_val = evaluate_interval_return(
                start_price=trail_bars[0][1],  # type: ignore[index]
                end_price=pb[1] if pb is not None else None,
                start_date_exclusive=trail_start_str,
                end_date_inclusive=prior_str,
                actions=sym_actions,
                daughter_bars_by_sym=daughter_bars,
            )
            spy_t0 = spy_series.get(trail_start_str)
            spy_20_val = evaluate_interval_return(
                start_price=spy_t0[1] if spy_t0 is not None else None,
                end_price=spy_pb[1] if spy_pb is not None else None,
                start_date_exclusive=trail_start_str,
                end_date_inclusive=prior_str,
                actions=spy_actions,
            )
            if stock_20_val.gross_return is not None and spy_20_val.gross_return is not None:
                prior_ret_20d_vs_spy = float(stock_20_val.gross_return - spy_20_val.gross_return)

        # Causal decision-time price & calendar schedule status (100% known at 09:35 NY on entry_session_date!)
        if entry_d > last_matured_entry_date or exit_str is None:
            decision_price_status = "excluded_unmatured_terminal_10d_tail"
        elif pb is None or eb is None or pb[1] <= 0.0 or eb[0] <= 0.0:
            decision_price_status = "excluded_missing_prior_or_entry_bar"
        elif (
            spy_pb is None
            or spy_eb is None
            or spy_pb[1] <= 0.0
            or spy_eb[0] <= 0.0
            or sec_pb is None
            or sec_eb is None
            or sec_pb[1] <= 0.0
            or sec_eb[0] <= 0.0
        ):
            decision_price_status = "excluded_missing_decision_benchmark_bars"
        elif vx_close is None or vx3_close is None:
            decision_price_status = "excluded_missing_vix_or_vix3m"
        else:
            decision_price_status = "valid_decision_time_inputs"

        # Post-entry 10-session outcome bar status (NEVER used for portfolio selection!)
        if exit_str is None:
            outcome_price_status = "excluded_unmatured_terminal_10d_tail"
        elif xb is None or xb[1] <= 0.0:
            outcome_price_status = "excluded_missing_10d_exit_bar"
        elif (
            spy_xb is None
            or spy_xb[1] <= 0.0
            or qqq_eb is None
            or qqq_eb[0] <= 0.0
            or qqq_xb is None
            or qqq_xb[1] <= 0.0
            or sec_xb is None
            or sec_xb[1] <= 0.0
        ):
            outcome_price_status = "excluded_missing_outcome_benchmark_bars"
        else:
            outcome_price_status = "valid_matured_10d_outcomes"

        if decision_price_status != "valid_decision_time_inputs":
            price_status = decision_price_status
        elif outcome_price_status != "valid_matured_10d_outcomes":
            price_status = outcome_price_status
        else:
            price_status = "valid_complete_raw_bars_and_matured_10d"

        # Compute causal decision-time features
        signed_gap = ov_val.gross_return
        abs_gap = float(abs(signed_gap)) if signed_gap is not None else None
        spy_gap = spy_ov_val.gross_return
        sec_gap = sec_ov_val.gross_return
        spy_rel_gap = float(signed_gap - spy_gap) if signed_gap is not None and spy_gap is not None else None
        sec_rel_gap = float(signed_gap - sec_gap) if signed_gap is not None and sec_gap is not None else None

        vix_ratio: float | None = None
        gap_x_vix: float | None = None
        if vx_close is not None and vx3_close is not None and vx3_close > 0.0:
            vix_ratio = float(vx_close / vx3_close)
            if signed_gap is not None:
                gap_x_vix = float(signed_gap * vix_ratio)

        # Compute post-entry 10-session outcomes with consistent stock & ETF total returns (including SPY dividends!)
        gross_10d = hd_val.gross_return
        net_10d_20: float | None = None
        net_10d_40: float | None = None
        spy_10d = spy_hd_val.gross_return if spy_hd_val is not None else None
        qqq_10d = qqq_hd_val.gross_return if qqq_hd_val is not None else None
        sec_10d = sec_hd_val.gross_return if sec_hd_val is not None else None
        exc_20: float | None = None
        exc_40: float | None = None

        if gross_10d is not None and eb is not None and eb[0] > 0.0:
            gross_mult = 1.0 + gross_10d
            net_10d_20 = float(gross_mult / 1.0020 - 1.0)
            net_10d_40 = float(gross_mult / 1.0040 - 1.0)
            if spy_10d is not None:
                exc_20 = float(net_10d_20 - spy_10d)
                exc_40 = float(net_10d_40 - spy_10d)

        timing_ok = timing_status in ("valid_overnight_wire_and_8k", "valid_overnight_8k_only")
        id_ok = identity_status == "valid_pit_sp500_and_cik"
        ov_ca_ok = ov_ca_status in ("valid_no_overnight_actions", "valid_reconciled_overnight_actions")
        dec_px_ok = decision_price_status == "valid_decision_time_inputs"

        # Strictly causal decision-time gate (zero future outcome fields!)
        decision_eligible = bool(id_ok and timing_ok and ov_ca_ok and dec_px_ok)
        decision_excl: str | None = None
        if not decision_eligible:
            if not id_ok:
                decision_excl = identity_status
            elif not timing_ok:
                if pre_close_flag:
                    decision_excl = f"{timing_status}:{pre_close_flag}"
                elif earlier_rep_flag:
                    decision_excl = f"{timing_status}:{earlier_rep_flag}"
                else:
                    decision_excl = timing_status
            elif not ov_ca_ok:
                decision_excl = ov_ca_status
            else:
                decision_excl = decision_price_status

        hd_ca_ok = hd_ca_status in ("valid_no_holding_actions", "valid_reconciled_holding_actions")
        out_px_ok = outcome_price_status == "valid_matured_10d_outcomes"
        outcome_valued = bool(decision_eligible and hd_ca_ok and out_px_ok and exc_20 is not None and exc_40 is not None)
        survives = bool(decision_eligible and outcome_valued)

        primary_excl: str | None = None
        if not survives:
            if decision_excl is not None:
                primary_excl = decision_excl
            elif not hd_ca_ok:
                primary_excl = hd_ca_status
            else:
                primary_excl = outcome_price_status

        episodes.append(
            HistoricalEpisodeRow(
                episode_id=f"hist8k:{sid}:{entry_str}:{r.accession_number}",
                issuer_id=sid,
                sec_cik=cik,
                ticker=tkr,
                sector=sector,
                sector_etf=sector_etf,
                liquidity_bucket=str(active_mem.liquidity_bucket),
                market_cap_bucket=str(active_mem.market_cap_bucket),
                prior_session_date=prior_str,
                entry_session_date=entry_str,
                exit_session_date=exit_str,
                prior_session_close_utc=prior_close_utc.isoformat(),
                entry_session_open_utc=entry_open_utc.isoformat(),
                decision_cutoff_utc=cutoff_utc.isoformat(),
                accession_number=str(r.accession_number),
                item_codes=str(r.item_codes),
                report_date=rep_date_str,
                wider_8k_accepted_at_utc=w8k_acc_utc.isoformat(),
                sec_accepted_at_utc=sec_acc_utc.isoformat(),
                sec_available_at_utc=sec_avail_utc.isoformat(),
                sec_acceptance_clock=sec_clock_kind,
                sec_acceptance_session_position=sec_pos,
                sec_report_timing=sec_rep_timing,
                earliest_pre_close_wire_utc=earliest_pre_wire_utc.isoformat() if earliest_pre_wire_utc else None,
                earliest_pre_close_wire_headline=earliest_pre_wire_ttl,
                earliest_overnight_wire_utc=earliest_ov_wire_utc.isoformat() if earliest_ov_wire_utc else None,
                earlier_pre_close_8k_utc=earlier_8k_utc.isoformat() if earlier_8k_utc else None,
                first_public_release_utc=first_public_utc.isoformat(),
                public_release_preceded_prior_close=public_preceded_close,
                pre_close_release_flag=pre_close_flag,
                timing_status=timing_status,
                identity_status=identity_status,
                corporate_action_status=ca_status,
                overnight_corporate_actions=tuple(a.action_name for a in ov_actions),
                holding_corporate_actions=tuple(a.action_name for a in hd_actions),
                price_status=price_status,
                survives_all_checks=survives,
                primary_exclusion_reason=primary_excl,
                prior_close_raw=pb[1] if pb is not None else None,
                entry_open_raw=eb[0] if eb is not None else None,
                exit_10d_close_raw=xb[1] if xb is not None else None,
                overnight_split_ratio=ov_val.cum_split,
                overnight_cash_dividend=ov_val.cum_cash_dividend,
                holding_split_ratio=hd_val.cum_split,
                holding_cash_dividend=hd_val.cum_cash_dividend,
                signed_gap=signed_gap,
                abs_signed_gap=abs_gap,
                spy_overnight_gap=spy_gap,
                sector_overnight_gap=sec_gap,
                spy_relative_gap=spy_rel_gap,
                sector_relative_gap=sec_rel_gap,
                log_trailing_dollar_volume_20d=log_dvol_20d,
                realized_vol_20d=rvol_20d,
                prior_return_20d_vs_spy=prior_ret_20d_vs_spy,
                vix_close=vx_close,
                vix3m_close=vx3_close,
                vix_term_ratio=vix_ratio,
                signed_gap_x_vix_term_ratio=gap_x_vix,
                stock_gross_10d_return=gross_10d,
                stock_net_10d_return_20bps=net_10d_20,
                stock_net_10d_return_40bps=net_10d_40,
                spy_10d_return=spy_10d,
                qqq_10d_return=qqq_10d,
                sector_10d_return=sec_10d,
                future_excess_return_10d_vs_spy_20bps=exc_20,
                future_excess_return_10d_vs_spy_40bps=exc_40,
                unseen_issuer_holdout=_unseen_issuer_holdout(sid),
                earlier_report_date_flag=earlier_rep_flag,
                overnight_corporate_action_status=ov_ca_status,
                holding_corporate_action_status=hd_ca_status,
                decision_price_status=decision_price_status,
                outcome_price_status=outcome_price_status,
                decision_eligible=decision_eligible,
                decision_exclusion_reason=decision_excl,
                outcome_matured_and_valued=outcome_valued,
                holding_spinoff_value_per_share=hd_val.spinoff_value_per_initial_share,
            )
        )

    episodes.sort(key=lambda e: (e.entry_session_date, e.issuer_id, e.accession_number))

    # 10. Build sequential waterfall AND disjoint overlap reconciliation across all 3,545 episodes
    s0 = episodes
    s1_id = [e for e in s0 if e.identity_status == "valid_pit_sp500_and_cik"]
    s2_sec_clock = [e for e in s1_id if e.timing_status != "excluded_sec_clock_not_overnight"]
    s3_verified_pre_close = [e for e in s2_sec_clock if not e.public_release_preceded_prior_close]
    s4_earlier_rep = [e for e in s3_verified_pre_close if e.timing_status != "excluded_unverified_earlier_report_date"]
    s5_decision = [e for e in s4_earlier_rep if e.decision_eligible]
    s6_valued = [e for e in s5_decision if e.outcome_matured_and_valued]

    def _sess_n(rows: list[HistoricalEpisodeRow]) -> int:
        return len({e.entry_session_date for e in rows})

    sequential_waterfall = [
        {
            "step": "0_reported_candidate_episodes",
            "description": "Reported S&P 500 PIT overnight 8-K Item 2.02 candidates with raw SIP unit & prior VIX/VIX3M",
            "surviving_episodes": len(s0),
            "surviving_entry_sessions": _sess_n(s0),
            "dropped_episodes": 0,
        },
        {
            "step": "1_identity_and_membership_span_through_cutoff",
            "description": "Permanent SEC CIK & S&P 500 PIT membership active across [first_public_release_utc, decision_cutoff_utc]",
            "surviving_episodes": len(s1_id),
            "surviving_entry_sessions": _sess_n(s1_id),
            "dropped_episodes": len(s0) - len(s1_id),
        },
        {
            "step": "2_sec_corrected_acceptance_clock_overnight",
            "description": (
                "SEC 8-K genuinely accepted in [prior_close_utc, entry_open_utc) & available <= cutoff on per-issuer corrected clock"
            ),
            "surviving_episodes": len(s2_sec_clock),
            "surviving_entry_sessions": _sess_n(s2_sec_clock),
            "dropped_episodes": len(s1_id) - len(s2_sec_clock),
        },
        {
            "step": "3a_exclude_verified_pre_close_public_releases",
            "description": (
                "Exclude overnight 8-Ks with a verified timestamped public release before prior_session_close_utc (wire or earlier 8-K)"
            ),
            "surviving_episodes": len(s3_verified_pre_close),
            "surviving_entry_sessions": _sess_n(s3_verified_pre_close),
            "dropped_episodes": len(s2_sec_clock) - len(s3_verified_pre_close),
        },
        {
            "step": "3b_exclude_unverified_earlier_report_dates",
            "description": (
                "Exclude overnight 8-Ks whose untimestamped report_date precedes prior_session_date without an overnight release wire"
            ),
            "surviving_episodes": len(s4_earlier_rep),
            "surviving_entry_sessions": _sess_n(s4_earlier_rep),
            "dropped_episodes": len(s3_verified_pre_close) - len(s4_earlier_rep),
        },
        {
            "step": "4_causal_decision_time_eligibility",
            "description": (
                "Causal 09:35 NY gate: overnight corporate actions reconciled + decision-time bars/VIX + predeclared schedule <= 2024-05-13"
            ),
            "surviving_episodes": len(s5_decision),
            "surviving_entry_sessions": _sess_n(s5_decision),
            "dropped_episodes": len(s4_earlier_rep) - len(s5_decision),
        },
        {
            "step": "5_post_entry_10d_outcome_valuation_supervision_only",
            "description": (
                "Post-entry 10-session exit bars & holding corporate actions valued "
                "(supervision/audit only; NEVER filters portfolio selection)"
            ),
            "surviving_episodes": len(s6_valued),
            "surviving_entry_sessions": _sess_n(s6_valued),
            "dropped_episodes": len(s5_decision) - len(s6_valued),
        },
    ]

    disjoint_combos: Counter[str] = Counter()
    for e in episodes:
        fails: list[str] = []
        if e.identity_status != "valid_pit_sp500_and_cik":
            fails.append(f"Identity({e.identity_status})")
        if e.timing_status == "excluded_sec_clock_not_overnight":
            fails.append("Timing(sec_clock_intraday_pre_close)")
        elif e.public_release_preceded_prior_close:
            fails.append(f"VerifiedPreClosePublic({e.pre_close_release_flag})")
        elif e.timing_status == "excluded_unverified_earlier_report_date":
            fails.append(f"UnverifiedEarlierReportDate({e.earlier_report_date_flag})")
        if e.overnight_corporate_action_status.startswith("excluded_"):
            fails.append(f"OvernightCorpAction({e.overnight_corporate_action_status})")
        if e.decision_price_status != "valid_decision_time_inputs":
            fails.append(f"DecisionScheduleOrPrice({e.decision_price_status})")
        if e.holding_corporate_action_status.startswith("excluded_"):
            fails.append(f"PostEntryHoldingCorpAction({e.holding_corporate_action_status})")
        if e.decision_price_status == "valid_decision_time_inputs" and e.outcome_price_status != "valid_matured_10d_outcomes":
            fails.append(f"PostEntryOutcomePrice({e.outcome_price_status})")
        key = " + ".join(fails) if fails else "SURVIVES_ALL_CHECKS"
        disjoint_combos[key] += 1

    corr_pos_summary = {str(k): int(v) for k, v in corr_202_df["acceptance_session_position"].value_counts().items()}

    flagged_examples = [
        {
            "episode_id": e.episode_id,
            "ticker": e.ticker,
            "prior_session_date": e.prior_session_date,
            "entry_session_date": e.entry_session_date,
            "prior_session_close_utc": e.prior_session_close_utc,
            "first_public_release_utc": e.first_public_release_utc,
            "sec_accepted_at_utc": e.sec_accepted_at_utc,
            "pre_close_release_flag": e.pre_close_release_flag,
            "earliest_pre_close_wire_headline": e.earliest_pre_close_wire_headline,
            "report_date": e.report_date,
        }
        for e in episodes
        if e.public_release_preceded_prior_close
    ][:10]

    earlier_report_examples = [
        {
            "episode_id": e.episode_id,
            "ticker": e.ticker,
            "item_codes": e.item_codes,
            "prior_session_date": e.prior_session_date,
            "entry_session_date": e.entry_session_date,
            "report_date": e.report_date,
            "sec_accepted_at_utc": e.sec_accepted_at_utc,
            "earlier_report_date_flag": e.earlier_report_date_flag,
        }
        for e in episodes
        if e.timing_status == "excluded_unverified_earlier_report_date"
    ][:10]

    ca_excluded_examples = [
        {
            "episode_id": e.episode_id,
            "ticker": e.ticker,
            "entry_session_date": e.entry_session_date,
            "exit_session_date": e.exit_session_date,
            "corporate_action_status": e.corporate_action_status,
            "overnight_corporate_actions": list(e.overnight_corporate_actions),
            "holding_corporate_actions": list(e.holding_corporate_actions),
        }
        for e in episodes
        if e.corporate_action_status not in ("valid_no_intervening_corporate_actions", "valid_reconciled_corporate_actions")
    ]

    decision_by_session = Counter(e.entry_session_date for e in s5_decision)
    episodes_jsonl_bytes = b"\n".join(canonical_json_bytes(e.to_dict()) for e in episodes) + b"\n"
    episodes_sha256 = bytes_sha256(episodes_jsonl_bytes)

    report: dict[str, Any] = {
        "schema_version": HISTORICAL_DEV_SCHEMA_VERSION,
        "scope_notice": (
            "DEVELOPMENT DIAGNOSTIC ONLY (2019-07-09 .. 2024-05-28). "
            "Uses raw daily SIP OHLC bars with reconciled stock and ETF corporate actions; cannot establish executable after-cost returns."
        ),
        "window": {
            "initial_fit_start": INITIAL_FIT_START.isoformat(),
            "initial_fit_end": INITIAL_FIT_END.isoformat(),
            "last_matured_entry_session": last_matured_entry_date.isoformat(),
            "holding_horizon_sessions": HOLDING_HORIZON_SESSIONS,
            "total_xnys_sessions_in_fit_window": len(fit_sessions),
            "decision_sessions_before_maturation_tail": len(fit_sessions) - HOLDING_HORIZON_SESSIONS,
        },
        "upstream_funnel_to_3545": {
            "wider_8k_total_rows": total_wider_8k_rows,
            "wider_8k_item_2_02_rows_all_dates": total_item_202_rows,
            "wider_8k_item_2_02_rows_20190709_20240528": total_item_202_in_fit_dates,
            "upstream_drops_before_pit_overnight": dict(sorted(upstream_drop_counts.items())),
            "sp500_pit_overnight_8k_filing_rows": pit_overnight_rows,
            "deduplicated_sp500_pit_overnight_episodes": len(deduped_3585),
            "deduplicated_sp500_pit_entry_sessions": len({str(x[4].date()) for x in deduped_3585}),
            "dropped_missing_raw_share_daily_unit": dropped_3585_no_raw_unit,
            "dropped_missing_prior_vix_vix3m": dropped_3585_no_vix,
            "reproduced_candidate_episodes": len(episodes),
            "reproduced_candidate_entry_sessions": _sess_n(episodes),
        },
        "sequential_waterfall": sequential_waterfall,
        "independent_check_counts": {
            "timing_status": dict(sorted(Counter(e.timing_status for e in episodes).items())),
            "pre_close_release_flags": dict(sorted(Counter(e.pre_close_release_flag or "none" for e in episodes).items())),
            "earlier_report_date_flags": dict(sorted(Counter(e.earlier_report_date_flag or "none" for e in episodes).items())),
            "identity_status": dict(sorted(Counter(e.identity_status for e in episodes).items())),
            "overnight_corporate_action_status": dict(sorted(Counter(e.overnight_corporate_action_status for e in episodes).items())),
            "holding_corporate_action_status": dict(sorted(Counter(e.holding_corporate_action_status for e in episodes).items())),
            "corporate_action_status": dict(sorted(Counter(e.corporate_action_status for e in episodes).items())),
            "decision_price_status": dict(sorted(Counter(e.decision_price_status for e in episodes).items())),
            "outcome_price_status": dict(sorted(Counter(e.outcome_price_status for e in episodes).items())),
            "price_status": dict(sorted(Counter(e.price_status for e in episodes).items())),
        },
        "disjoint_failure_reconciliation": {
            "total_candidate_episodes": len(episodes),
            "combinations": dict(sorted(disjoint_combos.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "clean_survivor_summary": {
            "decision_eligible_episodes": len(s5_decision),
            "decision_eligible_entry_sessions": _sess_n(s5_decision),
            "decision_eligible_complete_20d_history_features": int(
                sum(
                    1
                    for e in s5_decision
                    if e.log_trailing_dollar_volume_20d is not None
                    and e.realized_vol_20d is not None
                    and e.prior_return_20d_vs_spy is not None
                )
            ),
            "decision_eligible_missing_any_20d_history_feature": int(
                sum(
                    1
                    for e in s5_decision
                    if e.log_trailing_dollar_volume_20d is None or e.realized_vol_20d is None or e.prior_return_20d_vs_spy is None
                )
            ),
            "missing_20d_history_imputation_policy": (
                "Retained in causal decision_eligible pool (zero warmup survivor filtering); "
                "imputed per walk-forward fold using matured train-fold feature medians plus binary missingness indicators."
            ),
            "post_entry_unvalued_among_decision_eligible": len(s5_decision) - len(s6_valued),
            "surviving_episodes": len(s6_valued),
            "surviving_entry_sessions": _sess_n(s6_valued),
            "sessions_with_ge_5_candidates": int(sum(1 for c in decision_by_session.values() if c >= 5)),
            "sessions_with_1_to_4_candidates": int(sum(1 for c in decision_by_session.values() if 1 <= c < 5)),
            "zero_candidate_decision_sessions": (len(fit_sessions) - HOLDING_HORIZON_SESSIONS) - _sess_n(s5_decision),
            "unseen_issuer_holdout_episodes": int(sum(1 for e in s5_decision if e.unseen_issuer_holdout)),
            "overnight_wire_and_8k_survivors": int(sum(1 for e in s5_decision if e.timing_status == "valid_overnight_wire_and_8k")),
            "overnight_8k_only_survivors": int(sum(1 for e in s5_decision if e.timing_status == "valid_overnight_8k_only")),
            "reconciled_corporate_action_survivors": int(
                sum(1 for e in s6_valued if e.corporate_action_status == "valid_reconciled_corporate_actions")
            ),
        },
        "sec_clock_audit_note": {
            "corrected_clock_sp500_item_2_02_total_rows": int(len(corr_202_df)),
            "corrected_clock_session_positions": corr_pos_summary,
            "explanation": (
                "wider_8k_events.parquet shifted UTC EDGAR timestamps forward by 4-5h (treating UTC strings as New York time), "
                "which moved 110 regular-session filings into the 3,545 candidate set (excluded in Step 2 above) and moved "
                "5,386 genuine pre-open BMO 8-Ks into regular hours."
            ),
        },
        "corporate_actions_summary": ca_summary,
        "flagged_pre_close_release_examples": flagged_examples,
        "unverified_earlier_report_date_examples": earlier_report_examples,
        "corporate_action_excluded_examples": ca_excluded_examples,
        "episodes_jsonl_sha256": episodes_sha256,
        "input_provenance": provenance,
    }
    report["report_sha256"] = json_sha256(report)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "historical_episodes.jsonl").write_bytes(episodes_jsonl_bytes)
        (output_dir / "cohort_reconciliation_report.json").write_bytes(json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n")
        (output_dir / "cohort_reconciliation_report.md").write_text(
            render_cohort_reconciliation_markdown(report),
            encoding="utf-8",
        )

    return {
        "report": report,
        "episodes": episodes,
        "decision_eligible_episodes": s5_decision,
        "surviving_episodes": s6_valued,
        "bench_bars": bench_bars,
        "daughter_bars": daughter_bars,
        "ca_by_symbol": ca_by_symbol,
        "stock_bars_by_sid_tkr": stock_bars_by_sid_tkr,
        "stock_bars_by_sid_any": stock_bars_by_sid_any,
        "fit_sessions": fit_sessions,
        "last_matured_entry_date": last_matured_entry_date,
    }


def render_cohort_reconciliation_markdown(report: dict[str, Any]) -> str:
    """Render human-auditable Markdown exclusion waterfall and reconciliation tables."""
    uf = report["upstream_funnel_to_3545"]
    cs = report["clean_survivor_summary"]
    lines = [
        "# Historical S&P 500 Overnight Form 8-K Item 2.02 Cohort Reconciliation (`2019-07-09 .. 2024-05-28`)",
        "",
        f"- **Schema:** `{report['schema_version']}`",
        f"- **Report SHA-256:** `{report['report_sha256']}`",
        f"- **Episodes JSONL SHA-256:** `{report['episodes_jsonl_sha256']}`",
        f"- **Scope Notice:** {report['scope_notice']}",
        "",
        "## 1. Reproduction of the `3,545` Candidate Episodes Across `696` Entry Sessions",
        "",
        "| Upstream Funnel Stage | Count | Notes |",
        "| --- | ---: | --- |",
        f"| `wider_8k_events.parquet` total rows | `{uf['wider_8k_total_rows']}` | `2018-01-02 .. 2024-05-29` wider US 8-K universe |",
        (
            f"| Item `2.02` rows (`2019-07-09 .. 2024-05-28`) | `{uf['wider_8k_item_2_02_rows_20190709_20240528']}` | "
            f"Out of `{uf['wider_8k_item_2_02_rows_all_dates']}` all-date Item 2.02 rows |"
        ),
        (
            f"| S&P 500 PIT overnight Item `2.02` filing rows | `{uf['sp500_pit_overnight_8k_filing_rows']}` | "
            "Verified CIK + S&P 500 PIT span + overnight on `wider_8k` clock + `avail <= cutoff` |"
        ),
        (
            f"| Deduplicated `(sec_cik, entry_session_date)` episodes | `{uf['deduplicated_sp500_pit_overnight_episodes']}` | "
            f"Across `{uf['deduplicated_sp500_pit_entry_sessions']}` XNYS entry sessions |"
        ),
        (
            f"| Less missing `swing_initial_fit_raw_share_daily` stock unit | `-{uf['dropped_missing_raw_share_daily_unit']}` | "
            f"(`-{uf['dropped_missing_prior_vix_vix3m']}` missing prior-session VIX/VIX3M) |"
        ),
        (
            f"| **Reproduced Candidate Cohort** | **`{uf['reproduced_candidate_episodes']}`** | "
            f"**Across `{uf['reproduced_candidate_entry_sessions']}` XNYS entry sessions** |"
        ),
        "",
        "## 2. Sequential Exclusion Waterfall (`3,545` Candidates -> Causal Decision-Eligible & Valued Cohort)",
        "",
        "| Step | Check | Surviving Episodes | Entry Sessions | Dropped at Step |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for step in report["sequential_waterfall"]:
        lines.append(
            f"| `{step['step']}` | {step['description']} | `{step['surviving_episodes']}` | "
            f"`{step['surviving_entry_sessions']}` | `{step['dropped_episodes']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Separate Breakdown: Verified Pre-Close Releases vs Untimestamped Earlier `report_date` Rows",
            "",
            "| Timing / Release Classification | Episode Count |",
            "| --- | ---: |",
        ]
    )
    for k, v in report["independent_check_counts"]["timing_status"].items():
        lines.append(f"| `timing_status = {k}` | `{v}` |")
    for k, v in report["independent_check_counts"]["pre_close_release_flags"].items():
        if k != "none":
            lines.append(f"| `  ↳ pre_close_release_flag = {k}` | `{v}` |")
    for k, v in report["independent_check_counts"]["earlier_report_date_flags"].items():
        if k != "none":
            lines.append(f"| `  ↳ earlier_report_date_flag = {k}` | `{v}` |")

    lines.extend(
        [
            "",
            "## 4. Disjoint Failure Combinations (Exact Partition of `3,545` Candidates)",
            "",
            "| Disjoint Outcome / Exclusion Combination | Episode Count | % of `3,545` |",
            "| --- | ---: | ---: |",
        ]
    )
    tot = max(1, report["disjoint_failure_reconciliation"]["total_candidate_episodes"])
    for combo, cnt in report["disjoint_failure_reconciliation"]["combinations"].items():
        lines.append(f"| `{combo}` | `{cnt}` | `{100.0 * cnt / tot:.2f}%` |")

    lines.extend(
        [
            "",
            "## 5. Causal Decision-Eligible Cohort Breadth (`Arm A` & `Arm C` Common Selection Cohort)",
            "",
            (
                f"- **Causal Decision-Eligible Episodes (`09:35 NY`):** `{cs['decision_eligible_episodes']}` across "
                f"`{cs['decision_eligible_entry_sessions']}` active entry sessions "
                f"(`{cs['post_entry_unvalued_among_decision_eligible']}` post-entry unvalued)"
            ),
            (
                f"- **20-Session Trailing Feature Warmup & Imputation Disclosure:** "
                f"`{cs['decision_eligible_missing_any_20d_history_feature']}` of `{cs['decision_eligible_episodes']}` "
                f"decision-eligible episodes (`{cs['decision_eligible_complete_20d_history_features']}` complete) are missing "
                "at least one 20-session trailing feature (`log_trailing_dollar_volume_20d`, `realized_vol_20d`, "
                "`prior_return_20d_vs_spy`, e.g., initial July–August 2019 archive start or newly listed constituents). "
                f"Policy: {cs['missing_20d_history_imputation_policy']}"
            ),
            (
                f"- **Fully Valued 10-Session Outcome Episodes:** `{cs['surviving_episodes']}` across "
                f"`{cs['surviving_entry_sessions']}` active entry sessions"
            ),
            (
                f"- **Sessions with `>= 5` Decision-Eligible Stocks:** `{cs['sessions_with_ge_5_candidates']}` sessions "
                f"(`{cs['sessions_with_1_to_4_candidates']}` sessions with `1..4` candidates; "
                f"`{cs['zero_candidate_decision_sessions']}` zero-candidate decision sessions)"
            ),
            (
                f"- **Coincident Overnight Wire + 8-K:** `{cs['overnight_wire_and_8k_survivors']}`; "
                f"**Overnight 8-K Only:** `{cs['overnight_8k_only_survivors']}`"
            ),
            (
                "- **Survivors with Reconciled Cash-Dividend / Split / Spin-Off / Reorg Adjustments:** "
                f"`{cs['reconciled_corporate_action_survivors']}`"
            ),
            f"- **Secondary 20% Unseen-Issuer Holdout Episodes:** `{cs['unseen_issuer_holdout_episodes']}`",
            "",
        ]
    )
    return "\n".join(lines)
