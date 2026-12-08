"""Rename-safe daily mark resolution keyed by dated SEC ``security_id`` / CIK spans.

Fixes the literal-ticker mark lookup defect in Catalyst Lab replays where a ticker rename inside a
holding window (such as ViacomCBS ``VIAC`` -> Paramount Global ``PARA`` for ``cik:0000813828`` over
``2022-02-16 .. 2022-03-03``) produced ``NaN`` returns because ``VIAC`` stopped trading after
``2022-02-16``.

Design invariants:
1. Dated identity resolution: every session date resolves its active ticker from
   ``sec_identity_relations.parquet`` (or an explicit identity-span DataFrame) over half-open UTC
   intervals ``[effective_from_utc, effective_to_utc)`` evaluated at ``16:00 America/New_York``.
2. Fail-closed identity handling: zero active spans (``missing_identity_span``) or multiple
   simultaneously active tickers for one identifier on a date (``ambiguous_identity_span``, e.g.,
   querying a bare dual-class CIK without share-class qualification) fail closed with explicit
   unresolved status and ``None`` marks/returns.
3. Single consistent adjustment basis across renames: provider split- and dividend-adjusted bar units
   (Alpaca ``adjustment="all"``) for old vs. new tickers can carry different terminal dividend
   reference dates (for example, ``VIAC`` adjusted only through ``2022-02-16`` closes at ``29.58``
   while ``PARA`` adjusted through ``2024-05-28`` closes at ``27.07`` on the same session with
   identical volume ``89,683,238``). Dividing unbridged cross-unit adjusted closes would misstate the
   holding return by the entire post-rename dividend factor. When a rename spans adjusted units, this
   module verifies same-session volume agreement on an overlap link date and rebases onto the exit
   ticker's single consistent adjustment basis—or fails closed with an explicit unresolved status if
   no verified bridge exists (e.g., spin-off/when-issued volume divergence such as ``ARNC``/``HWM``
   or disjoint adjusted units with zero overlap).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Final, Literal
from zoneinfo import ZoneInfo

import pandas as pd

MARKET_TIMEZONE: Final[ZoneInfo] = ZoneInfo("America/New_York")
DEFAULT_SEC_IDENTITY_PATH: Final[Path] = Path(
    "data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
)
DEFAULT_ADJUSTED_BARS_ROOT: Final[Path] = Path("data/raw/swing_initial_fit_adjusted_canonical")

IdentityResolutionStatus = Literal[
    "resolved",
    "missing_identity_span",
    "ambiguous_identity_span",
    "invalid_security_id",
]

MarkResolutionStatus = Literal[
    "resolved",
    "invalid_date_order",
    "missing_entry_identity_span",
    "ambiguous_entry_identity_span",
    "missing_exit_identity_span",
    "ambiguous_exit_identity_span",
    "missing_identity_span",
    "ambiguous_identity_span",
    "invalid_security_id",
    "missing_entry_bar",
    "missing_exit_bar",
    "missing_bar",
    "invalid_entry_price",
    "invalid_exit_price",
    "invalid_price",
    "conflicting_bars",
    "unbridgeable_adjustment_basis",
    "unverified_overlap_volume_mismatch",
]

PriceBasis = Literal[
    "same_ticker_series",
    "cross_ticker_raw_unadjusted",
    "rebased_via_continuous_exit_adjusted_series",
    "rebased_via_overlap_link_date",
    "cross_ticker_unbridged",
    "unresolved",
]

_ADJUSTED_MODES: Final[frozenset[str]] = frozenset({"all", "split", "dividend"})
_RAW_MODES: Final[frozenset[str]] = frozenset({"raw", "none", "unadjusted"})


@dataclass(frozen=True, slots=True)
class DatedTickerResolution:
    """Point-in-time ticker resolution for one security identifier on one trading session date."""

    status: IdentityResolutionStatus
    security_id_query: str
    session_date: date
    ticker: str | None
    matched_security_id: str | None
    sec_cik: str | None
    candidate_tickers: tuple[str, ...]
    detail: str


@dataclass(frozen=True, slots=True)
class HoldingMarkResolution:
    """Resolved entry and exit daily close marks and gross return across a holding window."""

    status: MarkResolutionStatus
    security_id_query: str
    entry_date: date
    exit_date: date
    entry_ticker: str | None
    exit_ticker: str | None
    renamed_during_holding: bool
    entry_close: float | None
    exit_close: float | None
    entry_close_observed: float | None
    adjustment_bridge_factor: float | None
    bridge_link_date: date | None
    gross_return: float | None
    price_basis: PriceBasis
    detail: str


@dataclass(frozen=True, slots=True)
class HoldingSeriesResolution:
    """Resolved daily close mark path across all sessions in a holding window."""

    status: MarkResolutionStatus
    security_id_query: str
    dates: tuple[date, ...]
    tickers: tuple[str, ...]
    closes: tuple[float, ...]
    gross_return: float | None
    price_basis: PriceBasis
    adjustment_bridge_factor: float | None
    bridge_link_date: date | None
    detail: str


@dataclass(frozen=True, slots=True)
class _BarPoint:
    """Normalized daily close mark with optional volume and adjustment metadata."""

    close: float
    volume: float | None
    adjustment: str | None


def _coerce_session_date(value: date | datetime | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = value.strip()
    if len(text) >= 10:
        return date.fromisoformat(text[:10])
    raise ValueError(f"Invalid session_date: {value!r}")


def _session_close_utc(session_date: date) -> pd.Timestamp:
    """Return ``16:00 America/New_York`` on ``session_date`` converted to timezone-aware UTC."""
    ny_close = datetime.combine(session_date, time(16, 0), tzinfo=MARKET_TIMEZONE)
    return pd.Timestamp(ny_close.astimezone(UTC))


def _parse_query_identifier(security_id: str) -> tuple[str | None, str | None]:
    """Parse ``security_id`` into ``(exact_security_id, canonical_bare_cik)``.

    - Bare CIK (``"0000813828"`` or ``"cik:0000813828"``) returns ``(None, "0000813828")`` so
      lookup matches all spans belonging to that SEC CIK and detects dual-class ambiguity.
    - Qualified share-class ID (``"cik:0001652044:ticker:GOOG"``) or historical ID
      (``"sp500-historical:..."``) returns ``(exact_security_id, None)`` so lookup remains pinned
      strictly to that security class.
    """
    raw = security_id.strip()
    if not raw:
        return (None, None)
    if raw.isdigit():
        if len(raw) > 10 or int(raw) <= 0:
            return (None, None)
        return (None, raw.zfill(10))
    lower = raw.lower()
    if lower.startswith("cik:"):
        rest = raw[4:]
        if ":" not in rest:
            digits = rest.strip()
            if digits.isdigit() and len(digits) <= 10 and int(digits) > 0:
                return (None, digits.zfill(10))
            return (None, None)
        return (raw, None)
    return (raw, None)


def load_identity_spans(path: Path = DEFAULT_SEC_IDENTITY_PATH) -> pd.DataFrame:
    """Load canonical ``sec_identity_relations.parquet`` read-only."""
    if not path.exists():
        raise FileNotFoundError(f"SEC identity relations file not found: {path}")
    return pd.read_parquet(path)


def resolve_dated_ticker(
    security_id: str,
    session_date: date | datetime | str,
    identity_spans: pd.DataFrame,
    *,
    as_of_utc: datetime | pd.Timestamp | None = None,
) -> DatedTickerResolution:
    """Resolve the unique active ticker for ``security_id`` on ``session_date``.

    Fails closed with ``missing_identity_span`` when no span covers ``session_date``, or
    ``ambiguous_identity_span`` when two or more distinct tickers are simultaneously active.
    When ``as_of_utc`` is provided, spans with ``available_at_utc > as_of_utc`` are excluded.
    """
    resolved_date = _coerce_session_date(session_date)
    exact_sid, bare_cik = _parse_query_identifier(security_id)
    if exact_sid is None and bare_cik is None:
        return DatedTickerResolution(
            status="invalid_security_id",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=None,
            candidate_tickers=(),
            detail=f"Unparseable security_id: {security_id!r}",
        )

    if identity_spans.empty:
        return DatedTickerResolution(
            status="missing_identity_span",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=bare_cik,
            candidate_tickers=(),
            detail="Identity span table is empty",
        )

    df = identity_spans
    if exact_sid is not None:
        if "security_id" not in df.columns:
            return DatedTickerResolution(
                status="missing_identity_span",
                security_id_query=security_id,
                session_date=resolved_date,
                ticker=None,
                matched_security_id=None,
                sec_cik=None,
                candidate_tickers=(),
                detail="Identity span table lacks 'security_id' column",
            )
        subset = df[df["security_id"].astype(str) == exact_sid]
    else:
        assert bare_cik is not None
        mask = pd.Series(False, index=df.index)
        if "sec_cik" in df.columns:
            norm_ciks = df["sec_cik"].astype(str).str.strip().str.zfill(10)
            mask = mask | (norm_ciks == bare_cik)
        if "security_id" in df.columns:
            sid_str = df["security_id"].astype(str).str.strip()
            mask = mask | (sid_str == f"cik:{bare_cik}") | sid_str.str.startswith(f"cik:{bare_cik}:")
        subset = df[mask]

    if subset.empty:
        return DatedTickerResolution(
            status="missing_identity_span",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=bare_cik,
            candidate_tickers=(),
            detail=f"No identity spans found for {security_id!r}",
        )

    mark_ts = _session_close_utc(resolved_date)
    from_utc = pd.to_datetime(subset["effective_from_utc"], utc=True)
    to_utc = pd.to_datetime(subset["effective_to_utc"], utc=True)
    active_mask = (from_utc <= mark_ts) & (to_utc.isna() | (mark_ts < to_utc))

    if as_of_utc is not None and "available_at_utc" in subset.columns:
        cutoff_ts = pd.Timestamp(as_of_utc)
        if cutoff_ts.tzinfo is None:
            cutoff_ts = cutoff_ts.tz_localize("UTC")
        else:
            cutoff_ts = cutoff_ts.tz_convert("UTC")
        avail_utc = pd.to_datetime(subset["available_at_utc"], utc=True)
        active_mask = active_mask & (avail_utc.isna() | (avail_utc <= cutoff_ts))

    active = subset[active_mask]
    if active.empty:
        return DatedTickerResolution(
            status="missing_identity_span",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=bare_cik,
            candidate_tickers=(),
            detail=f"No active identity span covers {security_id!r} on {resolved_date.isoformat()}",
        )

    tickers = tuple(sorted({str(t).strip().upper() for t in active["ticker"].dropna() if str(t).strip()}))
    if not tickers:
        return DatedTickerResolution(
            status="missing_identity_span",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=bare_cik,
            candidate_tickers=(),
            detail=f"Active identity span for {security_id!r} on {resolved_date.isoformat()} has blank ticker",
        )
    if len(tickers) > 1:
        return DatedTickerResolution(
            status="ambiguous_identity_span",
            security_id_query=security_id,
            session_date=resolved_date,
            ticker=None,
            matched_security_id=None,
            sec_cik=bare_cik,
            candidate_tickers=tickers,
            detail=(
                f"Ambiguous identity span for {security_id!r} on {resolved_date.isoformat()}: "
                f"multiple active tickers {tickers}"
            ),
        )

    first_row = active.iloc[0]
    matched_sid = str(first_row["security_id"]) if "security_id" in active.columns and pd.notna(first_row["security_id"]) else None
    matched_cik: str | None = bare_cik
    if "sec_cik" in active.columns and pd.notna(first_row["sec_cik"]):
        raw_cik = str(first_row["sec_cik"]).strip()
        if raw_cik.isdigit() and len(raw_cik) <= 10:
            matched_cik = raw_cik.zfill(10)

    return DatedTickerResolution(
        status="resolved",
        security_id_query=security_id,
        session_date=resolved_date,
        ticker=tickers[0],
        matched_security_id=matched_sid,
        sec_cik=matched_cik,
        candidate_tickers=tickers,
        detail=f"Resolved {security_id!r} on {resolved_date.isoformat()} -> {tickers[0]}",
    )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_canonical_bars_for_tickers(
    bars_root: Path,
    *,
    tickers: Sequence[str],
    security_ids: Sequence[str] = (),
    verify_hashes: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load daily bar frames for the requested tickers from a canonical archive ``_manifest.json``.

    When ``security_ids`` is non-empty, restricts loaded units strictly to those ``security_id``
    values so a reused ticker from a different issuer can never contaminate the bar table.
    """
    manifest_path = bars_root / "_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Canonical bars manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_bytes())
    target_tickers = {t.strip().upper() for t in tickers if t.strip()}
    target_sids = {s.strip() for s in security_ids if s.strip()}

    pieces: dict[str, list[pd.DataFrame]] = {}
    for row in manifest.get("unit_artifacts", []):
        if row.get("status") != "observed":
            continue
        tkr = str(row.get("ticker", "")).strip().upper()
        if tkr not in target_tickers:
            continue
        unit_sid = str(row.get("security_id", "")).strip()
        if target_sids and unit_sid not in target_sids:
            continue
        bars_rel = row.get("bars_path")
        if not bars_rel:
            continue
        bars_path = bars_root / Path(str(bars_rel).replace("\\", "/"))
        if not bars_path.exists():
            continue
        if verify_hashes:
            expected_sha = row.get("bars_sha256")
            if expected_sha and _file_sha256(bars_path) != expected_sha:
                raise ValueError(f"SHA-256 mismatch for canonical bar artifact {bars_path}")
        frame = pd.read_parquet(bars_path)
        pieces.setdefault(tkr, []).append(frame)

    result: dict[str, pd.DataFrame] = {}
    for tkr, frames in pieces.items():
        result[tkr] = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    return result


def _index_ticker_bars(
    frame: pd.DataFrame,
    *,
    ticker: str,
) -> tuple[dict[date, _BarPoint] | None, str | None, str]:
    """Index a single ticker's daily bars by ``date``; reject conflicting duplicate closes."""
    if frame.empty:
        return ({}, None, "empty_bar_frame")

    sub = frame
    if "ticker" in sub.columns:
        sub = sub[sub["ticker"].astype(str).str.strip().str.upper() == ticker]
    if sub.empty:
        return ({}, None, f"no_rows_for_ticker_{ticker}")

    points: dict[date, _BarPoint] = {}
    adjustments: set[str] = set()
    has_vol = "volume" in sub.columns
    has_adj = "adjustment" in sub.columns

    for rec in sub.to_dict(orient="records"):
        raw_d = rec.get("session_date")
        if raw_d is None or pd.isna(raw_d):
            continue
        d = _coerce_session_date(raw_d)
        raw_close = rec.get("close")
        if raw_close is None or pd.isna(raw_close):
            continue
        close_val = float(raw_close)
        vol_val: float | None = None
        if has_vol:
            raw_v = rec.get("volume")
            if raw_v is not None and not pd.isna(raw_v):
                v_f = float(raw_v)
                if math.isfinite(v_f):
                    vol_val = v_f
        adj_val: str | None = None
        if has_adj:
            raw_a = rec.get("adjustment")
            if raw_a is not None and not pd.isna(raw_a):
                adj_str = str(raw_a).strip().lower()
                if adj_str:
                    adj_val = adj_str
                    adjustments.add(adj_str)

        existing = points.get(d)
        if existing is not None:
            if not math.isclose(existing.close, close_val, rel_tol=1e-9, abs_tol=1e-9):
                return (
                    None,
                    None,
                    f"Conflicting close prices for {ticker} on {d.isoformat()}: {existing.close} vs {close_val}",
                )
            continue
        points[d] = _BarPoint(close=close_val, volume=vol_val, adjustment=adj_val)

    if len(adjustments) > 1:
        return (None, None, f"Mixed adjustment modes for {ticker}: {sorted(adjustments)}")
    resolved_adj = next(iter(adjustments)) if adjustments else None
    return (points, resolved_adj, "ok")


def _extract_bars_map(
    *,
    tickers: Sequence[str],
    security_ids: Sequence[str],
    bars_root: Path | None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None,
    bars_df: pd.DataFrame | None,
    verify_hashes: bool,
) -> dict[str, pd.DataFrame]:
    """Assemble ticker -> bar DataFrame from in-memory inputs or canonical archive."""
    if bars_by_ticker is not None:
        return {k.strip().upper(): v for k, v in bars_by_ticker.items()}
    if bars_df is not None:
        out: dict[str, pd.DataFrame] = {}
        if "ticker" not in bars_df.columns:
            raise ValueError("bars_df must contain a 'ticker' column")
        tkr_col = bars_df["ticker"].astype(str).str.strip().str.upper()
        for tkr in {t.strip().upper() for t in tickers if t.strip()}:
            sub = bars_df[tkr_col == tkr]
            if not sub.empty:
                out[tkr] = sub
        return out
    resolved_root = bars_root if bars_root is not None else DEFAULT_ADJUSTED_BARS_ROOT
    return load_canonical_bars_for_tickers(
        resolved_root,
        tickers=tickers,
        security_ids=security_ids,
        verify_hashes=verify_hashes,
    )


def _compute_cross_ticker_bridge(
    *,
    entry_ticker: str,
    exit_ticker: str,
    entry_date: date,
    exit_date: date,
    entry_points: Mapping[date, _BarPoint],
    exit_points: Mapping[date, _BarPoint],
    entry_adj: str | None,
    exit_adj: str | None,
    require_consistent_adjustment_basis: bool,
    volume_match_tolerance: float,
) -> tuple[MarkResolutionStatus, PriceBasis, float | None, date | None, str]:
    """Determine the adjustment bridge factor ``exit_basis / entry_basis`` across a ticker rename."""
    # Unadjusted raw prices already share a single unadjusted dollar basis across a 1:1 ticker rename.
    if entry_adj in _RAW_MODES and exit_adj in _RAW_MODES:
        return (
            "resolved",
            "cross_ticker_raw_unadjusted",
            1.0,
            None,
            f"Raw unadjusted marks bridged directly across {entry_ticker} -> {exit_ticker}",
        )

    # Check overlapping sessions <= exit_date (preferring entry_date if present, else latest overlap).
    common_dates = sorted(
        d
        for d in (set(entry_points) & set(exit_points))
        if d <= exit_date
        and math.isfinite(entry_points[d].close)
        and entry_points[d].close > 0.0
        and math.isfinite(exit_points[d].close)
        and exit_points[d].close > 0.0
    )

    if common_dates:
        link_date = entry_date if entry_date in common_dates else common_dates[-1]
        ep = entry_points[link_date]
        xp = exit_points[link_date]

        if ep.volume is not None and xp.volume is not None and max(ep.volume, xp.volume) > 0.0:
            rel_diff = abs(ep.volume - xp.volume) / max(ep.volume, xp.volume)
            if rel_diff > volume_match_tolerance:
                return (
                    "unverified_overlap_volume_mismatch",
                    "unresolved",
                    None,
                    link_date,
                    (
                        f"Overlap volume mismatch on {link_date.isoformat()} between {entry_ticker} "
                        f"(vol={ep.volume:.0f}) and {exit_ticker} (vol={xp.volume:.0f}); refusing "
                        f"unverified adjusted-bar bridge (likely spin-off or when-issued overlap)"
                    ),
                )

        bridge = xp.close / ep.close
        basis: PriceBasis = (
            "rebased_via_continuous_exit_adjusted_series"
            if link_date == entry_date
            else "rebased_via_overlap_link_date"
        )
        return (
            "resolved",
            basis,
            bridge,
            link_date,
            (
                f"Bridged {entry_ticker} -> {exit_ticker} via verified overlap on {link_date.isoformat()} "
                f"(factor={bridge:.6f})"
            ),
        )

    # Zero overlapping dates between entry_ticker and exit_ticker bar series.
    is_adjusted = (entry_adj in _ADJUSTED_MODES) or (exit_adj in _ADJUSTED_MODES)
    if is_adjusted and require_consistent_adjustment_basis:
        return (
            "unbridgeable_adjustment_basis",
            "unresolved",
            None,
            None,
            (
                f"Cannot verify consistent dividend/split adjustment basis across disjoint adjusted "
                f"bar series for {entry_ticker} -> {exit_ticker} (no overlap date <= {exit_date.isoformat()})"
            ),
        )

    return (
        "resolved",
        "cross_ticker_unbridged",
        1.0,
        None,
        f"Unbridged cross-ticker marks across {entry_ticker} -> {exit_ticker}",
    )


def resolve_entry_exit_marks(
    security_id: str,
    entry_date: date | datetime | str,
    exit_date: date | datetime | str,
    *,
    identity_spans: pd.DataFrame | None = None,
    identity_path: Path = DEFAULT_SEC_IDENTITY_PATH,
    bars_root: Path | None = None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bars_df: pd.DataFrame | None = None,
    verify_hashes: bool = True,
    require_consistent_adjustment_basis: bool = True,
    volume_match_tolerance: float = 0.01,
) -> HoldingMarkResolution:
    """Resolve entry and exit daily close marks and gross return for ``security_id`` across renames.

    Resolves the active ticker independently on ``entry_date`` and ``exit_date`` via dated
    ``sec_identity_relations`` spans, fetches the corresponding daily close marks, reconciles
    cross-rename adjustment basis when needed, and fails closed with an explicit status on any
    missing span, ambiguous span, missing/invalid bar, or unverified adjustment bridge.
    """
    d_entry = _coerce_session_date(entry_date)
    d_exit = _coerce_session_date(exit_date)
    if d_entry > d_exit:
        return HoldingMarkResolution(
            status="invalid_date_order",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=None,
            exit_ticker=None,
            renamed_during_holding=False,
            entry_close=None,
            exit_close=None,
            entry_close_observed=None,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=f"entry_date {d_entry.isoformat()} is after exit_date {d_exit.isoformat()}",
        )

    spans = identity_spans if identity_spans is not None else load_identity_spans(identity_path)
    entry_res = resolve_dated_ticker(security_id, d_entry, spans)
    if entry_res.status != "resolved" or entry_res.ticker is None:
        fail_status: MarkResolutionStatus = (
            "invalid_security_id"
            if entry_res.status == "invalid_security_id"
            else (
                "ambiguous_entry_identity_span"
                if entry_res.status == "ambiguous_identity_span"
                else "missing_entry_identity_span"
            )
        )
        return HoldingMarkResolution(
            status=fail_status,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=None,
            exit_ticker=None,
            renamed_during_holding=False,
            entry_close=None,
            exit_close=None,
            entry_close_observed=None,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=entry_res.detail,
        )

    exit_res = resolve_dated_ticker(security_id, d_exit, spans)
    if exit_res.status != "resolved" or exit_res.ticker is None:
        fail_status_exit: MarkResolutionStatus = (
            "ambiguous_exit_identity_span"
            if exit_res.status == "ambiguous_identity_span"
            else "missing_exit_identity_span"
        )
        return HoldingMarkResolution(
            status=fail_status_exit,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_res.ticker,
            exit_ticker=None,
            renamed_during_holding=False,
            entry_close=None,
            exit_close=None,
            entry_close_observed=None,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=exit_res.detail,
        )

    entry_tkr = entry_res.ticker
    exit_tkr = exit_res.ticker
    renamed = entry_tkr != exit_tkr
    matched_sids = tuple(
        s for s in (entry_res.matched_security_id, exit_res.matched_security_id) if s is not None
    )

    bars_map = _extract_bars_map(
        tickers=(entry_tkr, exit_tkr),
        security_ids=matched_sids,
        bars_root=bars_root,
        bars_by_ticker=bars_by_ticker,
        bars_df=bars_df,
        verify_hashes=verify_hashes,
    )

    entry_frame = bars_map.get(entry_tkr, pd.DataFrame())
    entry_points, entry_adj, entry_msg = _index_ticker_bars(entry_frame, ticker=entry_tkr)
    if entry_points is None:
        return HoldingMarkResolution(
            status="conflicting_bars",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close=None,
            exit_close=None,
            entry_close_observed=None,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=entry_msg,
        )

    exit_points: dict[date, _BarPoint]
    if exit_tkr == entry_tkr:
        exit_points, exit_adj = entry_points, entry_adj
    else:
        exit_frame = bars_map.get(exit_tkr, pd.DataFrame())
        raw_exit_points, exit_adj, exit_msg = _index_ticker_bars(exit_frame, ticker=exit_tkr)
        if raw_exit_points is None:
            return HoldingMarkResolution(
                status="conflicting_bars",
                security_id_query=security_id,
                entry_date=d_entry,
                exit_date=d_exit,
                entry_ticker=entry_tkr,
                exit_ticker=exit_tkr,
                renamed_during_holding=renamed,
                entry_close=None,
                exit_close=None,
                entry_close_observed=None,
                adjustment_bridge_factor=None,
                bridge_link_date=None,
                gross_return=None,
                price_basis="unresolved",
                detail=exit_msg,
            )
        exit_points = raw_exit_points

    entry_pt = entry_points.get(d_entry)
    if entry_pt is None:
        return HoldingMarkResolution(
            status="missing_entry_bar",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close=None,
            exit_close=None,
            entry_close_observed=None,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=f"Missing entry close bar for {entry_tkr} on {d_entry.isoformat()}",
        )
    if not math.isfinite(entry_pt.close) or entry_pt.close <= 0.0:
        return HoldingMarkResolution(
            status="invalid_entry_price",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close=None,
            exit_close=None,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=f"Non-positive or non-finite entry close for {entry_tkr} on {d_entry.isoformat()}: {entry_pt.close}",
        )

    exit_pt = exit_points.get(d_exit)
    if exit_pt is None:
        return HoldingMarkResolution(
            status="missing_exit_bar",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close=None,
            exit_close=None,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=f"Missing exit close bar for {exit_tkr} on {d_exit.isoformat()}",
        )
    if not math.isfinite(exit_pt.close) or exit_pt.close <= 0.0:
        return HoldingMarkResolution(
            status="invalid_exit_price",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=renamed,
            entry_close=None,
            exit_close=None,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            gross_return=None,
            price_basis="unresolved",
            detail=f"Non-positive or non-finite exit close for {exit_tkr} on {d_exit.isoformat()}: {exit_pt.close}",
        )

    if not renamed:
        gross_ret = exit_pt.close / entry_pt.close - 1.0
        return HoldingMarkResolution(
            status="resolved",
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=False,
            entry_close=entry_pt.close,
            exit_close=exit_pt.close,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=1.0,
            bridge_link_date=None,
            gross_return=gross_ret,
            price_basis="same_ticker_series",
            detail=f"Resolved single-ticker holding {entry_tkr} ({d_entry.isoformat()}..{d_exit.isoformat()})",
        )

    bridge_status, price_basis, bridge_factor, link_date, bridge_detail = _compute_cross_ticker_bridge(
        entry_ticker=entry_tkr,
        exit_ticker=exit_tkr,
        entry_date=d_entry,
        exit_date=d_exit,
        entry_points=entry_points,
        exit_points=exit_points,
        entry_adj=entry_adj,
        exit_adj=exit_adj,
        require_consistent_adjustment_basis=require_consistent_adjustment_basis,
        volume_match_tolerance=volume_match_tolerance,
    )
    if bridge_status != "resolved" or bridge_factor is None:
        return HoldingMarkResolution(
            status=bridge_status,
            security_id_query=security_id,
            entry_date=d_entry,
            exit_date=d_exit,
            entry_ticker=entry_tkr,
            exit_ticker=exit_tkr,
            renamed_during_holding=True,
            entry_close=None,
            exit_close=exit_pt.close,
            entry_close_observed=entry_pt.close,
            adjustment_bridge_factor=None,
            bridge_link_date=link_date,
            gross_return=None,
            price_basis="unresolved",
            detail=bridge_detail,
        )

    rebased_entry = (
        exit_points[d_entry].close
        if price_basis == "rebased_via_continuous_exit_adjusted_series"
        else entry_pt.close * bridge_factor
    )
    gross_ret = exit_pt.close / rebased_entry - 1.0
    return HoldingMarkResolution(
        status="resolved",
        security_id_query=security_id,
        entry_date=d_entry,
        exit_date=d_exit,
        entry_ticker=entry_tkr,
        exit_ticker=exit_tkr,
        renamed_during_holding=True,
        entry_close=rebased_entry,
        exit_close=exit_pt.close,
        entry_close_observed=entry_pt.close,
        adjustment_bridge_factor=bridge_factor,
        bridge_link_date=link_date,
        gross_return=gross_ret,
        price_basis=price_basis,
        detail=bridge_detail,
    )


def resolve_holding_mark_series(
    security_id: str,
    session_dates: Sequence[date | datetime | str],
    *,
    identity_spans: pd.DataFrame | None = None,
    identity_path: Path = DEFAULT_SEC_IDENTITY_PATH,
    bars_root: Path | None = None,
    bars_by_ticker: Mapping[str, pd.DataFrame] | None = None,
    bars_df: pd.DataFrame | None = None,
    verify_hashes: bool = True,
    require_consistent_adjustment_basis: bool = True,
    volume_match_tolerance: float = 0.01,
) -> HoldingSeriesResolution:
    """Resolve a daily close series over ``session_dates`` on one consistent adjustment basis.

    Supports multi-day daily-NAV holding replays across ticker renames (such as ``VIAC -> PARA``).
    Fails closed if any session has a missing/ambiguous identity span, missing/invalid bar, or
    unbridgeable adjustment basis across a rename.
    """
    dates = tuple(_coerce_session_date(d) for d in session_dates)
    if not dates:
        return HoldingSeriesResolution(
            status="invalid_date_order",
            security_id_query=security_id,
            dates=(),
            tickers=(),
            closes=(),
            gross_return=None,
            price_basis="unresolved",
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            detail="session_dates must be non-empty",
        )
    if any(dates[i] > dates[i + 1] for i in range(len(dates) - 1)):
        return HoldingSeriesResolution(
            status="invalid_date_order",
            security_id_query=security_id,
            dates=dates,
            tickers=(),
            closes=(),
            gross_return=None,
            price_basis="unresolved",
            adjustment_bridge_factor=None,
            bridge_link_date=None,
            detail="session_dates must be sorted ascending",
        )

    spans = identity_spans if identity_spans is not None else load_identity_spans(identity_path)
    resolutions = [resolve_dated_ticker(security_id, d, spans) for d in dates]
    for res in resolutions:
        if res.status != "resolved" or res.ticker is None:
            fail_st: MarkResolutionStatus = (
                "invalid_security_id"
                if res.status == "invalid_security_id"
                else (
                    "ambiguous_identity_span"
                    if res.status == "ambiguous_identity_span"
                    else "missing_identity_span"
                )
            )
            return HoldingSeriesResolution(
                status=fail_st,
                security_id_query=security_id,
                dates=dates,
                tickers=(),
                closes=(),
                gross_return=None,
                price_basis="unresolved",
                adjustment_bridge_factor=None,
                bridge_link_date=None,
                detail=res.detail,
            )

    tickers = tuple(res.ticker for res in resolutions if res.ticker is not None)
    unique_tickers = tuple(dict.fromkeys(tickers))
    matched_sids = tuple(
        dict.fromkeys(res.matched_security_id for res in resolutions if res.matched_security_id is not None)
    )
    bars_map = _extract_bars_map(
        tickers=unique_tickers,
        security_ids=matched_sids,
        bars_root=bars_root,
        bars_by_ticker=bars_by_ticker,
        bars_df=bars_df,
        verify_hashes=verify_hashes,
    )

    indexed: dict[str, dict[date, _BarPoint]] = {}
    adj_by_tkr: dict[str, str | None] = {}
    for tkr in unique_tickers:
        pts, adj, msg = _index_ticker_bars(bars_map.get(tkr, pd.DataFrame()), ticker=tkr)
        if pts is None:
            return HoldingSeriesResolution(
                status="conflicting_bars",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                closes=(),
                gross_return=None,
                price_basis="unresolved",
                adjustment_bridge_factor=None,
                bridge_link_date=None,
                detail=msg,
            )
        indexed[tkr] = pts
        adj_by_tkr[tkr] = adj

    if len(unique_tickers) == 1:
        tkr = unique_tickers[0]
        single_pts = indexed[tkr]
        closes_single: list[float] = []
        for d in dates:
            pt = single_pts.get(d)
            if pt is None:
                return HoldingSeriesResolution(
                    status="missing_bar",
                    security_id_query=security_id,
                    dates=dates,
                    tickers=tickers,
                    closes=(),
                    gross_return=None,
                    price_basis="unresolved",
                    adjustment_bridge_factor=None,
                    bridge_link_date=None,
                    detail=f"Missing close bar for {tkr} on {d.isoformat()}",
                )
            if not math.isfinite(pt.close) or pt.close <= 0.0:
                return HoldingSeriesResolution(
                    status="invalid_price",
                    security_id_query=security_id,
                    dates=dates,
                    tickers=tickers,
                    closes=(),
                    gross_return=None,
                    price_basis="unresolved",
                    adjustment_bridge_factor=None,
                    bridge_link_date=None,
                    detail=f"Invalid close price for {tkr} on {d.isoformat()}: {pt.close}",
                )
            closes_single.append(pt.close)
        return HoldingSeriesResolution(
            status="resolved",
            security_id_query=security_id,
            dates=dates,
            tickers=tickers,
            closes=tuple(closes_single),
            gross_return=closes_single[-1] / closes_single[0] - 1.0,
            price_basis="same_ticker_series",
            adjustment_bridge_factor=1.0,
            bridge_link_date=None,
            detail=f"Resolved {len(dates)} daily marks for {tkr}",
        )

    # Rebase every earlier ticker onto the final (exit) ticker's adjustment basis.
    terminal_tkr = tickers[-1]
    terminal_pts = indexed[terminal_tkr]
    terminal_adj = adj_by_tkr[terminal_tkr]
    bridge_by_tkr: dict[str, float] = {terminal_tkr: 1.0}
    chosen_basis: PriceBasis = "same_ticker_series"
    chosen_link_date: date | None = None
    first_bridge: float | None = None

    for tkr in unique_tickers:
        if tkr == terminal_tkr:
            continue
        tkr_dates = [d for d, tk in zip(dates, tickers, strict=True) if tk == tkr]
        st, basis, factor, link_d, detail = _compute_cross_ticker_bridge(
            entry_ticker=tkr,
            exit_ticker=terminal_tkr,
            entry_date=tkr_dates[0],
            exit_date=dates[-1],
            entry_points=indexed[tkr],
            exit_points=terminal_pts,
            entry_adj=adj_by_tkr[tkr],
            exit_adj=terminal_adj,
            require_consistent_adjustment_basis=require_consistent_adjustment_basis,
            volume_match_tolerance=volume_match_tolerance,
        )
        if st != "resolved" or factor is None:
            return HoldingSeriesResolution(
                status=st,
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                closes=(),
                gross_return=None,
                price_basis="unresolved",
                adjustment_bridge_factor=None,
                bridge_link_date=link_d,
                detail=detail,
            )
        bridge_by_tkr[tkr] = factor
        if first_bridge is None:
            first_bridge = factor
            chosen_basis = basis
            chosen_link_date = link_d

    closes_multi: list[float] = []
    for d, tkr in zip(dates, tickers, strict=True):
        pt = indexed[tkr].get(d)
        if pt is None:
            return HoldingSeriesResolution(
                status="missing_bar",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                closes=(),
                gross_return=None,
                price_basis="unresolved",
                adjustment_bridge_factor=None,
                bridge_link_date=chosen_link_date,
                detail=f"Missing close bar for {tkr} on {d.isoformat()}",
            )
        if not math.isfinite(pt.close) or pt.close <= 0.0:
            return HoldingSeriesResolution(
                status="invalid_price",
                security_id_query=security_id,
                dates=dates,
                tickers=tickers,
                closes=(),
                gross_return=None,
                price_basis="unresolved",
                adjustment_bridge_factor=None,
                bridge_link_date=chosen_link_date,
                detail=f"Invalid close price for {tkr} on {d.isoformat()}: {pt.close}",
            )
        if (
            tkr != terminal_tkr
            and chosen_basis == "rebased_via_continuous_exit_adjusted_series"
            and d in terminal_pts
            and math.isfinite(terminal_pts[d].close)
            and terminal_pts[d].close > 0.0
        ):
            closes_multi.append(terminal_pts[d].close)
        else:
            closes_multi.append(pt.close * bridge_by_tkr[tkr])

    return HoldingSeriesResolution(
        status="resolved",
        security_id_query=security_id,
        dates=dates,
        tickers=tickers,
        closes=tuple(closes_multi),
        gross_return=closes_multi[-1] / closes_multi[0] - 1.0,
        price_basis=chosen_basis,
        adjustment_bridge_factor=first_bridge,
        bridge_link_date=chosen_link_date,
        detail=f"Resolved {len(dates)} daily marks across rename {' -> '.join(unique_tickers)}",
    )
