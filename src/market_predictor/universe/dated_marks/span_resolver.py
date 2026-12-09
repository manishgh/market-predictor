"""Point-in-time SEC identity span loading and dated ticker resolution."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd

from market_predictor.universe.dated_marks.contracts import (
    DEFAULT_SEC_IDENTITY_PATH,
    DatedTickerResolution,
    coerce_session_date,
    session_close_utc,
)


def _parse_query_identifier(security_id: str) -> tuple[str | None, str | None]:
    """Parse ``security_id`` into ``(exact_security_id, canonical_bare_cik)``."""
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
    resolved_date = coerce_session_date(session_date)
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

    mark_ts = session_close_utc(resolved_date)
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
    matched_sid = (
        str(first_row["security_id"])
        if "security_id" in active.columns and pd.notna(first_row["security_id"])
        else None
    )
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


__all__ = ["load_identity_spans", "resolve_dated_ticker"]
