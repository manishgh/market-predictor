"""Atomic collector for live Alpaca OPRA option-chain snapshots (zero ``features`` imports)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.collection.free_feeds.contracts import (
    FREE_FEED_MANIFEST_SCHEMA,
    FeedCollectionResult,
    file_artifact_record,
    write_gzip_bytes_atomic,
    write_manifest_atomic,
    write_parquet_atomic,
)
from market_predictor.sources.alpaca_opra_snapshots import (
    AlpacaOpraSnapshotSource,
    OpraSnapshotContractRow,
)

_CONTRACT_COLUMNS = [
    "underlying",
    "contract_symbol",
    "expiration_date",
    "option_type",
    "strike",
    "bid_price",
    "ask_price",
    "mid_price",
    "last_trade_price",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
    "quote_timestamp_utc",
    "trade_timestamp_utc",
    "observed_at_utc",
    "available_date",
]

_SURFACE_INPUT_COLUMNS = [
    "underlying",
    "session_date",
    "available_date",
    "observed_at_utc",
    "contract_count",
    "atm_expiration_date",
    "atm_dte",
    "atm_strike",
    "atm_call_mid",
    "atm_put_mid",
    "atm_straddle_price",
    "atm_iv",
    "put_25d_iv",
    "call_25d_iv",
    "skew_25d_iv",
]


def _summarize_surface_inputs(
    underlying: str,
    contracts: Sequence[OpraSnapshotContractRow],
    *,
    session_date: date,
    available_date: date,
    observed_at_utc: datetime,
) -> dict[str, Any]:
    """Extract raw ATM straddle and 25-delta put/call IV inputs directly from provider Greeks/quotes."""
    front_pairs: list[tuple[int, float, float, date, float, float, float, float | None]] = []
    by_exp_strike: dict[tuple[date, float], dict[str, OpraSnapshotContractRow]] = {}
    for row in contracts:
        dte = (row.expiration_date - session_date).days
        if 1 <= dte <= 45:
            by_exp_strike.setdefault((row.expiration_date, row.strike), {})[row.option_type] = row

    for (exp, strike), sides in by_exp_strike.items():
        if "call" not in sides or "put" not in sides:
            continue
        call_row, put_row = sides["call"], sides["put"]
        if call_row.mid_price is None or put_row.mid_price is None:
            continue
        dte = (exp - session_date).days
        # ATM proxy: call/put mid difference smallest or |call_delta - 0.5| smallest.
        delta_dist = abs(call_row.delta - 0.5) if call_row.delta is not None else abs(call_row.mid_price - put_row.mid_price)
        iv_vals = [v for v in (call_row.implied_volatility, put_row.implied_volatility) if v is not None]
        atm_iv = float(sum(iv_vals) / len(iv_vals)) if iv_vals else None
        front_pairs.append(
            (dte, delta_dist, strike, exp, call_row.mid_price, put_row.mid_price, call_row.mid_price + put_row.mid_price, atm_iv)
        )

    atm_exp: str | None = None
    atm_dte: int | None = None
    atm_strike: float | None = None
    atm_call_mid: float | None = None
    atm_put_mid: float | None = None
    atm_straddle: float | None = None
    atm_iv_val: float | None = None
    if front_pairs:
        front_pairs.sort(key=lambda item: (item[0], item[1]))
        best = front_pairs[0]
        atm_dte = best[0]
        atm_strike = best[2]
        atm_exp = best[3].isoformat()
        atm_call_mid = best[4]
        atm_put_mid = best[5]
        atm_straddle = best[6]
        atm_iv_val = best[7]

    put_25_cands = [
        (abs(r.delta - (-0.25)), abs((r.expiration_date - session_date).days - 30), r.implied_volatility)
        for r in contracts
        if r.option_type == "put"
        and r.delta is not None
        and r.implied_volatility is not None
        and -0.45 <= r.delta <= -0.10
        and 14 <= (r.expiration_date - session_date).days <= 65
    ]
    call_25_cands = [
        (abs(r.delta - 0.25), abs((r.expiration_date - session_date).days - 30), r.implied_volatility)
        for r in contracts
        if r.option_type == "call"
        and r.delta is not None
        and r.implied_volatility is not None
        and 0.10 <= r.delta <= 0.45
        and 14 <= (r.expiration_date - session_date).days <= 65
    ]
    put_25d_iv = float(min(put_25_cands, key=lambda x: (x[0], x[1]))[2]) if put_25_cands else None
    call_25d_iv = float(min(call_25_cands, key=lambda x: (x[0], x[1]))[2]) if call_25_cands else None
    skew_25d_iv = (
        float(put_25d_iv - call_25d_iv)
        if put_25d_iv is not None and call_25d_iv is not None
        else None
    )

    return {
        "underlying": underlying,
        "session_date": session_date.isoformat(),
        "available_date": available_date.isoformat(),
        "observed_at_utc": observed_at_utc.astimezone(UTC).isoformat(),
        "contract_count": len(contracts),
        "atm_expiration_date": atm_exp,
        "atm_dte": atm_dte,
        "atm_strike": atm_strike,
        "atm_call_mid": atm_call_mid,
        "atm_put_mid": atm_put_mid,
        "atm_straddle_price": atm_straddle,
        "atm_iv": atm_iv_val,
        "put_25d_iv": put_25d_iv,
        "call_25d_iv": call_25d_iv,
        "skew_25d_iv": skew_25d_iv,
    }


def collect_alpaca_opra_snapshots(
    *,
    output_root: Path,
    session_date: date,
    tickers: Sequence[str],
    max_tickers: int = 50,
    source: AlpacaOpraSnapshotSource | None = None,
) -> FeedCollectionResult:
    """Collect live Alpaca OPRA option-chain snapshots into ``output_root/opra_daily_snapshots/YYYY-MM-DD``."""
    resolved = source if source is not None else AlpacaOpraSnapshotSource.from_settings()
    now_utc = datetime.now(UTC)
    if not resolved.is_configured:
        return FeedCollectionResult(
            feed_name="alpaca_opra_snapshots",
            status="environment_pending",
            output_dir=None,
            manifest_path=None,
            manifest_sha256=None,
            observed_at_utc=now_utc,
            row_count=0,
            reason="ALPACA_API_KEY_ID and ALPACA_API_SECRET_KEY are not configured; OPRA snapshots are environment_pending.",
        )

    selected = tuple(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))[:max_tickers]
    out_dir = output_root / "opra_daily_snapshots" / session_date.isoformat()
    raw_dir = out_dir / "raw_snapshots"

    all_contract_rows: list[dict[str, Any]] = []
    surface_rows: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    observed_at = now_utc

    for ticker in selected:
        fetched = resolved.fetch_chain_snapshot(ticker)
        observed_at = max(observed_at, fetched.observed_at_utc)
        raw_path = raw_dir / f"{ticker}.json.gz"
        write_gzip_bytes_atomic(raw_path, fetched.raw_body)
        files.append(file_artifact_record(raw_path, out_dir))
        all_contract_rows.extend(row.to_dict() for row in fetched.contracts)
        surface_rows.append(
            _summarize_surface_inputs(
                ticker,
                fetched.contracts,
                session_date=session_date,
                available_date=fetched.available_date,
                observed_at_utc=fetched.observed_at_utc,
            )
        )

    contracts_frame = pd.DataFrame(all_contract_rows, columns=_CONTRACT_COLUMNS)
    contracts_path = out_dir / "option_snapshots.parquet"
    write_parquet_atomic(contracts_path, contracts_frame)
    files.append(file_artifact_record(contracts_path, out_dir, row_count=len(contracts_frame)))

    surface_frame = pd.DataFrame(surface_rows, columns=_SURFACE_INPUT_COLUMNS)
    surface_path = out_dir / "option_surface_inputs.parquet"
    write_parquet_atomic(surface_path, surface_frame)
    files.append(file_artifact_record(surface_path, out_dir, row_count=len(surface_frame)))

    manifest_path = out_dir / "_manifest.json"
    manifest_payload: dict[str, Any] = {
        "schema_version": FREE_FEED_MANIFEST_SCHEMA,
        "feed_name": "alpaca_opra_snapshots",
        "session_date": session_date.isoformat(),
        "observed_at_utc": observed_at.astimezone(UTC).isoformat(),
        "tickers": list(selected),
        "ticker_count": len(selected),
        "contract_row_count": len(contracts_frame),
        "surface_row_count": len(surface_frame),
        "files": sorted(files, key=lambda item: str(item["path"])),
    }
    manifest_sha = write_manifest_atomic(manifest_path, manifest_payload)
    return FeedCollectionResult(
        feed_name="alpaca_opra_snapshots",
        status="complete",
        output_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        observed_at_utc=observed_at,
        row_count=len(contracts_frame),
        details={
            "ticker_count": len(selected),
            "surface_row_count": len(surface_frame),
        },
    )


__all__ = ["collect_alpaca_opra_snapshots"]
