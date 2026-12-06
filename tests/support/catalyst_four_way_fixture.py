"""Write a deterministic synthetic input for the offline four-arm development checks."""

from __future__ import annotations

import argparse
import random
from datetime import timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import get_xnys_calendar, resolve_overnight_window
from market_predictor.catalyst_model_lab.four_way_inputs import INPUT_SCHEMA
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes

TICKERS = ("FXAL", "FXBR", "FXCH", "FXDL", "FXEC", "FXFO", "FXGL", "FXHT", "FXIN")
SLOT_CAPITAL = 10_000


def write_fixture(output_dir: Path, *, session_count: int = 570) -> Path:
    """Return a manifest with explicit synthetic quote/fill provenance and a gap-free decision grid."""
    if not 35 <= session_count <= 850:
        raise ValueError("Fixture supports 35–850 XNYS decision sessions")
    cal = get_xnys_calendar()
    sessions = cal.sessions_in_range("2020-01-02", "2024-05-28")[: session_count + 10]
    end = pd.Timestamp(sessions[session_count - 1]).date()
    observed_until = pd.Timestamp(cal.session_close(sessions[session_count - 1])).to_pydatetime()
    rng = random.Random(731)
    rows: list[dict[str, Any]] = []
    for i, session in enumerate(sessions[:session_count]):
        day = pd.Timestamp(session).date()
        window = resolve_overnight_window(day)
        decision = window.decision_cutoff_utc
        expiry = pd.Timestamp(cal.session_close(sessions[i + 10])).to_pydatetime()
        quote = window.prior_session_close_utc - timedelta(seconds=15)
        entry = decision + timedelta(seconds=23)
        vix_ratio = 0.65 + 0.6 * rng.random()
        n = len(TICKERS) if i % 23 else (3 if i % 46 else 0)
        for j, ticker in enumerate(TICKERS[:n]):
            gap = 0.012 + 0.07 * rng.random()
            implied = 0.025 + 0.135 * rng.random()
            # Independent quote information changes the highest-ranked names.
            generated_return = 0.021 * gap / implied - 0.008 + 0.013 * (vix_ratio - 1) + rng.gauss(0, 0.002)
            spy_return = rng.uniform(-0.005, 0.005)
            ask = 75.0 + j * 7.0 + rng.random()
            shares = int(8_500 / ask)
            entry_fee, exit_fee = 1.0, 1.0
            cost = ask * shares + entry_fee
            bid = (cost * (1 + generated_return + spy_return) + exit_fee) / shares
            outcome: dict[str, Any]
            if (i + j) % 31 == 0 and decision + timedelta(minutes=5) <= observed_until:
                outcome = {"state": "no_fill", "available_at": decision + timedelta(minutes=5)}
            elif (7 * i + j) % 59 == 0:
                outcome = {"state": "partial", "entry_at": entry, "available_at": entry}
            elif expiry > observed_until:
                outcome = {"state": "pending", "entry_at": entry, "available_at": entry}
            else:
                outcome = {
                    "state": "filled",
                    "entry_at": entry,
                    "exit_at": expiry,
                    "available_at": expiry,
                    "shares": shares,
                    "entry_displayed_shares": shares + 10,
                    "exit_displayed_shares": shares + 10,
                    "entry_ask": ask,
                    "exit_bid": bid,
                    "entry_fee": entry_fee,
                    "exit_fee": exit_fee,
                    "spy_entry_at": entry,
                    "spy_exit_at": expiry,
                    "spy_return": spy_return,
                }
            rows.append(
                {
                    "episode_id": f"{day}-{ticker}",
                    "issuer_id": f"fixture-issuer-{j}",
                    "ticker": ticker,
                    "entry_session_date": day,
                    "decision_at": decision,
                    "baseline_available_at": decision - timedelta(seconds=2),
                    "signed_gap": gap,
                    "abs_signed_gap": abs(gap),
                    "sector_relative_gap": gap - rng.gauss(0, 0.02),
                    "spy_relative_gap": gap - rng.gauss(0, 0.01),
                    "log_trailing_dollar_volume_20d": 16.0 + rng.gauss(0, 0.18),
                    "realized_vol_20d": 0.25 + rng.uniform(-0.05, 0.05),
                    "prior_return_20d_vs_spy": rng.gauss(0, 0.02),
                    "fixture_straddle": {
                        "quote_at": quote,
                        "received_at": quote + timedelta(seconds=1),
                        "release_at": window.prior_session_close_utc + timedelta(minutes=2),
                        "call_mid": 51 * implied,
                        "put_mid": 49 * implied,
                        "spot": 100.0,
                    }
                    if (i + 2 * j) % 17
                    else None,
                    "fixture_vix": {
                        "available_at": window.prior_session_close_utc + timedelta(minutes=16),
                        "vix": 20 * vix_ratio,
                        "vix3m": 20.0,
                    }
                    if i % 19
                    else None,
                    "outcome": outcome,
                }
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    data = b"\n".join(canonical_json_bytes(row) for row in rows) + b"\n"
    (output_dir / "panel.jsonl").write_bytes(data)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_bytes(
        canonical_json_bytes(
            {
                "schema_version": INPUT_SCHEMA,
                "mode": "synthetic_fixture",
                "start_session": pd.Timestamp(sessions[0]).date(),
                "end_session": end,
                "observed_until": observed_until,
                "slot_capital": SLOT_CAPITAL,
                "data": {"path": "panel.jsonl", "sha256": bytes_sha256(data)},
            }
        )
        + b"\n"
    )
    return manifest_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--session-count", type=int, default=570)
    arguments = parser.parse_args()
    print(write_fixture(arguments.output_dir, session_count=arguments.session_count))
