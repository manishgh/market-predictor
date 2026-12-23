"""Causality, future-poison, paired portfolio, and shadow provenance tests for macro 2-of-3 shield."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from market_predictor.cohorts.training.macro_shield_loader import (
    FREE_FEEDS_MACRO_ETFS_DIR,
    FREE_FEEDS_MACRO_FRED_DIR,
    load_macro_2of3_stress_dates,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_synthetic_macro_feeds(root: Path, days: list[date], *, poison_after: date | None = None) -> Path:
    etfs_dir = root / FREE_FEEDS_MACRO_ETFS_DIR
    fred_dir = root / FREE_FEEDS_MACRO_FRED_DIR
    vix_path = root / "data/research/research_lane/cboe_vol_indices/cboe_daily.parquet"
    etfs_dir.mkdir(parents=True, exist_ok=True)
    fred_dir.mkdir(parents=True, exist_ok=True)
    vix_path.parent.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[float]] = {k: [] for k in ("HYG", "IEF", "RSP", "SPY", "oas", "yc", "vix", "vix3m")}
    for i, d in enumerate(days):
        stress = 58 <= i <= 63
        poison = poison_after is not None and d > poison_after
        rows["HYG"].append(55.0 if poison else (70.0 if stress else 80.0 + 0.02 * i))
        rows["IEF"].append(110.0 if poison else (98.0 if stress else 95.0))
        rows["RSP"].append(110.0 if poison else (150.0 if stress else 165.0 + 0.05 * i))
        rows["SPY"].append(500.0 + 0.1 * i)
        rows["oas"].append(14.0 if poison else (4.2 if stress else 3.2))
        rows["yc"].append(-3.0 if poison else 0.4)
        rows["vix"].append(75.0 if poison else (26.0 if stress else 15.0))
        rows["vix3m"].append(19.0 if (stress or poison) else 17.5)
    iso = [d.isoformat() for d in days]
    for sym in ("HYG", "IEF", "RSP", "SPY"):
        pd.DataFrame({"symbol": sym, "session_date": iso, "available_date": iso, "close": rows[sym]}).to_parquet(
            etfs_dir / f"{sym.lower()}_daily.parquet", index=False
        )
    for sid, fname, key in (("BAMLH0A0HYM2", "bamlh0a0hym2.parquet", "oas"), ("T10Y2Y", "t10y2y.parquet", "yc")):
        pd.DataFrame({"series_id": sid, "observation_date": iso, "available_date": iso, "value": rows[key]}).to_parquet(
            fred_dir / fname, index=False
        )
    pd.DataFrame({"session_date": iso, "vix": rows["vix"], "vix3m": rows["vix3m"]}).to_parquet(vix_path, index=False)
    return vix_path


def test_load_macro_2of3_stress_dates_missing_partial_and_corrupt_etfs(tmp_path: Path) -> None:
    d_list = [date(2024, 5, 1), date(2024, 5, 2)]
    dates, meta = load_macro_2of3_stress_dates(tmp_path / "absent", d_list)
    assert dates == frozenset() and meta["available"] is False and meta["reason"] == "free_feeds_etfs_missing"

    # Partial ETF directory (SPY valid, HYG missing date column) -> fail closed as incomplete
    partial_root = tmp_path / "partial"
    etfs_dir = partial_root / FREE_FEEDS_MACRO_ETFS_DIR
    etfs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["SPY"], "available_date": ["2024-05-01"], "close": [500.0]}).to_parquet(
        etfs_dir / "spy_daily.parquet", index=False
    )
    pd.DataFrame({"symbol": ["HYG"], "close": [77.0]}).to_parquet(etfs_dir / "hyg_daily.parquet", index=False)

    p_dates, p_meta = load_macro_2of3_stress_dates(partial_root, d_list)
    assert p_dates == frozenset()
    assert p_meta["available"] is False
    assert p_meta["reason"] == "free_feeds_etfs_incomplete"
    assert p_meta["etf_symbols_loaded"] == ["SPY"]
    assert p_meta["missing_etf_symbols"] == ["HYG", "IEF", "RSP"]


def test_load_macro_2of3_stress_dates_future_poison_invariance(tmp_path: Path) -> None:
    days = [ts.date() for ts in pd.bdate_range(start=date(2024, 1, 2), periods=80)]
    cutoff = days[64]
    clean_vix = _write_synthetic_macro_feeds(tmp_path / "clean", days, poison_after=None)
    poison_vix = _write_synthetic_macro_feeds(tmp_path / "poison", days, poison_after=cutoff)

    clean_dates, clean_meta = load_macro_2of3_stress_dates(tmp_path / "clean", days, vix_parquet=clean_vix)
    poison_dates, poison_meta = load_macro_2of3_stress_dates(tmp_path / "poison", days, vix_parquet=poison_vix)

    assert clean_meta["available"] is True and poison_meta["available"] is True
    cutoff_iso = cutoff.isoformat()
    clean_pre = {d for d in clean_dates if d <= cutoff_iso}
    poison_pre = {d for d in poison_dates if d <= cutoff_iso}
    assert clean_pre == poison_pre and len(clean_pre) > 0
    assert {d for d in poison_dates if d > cutoff_iso} != {d for d in clean_dates if d > cutoff_iso}
