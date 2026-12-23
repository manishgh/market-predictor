"""The NCR spin-off price adjustment must be causal, exact and safe to apply twice."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from market_predictor.evidence.hashing import file_sha256
from market_predictor.evidence.paths import resolve_relocatable_path
from market_predictor.universe.operating_stocks import (
    VERIFIED_SPINOFF_ADJUSTMENTS,
    apply_verified_spinoff_bar_adjustments,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_ncr_spinoff_adjustment_strict_causality_idempotency_and_dv_invariance() -> None:
    rec = VERIFIED_SPINOFF_ADJUSTMENTS[0]
    assert rec.cik == "0000070866"
    archived_path = resolve_relocatable_path(REPO_ROOT, rec.source_reference)
    if archived_path.is_file():
        assert file_sha256(archived_path) == rec.source_sha256

    sessions = np.asarray(
        [
            np.datetime64("2023-10-13", "D"),
            np.datetime64("2023-10-16", "D"),
            np.datetime64("2023-10-17", "D"),
            np.datetime64("2023-10-18", "D"),
        ]
    )
    ciks = ("0000070866", "0000100001")
    close = np.array([[26.23, 50.0], [27.08, 50.5], [16.18, 51.0], [15.59, 51.2]], dtype=np.float32)
    open_ = np.array([[26.03, 49.8], [26.55, 50.2], [16.50, 50.6], [15.73, 50.9]], dtype=np.float32)
    high = np.maximum(open_, close) * np.float32(1.01)
    low = np.minimum(open_, close) * np.float32(0.99)
    vol = np.array([[1_000_000.0, 500_000.0]] * 4, dtype=np.float32)

    # 1. Pre-spin cutoff (2023-10-16 < 2023-10-17): MUST NOT leak future spin-off adjustment!
    pre_mats = {
        "open": open_[:2].copy(), "high": high[:2].copy(),
        "low": low[:2].copy(), "close": close[:2].copy(), "volume": vol[:2].copy(),
    }
    audit_pre = apply_verified_spinoff_bar_adjustments(pre_mats, sessions=sessions[:2], selected_ciks=ciks)
    assert audit_pre == []
    np.testing.assert_array_equal(pre_mats["close"], close[:2])

    # 2. Post-spin cutoff (>= 2023-10-17): scales pre-ex prices, preserves dollar volume, and is idempotent
    orig_dv_pre = (close[:2, 0].astype(np.float64)) * (vol[:2, 0].astype(np.float64))
    post_mats = {
        "open": open_.copy(), "high": high.copy(),
        "low": low.copy(), "close": close.copy(), "volume": vol.copy(),
    }
    audit_post = apply_verified_spinoff_bar_adjustments(post_mats, sessions=sessions, selected_ciks=ciks)
    assert len(audit_post) == 1 and audit_post[0]["cik"] == "0000070866"
    new_dv_pre = (post_mats["close"][:2, 0].astype(np.float64)) * (post_mats["volume"][:2, 0].astype(np.float64))
    np.testing.assert_allclose(new_dv_pre, orig_dv_pre, rtol=1e-6)
    assert float(post_mats["close"][1, 0]) == pytest.approx(27.08 * (16.50 / 26.75), rel=1e-6)
    assert float(post_mats["close"][2, 0]) == pytest.approx(16.18, rel=1e-6)
    np.testing.assert_array_equal(post_mats["close"][:, 1], close[:, 1])

    # Second invocation must be a no-op (idempotent)
    saved_after_once = post_mats["close"].copy()
    assert apply_verified_spinoff_bar_adjustments(post_mats, sessions=sessions, selected_ciks=ciks) == []
    np.testing.assert_array_equal(post_mats["close"], saved_after_once)
