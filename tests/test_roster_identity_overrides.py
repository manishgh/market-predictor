"""MPLX traded under another company's CIK for years; its spans must move to the right company and be excluded."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from market_predictor.universe.operating_stocks import (
    REASON_MLP_OR_PARTNERSHIP,
    apply_dated_roster_cik_overrides,
    apply_dated_submissions_meta_overrides,
    classify_us_operating_common_stock,
)


def test_mplx_dated_cik_override_remaps_0001339048_to_0001552000_and_excludes_mlp() -> None:
    spans = pd.DataFrame(
        [
            {"ticker": "MPLX", "cik": "0001339048", "valid_from": "2016-01-04", "valid_to": "2021-03-20"},
            {"ticker": "WNR", "cik": "0001339048", "valid_from": "2016-01-04", "valid_to": "2017-06-01"},
        ]
    )
    remapped, updated_sel, ov_report = apply_dated_roster_cik_overrides(spans, selected_ciks=["0001339048"])
    mplx_row = remapped.loc[remapped["ticker"] == "MPLX"].iloc[0]
    wnr_row = remapped.loc[remapped["ticker"] == "WNR"].iloc[0]
    assert mplx_row["cik"] == "0001552000"
    assert wnr_row["cik"] == "0001339048"
    assert "0001552000" in updated_sel and ov_report["remapped_spans"] == 1

    meta: dict[str, dict[str, Any]] = {
        "0001339048": {"cik": "0001339048", "name": "WESTERN REFINING, INC.", "sic": "2911", "ticker": "WNR"}
    }
    meta = apply_dated_submissions_meta_overrides(meta)
    assert meta["0001552000"]["name"] == "MPLX LP"
    assert meta["0001552000"]["sic"] == "4610"

    is_common, reason = classify_us_operating_common_stock(
        entity_name=meta["0001552000"]["name"],
        sic=meta["0001552000"]["sic"],
        dated_sec_forms=[("10-K", date(2020, 2, 28))],
        company_facts_payload=None,
        as_of_date=date(2020, 6, 15),
    )
    assert is_common is False
    assert reason == REASON_MLP_OR_PARTNERSHIP
