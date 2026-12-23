"""``python -m market_predictor.commands.index_companies`` finds the prices that the saved history lacks and collects them."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from market_predictor.cohorts.training.wider_panel_loader import load_wider_universe_data
from market_predictor.collection.index_companies import FOLDER, LEFT_OUT, collect, collect_records, price_gaps
from market_predictor.collection.noon_prices import UNIVERSE, collect_noon_prices
from market_predictor.evidence.paths import EvidencePaths


def main(argv: Sequence[str] | None = None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    root, last = Path.cwd(), date(2024, 5, 28)
    data = load_wider_universe_data(EvidencePaths(root, None), development_end=last, with_index_companies=False)
    ciks = [sid.removeprefix("cik:") for sid in data.panel.security_ids]
    index_ciks = {cik for cik, ever in zip(ciks, np.asarray(data.sp500_member_mask.any(axis=0)), strict=True) if ever}
    roster = cast(Any, pq).read_table(root / UNIVERSE / "roster_spans.parquet").to_pandas()
    for column in ("valid_from", "valid_to"):
        roster[column] = pd.to_datetime(roster[column]).dt.date
    days = [date.fromisoformat(str(day)[:10]) for day in data.panel.sessions]
    collect(price_gaps(np.asarray(data.panel.close), days, ciks, index_ciks | set(LEFT_OUT), roster), root)
    collect_records(sorted(LEFT_OUT), root, last)
    collect_noon_prices(roster[roster["cik"].isin(set(LEFT_OUT))], root / FOLDER / "noon_prices")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
