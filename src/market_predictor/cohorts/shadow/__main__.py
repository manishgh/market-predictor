"""Module execution entrypoint for ``python -m market_predictor.cohorts.shadow``."""

from __future__ import annotations

from market_predictor.cohorts.shadow.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
