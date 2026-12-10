"""Module execution entrypoint for ``python -m market_predictor.cohorts.training``."""

from __future__ import annotations

from market_predictor.cohorts.training.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
