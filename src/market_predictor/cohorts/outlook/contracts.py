"""Names, folders and the hash-checked reader of the daily outlook. Loads no ML library, so the HTTP API may use it."""

from __future__ import annotations

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final, cast

import pandas as pd

from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import file_sha256

MODEL_DIRECTORY: Final = Path("data/research/research_lane/models/stock_outlook")
DAILY_DIRECTORY: Final = Path("data/research/research_lane/stock_outlook")
MODEL_SCHEMA: Final = "market_predictor.stock_outlook.model"
DAILY_SCHEMA: Final = "market_predictor.stock_outlook.daily"
MANIFEST_FILE: Final = "_manifest.json"
MODELS_FILE: Final = "models.joblib"
GENERAL_FILE: Final = "general.parquet"
EARNINGS_FILE: Final = "earnings.parquet"
HOLDING_SESSIONS: Final = 21


def read_manifest(folder: Path, schema: str) -> dict[str, Any]:
    """The manifest of a model or of one day, after checking every file it names."""
    try:
        manifest = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
        if manifest["schema"] != schema or manifest["research_only"] is not True or manifest["actionable"] is not False:
            raise ValueError("wrong schema, or not marked research only")
        for name, expected in cast(Mapping[str, str], manifest["files"]).items():
            if Path(name).name != name or file_sha256(folder / name) != expected:
                raise ValueError(f"{name} was changed after it was saved")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise DataReadinessError(f"The stock outlook in {folder} is missing or damaged: {exc}") from exc
    return cast(dict[str, Any], manifest)


@dataclass(frozen=True)
class DailyOutlook:
    decision_date: date
    manifest: dict[str, Any]
    general: pd.DataFrame
    earnings: pd.DataFrame


def latest_day(root: Path) -> Path | None:
    days = [p for p in root.iterdir() if p.is_dir() and _is_day(p.name)] if root.is_dir() else []
    return max(days, key=lambda p: p.name, default=None)


def _is_day(name: str) -> bool:
    try:
        return date.fromisoformat(name).isoformat() == name
    except ValueError:
        return False


def read_daily_outlook(folder: Path) -> DailyOutlook:
    manifest = read_manifest(folder, DAILY_SCHEMA)
    general, earnings = (pd.read_parquet(io.BytesIO((folder / name).read_bytes())) for name in (GENERAL_FILE, EARNINGS_FILE))
    return DailyOutlook(date.fromisoformat(manifest["decision_date"]), manifest, general, earnings)


__all__ = [
    "DAILY_DIRECTORY", "DAILY_SCHEMA", "EARNINGS_FILE", "GENERAL_FILE", "HOLDING_SESSIONS", "MANIFEST_FILE", "MODELS_FILE",
    "MODEL_DIRECTORY", "MODEL_SCHEMA", "DailyOutlook", "latest_day", "read_daily_outlook", "read_manifest",
]
