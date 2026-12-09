from __future__ import annotations

import importlib
import re
from datetime import UTC, date, datetime, time, timedelta
from types import ModuleType
from typing import Any, Protocol, cast
from zoneinfo import ZoneInfo

import pandas as pd

SENTIMENT_INPUT_MODES = ("title", "title_summary", "text")
_NY_TZ = ZoneInfo("America/New_York")
_MARKET_CLOSE = time(16, 0)


class SentimentScorer(Protocol):
    def score_texts(self, texts: list[str], batch_size: int = 16) -> pd.DataFrame: ...


def _next_weekday(value: date) -> date:
    value = value + timedelta(days=1)
    while value.weekday() >= 5:
        value = value + timedelta(days=1)
    return value


def feature_date_for_timestamp(timestamp: pd.Timestamp | datetime) -> date:
    """Assign a public event to the trading feature date that could use it."""
    ts = pd.Timestamp(timestamp)
    if ts.tzinfo is None:
        ts = ts.tz_localize(UTC)
    local = ts.tz_convert(_NY_TZ)
    assigned = cast(date, local.date())
    if local.time() > _MARKET_CLOSE or local.weekday() >= 5:
        assigned = _next_weekday(assigned)
    return assigned


def events_to_frame(events: list[dict[str, object]]) -> pd.DataFrame:
    if not events:
        return pd.DataFrame(columns=["ticker", "timestamp", "source", "title", "url", "summary", "text"])
    frame = pd.DataFrame(events)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["date"] = frame["timestamp"].map(feature_date_for_timestamp)
    frame["text"] = frame["text"].fillna(frame["summary"]).fillna(frame["title"]).fillna("")
    for col in ["engagement_score", "engagement_comments", "engagement_upvote_ratio"]:
        if col not in frame.columns:
            frame[col] = 0.0
        frame[col] = frame[col].fillna(0.0)
    return frame


def add_finbert(events: pd.DataFrame, model_name: str) -> pd.DataFrame:
    if events.empty:
        return events
    scorer = FinbertScorer(model_name)
    return add_finbert_with_scorer(events, scorer)


def add_finbert_with_scorer(
    events: pd.DataFrame,
    scorer: SentimentScorer,
    *,
    batch_size: int = 16,
    text_column: str = "text",
    scored_at_utc: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    if events.empty:
        return events
    if text_column not in events.columns:
        raise ValueError(f"FinBERT input column {text_column!r} is missing.")
    scores = scorer.score_texts(events[text_column].astype(str).tolist(), batch_size=batch_size)
    existing_score_cols = [col for col in scores.columns if col in events.columns]
    events = events.drop(columns=existing_score_cols, errors="ignore")
    output = pd.concat([events.reset_index(drop=True), scores.reset_index(drop=True)], axis=1)
    output["sentiment_scored_at_utc"] = pd.Timestamp(scored_at_utc or datetime.now(UTC))
    return output


def build_sentiment_inputs(events: pd.DataFrame, *, mode: str = "title_summary") -> pd.Series:
    """Build bounded-purpose FinBERT inputs without modifying raw provider text."""
    if mode not in SENTIMENT_INPUT_MODES:
        choices = ", ".join(SENTIMENT_INPUT_MODES)
        raise ValueError(f"Unsupported sentiment input mode {mode!r}; expected one of: {choices}.")

    def clean(column: str) -> pd.Series:
        if column not in events.columns:
            return pd.Series("", index=events.index, dtype="object")
        return events[column].fillna("").astype(str).str.strip()

    title = clean("title")
    summary = clean("summary")
    text = clean("text")
    if mode == "title":
        return title.mask(title.eq(""), summary).mask(lambda values: values.eq(""), text)
    if mode == "text":
        return text.mask(text.eq(""), summary).mask(lambda values: values.eq(""), title)

    distinct_summary = summary.mask(summary.eq(title), "")
    combined = (title + ". " + distinct_summary).str.strip(". ")
    return combined.mask(combined.eq(""), text)


class FinbertScorer:
    def __init__(
        self,
        model_name: str = "ProsusAI/finbert",
        *,
        revision: str | None = None,
        torch_num_threads: int = 0,
        max_length: int = 512,
    ) -> None:
        if revision is not None and re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            raise ValueError("FinBERT revision must be a full immutable model commit hash")
        torch = _load_optional_dependency("torch", extra="training")
        transformers = _load_optional_dependency("transformers", extra="training")

        self.model_name = model_name
        self.max_length = max(1, int(max_length))
        if torch_num_threads > 0:
            torch.set_num_threads(torch_num_threads)
        device = 0 if torch.cuda.is_available() else -1
        try:
            revision_options = {"revision": revision} if revision is not None else {}
            tokenizer = transformers.AutoTokenizer.from_pretrained(model_name, local_files_only=True, **revision_options)
            model = transformers.AutoModelForSequenceClassification.from_pretrained(
                model_name,
                local_files_only=True,
                **revision_options,
            )
        except OSError as exc:
            raise RuntimeError(
                f"FinBERT model {model_name!r} is not available in the local cache; "
                "run `market-predictor download-model` before offline inference."
            ) from exc
        self.model_revision = str(
            getattr(model.config, "_commit_hash", "") or "unversioned-local-cache"
        )
        if revision is not None and self.model_revision != revision:
            raise RuntimeError("Cached FinBERT weights do not match the requested immutable revision")
        self.device = "cuda:0" if device == 0 else "cpu"
        self.classifier: Any = transformers.pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            truncation=True,
            max_length=self.max_length,
        )

    def score_texts(self, texts: list[str], batch_size: int = 16) -> pd.DataFrame:
        if not texts:
            return pd.DataFrame(columns=["sentiment_label", "sentiment_score", "sentiment_numeric"])
        results = self.classifier(
            texts,
            batch_size=batch_size,
            truncation=True,
            max_length=self.max_length,
        )
        frame = pd.DataFrame(results).rename(columns={"label": "sentiment_label", "score": "sentiment_score"})
        frame["sentiment_numeric"] = frame.apply(self._numeric_score, axis=1)
        return frame

    @staticmethod
    def _numeric_score(row: pd.Series) -> float:
        label = str(row["sentiment_label"]).lower()
        score = float(row["sentiment_score"])
        if "positive" in label:
            return score
        if "negative" in label:
            return -score
        return 0.0


def download_model(model_name: str) -> None:
    transformers = _load_optional_dependency("transformers", extra="training")
    transformers.AutoTokenizer.from_pretrained(model_name)
    transformers.AutoModelForSequenceClassification.from_pretrained(model_name)


def _load_optional_dependency(module_name: str, *, extra: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != module_name:
            raise
        raise RuntimeError(
            f"Optional dependency {module_name!r} is required; "
            f"install the market-predictor {extra!r} dependency group."
        ) from exc
