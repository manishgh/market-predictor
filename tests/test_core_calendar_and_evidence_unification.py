"""Regression tests for unified core XNYS calendar and evidence hashing/IO/publication utilities."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from market_predictor.catalyst_model_lab import calendar_clock
from market_predictor.core.calendar import (
    XnysSessionClock,
    is_xnys_session,
    latest_settled_xnys_session,
    parse_optional_utc_timestamp,
    parse_utc_timestamp,
    resolve_overnight_window,
    resolve_xnys_session_clock,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.contracts import ImmutableEvidenceContract, SourcePin
from market_predictor.evidence.hashing import bytes_sha256, feature_contract_sha256, file_sha256
from market_predictor.evidence.io import write_json_atomic, write_text_atomic
from market_predictor.evidence.publication import (
    NON_ACTIONABLE_RESEARCH_FLAGS,
    ArtifactReference,
    publish_immutable_artifact,
    read_pinned_json_object,
)
from market_predictor.modeling.bundles import compute_feature_contract_sha256
from market_predictor.research_lane import prospective_contracts
from market_predictor.swing.contracts.holding_accounting import HoldingContract
from market_predictor.swing.contracts.holding_materialization import SourcePin as SwingSourcePin


def test_xnys_calendar_single_source_of_truth_and_early_close() -> None:
    assert prospective_contracts.SessionClock is XnysSessionClock
    assert calendar_clock.resolve_overnight_window is resolve_overnight_window
    assert not is_xnys_session(date(2026, 11, 26))
    clk = resolve_xnys_session_clock(date(2026, 11, 27))
    assert clk.is_early_close is True
    assert clk.session_close_utc == datetime(2026, 11, 27, 18, 0, tzinfo=UTC)
    assert clk.next_tradable_session == date(2026, 11, 30)

    settled = latest_settled_xnys_session(datetime(2026, 11, 27, 18, 25, tzinfo=UTC))
    assert settled.as_of_date == date(2026, 11, 27)

    with pytest.raises(DataReadinessError):
        resolve_xnys_session_clock(date(2026, 11, 26))


def test_utc_parsing_strict_vs_optional_semantics() -> None:
    expected = datetime(2026, 11, 27, 18, 0, tzinfo=UTC)
    assert parse_utc_timestamp("2026-11-27T18:00:00Z") == expected
    assert parse_optional_utc_timestamp("2026-11-27T18:00:00Z") == expected
    assert parse_utc_timestamp(None) is None
    assert parse_optional_utc_timestamp(None) is None
    assert parse_optional_utc_timestamp("2026-11-27T18:00:00") is None
    assert parse_optional_utc_timestamp("not-a-timestamp") is None
    with pytest.raises(ValueError):
        parse_utc_timestamp("2026-11-27T18:00:00")


def test_evidence_hashing_atomic_io_and_contracts_parity(tmp_path: Path) -> None:
    assert HoldingContract is ImmutableEvidenceContract
    assert SwingSourcePin is SourcePin

    raw_bytes = b"market-predictor-wave1"
    target = tmp_path / "nested" / "payload.json"
    write_json_atomic(target, {"b": 2, "a": 1})
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1, "b": 2}
    assert file_sha256(target) == bytes_sha256(target.read_bytes())

    text_file = tmp_path / "nested" / "note.txt"
    write_text_atomic(text_file, "ok\n")
    assert text_file.read_text(encoding="utf-8") == "ok\n"
    assert bytes_sha256(raw_bytes) == bytes_sha256(b"market-predictor-wave1")

    features = ("ret_5d", "vol_20d")
    vocab = ("sp500", "midcap_liquid")
    assert feature_contract_sha256(features) == compute_feature_contract_sha256(features)
    assert feature_contract_sha256(features, cohort_vocabulary=vocab) == compute_feature_contract_sha256(
        features, cohort_vocabulary=vocab
    )


def test_publish_immutable_artifact_and_tamper_detection(tmp_path: Path) -> None:
    src = tmp_path / "input.json"
    src.write_text(json.dumps({"hello": "world"}), encoding="utf-8")
    digest = file_sha256(src)
    pins: dict[str, str] = {}
    parsed = read_pinned_json_object(tmp_path, ArtifactReference(path="input.json", sha256=digest), pins)
    assert parsed == {"hello": "world"}

    def _write_child(staged: Path) -> None:
        (staged / "child.txt").write_text("immutable\n", encoding="utf-8")

    out_dir = tmp_path / "published"
    result = publish_immutable_artifact(
        out_dir,
        {"status": "complete", **NON_ACTIONABLE_RESEARCH_FLAGS},
        pins,
        _write_child,
        memory_guard=lambda _stage: None,
    )
    assert result["status"] == "complete"
    assert result["production_eligible"] is False
    assert (out_dir / "_manifest.json").is_file()
    assert (out_dir / "child.txt").is_file()

    # Refuses overwrite
    with pytest.raises(FileExistsError):
        publish_immutable_artifact(
            out_dir,
            {"status": "complete"},
            pins,
            memory_guard=lambda _stage: None,
        )

    # Detects source tamper before publication
    src.write_text(json.dumps({"hello": "tampered"}), encoding="utf-8")
    with pytest.raises(DataReadinessError):
        publish_immutable_artifact(
            tmp_path / "published_after_tamper",
            {"status": "complete"},
            pins,
            memory_guard=lambda _stage: None,
        )
