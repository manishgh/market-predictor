"""Prospective shortlist selection, timing, identity, costs and reporting."""

import json
import runpy
import sys
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from market_predictor.evidence.hashing import json_sha256
from market_predictor.heavy_jobs import HeavyJobBusyError
from market_predictor.research_lane import shortlist_forward as forward
from market_predictor.research_lane import shortlist_outcomes as outcomes
from market_predictor.research_lane.prospective_contracts import resolve_xnys_session_clock


def test_rank_ties_sector_cutoff_and_exact_etf_endpoints():
    stocks = pd.DataFrame({"security_id": [f"id{i:03}" for i in range(100)], "score": range(100), "sector": "Energy"})
    stocks.loc[98:, "score"] = 99
    stocks.loc[95:, "sector"] = "Utilities"
    arms = forward.select(stocks.iloc[::-1], {"XLE": 0.03, "XLU": 0})
    assert arms["unfiltered"].security_id.tolist() == ["id098", "id099", "id097", "id096", "id095"]
    assert arms["sector"].security_id.tolist() == ["id094", "id093", "id092", "id091", "id090"]
    bars = pd.DataFrame(
        [{"session": day, "ticker": t, "close": 10} for day in ["a", "b", "c"] for t in ["SPY", *forward.RULE["sector_etfs"].values()]]
    )
    bars = bars[~(bars.ticker.eq("SPY") & bars.session.eq("a"))]
    with pytest.raises(ValueError, match="exact ETF"):
        forward.sector_returns(bars, "a", "c")


def test_record_creation_is_once_only_and_on_time(tmp_path):
    path = tmp_path / "decision.json"
    with pytest.raises(ValueError, match="missed"):
        forward.save_json(path, {}, create_only=True, deadline=datetime.now(UTC) - timedelta(seconds=1))
    assert not path.exists()
    forward.save_json(path, {"first": True}, create_only=True)
    with pytest.raises(FileExistsError):
        forward.save_json(path, {"first": False}, create_only=True)
    assert json.loads(path.read_text()) == {"first": True}


def test_publication_receipt_pins_bytes_and_cannot_be_backdated(tmp_path, monkeypatch):
    clock = resolve_xnys_session_clock(pd.Timestamp("2026-11-27").date())
    observed = datetime(2026, 11, 29, 20, tzinfo=UTC)

    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return observed

    monkeypatch.setattr(forward, "datetime", FrozenDateTime)
    path = tmp_path / "decisions" / "2026-11-27.json"
    record = {
        "rule": forward.RULE,
        "source_manifest_sha256": "a" * 64,
        "decision_session": "2026-11-27",
        "published_at_utc": "2026-11-29T19:00:00+00:00",
        "entry": clock.next_tradable_open_utc.isoformat(),
    }
    forward.save_json(path, {"decision": record, "sha256": json_sha256(record)}, create_only=True)
    receipt = forward.publication_receipt(path, record, clock)
    receipt_path = tmp_path / "publications" / path.name
    original = receipt_path.read_bytes()
    assert receipt["decision_file_sha256"] == forward.file_sha256(path)
    assert receipt["decision_sha256"] == json_sha256(record)
    assert receipt["published_at_utc"] == observed.isoformat()
    observed = datetime(2026, 11, 30, 15, tzinfo=UTC)
    assert forward.publication_receipt(path, record, clock) == receipt
    assert receipt_path.read_bytes() == original
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="changed"):
        forward.publication_receipt(path, record, clock)
    receipt_path.unlink()
    with pytest.raises(ValueError, match="outside its entry window"):
        forward.publication_receipt(path, record, clock)
    assert not receipt_path.exists()


def test_standalone_cli_exits_retryably_when_another_job_owns_lease(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["shortlist_forward", "--root", str(tmp_path)])

    def busy(*args, **kwargs):
        raise HeavyJobBusyError("another heavy market-predictor job owns the workspace lease")

    monkeypatch.setattr("market_predictor.heavy_jobs.heavy_job_lease", busy)
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(forward.__file__, run_name="__main__")
    assert stopped.value.code == 75


def test_news_future_poison_and_missing_coverage():
    clock = resolve_xnys_session_clock(pd.Timestamp("2026-11-27").date())
    event = dict(
        security_id="issuer",
        event_session="2026-11-27",
        source_family="alpaca",
        title="After close",
        event_id="article",
        url="source",
        rx_1d=1.0,
        structured_catalyst="earnings",
        feature_available_at_utc="2026-11-27T18:01:00Z",
    )
    events = pd.DataFrame([event, {**event, "security_id": "other", "feature_available_at_utc": "2026-11-26T10:00:00Z"}])
    flags = forward.evidence(events, "2026-10-29", clock, "issuer", "unqueried")
    assert flags["events"] == [] and flags["provider_linked_news"] is None


def test_entry_missing_exit_pending_then_paired_returns(monkeypatch):
    entry = pd.Timestamp("2026-11-30T14:30:00Z")
    exit_time = pd.Timestamp("2026-12-14T14:30:00Z")
    flags = {
        "sector": "Energy",
        "sector_excess": 0.02,
        "sec_filing": True,
        "earnings_8k": False,
        "positive_earnings_reaction": False,
        "news_coverage": "queried",
        "provider_linked_news": True,
    }
    record = {
        "entry": entry.isoformat(),
        "exit": exit_time.isoformat(),
        "lists": {"sector": ["A", "B"], "unfiltered": ["A", "C"]},
        "picks": {s: dict(ticker=s, **flags) for s in "ABC"},
    }
    prev = {arm: {} for arm in forward.ARMS}
    prices = {s: {"entry": 100, "exit": end} for s, end in [("A", 110), ("B", 120), ("C", 90), ("benchmark:SPY", 105)]}
    assert outcomes.period(None, record, entry - timedelta(seconds=1), prev)["status"] == "pending_entry"
    monkeypatch.setattr(outcomes, "observed_prices", lambda *a: prices)
    assert outcomes.period(None, record, entry, prev)["status"] == "pending_exit"
    prices["benchmark:SPY"]["exit"] = None
    missing = outcomes.period(None, record, exit_time, prev)
    assert missing["missing"] == ["benchmark:SPY/exit"] and missing["comparisons"] is None
    prices["benchmark:SPY"]["exit"] = 105
    result = outcomes.period(None, record, exit_time, prev)
    assert result["stock_outcomes"]["A"]["paired_gross_contribution"] == 0
    assert sum(row["paired_gross_contribution"] for row in result["stock_outcomes"].values()) == pytest.approx(0.15)
    assert result["comparisons"] == pytest.approx(
        {"sector_minus_spy": 0.099, "sector_minus_unfiltered": 0.15, "unfiltered_minus_spy": -0.051}
    )
    groups = outcomes.summarize({"first": result})["stock_groups"]
    sec = next(r for r in groups if r["feature"] == "sec_filing")
    assert sec["issuer_decisions"] == 3 and sec["wins"] == 2
    assert outcomes.period(None, record, exit_time, None)["status"] == "incomplete_prior_rebalance"


def test_rebalance_retains_weight_drift_and_cash():
    prices = {"A": {"entry": 10, "exit": 20}, "B": {"entry": 10, "exit": 10, "merger": {"id": 1}}}
    first = outcomes.arm_result(["A", "B"], prices, {})
    assert first["drifted_weights"] == pytest.approx({"A": 2 / 3})
    second = outcomes.arm_result(["A"], prices, first["drifted_weights"])
    assert second["cost"] == pytest.approx(0.001 / 3)
    assert outcomes.arm_result([], {}, {})["net"] == 0


def test_entry_register_retains_pending_missing_and_renamed_symbols(tmp_path, monkeypatch):
    entry = pd.Timestamp("2026-11-30T14:30:00Z")
    record = {
        "rule": forward.RULE,
        "decision_session": "2026-11-27",
        "source_manifest_sha256": "a" * 64,
        "published_at_utc": "2026-11-29T19:00:00+00:00",
        "entry": entry.isoformat(),
        "exit": "2026-12-14T14:30:00Z",
        "picks": {"cik:one": {"ticker": "OLD"}, "cik:two": {"ticker": "TWO"}},
    }
    path = tmp_path / "decisions" / "2026-11-27.json"
    forward.save_json(path, {"decision": record, "sha256": json_sha256(record)}, create_only=True)
    class FrozenDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 29, 20, tzinfo=UTC)

    monkeypatch.setattr(forward, "datetime", FrozenDateTime)
    forward.publication_receipt(path, record, resolve_xnys_session_clock(pd.Timestamp("2026-11-27").date()))
    before = outcomes.evaluate(None, tmp_path, entry - timedelta(seconds=1))["periods"]["2026-11-27"]
    assert [row["status"] for row in before["entry_opens"]] == ["pending"] * 3
    prices = {
        "cik:one": {"entry": 21.25, "entry_ticker": "NEW"},
        "cik:two": {"entry": None, "entry_ticker": "TWO"},
        "benchmark:SPY": {"entry": None, "entry_ticker": "SPY"},
    }
    monkeypatch.setattr(outcomes, "observed_prices", lambda *args: prices)
    due = outcomes.evaluate(None, tmp_path, entry)["periods"]["2026-11-27"]
    first, second, spy = due["entry_opens"]
    assert first == {"decision_ticker": "OLD", "security_id": "cik:one", "entry_ticker": "NEW", "open_usd": 21.25, "status": "verified"}
    assert second["status"] == spy["status"] == "missing" and due["comparisons"] is None
    prices["cik:two"]["entry"], prices["benchmark:SPY"]["entry"] = 30, 520
    retry = outcomes.evaluate(None, tmp_path, entry + timedelta(days=1))["periods"]["2026-11-27"]
    assert retry["entry"] == entry.isoformat() and retry["status"] == "pending_exit"
    assert all(row["status"] == "verified" for row in retry["entry_opens"])


@pytest.mark.parametrize("receipt_state", ["missing", "late", "changed_bytes"])
def test_future_drafts_cannot_enter_results_even_with_sealed_outcome(tmp_path, monkeypatch, receipt_state):
    day = "2026-12-11"
    clock = resolve_xnys_session_clock(pd.Timestamp(day).date())
    record = {
        "rule": forward.RULE, "decision_session": day, "source_manifest_sha256": "a" * 64,
        "published_at_utc": "2026-12-12T19:00:00+00:00", "entry": clock.next_tradable_open_utc.isoformat(),
        "exit": "2026-12-29T14:30:00+00:00", "picks": {},
    }
    path = tmp_path / "decisions" / f"{day}.json"
    forward.save_json(path, {"decision": record, "sha256": json_sha256(record)}, create_only=True)
    sealed = tmp_path / "outcomes" / path.name
    forward.save_json(sealed, {"unreviewed": True}, create_only=True)
    original_sealed = sealed.read_bytes()
    if receipt_state != "missing":
        class FrozenDateTime(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 12, 12, 20, tzinfo=UTC)

        monkeypatch.setattr(forward, "datetime", FrozenDateTime)
        receipt = forward.publication_receipt(path, record, clock)
        if receipt_state == "late":
            receipt["published_at_utc"] = (clock.next_tradable_open_utc + timedelta(seconds=1)).isoformat()
            forward.save_json(tmp_path / "publications" / path.name, {"publication": receipt, "sha256": json_sha256(receipt)})
        else:
            path.write_bytes(path.read_bytes() + b"\n")
    monkeypatch.setattr(outcomes, "period", lambda *args: pytest.fail("unpublished basket reached price evaluation"))
    report = outcomes.evaluate(None, tmp_path, clock.next_tradable_open_utc + timedelta(seconds=1))
    assert report["periods"][day]["status"] == "missed_publication"
    assert report["periods"][day]["comparisons"] is None
    assert report["summary"]["completed_pairs"] == 0
    assert sealed.read_bytes() == original_sealed
    if receipt_state == "missing":
        assert not (tmp_path / "publications" / path.name).exists()


def test_original_exception_is_exact_and_valid_sealed_outcome_is_preserved(tmp_path, monkeypatch):
    key = "2026-11-27"
    record = {
        "rule": forward.RULE, "entry": "2026-11-30T14:30:00+00:00", "exit": "2026-12-14T14:30:00+00:00", "picks": {},
    }
    path = tmp_path / "decisions" / f"{key}.json"
    forward.save_json(path, {"decision": record, "sha256": json_sha256(record)}, create_only=True)
    monkeypatch.setattr(outcomes, "FIRST_DECISION_FILE_SHA256", forward.file_sha256(path))
    monkeypatch.setattr(outcomes, "FIRST_DECISION_SHA256", json_sha256(record))
    result = {
        "status": "complete", "entry": record["entry"], "exit": record["exit"], "prices": {},
        "comparisons": {"sector_minus_unfiltered": 0}, "stock_outcomes": {}, "spy": 0,
        "arms": {arm: {"net": 0, "drifted_weights": {}} for arm in forward.ARMS},
    }
    sealed = tmp_path / "outcomes" / path.name
    forward.save_json(sealed, {"decision_sha256": json_sha256(record), "sha256": json_sha256(result), "period": result}, create_only=True)
    original = sealed.read_bytes()
    now = pd.Timestamp("2026-12-14T15:00:00Z")
    report = outcomes.evaluate(None, tmp_path, now)
    assert report["periods"][key]["status"] == "complete" and report["summary"]["completed_pairs"] == 1
    assert sealed.read_bytes() == original
    path.write_bytes(path.read_bytes() + b"\n")
    assert outcomes.evaluate(None, tmp_path, now)["periods"][key]["status"] == "missed_publication"
    assert sealed.read_bytes() == original
