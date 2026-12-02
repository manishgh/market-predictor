"""Unit tests for Step 5h: prospective forward-score & OPRA option maturation evaluator."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pydantic import SecretStr

from market_predictor.config import Settings
from market_predictor.core.errors import ArtifactIntegrityError
from market_predictor.research_lane import forward_record
from market_predictor.research_lane.forward_evaluate import evaluate_forward_scores
from market_predictor.research_lane.forward_record import FORWARD_RECORD_DIRECTORY
from market_predictor.research_lane.panel import ResearchPanel, SealedPeriodError, file_sha256


def _write_roster(root: Path, spans: list[tuple[str, str, str, str]]) -> None:
    path = root / "data/research/research_lane/wider_us_universe/roster_spans.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(spans, columns=["cik", "ticker", "valid_from", "valid_to"]).to_parquet(path, index=False)


def _publish_base_candidate(root: Path, days: list[str], idx: int, tickers: list[str]) -> None:
    import numpy as np

    from market_predictor.research_lane.prospective_contracts import (
        FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
        build_payload_artifacts_manifest,
    )

    spec = next(s for s in FROZEN_PROSPECTIVE_CANDIDATE_SPECS if s.candidate_id == "mid_small_bn_sec_xgb_10d")
    source = {"sec_xgb_model": {
        "model_scored": True, "manifest_sha256": spec.expected_model_manifest_sha256,
        "feature_contract_sha256": spec.expected_feature_contract_sha256,
    }}
    parent = root / FORWARD_RECORD_DIRECTORY
    day = days[idx]
    scores = pd.DataFrame({
        "security_id": [f"cik:{i + 1:010d}" for i in range(30)], "ticker": tickers,
        "sector": "Tech", "session_date": day, spec.score_column: range(30), "sec_submissions_sha256": "a" * 64,
    })
    holdings, summary = forward_record.build_snapshot_decision_holdings(
        scores, panel_sessions=np.asarray(days[:idx + 1], dtype="datetime64[D]"), dest_parent=parent,
        candidate_specs=(spec,), catalyst_summary=source,
    )
    folder = parent / day
    folder.mkdir(parents=True)
    scores.to_parquet(folder / "scores.parquet", index=False)
    holdings.to_parquet(folder / "holdings.parquet", index=False)
    (folder / "_manifest.json").write_text(json.dumps({
        "scored_session": day, "record_mode": "prospective", "published_at_utc": f"{day}T22:00:00Z",
        "payload_artifacts": build_payload_artifacts_manifest(folder), "decision_holdings_summary": summary,
        "frozen_prospective_candidates": [spec.to_dict()], "catalyst_summary": source,
    }), encoding="utf-8")


def test_dated_holding_prices_survive_rename_reuse_and_later_rebalance(tmp_path: Path) -> None:
    days = pd.bdate_range("2026-07-13", periods=22).strftime("%Y-%m-%d").tolist()
    symbols = [f"T{i:02d}" for i in range(29)] + ["OLD"]
    stable = [(str(i + 1), ticker, days[0], days[-1]) for i, ticker in enumerate(symbols[:-1])]
    old_span = ("30", "OLD", days[0], days[5])
    new_span = ("30", "NEW", days[6], days[-1])
    reused = ("31", "OLD", days[6], days[-1])
    _write_roster(tmp_path, [*stable, old_span, new_span, reused])

    def fetch(tickers: tuple[str, ...], *args: Any, **kwargs: Any) -> pd.DataFrame:
        rows = []
        for i, day in enumerate(days):
            prices = {"OLD": 100 if i < 6 else 700, "NEW": 900 if i < 6 else 120}
            for ticker in sorted(set(tickers) | {"SPY"}):
                price = prices.get(ticker, 100)
                rows.append((day, ticker, price, price))
        return pd.DataFrame(rows, columns=["session", "ticker", "open", "close"])

    def grade(label: str) -> dict[str, Any]:
        cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
        with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", side_effect=fetch), patch(
            "market_predictor.research_lane.forward_evaluate.guard"
        ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
            result = evaluate_forward_scores(root=tmp_path, output=Path(label), as_of_date=date.fromisoformat(days[-1]),
                                             horizons=(10,), settings=cfg)
        report = json.loads((tmp_path / result["output"] / "report.json").read_text(encoding="utf-8"))
        return report["pooled_candidates_by_horizon"]["10"]["mid_small_bn_sec_xgb_10d"]

    _publish_base_candidate(tmp_path, days, 0, symbols)
    first = grade("first")["by_snapshot"][0]
    assert first["portfolio_gross_return"] == pytest.approx(0.20 / 3)
    assert first["holding_prices"]["cik:0000000030"] == {
        "entry_ticker": "OLD", "entry_open": 100, "exit_ticker": "NEW", "exit_open": 120,
    }
    _publish_base_candidate(tmp_path, days, 10, [*symbols[:-1], "NEW"])
    both = grade("both")["by_snapshot"]
    assert len(both) == 2
    assert both[0] == first
    assert both[1]["portfolio_gross_return"] == pytest.approx(0.0)

    for label, spans, leg in [
        ("missing", [old_span, reused], "exit"),
        ("two_owners", [old_span, new_span, reused, ("31", "NEW", days[6], days[-1])], "exit"),
        ("two_tickers", [old_span, new_span, reused, ("30", "EXTRA", days[0], days[5])], "entry"),
    ]:
        _write_roster(tmp_path, [*stable, *spans])
        candidate = grade(label)
        period = candidate["by_snapshot"][0]
        assert not period["period_complete"]
        assert candidate["compounded_net_20bps"] is None
        assert period["portfolio_gross_return"] is None
        assert period["unresolved_identity_legs"] == [
            {"security_id": "cik:0000000030", "leg": leg, "session": days[1 if leg == "entry" else 11]}
        ]


def test_xnys_holding_dates_and_missing_spy_opens(tmp_path: Path) -> None:
    # Labor Day (Monday) and two weekends fall in the September 4 decision window.
    decision, entry, exit_day = "2026-09-04", "2026-09-08", "2026-09-22"
    days = pd.bdate_range(decision, "2026-09-23").strftime("%Y-%m-%d").tolist()
    tickers = [f"T{i:02d}" for i in range(30)]
    _write_roster(tmp_path, [(str(i + 1), tk, decision, days[-1]) for i, tk in enumerate(tickers)])
    _publish_base_candidate(tmp_path, days, 0, tickers)
    bars = pd.DataFrame([
        (day, tk, price, price + 1)
        for i, day in enumerate(days) if day != "2026-09-07" for tk in ["SPY", *tickers]
        for price in [100 + i if tk == "SPY" else 200 + i]
    ], columns=["session", "ticker", "open", "close"])
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))

    def grade(label: str, clock: str, missing: tuple[str, ...] = ()) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any]]:
        prices = bars.loc[~((bars["ticker"] == "SPY") & bars["session"].isin(missing))]
        with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=prices), patch(
            "market_predictor.research_lane.forward_evaluate.datetime", wraps=datetime
        ) as frozen, patch("market_predictor.research_lane.forward_evaluate.guard"), patch.dict(
            "os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}
        ):
            frozen.now.return_value = datetime.fromisoformat(clock)
            day = None if label.startswith("before") else date.fromisoformat(clock[:10])
            result = evaluate_forward_scores(root=tmp_path, as_of_date=day, horizons=(10,), output=Path(label), settings=cfg)
        report = json.loads((tmp_path / result["output"] / "report.json").read_text(encoding="utf-8"))
        if label == "missing_close":
            signal_stats = report["pooled_signals_by_horizon"]["10"]["score_mid_small_bn_sec_xgb_10d"]
            assert signal_stats["mean_spy_return"] is None and signal_stats["mean_top10_net_minus_spy"] is None
            assert signal_stats["mean_top10_net_20bps"] is not None
        row, = report["candidate_rebalance_schedule"]
        assert (row["entry_session"], row["exit_session"]) == (entry, exit_day)
        return row, report["pooled_candidates_by_horizon"].get("10", {}).get("mid_small_bn_sec_xgb_10d"), report["maturation_schedule"][0]

    after = "2026-09-23T22:00:00+00:00"
    complete, portfolio, signal = grade("complete", after)
    assert portfolio and complete["status"] == "matured_complete"
    first = portfolio["by_snapshot"][0]
    assert first["spy_return"] == pytest.approx(112 / 102 - 1)
    assert first["portfolio_gross_return"] == pytest.approx(212 / 202 - 1)
    assert signal["exit_session"] == "2026-09-21"
    assert grade("gap", after, ("2026-09-11",)) == (complete, portfolio, signal)
    assert grade("missing_decision", after, (decision,)) == (complete, portfolio, signal)
    for leg, day in [("entry_open", entry), ("exit_open", exit_day)]:
        row, inc, _ = grade(leg, after, (day,))
        assert row["status"] == "matured_incomplete_benchmark"
        assert row["missing_spy_legs"] == {leg: day}
        assert inc and not inc["portfolio_complete"] and inc["compounded_net_excess_vs_spy"] is None
    row, _, _ = grade("before_entry", entry + "T13:29:59+00:00", (entry,))
    assert row["status"] == "pending_entry_bar"
    row, _, _ = grade("after_entry", entry + "T13:30:01+00:00", (entry,))
    assert row["status"] == "incomplete_benchmark" and row["missing_spy_legs"] == {"entry_open": entry}
    row, _, _ = grade("before_exit", exit_day + "T13:29:59+00:00", (exit_day,))
    assert row["status"] == "pending_maturation"
    row, inc, _ = grade("after_exit", exit_day + "T13:30:01+00:00", (exit_day,))
    assert row["status"] == "matured_incomplete_benchmark" and inc
    _, _, signal = grade("before_close", "2026-09-21T19:59:59+00:00")
    assert signal["status"] == "pending_maturation"
    _, _, signal = grade("missing_close", after, ("2026-09-21",))
    assert signal["status"] == "matured_incomplete_benchmark" and signal["missing_spy_legs"] == {"exit_close": "2026-09-21"}


def _write_snapshot(
    base_dir: Path,
    snap_date: str,
    *,
    backwardation: bool,
    veto_last: bool = False,
    published_at_utc: str | None = None,
    record_mode: str = "prospective",
) -> None:
    snap_dir = base_dir / snap_date
    snap_dir.mkdir(parents=True, exist_ok=True)
    # 12 stocks S00..S11 where S00 has highest score_beta_neutral_price_12 & score_r2_opra_conditioned
    rows = []
    for idx in range(12):
        sc = 0.5 - (idx / 11.0)
        is_veto = veto_last and idx == 11
        rows.append({
            "session_date": snap_date,
            "security_id": f"ticker:S{idx:02d}",
            "sector": "Tech",
            "close_adjusted": 100.0,
            "score_price_equal_12": sc,
            "score_beta_neutral_price_12": sc,
            "score_r2_opra_conditioned": sc,
            "score_reversal_short": -sc,
            "score_reversal_skew_vetoed": None if is_veto else -sc,
            "falling_knife_put_skew_veto": is_veto,
            "catalyst_shock_to_straddle": 1.40 if idx == 0 else 0.30,
        })
    cast(Any, pq).write_table(pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False), snap_dir / "scores.parquet")
    default_pub = f"{snap_date}T22:00:00+00:00"
    pub = published_at_utc if published_at_utc is not None else default_pub
    manifest = {
        "scored_session": snap_date,
        "record_mode": record_mode,
        "published_at_utc": pub,
        "recorded_at_utc": pub,
        "options_summary": {
            "opra_enabled": True,
            "benchmark_observation_kind": "synchronized_close",
            "opra_regime": "backwardation" if backwardation else "contango",
            "opra_backwardation": backwardation,
            "spy_iv_term_30_90": 1.08 if backwardation else 0.94,
            "qqq_iv_term_30_90": 1.05 if backwardation else 0.95,
        },
    }
    (snap_dir / "_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_forward_evaluator_maturation_vs_pending_and_sealed_guard(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    fdir = tmp_path / FORWARD_RECORD_DIRECTORY
    _write_snapshot(fdir, "2026-11-16", backwardation=False, veto_last=True)
    _write_snapshot(fdir, "2026-11-19", backwardation=True, veto_last=False)
    _write_snapshot(fdir, "2026-11-20", backwardation=False, veto_last=False)

    # Sealed as_of_date <= 2026-07-08 must raise SealedPeriodError immediately
    with pytest.raises(SealedPeriodError):
        evaluate_forward_scores(root=tmp_path, as_of_date=date(2025, 12, 15), settings=cfg)

    sessions = ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
    bar_rows = []
    for s_idx, s_day in enumerate(sessions):
        bar_rows.append({"ticker": "SPY", "session": s_day, "open": 500.0 + s_idx, "close": 501.0 + s_idx})
        for stk_i in range(12):
            # S00 rises strongly (+4%/day), S11 falls (-3%/day, confirming falling-knife veto!)
            drift = 0.04 - (stk_i * 0.006)
            px_o = 100.0 * ((1.0 + drift) ** s_idx)
            px_c = px_o * (1.0 + drift)
            bar_rows.append({"ticker": f"S{stk_i:02d}", "session": s_day, "open": px_o, "close": px_c})
    fake_bars = pd.DataFrame(bar_rows)

    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=fake_bars), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        res = evaluate_forward_scores(
            root=tmp_path,
            as_of_date=date(2026, 11, 20),
            horizons=(1, 3, 10),
            settings=cfg,
        )

    # 2026-11-16 matures h=1, h=3 (h=10 pending); 2026-11-19 matures h=1 (h=3,10 pending); 2026-11-20 has 0 matured (pending_entry_bar)
    assert res["snapshots_total"] == 3
    assert res["matured_pairs"] == 3
    assert res["pending_pairs"] == 6

    report = json.loads((tmp_path / res["output"] / "report.json").read_text(encoding="utf-8"))
    assert report["sealed_holdout_untouched"] is True
    # Positive cross-sectional IC because S00..S11 scores match monotonic positive-to-negative returns
    sig_1d = report["pooled_signals_by_horizon"]["1"]["score_r2_opra_conditioned"]
    assert sig_1d["matured_dates"] == 2
    assert sig_1d["mean_rank_ic"] > 0.90
    assert sig_1d["mean_top10_net_minus_spy"] > 0.02

    # Bare legacy snapshots without `frozen_prospective_candidates` or `holdings.parquet` record explicit rejection (`R6`)
    assert report["pooled_candidates_by_horizon"] == {}
    assert len(report["candidate_abstentions_and_rejections"]) == 3
    assert all(r["status"] == "no_frozen_candidates_declared" for r in report["candidate_abstentions_and_rejections"])

    # Vetoed stock S11 on 2026-11-16 underperformed SPY (`vetoed_mean_excess_vs_spy < 0`), while shock>straddle S00 beat SPY!
    diag_nov16_1d = next(
        d for d in report["opra_diagnostics"] if d["snapshot_date"] == "2026-11-16" and d["horizon_sessions"] == 1
    )
    assert diag_nov16_1d["vetoed_count"] == 1
    assert float(diag_nov16_1d["vetoed_mean_excess_vs_spy"]) < -0.02
    assert diag_nov16_1d["shock_gt_straddle_count"] == 1
    assert float(diag_nov16_1d["shock_gt_straddle_mean_excess_vs_spy"]) > 0.02


def test_r1_post_entry_and_retrospective_replay_snapshots_rejected_from_prospective_pool(tmp_path: Path) -> None:
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    fdir = tmp_path / FORWARD_RECORD_DIRECTORY
    # 2026-11-18 recorded AFTER 2026-11-19 09:30 ET (14:30 UTC) open -> must be flagged recorded_after_entry & excluded!
    _write_snapshot(
        fdir,
        "2026-11-18",
        backwardation=False,
        published_at_utc="2026-11-19T17:13:57+00:00",
        record_mode="prospective",
    )
    # 2026-11-19 recorded as retrospective_replay -> excluded from prospective pool even if timestamp precedes open!
    _write_snapshot(
        fdir,
        "2026-11-19",
        backwardation=False,
        published_at_utc="2026-11-19T22:00:00+00:00",
        record_mode="retrospective_replay",
    )

    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars") as mock_bars, patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        res = evaluate_forward_scores(
            root=tmp_path,
            as_of_date=date(2026, 11, 20),
            horizons=(1,),
            settings=cfg,
        )
        # Zero admitted prospective snapshots -> zero bar fetches & zero matured pairs!
        assert mock_bars.call_count == 0
        assert res["snapshots_recorded_after_entry_dates"] == ["2026-11-18"]
        assert res["matured_pairs"] == 0
        assert res["rejected_pairs"] == 2
        doc = json.loads((tmp_path / res["output"] / "report.json").read_text(encoding="utf-8"))
        assert doc["pooled_signals_by_horizon"] == {}


def test_replay_mode_keeps_live_snapshots_out_of_diagnostic_results(tmp_path: Path) -> None:
    fdir = tmp_path / FORWARD_RECORD_DIRECTORY
    _write_snapshot(fdir, "2026-11-18", backwardation=False)
    _write_snapshot(fdir, "2026-11-19", backwardation=False, record_mode="retrospective_replay")
    bars = pd.DataFrame([
        {"ticker": "SPY", "session": day, "open": 100.0, "close": 100.0}
        for day in ["2026-11-18", "2026-11-19", "2026-11-20"]
    ])
    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=bars), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        result = evaluate_forward_scores(
            root=tmp_path, as_of_date=date(2026, 11, 20), horizons=(1,), allow_retrospective_replay=True,
            settings=Settings(_env_file=None),
        )
    report = json.loads((tmp_path / result["output"] / "report.json").read_text(encoding="utf-8"))
    assert report["snapshot_dates"] == ["2026-11-19"]
    assert report["evaluation_mode"] == "retrospective_replay"


def test_r1_retained_november_snapshots_stay_untouched_and_zero_qualify_for_sec_model(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    real_records = repo_root / FORWARD_RECORD_DIRECTORY
    if not real_records.is_dir():
        pytest.skip("retained forward_records not present in checkout")

    expected_days = ("2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20")
    pre_hashes: dict[str, str] = {}
    for d_str in expected_days:
        for fname in ("_manifest.json", "scores.parquet"):
            fpath = real_records / d_str / fname
            assert fpath.is_file(), f"missing retained snapshot file {fpath}"
            pre_hashes[f"{d_str}/{fname}"] = file_sha256(fpath)

    # Evaluate retained snapshots into a scratch output folder under tmp_path without touching repo data!
    # Copy retained bytes read-only into tmp_path's forward_records to avoid writing anything under repo_root,
    # while ALSO running audit_snapshot_admission directly on `real_records` to verify real paths & preserve bytes.
    from market_predictor.research_lane.prospective_contracts import audit_snapshot_admission

    audits = []
    for d_str in expected_days:
        s_dir = real_records / d_str
        s_df = cast(Any, pq).read_table(s_dir / "scores.parquet", use_threads=False).to_pandas()
        m_js = json.loads((s_dir / "_manifest.json").read_text(encoding="utf-8"))
        audits.append(audit_snapshot_admission(s_dir, s_df, m_js))

    after_entry = [a["snapshot_date"] for a in audits if a["clock_status"] == "recorded_after_entry"]
    before_entry = [a["snapshot_date"] for a in audits if a["published_before_entry"]]
    sec_qualified = [a["snapshot_date"] for a in audits if a["qualifies_for_persisted_sec_model"]]

    assert after_entry == ["2026-11-16", "2026-11-17", "2026-11-18"]
    assert before_entry == ["2026-11-19", "2026-11-20"]
    assert sec_qualified == []
    assert all(a["unknown_sector_rows"] == 1000 for a in audits)

    # Verify original retained bytes are 100% untouched
    for d_str in expected_days:
        for fname in ("_manifest.json", "scores.parquet"):
            assert file_sha256(real_records / d_str / fname) == pre_hashes[f"{d_str}/{fname}"]
    _ = datetime(2026, 11, 20, tzinfo=UTC)


def test_r9_edited_score_file_rejected_and_swapped_model_cannot_be_graded_under_original_identity(
    tmp_path: Path,
) -> None:
    import numpy as np

    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    sessions = pd.bdate_range("2026-07-15", "2026-11-19").to_numpy().astype("datetime64[D]")
    n_s, n_c = len(sessions), 6
    close = np.full((n_s, n_c), 60.0, dtype=np.float32) * np.linspace(1.0, 1.12, n_s, dtype=np.float32)[:, None]
    spy_c = np.full(n_s, 520.0, dtype=np.float32)
    panel = ResearchPanel(
        sessions=sessions,
        security_ids=tuple(f"cik:{i + 1:010d}" for i in range(n_c)),
        open=close,
        high=close * np.float32(1.01),
        low=close * np.float32(0.99),
        close=close,
        volume=np.full((n_s, n_c), 8e5, dtype=np.float32),
        eligible=np.ones((n_s, n_c), dtype=bool),
        sector=np.zeros((n_s, n_c), dtype=np.int16),
        sector_names=("Industrials",),
        spy_open=spy_c,
        spy_close=spy_c,
        qqq_open=spy_c,
        qqq_close=spy_c,
        development_end=date(2026, 11, 19),
        load_report={},
    )
    with patch(
        "market_predictor.research_lane.forward_record._fetch_live_prospective_panel",
        return_value=panel,
    ), patch("market_predictor.research_lane.forward_record.guard"), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        m_first = forward_record.record_forward_scores(
            root=tmp_path,
            as_of_date=date(2026, 11, 19),
            live_prospective=True,
            include_live_catalysts=False,
            include_live_options=False,
            skip_existing=True,
            settings=cfg,
            clock_fn=lambda: datetime(2026, 11, 19, 22, 0, tzinfo=UTC),
        )
        assert m_first["status"] == "recorded"
        assert "scores.parquet" in m_first["payload_artifacts"]

        # 1. Identical --skip-existing retry succeeds once cleanly
        m_retry = forward_record.record_forward_scores(
            root=tmp_path,
            as_of_date=date(2026, 11, 19),
            live_prospective=True,
            include_live_catalysts=False,
            include_live_options=False,
            skip_existing=True,
            settings=cfg,
            clock_fn=lambda: datetime(2026, 11, 19, 22, 5, tzinfo=UTC),
        )
        assert m_retry["status"] == "already_recorded"

        # 2. Editing scores.parquet (valid Parquet, altered score value) MUST raise ArtifactIntegrityError on BOTH
        #    record_forward_scores(--skip-existing) AND evaluate_forward_scores!
        scores_pq = tmp_path / FORWARD_RECORD_DIRECTORY / "2026-11-19" / "scores.parquet"
        orig_pq_bytes = scores_pq.read_bytes()
        tampered_df = cast(Any, pq).read_table(scores_pq, use_threads=False).to_pandas()
        tampered_df.loc[0, "score_price_equal_12"] = 0.999999
        cast(Any, pq).write_table(pa.Table.from_pandas(tampered_df, preserve_index=False), scores_pq)

        with pytest.raises(ArtifactIntegrityError):
            forward_record.record_forward_scores(
                root=tmp_path,
                as_of_date=date(2026, 11, 19),
                live_prospective=True,
                include_live_catalysts=False,
                include_live_options=False,
                skip_existing=True,
                settings=cfg,
                clock_fn=lambda: datetime(2026, 11, 19, 22, 10, tzinfo=UTC),
            )
        with pytest.raises(ArtifactIntegrityError):
            evaluate_forward_scores(
                root=tmp_path,
                as_of_date=date(2026, 11, 20),
                horizons=(1,),
                settings=cfg,
            )

        # Restore valid scores.parquet, then simulate a snapshot claiming a DIFFERENT valid model manifest SHA-256:
        # audit_snapshot_admission must reject it (`model_manifest_sha256_mismatch`) under original candidate identity!
        scores_pq.write_bytes(orig_pq_bytes)
        from market_predictor.research_lane.prospective_contracts import audit_snapshot_admission

        snap_dir = tmp_path / FORWARD_RECORD_DIRECTORY / "2026-11-19"
        man_doc = json.loads((snap_dir / "_manifest.json").read_text(encoding="utf-8"))
        man_doc["catalyst_summary"] = {
            "sec_xgb_model": {
                "model_scored": True,
                "manifest_sha256": "f" * 64,
                "feature_contract_sha256": "d244cea55bde7b79c22167da6bc83ad315f5165b33fbb3a39826b32d022b868e",
            }
        }
        valid_df = cast(Any, pq).read_table(scores_pq, use_threads=False).to_pandas()
        valid_df["score_mid_small_bn_sec_xgb_10d"] = 0.15
        aud = audit_snapshot_admission(snap_dir, valid_df, man_doc)
        assert aud["qualifies_for_persisted_sec_model"] is False
        reasons = aud["candidate_admissions"]["mid_small_bn_sec_xgb_10d"]["rejection_reasons"]
        assert any("model_manifest_sha256_mismatch" in r for r in reasons)


def test_r5_removing_highest_ranked_exit_preserves_selected_holdings_and_marks_incomplete(tmp_path: Path) -> None:
    """Reproduce the 20-stock `-50%` vs `+1%` example: missing top exit never replaces holding or fabricates `+0.8%` (`R5`)."""
    import numpy as np

    from market_predictor.research_lane.forward_evaluate import _score_single_signal_cohort
    from market_predictor.research_lane.prospective_contracts import (
        PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
        PERSISTED_SEC_MODEL_MANIFEST_SHA256,
    )

    sids = tuple(f"cik:{i + 1:010d}" for i in range(30))
    # First test exact 20-stock cohort: S00 = -50%, S01..S19 = +1%
    sids_20 = sids[:20]
    sig_20 = np.linspace(0.5, -0.5, 20, dtype=np.float64)
    rets_complete = np.full(20, 0.01, dtype=np.float64)
    rets_complete[0] = -0.50

    res_ok = _score_single_signal_cohort(sig_20, rets_complete, 0.005, security_ids=sids_20)
    assert res_ok is not None
    assert res_ok["top10_complete"] is True
    assert res_ok["selected_security_ids"] == ["cik:0000000001", "cik:0000000002"]
    assert res_ok["top10_gross_return"] == pytest.approx(-0.245, abs=1e-12)
    assert res_ok["top10_net_20bps_return"] == pytest.approx(-0.247, abs=1e-12)

    # Remove ONLY the highest-scored stock's future exit (`NaN`):
    # Selected identities MUST stay `["cik:0000000001", "cik:0000000002"]` and cohort return MUST be `None` (`incomplete`)!
    rets_missing_top = rets_complete.copy()
    rets_missing_top[0] = np.nan
    res_inc = _score_single_signal_cohort(sig_20, rets_missing_top, 0.005, security_ids=sids_20)
    assert res_inc is not None
    assert res_inc["selected_security_ids"] == ["cik:0000000001", "cik:0000000002"]
    assert res_inc["top10_complete"] is False
    assert res_inc["selected_unresolved_outcomes"] == 1
    assert res_inc["top10_gross_return"] is None
    assert res_inc["top10_net_20bps_return"] is None
    assert res_inc["rank_ic_scope"] == "observed_subset_diagnostic"
    assert res_inc["observed_subset_rank_ic"] is not None

    # Also verify `build_snapshot_decision_holdings` freezes target weights (`3` stocks of `30` = `1/3` each) from decision inputs only!
    scores_df = pd.DataFrame({
        "session_date": ["2026-11-20"] * 30,
        "security_id": list(sids),
        "ticker": [f"T{i:02d}" for i in range(30)],
        "sector": ["Industrials"] * 30,
        "score_mid_small_bn_sec_xgb_10d": np.linspace(0.5, -0.5, 30),
        "score_mid_small_bn_sec_xgb_21d": np.linspace(0.5, -0.5, 30),
        "score_mid_small_bn_sec_xgb_opra_10d": [None] * 30,
    })
    h_df, h_sum = forward_record.build_snapshot_decision_holdings(
        scores_df,
        panel_sessions=np.asarray(["2026-11-20"], dtype="datetime64[D]"),
        dest_parent=tmp_path,
        options_summary=None,
        catalyst_summary={
            "sec_xgb_model": {
                "model_scored": True,
                "manifest_sha256": PERSISTED_SEC_MODEL_MANIFEST_SHA256,
                "feature_contract_sha256": PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
            }
        },
    )
    c10 = h_df.loc[h_df["candidate_id"] == "mid_small_bn_sec_xgb_10d"].reset_index(drop=True)
    assert not bool(c10["abstained"].any())
    assert c10["security_id"].tolist() == ["cik:0000000001", "cik:0000000002", "cik:0000000003"]
    assert np.allclose(c10["target_weight"].to_numpy(dtype=np.float64), 1.0 / 3.0)
    # OPRA candidate abstains with explicit reason because OPRA was not collected
    copra = h_df.loc[h_df["candidate_id"] == "mid_small_bn_sec_xgb_opra_10d"].iloc[0]
    assert bool(copra["abstained"]) is True
    assert "opra_observation_not_synchronized_close" in str(copra["abstain_reason"])
    assert h_sum["mid_small_bn_sec_xgb_10d"]["selected_equities"] == 3


def test_r6_batch_vs_forward_policy_parity_across_consecutive_rebalances(tmp_path: Path) -> None:
    """Verify batch `benchmark_tilt` and `forward_evaluate` agree to `1e-12` across consecutive `10d` rebalances (`R6`)."""
    import numpy as np

    from market_predictor.research_lane import benchmark_tilt, vol_regime
    from market_predictor.research_lane.prospective_contracts import (
        FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
        PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
        PERSISTED_SEC_MODEL_MANIFEST_SHA256,
        build_payload_artifacts_manifest,
    )

    # 35 business sessions strictly after 2026-07-08 so 3 contiguous 10d rebalances (rows 0, 10, 20 -> exits 11, 21, 31) mature!
    sess_dates = [d.date() for d in pd.bdate_range("2026-07-13", periods=35)]
    sess_np = np.asarray([d.isoformat() for d in sess_dates], dtype="datetime64[D]")
    n_s, n_c = len(sess_dates), 30
    rng = np.random.default_rng(20261122)

    close = (50.0 * np.cumprod(1.0 + rng.normal(0.0008, 0.015, size=(n_s, n_c)), axis=0)).astype(np.float32)
    open_px = (close * (1.0 + rng.normal(0.0, 0.004, size=(n_s, n_c)))).astype(np.float32)
    spy_o = (520.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.008, size=n_s))).astype(np.float32)
    spy_c = (spy_o * np.float32(1.002)).astype(np.float32)

    cik_sids = tuple(f"cik:{i + 1:010d}" for i in range(n_c))
    tks = [f"M{i:02d}" for i in range(n_c)]
    _write_roster(tmp_path, [(sid[4:], tk, sess_dates[0].isoformat(), sess_dates[-1].isoformat())
                             for sid, tk in zip(cik_sids, tks, strict=True)])
    panel = ResearchPanel(
        sessions=sess_np,
        security_ids=cik_sids,
        open=open_px,
        high=np.maximum(open_px, close) * np.float32(1.01),
        low=np.minimum(open_px, close) * np.float32(0.99),
        close=close,
        volume=np.full((n_s, n_c), 1e6, dtype=np.float32),
        eligible=np.ones((n_s, n_c), dtype=bool),
        sector=np.tile((np.arange(n_c) % 4).astype(np.int16), (n_s, 1)),
        sector_names=("Tech", "Health", "Ind", "Fin"),
        spy_open=spy_o,
        spy_close=spy_c,
        qqq_open=spy_o,
        qqq_close=spy_c,
        development_end=sess_dates[-1],
        load_report={},
    )

    # Smoothly evolving cross-sectional signal so buffered hold-33% retains part of prior holdings and rotates part
    base_rank = np.linspace(0.5, -0.5, n_c, dtype=np.float64)
    sig_10 = np.zeros((n_s, n_c), dtype=np.float64)
    for r in range(n_s):
        sig_10[r] = base_rank + rng.normal(0.0, 0.22, size=n_c)
    sig_21 = sig_10 * 0.9

    # Batch reference: 10d standalone (`mid_small_bn_sec_xgb_10d`) AND 10d 90/10 OPRA R1 (`mid_small_bn_sec_xgb_opra_10d`)
    # Set contango on r_0 (`row 0`) & r_1 (`row 10`) (exercising 90/10 hysteresis + drift) and backwardation on r_2 (`row 20`)!
    is_back_arr = np.zeros(n_s, dtype=np.float64)
    is_back_arr[20] = 1.0

    win10 = benchmark_tilt.continuous_rebalance_windows(panel, first_row=0, horizon=10)
    assert win10.decision_rows.tolist() == [0, 10, 20]
    w_dec_10, _ = benchmark_tilt.build_skill_weights(panel, sig_10, win10.decision_rows, buffered=True, minimum_stocks=30)
    w_fill_10 = benchmark_tilt._apply_open_fills(w_dec_10, win10.tradable)
    batch_path_10 = benchmark_tilt.simulate_portfolio_path(w_fill_10, win10.stock_returns)

    sp_dummy_win = benchmark_tilt.ContinuousWindows(
        horizon=10,
        decision_rows=win10.decision_rows,
        entry_rows=win10.entry_rows,
        exit_rows=win10.exit_rows,
        years=win10.years,
        tradable=np.zeros((len(win10.decision_rows), 1), dtype=bool),
        stock_returns=np.zeros((len(win10.decision_rows), 1), dtype=np.float64),
        spy_returns=win10.spy_returns,
        unfilled_eligible_entries=0,
        missing_exit_fallbacks=0,
    )
    batch_r1_opra = vol_regime._simulate_r1_backwardation_to_spy(
        core_mode="core_spy",
        core_weight=0.90,
        sp_tilt_weights=None,
        mid_sat_weights=w_fill_10,
        is_backwardation_at_decisions=(is_back_arr[win10.decision_rows] > 0.5),
        sp_windows=sp_dummy_win,
        mid_windows=win10,
        horizon=10,
    )

    # Record the 3 rebalance snapshots (rows 0, 10, 20) using `build_snapshot_decision_holdings` + SHA-256 payload manifest!
    fdir = tmp_path / FORWARD_RECORD_DIRECTORY
    cat_sum = {
        "sec_xgb_model": {
            "model_scored": True,
            "manifest_sha256": PERSISTED_SEC_MODEL_MANIFEST_SHA256,
            "feature_contract_sha256": PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
        }
    }
    for r_row in (0, 10, 20):
        d_day = sess_dates[r_row]
        d_iso = d_day.isoformat()
        back_flag = r_row == 20
        opt_sum = {
            "opra_enabled": True,
            "benchmark_observation_kind": "synchronized_close",
            "opra_regime": "backwardation" if back_flag else "contango",
            "opra_backwardation": back_flag,
            "spy_iv_term_30_90": 1.12 if back_flag else 0.91,
            "qqq_iv_term_30_90": 1.09 if back_flag else 0.93,
        }
        s_df = pd.DataFrame({
            "session_date": [d_iso] * n_c,
            "security_id": list(cik_sids),
            "ticker": tks,
            "sector": [["Tech", "Health", "Ind", "Fin"][i % 4] for i in range(n_c)],
            "close_adjusted": close[r_row].astype(np.float64),
            "score_price_equal_12": sig_10[r_row],
            "score_beta_neutral_price_12": sig_10[r_row],
            "score_mid_small_bn_sec_xgb_10d": sig_10[r_row],
            "sec_submissions_sha256": ["a" * 64] * n_c,
            "score_mid_small_bn_sec_xgb_21d": sig_21[r_row],
            "score_mid_small_bn_sec_xgb_opra_10d": sig_10[r_row],
        })
        h_df, h_sum = forward_record.build_snapshot_decision_holdings(
            s_df,
            panel_sessions=sess_np[: r_row + 1],
            dest_parent=fdir,
            candidate_specs=FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
            options_summary=opt_sum,
            catalyst_summary=cat_sum,
        )
        s_dir = fdir / d_iso
        s_dir.mkdir(parents=True)
        cast(Any, pq).write_table(pa.Table.from_pandas(s_df, preserve_index=False), s_dir / "scores.parquet")
        cast(Any, pq).write_table(pa.Table.from_pandas(h_df, preserve_index=False), s_dir / "holdings.parquet")
        payload_art = build_payload_artifacts_manifest(s_dir)
        pub_str = f"{d_iso}T22:00:00+00:00"
        mf = {
            "scored_session": d_iso,
            "record_mode": "prospective",
            "published_at_utc": pub_str,
            "recorded_at_utc": pub_str,
            "frozen_prospective_candidates": [sp.to_dict() for sp in FROZEN_PROSPECTIVE_CANDIDATE_SPECS],
            "decision_holdings_summary": h_sum,
            "payload_artifacts": payload_art,
            "catalyst_summary": cat_sum,
            "options_summary": opt_sum,
        }
        (s_dir / "_manifest.json").write_text(json.dumps(mf), encoding="utf-8")

    bar_rows = []
    for s_idx, d_day in enumerate(sess_dates):
        d_s = d_day.isoformat()
        bar_rows.append({"ticker": "SPY", "session": d_s, "open": float(spy_o[s_idx]), "close": float(spy_c[s_idx])})
        for j, tk in enumerate(tks):
            bar_rows.append({"ticker": tk, "session": d_s, "open": float(open_px[s_idx, j]), "close": float(close[s_idx, j])})
    fake_bars = pd.DataFrame(bar_rows)

    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=fake_bars), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        eval_res = evaluate_forward_scores(
            root=tmp_path,
            as_of_date=sess_dates[-1],
            horizons=(1, 10, 21),
            settings=cfg,
        )

    rep = json.loads((tmp_path / eval_res["output"] / "report.json").read_text(encoding="utf-8"))
    # Candidate portfolios ONLY appear at their declared horizons (`10` and `21`), NEVER at `1`!
    assert "1" not in rep["pooled_candidates_by_horizon"]
    cand_10 = rep["pooled_candidates_by_horizon"]["10"]["mid_small_bn_sec_xgb_10d"]
    assert cand_10["portfolio_complete"] is True
    assert cand_10["matured_dates"] == 3
    assert cand_10["compounded_net_20bps"] == pytest.approx(
        benchmark_tilt._compounded_return(batch_path_10.net_returns_20bps), abs=1e-12,
    )
    assert cand_10["compounded_spy_return"] == pytest.approx(
        benchmark_tilt._compounded_return(win10.spy_returns), abs=1e-12,
    )

    for k, item in enumerate(cand_10["by_snapshot"]):
        assert item["one_way_turnover"] == pytest.approx(float(batch_path_10.one_way_turnovers[k]), abs=1e-12)
        assert item["portfolio_gross_return"] == pytest.approx(float(batch_path_10.gross_returns[k]), abs=1e-12)
        assert item["portfolio_net_20bps"] == pytest.approx(float(batch_path_10.net_returns_20bps[k]), abs=1e-12)
        assert item["spy_return"] == pytest.approx(float(win10.spy_returns[k]), abs=1e-12)
        # Verify filled holdings match batch `w_fill_10[k]` security-by-security!
        batch_held = {cik_sids[j]: float(w_fill_10[k, j]) for j in range(n_c) if w_fill_10[k, j] > 0.0}
        assert set(item["filled_holdings"].keys()) == set(batch_held.keys())
        for sid_k, w_val in batch_held.items():
            assert item["filled_holdings"][sid_k] == pytest.approx(w_val, abs=1e-12)

    # Also verify `mid_small_bn_sec_xgb_opra_10d` matches batch `vol_regime._simulate_r1_backwardation_to_spy`!
    cand_opra = rep["pooled_candidates_by_horizon"]["10"]["mid_small_bn_sec_xgb_opra_10d"]
    assert cand_opra["compounded_net_20bps"] == pytest.approx(float(batch_r1_opra["compounded_net_20bps"]), abs=1e-12)
    assert cand_opra["backwardation_dates"] == 1
    assert cand_opra["by_snapshot"][2]["opra_regime"] == "backwardation"
    assert cand_opra["by_snapshot"][2]["filled_holdings"] == {"benchmark:SPY": 1.0}

    # Verify signal diagnostics (`close[t+h]/open[t+1]-1`) remain distinct from portfolio exit (`open[t+h+1]/open[t+1]-1`)!
    sig_snap0_spy = rep["pooled_signals_by_horizon"]["10"]["score_mid_small_bn_sec_xgb_10d"]["by_snapshot"][0]["spy_return"]
    assert sig_snap0_spy != pytest.approx(cand_10["by_snapshot"][0]["spy_return"], abs=1e-6)


@pytest.mark.parametrize("invalid_evidence", ["model_hash", "opra_spec", "unknown_candidate", "duplicate_id", "sec_peer"])
def test_only_admitted_candidates_enter_matured_portfolios(tmp_path: Path, invalid_evidence: str) -> None:
    import numpy as np

    from market_predictor.research_lane.prospective_contracts import (
        FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
        build_payload_artifacts_manifest,
    )

    sessions = pd.bdate_range("2026-07-13", periods=12)
    day = sessions[0].date().isoformat()
    base, overlay = (s for s in FROZEN_PROSPECTIVE_CANDIDATE_SPECS if s.horizon_sessions == 10)
    tickers = [f"T{i:02d}" for i in range(30)]
    _write_roster(tmp_path, [(str(i + 1), tk, day, sessions[-1].date().isoformat()) for i, tk in enumerate(tickers)])
    scores = pd.DataFrame({
        "security_id": [f"cik:{i + 1:010}" for i in range(30)], "ticker": tickers, "sector": "Tech",
        "session_date": day, base.score_column: range(30), overlay.score_column: range(30),
        "sec_submissions_sha256": ["a" * 64] * 30,
    })
    if invalid_evidence == "sec_peer":
        scores.loc[0, "sec_submissions_sha256"] = None
    source = {"sec_xgb_model": {
        "model_scored": True, "manifest_sha256": base.expected_model_manifest_sha256,
        "feature_contract_sha256": base.expected_feature_contract_sha256,
    }}
    options = {"opra_enabled": True, "benchmark_observation_kind": "synchronized_close", "opra_regime": "contango"}
    parent = tmp_path / FORWARD_RECORD_DIRECTORY
    holdings, summary = forward_record.build_snapshot_decision_holdings(
        scores, panel_sessions=np.asarray([day], dtype="datetime64[D]"), dest_parent=parent,
        candidate_specs=(base, overlay), catalyst_summary=source, options_summary=options,
    )
    snap = parent / day
    snap.mkdir(parents=True)
    scores.to_parquet(snap / "scores.parquet", index=False)
    holdings.to_parquet(snap / "holdings.parquet", index=False)
    policy = overlay.to_dict()
    policies = [base.to_dict(), policy]
    if invalid_evidence == "model_hash":
        source["sec_xgb_model"]["manifest_sha256"] = "f" * 64
        expected_reason = "model_manifest_sha256_mismatch"
    elif invalid_evidence == "sec_peer":
        expected_reason = "unverified_sec_submissions_coverage"
    elif invalid_evidence == "duplicate_id":
        policies.append(overlay.to_dict())
        expected_reason = "duplicate_candidate_id"
    else:
        policy.pop("candidate_spec_sha256")
        if invalid_evidence == "opra_spec":
            policy["cost_bps"] = 25
            expected_reason = "candidate_spec_mismatch"
        else:
            policy["candidate_id"] = "unregistered_overlay"
            expected_reason = "candidate_admission_missing"
    (snap / "_manifest.json").write_text(json.dumps({
        "scored_session": day, "record_mode": "prospective", "published_at_utc": f"{day}T22:00:00Z",
        "payload_artifacts": build_payload_artifacts_manifest(snap), "decision_holdings_summary": summary,
        "frozen_prospective_candidates": policies, "catalyst_summary": source,
        "options_summary": options,
    }), encoding="utf-8")
    bars = pd.DataFrame([
        {"ticker": ticker, "session": d.date().isoformat(), "open": 100.0, "close": 100.0}
        for d in sessions for ticker in ["SPY", *tickers]
    ])
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=bars), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        result = evaluate_forward_scores(root=tmp_path, as_of_date=sessions[-1].date(), horizons=(10,), settings=cfg)
    report = json.loads((tmp_path / result["output"] / "report.json").read_text(encoding="utf-8"))
    rejected = {row["candidate_id"]: row for row in report["candidate_abstentions_and_rejections"]}
    expected_ids = {policy["candidate_id"]}
    if invalid_evidence in {"model_hash", "sec_peer"}:
        expected_ids.add(base.candidate_id)
    assert set(rejected) == expected_ids
    for candidate_id in expected_ids:
        assert expected_reason in rejected[candidate_id]["reason"]
        assert candidate_id not in report["pooled_candidates_by_horizon"].get("10", {})
        assert all(row["candidate_id"] != candidate_id for row in report["candidate_rebalance_schedule"])
    gates = report["prospective_promotion_gate"]["by_candidate"]
    assert gates[overlay.candidate_id]["matured_rebalances"] == 0
    if invalid_evidence in {"model_hash", "sec_peer"}:
        assert gates[base.candidate_id]["matured_rebalances"] == 0
    else:
        sibling = report["pooled_candidates_by_horizon"]["10"][base.candidate_id]
        assert sibling["matured_dates"] == 1
        assert sibling["compounded_net_20bps"] == pytest.approx(-0.001)


def test_r6_incomplete_candidate_definition_abstention_and_pre_entry_pending_status(tmp_path: Path) -> None:
    """Verify incomplete candidate specs, recorded abstentions, and pre-entry pending candidate status (`R6`, Item 8)."""
    import numpy as np

    from market_predictor.research_lane.prospective_contracts import (
        FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
        PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
        PERSISTED_SEC_MODEL_MANIFEST_SHA256,
        build_payload_artifacts_manifest,
    )

    fdir = tmp_path / FORWARD_RECORD_DIRECTORY
    sids = [f"cik:{i + 1:010d}" for i in range(30)]
    tks = [f"P{i:02d}" for i in range(30)]

    # 1. Snapshot 2026-11-16 with an INCOMPLETE legacy candidate dict (missing core_spy_weight, cost_bps, selection_rule)
    s16_dir = fdir / "2026-11-16"
    s16_dir.mkdir(parents=True)
    df16 = pd.DataFrame({
        "session_date": ["2026-11-16"] * 30,
        "security_id": sids,
        "ticker": tks,
        "sector": ["Tech"] * 30,
        "score_price_equal_12": np.linspace(0.5, -0.5, 30),
    })
    cast(Any, pq).write_table(pa.Table.from_pandas(df16, preserve_index=False), s16_dir / "scores.parquet")
    (s16_dir / "_manifest.json").write_text(
        json.dumps({
            "scored_session": "2026-11-16",
            "record_mode": "prospective",
            "published_at_utc": "2026-11-16T22:00:00+00:00",
            "payload_artifacts": build_payload_artifacts_manifest(s16_dir),
            "frozen_prospective_candidates": [
                {"candidate_id": "legacy_incomplete_r1", "horizon_sessions": 10},
            ],
        }),
        encoding="utf-8",
    )

    # 2. Eligible new prospective session 2026-11-20 published BEFORE Monday 2026-11-23 open:
    #    `mid_small_bn_sec_xgb_10d` & `21d` active, `mid_small_bn_sec_xgb_opra_10d` abstains (`opra_regime_unknown`)!
    s20_dir = fdir / "2026-11-20"
    s20_dir.mkdir(parents=True)
    cat_sum = {
        "sec_xgb_model": {
            "model_scored": True,
            "manifest_sha256": PERSISTED_SEC_MODEL_MANIFEST_SHA256,
            "feature_contract_sha256": PERSISTED_SEC_FEATURE_CONTRACT_SHA256,
        }
    }
    opt_unknown = {
        "opra_enabled": True,
        "benchmark_observation_kind": "synchronized_close",
        "opra_regime": "unknown",
        "opra_backwardation": None,
        "spy_iv_term_30_90": 0.94,
        "qqq_iv_term_30_90": None,
    }
    df20 = pd.DataFrame({
        "sec_submissions_sha256": ["a" * 64] * 30,
        "session_date": ["2026-11-20"] * 30,
        "security_id": sids,
        "ticker": tks,
        "sector": ["Tech"] * 30,
        "score_price_equal_12": np.linspace(0.5, -0.5, 30),
        "score_mid_small_bn_sec_xgb_10d": np.linspace(0.5, -0.5, 30),
        "score_mid_small_bn_sec_xgb_21d": np.linspace(0.5, -0.5, 30),
        "score_mid_small_bn_sec_xgb_opra_10d": [None] * 30,
    })
    h20, h20_sum = forward_record.build_snapshot_decision_holdings(
        df20,
        panel_sessions=np.asarray(["2026-11-20"], dtype="datetime64[D]"),
        dest_parent=fdir,
        candidate_specs=FROZEN_PROSPECTIVE_CANDIDATE_SPECS,
        options_summary=opt_unknown,
        catalyst_summary=cat_sum,
    )
    cast(Any, pq).write_table(pa.Table.from_pandas(df20, preserve_index=False), s20_dir / "scores.parquet")
    cast(Any, pq).write_table(pa.Table.from_pandas(h20, preserve_index=False), s20_dir / "holdings.parquet")
    (s20_dir / "_manifest.json").write_text(
        json.dumps({
            "scored_session": "2026-11-20",
            "record_mode": "prospective",
            "published_at_utc": "2026-11-20T22:15:00+00:00",
            "decision_holdings_summary": h20_sum,
            "payload_artifacts": build_payload_artifacts_manifest(s20_dir),
            "frozen_prospective_candidates": [sp.to_dict() for sp in FROZEN_PROSPECTIVE_CANDIDATE_SPECS],
            "catalyst_summary": cat_sum,
            "options_summary": opt_unknown,
        }),
        encoding="utf-8",
    )

    sessions = ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]
    fake_bars = pd.DataFrame([
        {"ticker": tk, "session": d_s, "open": 100.0, "close": 101.0}
        for d_s in sessions
        for tk in ["SPY", *tks]
    ])
    cfg = Settings(_env_file=None, ALPACA_API_KEY_ID="k", ALPACA_API_SECRET_KEY=SecretStr("s"))
    with patch("market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars", return_value=fake_bars), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        res = evaluate_forward_scores(root=tmp_path, as_of_date=date(2026, 11, 20), horizons=(1, 10, 21), settings=cfg)

    assert res["snapshots_qualifying_for_persisted_sec_model_dates"] == ["2026-11-20"]
    assert res["pending_candidate_rebalances"] == 2
    rep = json.loads((tmp_path / res["output"] / "report.json").read_text(encoding="utf-8"))
    assert rep["pooled_candidates_by_horizon"] == {}

    rejs = {(r["snapshot_date"], r["candidate_id"]): r for r in rep["candidate_abstentions_and_rejections"]}
    assert rejs[("2026-11-16", "legacy_incomplete_r1")]["status"] == "incomplete_candidate_definition"
    assert "core_spy_weight" in rejs[("2026-11-16", "legacy_incomplete_r1")]["reason"]
    assert rejs[("2026-11-20", "mid_small_bn_sec_xgb_opra_10d")]["status"] == "candidate_admission_rejected"
    assert "opra_regime_unknown_abstain" in rejs[("2026-11-20", "mid_small_bn_sec_xgb_opra_10d")]["reason"]

    sched = {(r["snapshot_date"], r["candidate_id"]): r for r in rep["candidate_rebalance_schedule"]}
    assert sched[("2026-11-20", "mid_small_bn_sec_xgb_10d")]["status"] == "pending_entry_bar"
    assert sched[("2026-11-20", "mid_small_bn_sec_xgb_10d")]["entry_session"] == "2026-11-23"
    assert sched[("2026-11-20", "mid_small_bn_sec_xgb_21d")]["status"] == "pending_entry_bar"
    assert ("2026-11-20", "mid_small_bn_sec_xgb_opra_10d") not in sched


def test_step8_cli_entry_points_record_and_evaluate_wiring(tmp_path: Path) -> None:
    """Exercise normal Typer CLI commands `record-forward-research-scores` and `evaluate-forward-research-scores` (`Item 8`)."""
    import numpy as np
    import typer
    from typer.testing import CliRunner

    from market_predictor.commands.research_lane import register_research_lane_commands

    app = typer.Typer()
    register_research_lane_commands(app)
    runner = CliRunner()

    sessions = pd.bdate_range("2025-10-15", "2026-11-19").to_numpy().astype("datetime64[D]")
    n_s, n_c = len(sessions), 6
    close = np.full((n_s, n_c), 50.0, dtype=np.float32) * np.linspace(1.0, 1.15, n_s, dtype=np.float32)[:, None]
    spy_c = np.full(n_s, 500.0, dtype=np.float32)
    panel = ResearchPanel(
        sessions=sessions,
        security_ids=tuple(f"cik:{i + 1:010d}" for i in range(n_c)),
        open=close,
        high=close * np.float32(1.01),
        low=close * np.float32(0.99),
        close=close,
        volume=np.full((n_s, n_c), 5e5, dtype=np.float32),
        eligible=np.ones((n_s, n_c), dtype=bool),
        sector=np.zeros((n_s, n_c), dtype=np.int16),
        sector_names=("Tech",),
        spy_open=spy_c,
        spy_close=spy_c,
        qqq_open=spy_c,
        qqq_close=spy_c,
        development_end=date(2026, 11, 19),
        load_report={},
    )
    fake_bars = pd.DataFrame([
        {"ticker": tk, "session": d_s, "open": 100.0, "close": 101.0}
        for d_s in ("2026-11-19", "2026-11-20")
        for tk in ["SPY", *[f"000000000{i + 1}" for i in range(n_c)]]
    ])
    with patch(
        "market_predictor.research_lane.forward_record._fetch_live_prospective_panel",
        return_value=panel,
    ), patch(
        "market_predictor.research_lane.forward_evaluate._fetch_post_holdout_bars",
        return_value=fake_bars,
    ), patch("market_predictor.research_lane.forward_record.guard"), patch(
        "market_predictor.research_lane.forward_evaluate.guard"
    ), patch.dict("os.environ", {"MARKET_PREDICTOR_RUNTIME_DIR": str(tmp_path / "rt")}):
        r_rec = runner.invoke(
            app,
            [
                "record-forward-research-scores",
                "--root",
                str(tmp_path),
                "--as-of-date",
                "2026-11-19",
                "--record-mode",
                "retrospective_replay",
                "--live-prospective",
                "--no-include-live-catalysts",
                "--no-include-live-options",
                "--output-dir",
                "data/research/research_lane/forward_records_cli_test",
            ],
        )
        assert r_rec.exit_code == 0, r_rec.output
        rec_js = json.loads(r_rec.stdout)
        assert rec_js["record_mode"] == "retrospective_replay"
        assert "holdings.parquet" in rec_js["payload_artifacts"]

        r_eval = runner.invoke(
            app,
            [
                "evaluate-forward-research-scores",
                "--root",
                str(tmp_path),
                "--as-of-date",
                "2026-11-20",
                "--forward-dir",
                "data/research/research_lane/forward_records_cli_test",
                "--output",
                "data/research/research_lane/forward_evaluations/cli_test_eval",
                "--allow-retrospective-replay",
            ],
        )
        assert r_eval.exit_code == 0, r_eval.output
        eval_js = json.loads(r_eval.stdout)
        assert eval_js["evaluation_mode"] == "retrospective_replay"
        assert eval_js["snapshots_total"] == 1
        assert eval_js["prospective_promotion_ready"] is False


def test_prospective_promotion_gate_blocks_until_matured_and_statistical_outperformance() -> None:
    from market_predictor.research_lane.forward_evaluate import _evaluate_prospective_promotion_gate

    # 1. Pending prospective rebalances (`0` matured) -> blocked with plain-English reason
    gate_pending = _evaluate_prospective_promotion_gate(
        {},
        [
            {
                "candidate_id": "mid_small_bn_sec_xgb_10d",
                "status": "pending_entry_bar",
            }
        ],
        evaluation_mode="prospective",
    )
    assert gate_pending["promotion_ready"] is False
    assert gate_pending["api_v1_actionable"] is False
    assert gate_pending["quantitatively_passing_candidates"] == []
    c10_pend = gate_pending["by_candidate"]["mid_small_bn_sec_xgb_10d"]
    assert c10_pend["quantitative_criteria_passed"] is False
    assert c10_pend["pending_rebalances"] == 1
    assert any("0 complete vs 12 required" in r for r in c10_pend["blocking_reasons"])

    # 2. 12 complete prospective 10d rebalances consistently outperforming SPY (`NW t >= 2.0`):
    #    passes quantitative prospective criteria (`quantitative_criteria_passed == True`) while
    #    keeping `promotion_ready == False` / `api_v1_actionable == False` pending section 4.3 governance!
    pooled_pass = {
        "10": {
            "mid_small_bn_sec_xgb_10d": {
                "matured_dates": 12,
                "complete_matured_dates": 12,
                "portfolio_complete": True,
                "compounded_net_20bps": 0.185,
                "compounded_spy_return": 0.082,
                "newey_west_t_vs_spy": 2.65,
            }
        }
    }
    gate_quant = _evaluate_prospective_promotion_gate(
        pooled_pass,
        [],
        evaluation_mode="prospective",
    )
    assert gate_quant["quantitatively_passing_candidates"] == ["mid_small_bn_sec_xgb_10d"]
    assert gate_quant["promotion_ready"] is False
    assert gate_quant["api_v1_actionable"] is False
    assert gate_quant["by_candidate"]["mid_small_bn_sec_xgb_10d"]["quantitative_criteria_passed"] is True

    # 3. Same numbers under `retrospective_replay` MUST NOT pass quantitative prospective gate!
    gate_replay = _evaluate_prospective_promotion_gate(
        pooled_pass,
        [],
        evaluation_mode="retrospective_replay",
    )
    assert gate_replay["quantitatively_passing_candidates"] == []
    assert gate_replay["by_candidate"]["mid_small_bn_sec_xgb_10d"]["quantitative_criteria_passed"] is False
