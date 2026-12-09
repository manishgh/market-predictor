"""Causal regression tests for dated, cohort-agnostic security exclusions (`configs/runs/exclusions.toml`)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from market_predictor.core.errors import DataReadinessError
from market_predictor.core.run_config import ExclusionsRunConfig, load_run_config
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.research_lane import live_cohort
from market_predictor.research_lane.live_cohort import _extend_roster_spans
from market_predictor.universe.exclusions import (
    DEFAULT_EXCLUSIONS_REL,
    SecurityExclusionRegistry,
    format_exclusion_audit_record,
    load_security_exclusions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_EXCLUSIONS_TOML = REPO_ROOT / "configs" / "runs" / "exclusions.toml"


def _sample_base_roster(last_day: date) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"cik": "0001013462", "ticker": "ANSS", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0001114483", "ticker": "ITGR", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0001396814", "ticker": "PCRX", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0001232582", "ticker": "AHT", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0000000999", "ticker": "LIVE", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
        ]
    )


def _setup_refresh_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    base: pd.DataFrame,
    selected_ciks: list[str],
    sec_tickers_payload: dict[str, dict[str, Any]],
    target: date,
) -> tuple[Path, list[str]]:
    base_path = tmp_path / "base.parquet"
    base.to_parquet(base_path, index=False)
    wider = tmp_path / "wider"
    wider.mkdir(exist_ok=True)
    (wider / "selected_ciks.json").write_text(json.dumps({"selected_ciks": selected_ciks}), encoding="utf-8")
    backfill = tmp_path / "backfill"
    backfill.mkdir(exist_ok=True)
    (tmp_path / live_cohort.COMPANY_FACTS_DIRECTORY / live_cohort.COMPANY_FACTS_SOURCES).mkdir(
        parents=True, exist_ok=True
    )
    monkeypatch.setenv("MARKET_PREDICTOR_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(live_cohort, "guard", lambda _: None)
    monkeypatch.setattr(
        live_cohort,
        "_inspect_latest_post_panel_sp500_membership",
        lambda *a, **k: (target, "fixture_sp500", None, None),
    )
    monkeypatch.setattr(live_cohort, "_resolve_roster_parquet", lambda *a, **k: (base_path, "base.parquet", base))
    monkeypatch.setattr(live_cohort, "_fetch_name_change_transitions", lambda *a: ([], []))

    facts_fetched: list[str] = []

    def get_json(url: str) -> dict[str, Any]:
        assert url == live_cohort.SEC_COMPANY_TICKERS_URL
        return sec_tickers_payload

    def fetch_facts(cik: str) -> tuple[None, SimpleNamespace]:
        facts_fetched.append(cik)
        return None, SimpleNamespace(body=b'{"facts":{}}')

    monkeypatch.setattr(
        live_cohort,
        "SecSource",
        lambda _: SimpleNamespace(
            client=SimpleNamespace(get_json=get_json),
            submissions_url="https://data.sec.gov/submissions/CIK{cik}.json",
            fetch_cik_company_facts=fetch_facts,
        ),
    )
    return base_path, facts_fetched


def test_exclusions_respect_point_in_time_causality_before_excluded_from_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On 2026-11-30 (< 2026-12-09), exclusions.toml must NOT suppress missing ANSS/ITGR/PCRX/AHT."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    last_day = date(2026, 11, 27)
    target = date(2026, 11, 30)
    base = _sample_base_roster(last_day)
    selected = set(base["cik"].astype(str))
    sec_owners = {"LIVE": {"0000000999"}}

    # Passing even the full unfiltered map into _extend_roster_spans must enforce excluded_from_date <= target
    all_entries = {(e.cik, e.ticker): e for e in cfg.exclusions}
    with pytest.raises(
        DataReadinessError,
        match="0001013462/ANSS, 0001114483/ITGR, 0001396814/PCRX, 0001232582/AHT",
    ):
        _extend_roster_spans(base, selected, target, [], sec_owners, forward_exclusions=all_entries)

    # End-to-end refresh_live_mid_small_authorities must also fail closed on 2026-11-30
    _setup_refresh_fixture(
        tmp_path,
        monkeypatch,
        base=base,
        selected_ciks=sorted(selected),
        sec_tickers_payload={"0": {"cik_str": 999, "ticker": "LIVE"}},
        target=target,
    )
    with pytest.raises(
        DataReadinessError,
        match="0001013462/ANSS, 0001114483/ITGR, 0001396814/PCRX, 0001232582/AHT",
    ):
        live_cohort.refresh_live_mid_small_authorities(
            root=tmp_path,
            as_of_date=target,
            wider_rel=Path("wider"),
            sp500_backfill_rel=Path("backfill"),
            live_auth_rel=Path("authority"),
            exclusions_path=REPO_EXCLUSIONS_TOML,
            settings=SimpleNamespace(sec_user_agent="Fixture owner@example.test"),  # type: ignore[arg-type]
            clock_fn=lambda: datetime(2026, 11, 30, 23, tzinfo=UTC),
        )


def test_exclusions_cap_lost_issuers_on_effective_date_and_record_audit_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On 2026-12-09 (>= excluded_from_date), excluded issuers are capped and recorded with reason_code."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    last_day = date(2026, 11, 27)
    target = date(2026, 12, 9)
    base = _sample_base_roster(last_day)
    selected = set(base["cik"].astype(str))

    _, facts_fetched = _setup_refresh_fixture(
        tmp_path,
        monkeypatch,
        base=base,
        selected_ciks=sorted(selected),
        sec_tickers_payload={"0": {"cik_str": 999, "ticker": "LIVE"}},
        target=target,
    )
    report = live_cohort.refresh_live_mid_small_authorities(
        root=tmp_path,
        as_of_date=target,
        wider_rel=Path("wider"),
        sp500_backfill_rel=Path("backfill"),
        live_auth_rel=Path("authority"),
        exclusions_path=REPO_EXCLUSIONS_TOML,
        settings=SimpleNamespace(sec_user_agent="Fixture owner@example.test"),  # type: ignore[arg-type]
        clock_fn=lambda: datetime(2026, 12, 9, 23, tzinfo=UTC),
    )

    auth_dir = tmp_path / "authority"
    spans = pd.read_parquet(auth_dir / report["live_roster_parquet"]).set_index("ticker")
    assert spans.loc["LIVE", "valid_to"] == target
    for excluded_tk in ("ANSS", "ITGR", "PCRX", "AHT"):
        assert spans.loc[excluded_tk, "valid_to"] == last_day
        assert spans.loc[excluded_tk, "valid_to"] <= date(2026, 12, 8)
    assert facts_fetched == ["0000000999"]

    expected_sha = cfg.config_sha256()
    manifest = json.loads((auth_dir / "_manifest.json").read_text(encoding="utf-8"))
    evidence = json.loads((auth_dir / report["roster_inputs"]).read_text(encoding="utf-8"))
    for payload in (report, manifest, evidence):
        assert payload["exclusions_config_sha256"] == expected_sha
        excls = payload["exclusions"]
        assert [(e["cik"], e["ticker"], e["reason_code"]) for e in excls] == [
            ("0001013462", "ANSS", "delisted_acquired"),
            ("0001114483", "ITGR", "delisted_sec_25_nse"),
            ("0001232582", "AHT", "delisted_lost_ticker"),
            ("0001396814", "PCRX", "delisted_sec_25_nse"),
        ]
        for entry in excls:
            assert entry["excluded_from_date"] == "2026-12-09"
            assert entry["terminal_valid_to"] == "2026-11-27"
            assert entry["detail"]


def test_unlisted_missing_issuer_still_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An issuer missing from SEC company_tickers and NOT in exclusions.toml still raises DataReadinessError."""
    last_day = date(2026, 11, 27)
    target = date(2026, 12, 9)
    base = pd.concat(
        [
            _sample_base_roster(last_day),
            pd.DataFrame(
                [{"cik": "0000099999", "ticker": "ZZZZ", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1}]
            ),
        ],
        ignore_index=True,
    )
    selected = set(base["cik"].astype(str))
    _setup_refresh_fixture(
        tmp_path,
        monkeypatch,
        base=base,
        selected_ciks=sorted(selected),
        sec_tickers_payload={"0": {"cik_str": 999, "ticker": "LIVE"}},
        target=target,
    )
    with pytest.raises(DataReadinessError, match="0000099999/ZZZZ"):
        live_cohort.refresh_live_mid_small_authorities(
            root=tmp_path,
            as_of_date=target,
            wider_rel=Path("wider"),
            sp500_backfill_rel=Path("backfill"),
            live_auth_rel=Path("authority"),
            exclusions_path=REPO_EXCLUSIONS_TOML,
            settings=SimpleNamespace(sec_user_agent="Fixture owner@example.test"),  # type: ignore[arg-type]
            clock_fn=lambda: datetime(2026, 12, 9, 23, tzinfo=UTC),
        )


def test_excluded_issuer_present_in_sec_owners_is_still_capped_and_dropped_from_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if SEC company_tickers still lists AHT, exclusion caps it before 2026-12-09 and skips facts refresh."""
    last_day = date(2026, 12, 10)
    target = date(2026, 12, 11)
    base = pd.DataFrame(
        [
            {"cik": "0001232582", "ticker": "AHT", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0000000999", "ticker": "LIVE", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
        ]
    )
    selected = {"0001232582", "0000000999"}
    _, facts_fetched = _setup_refresh_fixture(
        tmp_path,
        monkeypatch,
        base=base,
        selected_ciks=sorted(selected),
        sec_tickers_payload={
            "0": {"cik_str": 999, "ticker": "LIVE"},
            "1": {"cik_str": 1232582, "ticker": "AHT"},
        },
        target=target,
    )
    report = live_cohort.refresh_live_mid_small_authorities(
        root=tmp_path,
        as_of_date=target,
        wider_rel=Path("wider"),
        sp500_backfill_rel=Path("backfill"),
        live_auth_rel=Path("authority"),
        exclusions_path=REPO_EXCLUSIONS_TOML,
        settings=SimpleNamespace(sec_user_agent="Fixture owner@example.test"),  # type: ignore[arg-type]
        clock_fn=lambda: datetime(2026, 12, 11, 23, tzinfo=UTC),
    )

    spans = pd.read_parquet(tmp_path / "authority" / report["live_roster_parquet"]).set_index("ticker")
    assert spans.loc["AHT", "valid_to"] == date(2026, 12, 8)
    assert spans.loc["LIVE", "valid_to"] == target
    assert facts_fetched == ["0000000999"]
    assert report["exclusions"][0]["terminal_valid_to"] == "2026-12-08"


def test_post_exclusion_transition_omits_dead_successor_span() -> None:
    """If a transition starts on/after excluded_from_date, cap_to < start omits the post-exclusion span."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    last_day = date(2026, 12, 8)
    target = date(2026, 12, 10)
    base = pd.DataFrame(
        [
            {"cik": "0001232582", "ticker": "OLDX", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
            {"cik": "0000000999", "ticker": "LIVE", "valid_from": date(2020, 1, 2), "valid_to": last_day, "source_priority": 1},
        ]
    )
    result, added = _extend_roster_spans(
        base,
        {"0001232582", "0000000999"},
        target,
        [(date(2026, 12, 9), "OLDX", "AHTR")],
        {"LIVE": {"0000000999"}, "AHTR": {"0001232582"}},
        forward_exclusions=cfg.active_for_date(target),
    )
    assert added == 1
    assert set(result["ticker"]) == {"OLDX", "LIVE"}
    old_row = result.loc[result["ticker"] == "OLDX"].iloc[0]
    assert old_row["valid_to"] == date(2026, 12, 8)


def test_load_decision_date_cohort_masks_live_in_span_only_from_excluded_date(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live cohort masks in_span from excluded_from_date onward without altering prior sessions."""
    cfg = load_run_config(REPO_EXCLUSIONS_TOML, ExclusionsRunConfig)
    as_of = date(2026, 12, 10)
    sessions = [date(2026, 12, 7), date(2026, 12, 8), date(2026, 12, 9), date(2026, 12, 10)]

    wider = tmp_path / "wider"
    wider.mkdir()
    selected = ["0000000999", "0001232582"]
    (wider / "selected_ciks.json").write_text(json.dumps({"selected_ciks": selected}), encoding="utf-8")
    (wider / "cik_sectors.json").write_text(
        json.dumps({"0000000999": "Technology", "0001232582": "Real Estate"}), encoding="utf-8"
    )
    (tmp_path / "backfill").mkdir()
    (tmp_path / live_cohort.COMPANY_FACTS_DIRECTORY / live_cohort.COMPANY_FACTS_SOURCES).mkdir(parents=True)
    monkeypatch.setenv("MARKET_PREDICTOR_RUNTIME_DIR", str(tmp_path / "runtime"))

    # Deliberately keep AHT open through 2026-12-10 in roster_df to prove load_decision_date_mid_small_cohort masks it
    roster_df = pd.DataFrame(
        [
            {"cik": "0000000999", "ticker": "LIVE", "valid_from": date(2020, 1, 2), "valid_to": as_of, "source_priority": 1},
            {"cik": "0001232582", "ticker": "AHT", "valid_from": date(2020, 1, 2), "valid_to": as_of, "source_priority": 1},
        ]
    )
    monkeypatch.setattr(
        live_cohort,
        "verify_mid_small_cohort_authorities",
        lambda *a, **k: (roster_df, None, {"as_of_date": as_of.isoformat()}),
    )

    def fake_fetch(_alpaca: Any, tickers: list[str], *_a: Any, **_k: Any) -> pd.DataFrame:
        rows = []
        for tk in tickers:
            for d in sessions:
                rows.append(
                    {
                        "ticker": tk,
                        "session_date": d,
                        "open": 25.0,
                        "high": 26.0,
                        "low": 24.0,
                        "close": 25.0,
                        "volume": 1_000_000.0,
                    }
                )
        return pd.DataFrame(rows)

    monkeypatch.setattr(live_cohort, "AlpacaSource", lambda _cfg: SimpleNamespace())
    monkeypatch.setattr(live_cohort, "_fetch_alpaca_daily_batch", fake_fetch)

    captured_in_span: list[np.ndarray] = []

    def fake_elig(
        _close: Any,
        _vol: Any,
        _unadj: Any,
        in_span: np.ndarray,
        _sessions: Any,
        **_k: Any,
    ) -> np.ndarray:
        captured_in_span.append(in_span.copy())
        return in_span.copy()

    monkeypatch.setattr(live_cohort, "compute_pit_liquidity_eligibility", fake_elig)

    cohort = live_cohort.load_decision_date_mid_small_cohort(
        EvidencePaths(tmp_path),
        as_of_date=as_of,
        source_cutoff_utc=datetime(2026, 12, 10, 22, tzinfo=UTC),
        wider_rel=Path("wider"),
        sp500_backfill_rel=Path("backfill"),
        live_prospective=True,
        exclusions_path=REPO_EXCLUSIONS_TOML,
        settings=SimpleNamespace(),  # type: ignore[arg-type]
    )

    assert len(captured_in_span) == 1
    in_span = captured_in_span[0]
    # col 0 = 0000000999 (LIVE): active all 4 sessions; col 1 = 0001232582 (AHT): active 12-07 & 12-08, masked 12-09 & 12-10
    assert in_span[:, 0].tolist() == [True, True, True, True]
    assert in_span[:, 1].tolist() == [True, True, False, False]

    report = cohort.authority_report
    assert report["exclusions_config_sha256"] == cfg.config_sha256()
    applied = report["exclusions_applied"]
    assert [(e["cik"], e["ticker"], e["reason_code"], e["terminal_valid_to"]) for e in applied] == [
        ("0001232582", "AHT", "delisted_lost_ticker", "2026-12-08"),
        ("0001232582", "AHTR", "delisted_lost_ticker", "2026-12-08"),
    ]
    assert all(e["detail"] for e in applied)

    # Explicit missing exclusions_path must fail closed
    with pytest.raises(FileNotFoundError):
        live_cohort.load_decision_date_mid_small_cohort(
            EvidencePaths(tmp_path),
            as_of_date=as_of,
            source_cutoff_utc=datetime(2026, 12, 10, 22, tzinfo=UTC),
            wider_rel=Path("wider"),
            sp500_backfill_rel=Path("backfill"),
            live_prospective=True,
            exclusions_path=tmp_path / "does_not_exist.toml",
            settings=SimpleNamespace(),  # type: ignore[arg-type]
        )


def test_security_exclusion_registry_point_in_time_queries(tmp_path: Path) -> None:
    """SecurityExclusionRegistry provides cohort-agnostic causal exclusion queries and audit records."""
    assert DEFAULT_EXCLUSIONS_REL == Path("configs/runs/exclusions.toml")
    cfg, resolved = load_security_exclusions(REPO_ROOT)
    assert cfg is not None
    assert resolved == REPO_EXCLUSIONS_TOML

    registry = SecurityExclusionRegistry.from_path(REPO_ROOT)
    assert not registry.is_empty
    assert registry.config_sha256 == cfg.config_sha256()
    assert not registry.is_excluded(cik="1013462", ticker="anss", as_of_date=date(2026, 12, 8))
    assert registry.is_excluded(cik="1013462", ticker="anss", as_of_date=date(2026, 12, 9))
    entry = registry.exclusion_for(cik="0001013462", ticker="ANSS", as_of_date=date(2026, 12, 9))
    assert entry is not None
    record = format_exclusion_audit_record(entry, terminal_valid_to=date(2026, 12, 8))
    assert record["cik"] == "0001013462"
    assert record["reason_code"] == "delisted_acquired"
    assert record["terminal_valid_to"] == "2026-12-08"

    empty_registry = SecurityExclusionRegistry.from_path(tmp_path)
    assert empty_registry.is_empty
    assert empty_registry.config_sha256 is None
    assert empty_registry.active_for_date(date(2026, 12, 9)) == {}
