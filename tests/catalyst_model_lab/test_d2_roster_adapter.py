"""Regression tests for Owner Decision D2 S&P 500 post-archive roster adapter and per-session deltas."""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from html import escape
from pathlib import Path
from threading import Barrier, Event
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from market_predictor.catalyst_model_lab import d2_roster_adapter, d2_session_decision, preclose_roster
from market_predictor.catalyst_model_lab.d2_roster_adapter import (
    DEFAULT_AUG15_EVENTS_REL,
    DEFAULT_AUG15_MEMBERSHIP_REL,
    DEFAULT_AUG15_RAW_ARCHIVE_REL,
    DEFAULT_JULY_MEMBERSHIP_REL,
    DEFAULT_LIVE_ROSTER_SPANS_REL,
    DEFAULT_SP500_OBSERVED_REL,
    build_proposed_sp500_session_delta,
)
from market_predictor.catalyst_model_lab.d2_session_decision import read_session_decision
from market_predictor.catalyst_model_lab.hashing import file_sha256, json_sha256
from market_predictor.catalyst_model_lab.prospective_manifest import (
    _build_unpublished_d2_manifest,
    build_sp500_prospective_manifest,
    build_sp500_prospective_manifests_for_sessions,
)
from market_predictor.research_cli import app as research_app
from market_predictor.sources.spglobal.archive import SEARCH_PAGE_SIZE
from tests.catalyst_model_lab.test_prospective_manifest_and_collector import (
    BASELINE_SP500_MANIFEST_PATH,
    _materialize_manifest_archive_fixture,
)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _seal_observed_snapshot(snapshot: Path, manifest: dict[str, Any]) -> None:
    units = [json.loads(path.read_bytes()) for path in (snapshot / "units").glob("*.json")]
    ordered = [
        unit for role in ("search_page", "release", "anchor", "identity_anchor")
        for unit in sorted((u for u in units if u["role"] == role), key=lambda u: u.get("source_url", u["unit_id"]))
    ]
    request = json.loads((snapshot / "_request.json").read_bytes())
    _write_json(snapshot / "memberships.parquet.manifest.json", {
        "artifact_sha256": manifest["membership_sha256"],
        "rows": manifest["membership_intervals"],
        "inputs": {
            "base_membership_table_sha256": request["base_membership_table_sha256"],
            "request_sha256": request["request_sha256"],
            "observation_unit_set_sha256": json_sha256(ordered),
        },
    })
    _write_json(snapshot / "_manifest.json", manifest)
    _write_json(snapshot / "_authority.json", {
        "state": "observed_membership_complete", "artifact": "_manifest.json",
        "artifact_sha256": file_sha256(snapshot / "_manifest.json"), "request_sha256": request["request_sha256"],
    })


def _build_synthetic_d2_mp_root(base_dir: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Build a self-contained Market Predictor + TradingFlow fixture tree with full D2 S&P 500 authorities."""
    mp_root, tf_root = _materialize_manifest_archive_fixture(base_dir / "mp", base_dir / "tf")
    baseline = json.loads(BASELINE_SP500_MANIFEST_PATH.read_text(encoding="utf-8"))

    # 1. Build 503-line August 15 memberships.parquet (500 baseline lines + BRK-B, BF-B, FISV + FERG/EA Aug 5)
    aug_rows: list[dict[str, Any]] = []
    for c in baseline["constituents"]:
        tickers = [str(c["primary_ticker"]), *[str(st) for st in c["secondary_tickers"]]]
        for tkr in tickers:
            eff_to = pd.Timestamp("2026-08-05T04:00:00Z") if tkr == "EA" else pd.NaT
            aug_rows.append(
                {
                    "ticker": tkr,
                    "security_id": f"cik:{c['sec_cik']}",
                    "effective_from_utc": pd.Timestamp("2026-07-09T00:00:00Z"),
                    "effective_to_utc": eff_to,
                    "available_at_utc": pd.Timestamp("2026-07-09T00:00:00Z"),
                    "sector": str(c["sector"]),
                    "source": "spglobal_official_point_in_time",
                }
            )
    for bridge_tkr, bridge_cik, bridge_sec in (
        ("BRK-B", "0001067983", "Financials"),
        ("BF-B", "0000014693", "Consumer Staples"),
        ("FISV", "0000798354", "Financials"),
    ):
        aug_rows.append(
            {
                "ticker": bridge_tkr,
                "security_id": f"cik:{bridge_cik}",
                "effective_from_utc": pd.Timestamp("2026-07-09T00:00:00Z"),
                "effective_to_utc": pd.NaT,
                "available_at_utc": pd.Timestamp("2026-07-09T00:00:00Z"),
                "sector": bridge_sec,
                "source": "spglobal_official_point_in_time",
            }
        )
    # FERG added Aug 5 (replacing EA -> keeps 503 active lines through Aug 15)
    aug_rows.append(
        {
            "ticker": "FERG",
            "security_id": "cik:0002011641",
            "effective_from_utc": pd.Timestamp("2026-08-05T04:00:00Z"),
            "effective_to_utc": pd.NaT,
            "available_at_utc": pd.Timestamp("2026-08-16T06:58:29.336571Z"),
            "sector": "Industrials",
            "source": "spglobal_official_point_in_time",
        }
    )

    mem_dir = mp_root / DEFAULT_AUG15_MEMBERSHIP_REL
    mem_dir.mkdir(parents=True, exist_ok=True)
    mem_pq = mem_dir / "memberships.parquet"
    pd.DataFrame(aug_rows).to_parquet(mem_pq, index=False)

    july_dir = mp_root / DEFAULT_JULY_MEMBERSHIP_REL
    july_dir.mkdir(parents=True)
    july_membership = july_dir / "memberships.parquet"
    july_memberships = pd.DataFrame(aug_rows[:-1])
    july_memberships.to_parquet(july_membership, index=False)
    july_pins = {
        "schema": "edge_rebuild.sp500_membership_extension_parent.v1",
        "start_date": "2018-05-29",
        "cutoff_date": "2026-07-08",
        "membership_table_sha256": file_sha256(july_membership),
        "universe_sha256": json_sha256(list(zip(july_memberships["ticker"], july_memberships["security_id"], strict=True))),
    }
    _write_json(july_dir / "_manifest.json", {
        "status": "complete", "start_date": july_pins["start_date"], "cutoff_date": july_pins["cutoff_date"],
        "membership_artifact": {"sha256": july_pins["membership_table_sha256"]},
        "universe_sha256": july_pins["universe_sha256"],
    })
    july_pins["manifest_sha256"] = file_sha256(july_dir / "_manifest.json")
    _write_json(july_dir / "_authority.json", {
        "state": "membership_complete", "artifact_sha256": july_pins["manifest_sha256"],
        "universe_sha256": july_pins["universe_sha256"],
    })
    july_pins["authority_sha256"] = file_sha256(july_dir / "_authority.json")
    monkeypatch.setattr(d2_roster_adapter, "_JULY_PARENT_PINS", july_pins)

    exclusions = [
        {"effective_at_utc": "2026-03-23T04:00:00+00:00", "reason": "addition_absent_from_cutoff_anchor_replay", "ticker": t}
        for t in ("SATS", "CDAY", "BMS", "GDI", "FLT")
    ]
    excl_p = mem_dir / "security_exclusions.json"
    excl_p.write_text(json.dumps(exclusions, indent=2), encoding="utf-8")

    (mem_dir / "_manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "cutoff_date": "2026-08-15",
                "excluded_security_count": 5,
                "extension_parent": july_pins,
                "membership_artifact": {"path": "memberships.parquet", "sha256": file_sha256(mem_pq)},
                "exclusion_artifact": {"path": "security_exclusions.json", "sha256": file_sha256(excl_p)},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Closed events & raw archive (`FERG`/`EA` Aug 5, retrieved 2026-08-16T06:58:29Z)
    ev_dir = mp_root / DEFAULT_AUG15_EVENTS_REL
    ev_dir.mkdir(parents=True, exist_ok=True)
    ferg_url = "https://press.spglobal.com/2026-07-31-Ferguson-Set-to-Join-S-P-500"
    closed_events = [
        {
            "action": "addition",
            "ticker": "FERG",
            "companies": ["Ferguson Enterprises"],
            "sector": "Industrials",
            "effective_at_utc": "2026-08-05T04:00:00+00:00",
            "supporting_sources": [
                {"source_url": ferg_url, "source_published_date": "2026-07-31", "source_sha256": "3ac8" * 16}
            ],
        },
        {
            "action": "deletion",
            "ticker": "EA",
            "companies": ["Electronic Arts"],
            "sector": "Communication Services",
            "effective_at_utc": "2026-08-05T04:00:00+00:00",
            "supporting_sources": [
                {"source_url": ferg_url, "source_published_date": "2026-07-31", "source_sha256": "3ac8" * 16}
            ],
        },
    ]
    ev_p = ev_dir / "events.json"
    ev_p.write_text(json.dumps(closed_events, indent=2), encoding="utf-8")
    rel_set_sha = "a4f1" * 16
    (ev_dir / "_manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "raw_release_set_sha256": rel_set_sha,
                "artifacts": {"events": {"path": "events.json", "sha256": file_sha256(ev_p)}},
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    raw_dir = mp_root / DEFAULT_AUG15_RAW_ARCHIVE_REL
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "_manifest.json").write_text(
        json.dumps(
            {
                "discovery_complete": True,
                "failed_releases": {},
                "release_set_sha256": rel_set_sha,
                "releases": [
                    {
                        "url": ferg_url,
                        "published_date": "2026-07-31",
                        "retrieved_at_utc": "2026-08-16T06:58:29.336571+00:00",
                        "sha256": "3ac8" * 16,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_json(raw_dir / "_authority.json", {
        "release_set_sha256": rel_set_sha, "state": "raw_complete",
        "artifact_sha256": file_sha256(raw_dir / "_manifest.json"),
    })

    # 3. `live_roster_spans.parquet` with expired 2020 SN row (`0001528837`, Sanchez Energy)
    lrs_p = mp_root / DEFAULT_LIVE_ROSTER_SPANS_REL
    lrs_p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "cik": "0001528837",
                "ticker": "SN",
                "valid_from": date(2016, 1, 4),
                "valid_to": date(2020, 6, 20),
                "source_priority": 3,
            }
        ]
    ).to_parquet(lrs_p, index=False)

    # 4. Helper to write an `sp500_observed_*` snapshot directory
    vylr_url = "https://press.spglobal.com/2026-10-01-Vylor-Added-to-the-S-P-500"
    sn_url = "https://press.spglobal.com/2026-11-23-SharkNinja-Set-to-Join-S-P-500"

    def _write_obs_snapshot(name: str, obs_utc: str, horizon_d: str, *, include_rename: bool = True) -> None:
        sdir = mp_root / DEFAULT_SP500_OBSERVED_REL / name
        (sdir / "units").mkdir(parents=True, exist_ok=True)
        (sdir / "bodies").mkdir(parents=True, exist_ok=True)
        request = {
            "base_membership_table_sha256": file_sha256(mem_pq),
            "closed_cutoff_date": "2026-08-15",
            "closed_events_sha256": file_sha256(ev_p),
        }
        request_sha = json_sha256(request)
        _write_json(sdir / "_request.json", {**request, "request_sha256": request_sha})

        def receipt(role: str, unit_id: str, url: str, body: bytes, time: str, **fields: Any) -> str:
            body_path = sdir / "bodies" / f"{unit_id}.bin"
            body_path.write_bytes(body)
            digest = file_sha256(body_path)
            _write_json(sdir / "units" / f"{unit_id}.json", {
                "schema": "edge_rebuild.sp500_observed_http_unit", "status_code": 200,
                "role": role, "unit_id": unit_id, "request_sha256": request_sha,
                "body_path": body_path.relative_to(sdir).as_posix(), "body_sha256": digest,
                "body_length": len(body), "retrieved_at_utc": time, "final_url": url, **fields,
            })
            return digest

        published_urls = [sn_url, vylr_url] + [
            f"https://press.spglobal.com/2026-08-15-synthetic-archive-entry-{i}" for i in range(SEARCH_PAGE_SIZE - 2)
        ]
        search_body = "<html>" + "".join(f'<a href="{url}">Test archive entry</a>' for url in published_urls) + "</html>"
        receipt("search_page", "search-0", "https://press.spglobal.com/", search_body.encode(), obs_utc, page_number=0)
        vylr_at = "2026-11-22T20:42:30.532909+00:00"
        sn_at = "2026-11-27T18:20:19.365202+00:00"

        def table(headings: tuple[str, ...], rows: list[tuple[str, ...]], *, table_id: str = "") -> bytes:
            header = "<tr>" + "".join(f"<th>{escape(title)}</th>" for title in headings) + "</tr>"
            body = "".join("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in row) + "</tr>" for row in rows)
            return f'<html><table id="{table_id}">{header}{body}</table></html>'.encode()

        release_headings = ("Effective Date", "Index Name", "Action", "Company Name", "Ticker", "GICS Sector")
        vylr_body = table(release_headings, [
            ("2026-10-01", "S&P 500", "Addition", "Vylor", "VYLR", "Consumer Staples"),
            ("2026-10-06", "S&P 500", "Addition", "Twilio", "TWLO", "Information Technology"),
            ("2026-10-06", "S&P 500", "Deletion", "Corteva", "CTVA", "Materials"),
            ("2026-10-06", "S&P 500", "Deletion", "Warner Bros. Discovery", "WBD", "Communication Services"),
        ])
        sn_body = table(release_headings, [
            ("2026-12-02", "S&P 500", "Addition", "SharkNinja", "SN", "Consumer Discretionary"),
            ("2026-12-02", "S&P 500", "Deletion", "AES", "AES", "Utilities"),
        ])
        vylr_sha = receipt("release", "release-vylr", vylr_url, vylr_body, vylr_at,
                           source_url=vylr_url, published_date="2026-10-01")
        sn_sha = receipt("release", "release-sn", sn_url, sn_body, sn_at,
                         source_url=sn_url, published_date="2026-11-23")

        obs_df = pd.DataFrame(aug_rows).copy()
        # Add VYLR + TWLO and remove CTVA + WBD so active line count remains 503
        for rem_t, eff_s in (("CTVA", "2026-10-06T04:00:00Z"), ("WBD", "2026-10-06T04:00:00Z")):
            obs_df.loc[obs_df["ticker"] == rem_t, "effective_to_utc"] = pd.Timestamp(eff_s)
        extra_obs = [
            {
                "ticker": "VYLR",
                "security_id": "cik:0002128626",
                "effective_from_utc": pd.Timestamp("2026-10-01T04:00:00Z"),
                "effective_to_utc": pd.NaT,
                "available_at_utc": pd.Timestamp("2026-11-22T20:42:30Z"),
                "sector": "Consumer Staples",
                "source": "spglobal_official_point_in_time",
            },
            {
                "ticker": "TWLO",
                "security_id": "cik:0001447669",
                "effective_from_utc": pd.Timestamp("2026-10-06T04:00:00Z"),
                "effective_to_utc": pd.NaT,
                "available_at_utc": pd.Timestamp("2026-11-22T20:42:30Z"),
                "sector": "Information Technology",
                "source": "spglobal_official_point_in_time",
            },
        ]
        if include_rename:
            # Rename EQR -> VMRK on cik:0000906107
            obs_df.loc[obs_df["ticker"] == "EQR", "effective_to_utc"] = pd.Timestamp("2026-11-27T18:20:20Z")
            extra_obs.append(
                {
                    "ticker": "VMRK",
                    "security_id": "cik:0000906107",
                    "effective_from_utc": pd.Timestamp("2026-11-27T18:20:20Z"),
                    "effective_to_utc": pd.NaT,
                    "available_at_utc": pd.Timestamp("2026-11-27T18:20:20Z"),
                    "sector": "Real Estate",
                    "source": "spglobal_current_anchor_sec_identity",
                }
            )
        obs_df = pd.concat([obs_df, pd.DataFrame(extra_obs)], ignore_index=True)
        obs_pq = sdir / "memberships.parquet"
        obs_df.to_parquet(obs_pq, index=False)

        # Build SEC company_tickers.json (`identity_anchor`) with SharkNinja = 0001957132
        ct_body = json.dumps(
            {
                "0": {"cik_str": 1957132, "ticker": "SN", "title": "SharkNinja, Inc."},
                "1": {"cik_str": 874761, "ticker": "AES", "title": "AES CORP"},
                "2": {"cik_str": 2011641, "ticker": "FERG", "title": "Ferguson Enterprises Inc."},
                "3": {"cik_str": 2128626, "ticker": "VYLR", "title": "Vylor Inc."},
                "4": {"cik_str": 1447669, "ticker": "TWLO", "title": "TWILIO INC"},
                "5": {"cik_str": 1067983, "ticker": "BRK-B", "title": "BERKSHIRE HATHAWAY INC"},
                "6": {"cik_str": 14693, "ticker": "BF-B", "title": "BROWN FORMAN CORP"},
                "7": {"cik_str": 798354, "ticker": "FISV", "title": "FISERV INC"},
                "8": {"cik_str": 906107, "ticker": "VMRK", "title": "VERIMARK RESIDENTIAL"},
            }
        ).encode("utf-8")
        receipt("identity_anchor", "identity_anchor", "https://www.sec.gov/files/company_tickers.json", ct_body, obs_utc)

        # Anchor CSV
        act_obs = obs_df[obs_df["effective_to_utc"].isna()]
        anc_rows = [
            {
                "ticker": str(r.ticker),
                "company": str(r.ticker),
                "sector": str(r.sector),
                "industry": str(r.sector),
                "cik": str(r.security_id).split(":", 1)[1],
            }
            for r in act_obs.itertuples(index=False)
        ]
        pd.DataFrame(anc_rows).to_csv(sdir / "current_anchor.csv", index=False)
        anchor_body = table(
            ("Symbol", "Security", "GICS Sector", "GICS Sub-Industry", "CIK"),
            [(r["ticker"], r["company"], r["sector"], r["industry"], r["cik"]) for r in anc_rows],
            table_id="constituents",
        )
        receipt("anchor", "anchor", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", anchor_body, obs_utc)

        observed_events = [
            {
                "action": "addition",
                "ticker": "VYLR",
                "company": "Vylor",
                "sector": "Consumer Staples",
                "effective_at_utc": "2026-10-01T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": vylr_sha,
                "source_url": vylr_url,
            },
            {
                "action": "addition",
                "ticker": "TWLO",
                "company": "Twilio",
                "sector": "Information Technology",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": vylr_sha,
                "source_url": vylr_url,
            },
            {
                "action": "deletion",
                "ticker": "CTVA",
                "company": "Corteva",
                "sector": "Materials",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": vylr_sha,
                "source_url": vylr_url,
            },
            {
                "action": "deletion",
                "ticker": "WBD",
                "company": "Warner Bros. Discovery",
                "sector": "Communication Services",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": vylr_sha,
                "source_url": vylr_url,
            },
        ]
        pending = [
            {
                "action": "addition",
                "ticker": "SN",
                "company": "SharkNinja",
                "sector": "Consumer Discretionary",
                "effective_at_utc": "2026-12-02T05:00:00+00:00",
                "source_published_date": "2026-11-23",
                "source_sha256": sn_sha,
                "source_url": sn_url,
            },
            {
                "action": "deletion",
                "ticker": "AES",
                "company": "AES",
                "sector": "Utilities",
                "effective_at_utc": "2026-12-02T05:00:00+00:00",
                "source_published_date": "2026-11-23",
                "source_sha256": sn_sha,
                "source_url": sn_url,
            },
        ]
        (sdir / "observed_events.json").write_text(json.dumps(observed_events + pending, indent=2), encoding="utf-8")
        (sdir / "pending_changes.json").write_text(json.dumps(pending, indent=2), encoding="utf-8")
        (sdir / "release_outcomes.json").write_text(
            json.dumps(
                [
                    {
                        "source_url": vylr_url,
                        "published_date": "2026-10-01",
                        "source_sha256": vylr_sha,
                        "first_observed_at_utc": vylr_at,
                        "disposition": "membership_event",
                        "event_count": 4,
                    },
                    {
                        "source_url": sn_url,
                        "published_date": "2026-11-23",
                        "source_sha256": sn_sha,
                        "first_observed_at_utc": sn_at,
                        "disposition": "membership_event",
                        "event_count": 2,
                    },
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        _seal_observed_snapshot(sdir, {
                    "schema": "market_predictor.research_lane.sp500_observed_manifest.v1",
                    "status": "complete",
                    "request_sha256": request_sha,
                    "closed_cutoff_date": "2026-08-15",
                    "observed_at_utc": obs_utc,
                    "effective_horizon_date": horizon_d,
                    "anchor_constituent_count": len(anc_rows),
                    "membership_sha256": file_sha256(obs_pq),
                    "membership_intervals": len(obs_df),
                    "security_count": int(obs_df["security_id"].nunique()),
                    "ticker_count": int(obs_df["ticker"].nunique()),
                    "observed_event_count": len(observed_events) + len(pending),
                    "pending_change_count": len(pending),
                    "official_search_page_count": 1,
                    "new_release_count": 2,
                    **{key: {"path": filename, "sha256": file_sha256(sdir / filename)}
                        for key, filename in (
                            ("membership_artifact", "memberships.parquet"), ("anchor_artifact", "current_anchor.csv"),
                            ("event_artifact", "observed_events.json"), ("outcome_artifact", "release_outcomes.json"),
                            ("pending_artifact", "pending_changes.json"),
                        )},
                    "production_ready": False,
        })

    # Snapshot 1: Nov 27 18:20:20Z (early observation of SN/AES pending change)
    _write_obs_snapshot("sp500_observed_20261127T182014Z", "2026-11-27T18:20:20.421745+00:00", "2026-11-27")
    # Snapshot 2: Nov 30 21:35:36Z (LATE for Dec 1's 20:40:00Z freeze!)
    _write_obs_snapshot("sp500_observed_20261130T213529Z", "2026-11-30T21:35:36.767007+00:00", "2026-11-30")
    _write_obs_snapshot("sp500_observed_20261201T213518Z", "2026-12-01T21:35:24.000000+00:00", "2026-12-01")
    return mp_root, tf_root


def test_d2_adapter_blocks_late_nov30_capture_for_dec1_and_same_day_oct1_without_intraday_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Nov 30 21:35:36Z fails closed for Dec 1 (20:40Z freeze) and Oct 1 VYLR fails without pre-freeze proof."""
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path / "env1", monkeypatch)
    deltas_dir = tmp_path / "deltas"
    rosters_dir = tmp_path / "verified_rosters"

    # 1. Dec 1 with only Nov 30 21:35:36Z (> 20:40:00Z freeze) MUST fail closed and write NO verified roster
    res_dec1_late = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 12, 1),
        mp_root=mp_root,
        tf_root=tf_root,
        delta_output_dir=deltas_dir,
        verified_roster_output_dir=rosters_dir,
    )
    assert res_dec1_late.manifest.eligible_for_live_capture is False
    assert res_dec1_late.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"
    assert res_dec1_late.verified_roster_path is None
    assert not rosters_dir.exists()
    assert res_dec1_late.delta_document["research_only"] is True
    assert res_dec1_late.delta_document["baseline_reconciliation"]["reconciled_canonical_share_lines"] == 503

    # 2. Oct 1 (`VYLR` published_date == 2026-10-01, no pre-freeze intraday proof) MUST fail closed
    res_oct1 = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 10, 1),
        mp_root=mp_root,
        tf_root=tf_root,
        delta_output_dir=deltas_dir,
        verified_roster_output_dir=rosters_dir,
    )
    assert res_oct1.manifest.eligible_for_live_capture is False
    assert res_oct1.verified_roster_path is None

    # The saved August archive was observed after this entry session's roster freeze.
    res_aug5 = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 8, 5), mp_root=mp_root, tf_root=tf_root, delta_output_dir=deltas_dir,
    )
    assert res_aug5.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"


@pytest.mark.parametrize("scope", ["interval", "release"])
def test_d2_adapter_rejects_self_attested_timely_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scope: str,
) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    raw_dir = mp_root / DEFAULT_AUG15_RAW_ARCHIVE_REL
    interval_digest = file_sha256(raw_dir / "_manifest.json")
    release = json.loads((raw_dir / "_manifest.json").read_bytes())["releases"][0]
    proof_path = tmp_path / "timely_proof.json"
    url, digest = ("interval://2026-07-09..2026-08-15", interval_digest) if scope == "interval" else (release["url"], release["sha256"])
    proof = {"source_url": url, "proof_sha256": digest, "verified_available_at_utc": "2026-08-03T19:00:00+00:00"}
    _write_json(proof_path, {"proofs": [proof]})
    with pytest.raises(ValueError, match="Timely proof does not match the retained source digest and observation time"):
        build_proposed_sp500_session_delta(
            entry_session_date=date(2026, 8, 5), mp_root=mp_root, tf_root=tf_root, timely_proof_path=proof_path,
        )

    proof["verified_available_at_utc"] = release["retrieved_at_utc"]
    _write_json(proof_path, {"proofs": [proof]})
    result = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 8, 5), mp_root=mp_root, tf_root=tf_root, timely_proof_path=proof_path,
    )
    assert result.delta_document["upstream_evidence"]["timely_proof_sha256"] == file_sha256(proof_path)
    assert result.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"


def _add_timely_december_snapshots(mp_root: Path) -> None:
    # Add timely pre-freeze snapshots on Nov 30 at 20:35Z (<= 20:40Z freeze for Dec 1)
    # and Dec 1 at 20:35Z (<= 20:40Z freeze for Dec 2)!
    obs_root = mp_root / DEFAULT_SP500_OBSERVED_REL
    nov30_late = obs_root / "sp500_observed_20261130T213529Z"
    for snap_name, obs_ts, horizon_s in (
        ("sp500_observed_20261130T203500Z", "2026-11-30T20:35:00+00:00", "2026-11-30"),
        ("sp500_observed_20261201T203500Z", "2026-12-01T20:35:00+00:00", "2026-12-01"),
    ):
        dst = obs_root / snap_name
        shutil.copytree(nov30_late, dst)
        man = json.loads((nov30_late / "_manifest.json").read_text(encoding="utf-8"))
        man["observed_at_utc"] = obs_ts
        man["effective_horizon_date"] = horizon_s
        for path in (dst / "units").glob("*.json"):
            unit = json.loads(path.read_bytes())
            if unit["role"] != "release":
                unit["retrieved_at_utc"] = obs_ts
                _write_json(path, unit)
        _seal_observed_snapshot(dst, man)


def _check_preclose_cli(mp_root: Path, tf_root: Path, out: Path, entry: str = "2026-12-02") -> tuple[int, dict[str, Any]]:
    result = CliRunner().invoke(research_app, [
        "check-catalyst-lab-preclose-roster", "--entry-session-date", entry,
        "--root", str(mp_root), "--trading-flow-root", str(tf_root), "--output-dir", str(out),
    ])
    assert result.exception is None or isinstance(result.exception, SystemExit), result.exception
    status = json.loads(result.output)
    assert json.loads(Path(status["status_path"]).read_bytes()) == status
    assert status["scope"] == "d2_roster_only"
    return result.exit_code, status


@pytest.mark.parametrize(("clock_case", "blocker"), [
    (None, None),
    ("late_acquisition", "BLOCKED_FREEZE_PASSED"),
    ("late_decision", "BLOCKED_FREEZE_PASSED"),
    ("late_publication", "BLOCKED_FREEZE_PASSED"),
    ("acquisition_rollback", "BLOCKED_ACQUISITION"),
    ("decision_rollback", "BLOCKED_D2"),
])
def test_preclose_cli_binds_only_fresh_timely_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clock_case: str | None, blocker: str | None,
) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    _add_timely_december_snapshots(mp_root)
    source = mp_root / DEFAULT_SP500_OBSERVED_REL / "sp500_observed_20261201T203500Z"
    acquired_at = "2026-12-01T20:35:00+00:00"
    clock = datetime.fromisoformat("2026-12-01T20:34:59+00:00")
    late = datetime.fromisoformat("2026-12-01T20:40:00.000001+00:00")
    acquired_finish = datetime.fromisoformat("2026-12-01T20:35:02+00:00")
    out = tmp_path / "preclose"

    def collect(*, output_directory: Path, **kwargs: Any) -> dict[str, Any]:
        nonlocal clock
        assert kwargs["base_membership_directory"] == mp_root / DEFAULT_AUG15_MEMBERSHIP_REL
        assert kwargs["closed_event_directory"] == mp_root / DEFAULT_AUG15_EVENTS_REL
        shutil.copytree(source, output_directory)
        clock = {
            "late_acquisition": late,
            "acquisition_rollback": datetime.fromisoformat("2026-12-01T20:34:59.500000+00:00"),
        }.get(clock_case, acquired_finish)
        return json.loads((output_directory / "_manifest.json").read_bytes())

    def verify(*args: Any) -> dict[str, Any]:
        nonlocal clock
        value = read_session_decision(*args)
        if clock_case == "late_decision":
            clock = late
        if clock_case == "decision_rollback":
            clock = datetime.fromisoformat("2026-12-01T20:35:01+00:00")
        return value

    def build(**kwargs: Any) -> d2_roster_adapter.D2SessionBuildResult:
        nonlocal clock
        result = build_proposed_sp500_session_delta(**kwargs)
        if clock_case == "late_publication":
            clock = late
        return result

    monkeypatch.setattr(preclose_roster, "_utc_now", lambda: clock)
    monkeypatch.setattr(preclose_roster, "_collect_research_lane_observed_sp500_membership", collect)
    monkeypatch.setattr(d2_session_decision, "read_session_decision", verify)
    monkeypatch.setattr(preclose_roster, "build_proposed_sp500_session_delta", build)
    code, status = _check_preclose_cli(mp_root, tf_root, out)
    attempt = Path(status["status_path"]).parent
    assert status["observed_at_utc"] == acquired_at
    assert status["freeze_cutoff_utc"] == "2026-12-01T20:40:00+00:00"
    assert status["started_at_utc"] != status["observed_at_utc"] != status["acquisition_finished_at_utc"]
    if blocker is not None:
        assert code == 2 and status["status"] == blocker
        assert not status["eligible_for_live_capture"]
        assert not (attempt / "observed").exists()
        assert list((attempt / "acquisition").glob("sp500_observed_*/_manifest.json"))
        pointer = attempt / "decision" / "2026-12-02.json"
        if clock_case == "late_publication":
            assert not pointer.exists()
            assert pointer.with_suffix(".unpublished").is_file()
            assert status["decision_publication_finished_at_utc"] == late.isoformat()
        if pointer.exists():
            with pytest.raises(ValueError, match="blocked"):
                read_session_decision(pointer, pointer.read_bytes(), date(2026, 12, 2))
        return

    assert code == 0 and status["eligible_for_live_capture"]
    pointer = Path(status["decision_path"])
    decision = read_session_decision(pointer, pointer.read_bytes(), date(2026, 12, 2))
    assert decision["eligible_for_live_capture"] is True
    assert Path(status["observation_path"]).is_dir()

    # Even a failed acquisition that leaves complete-looking bytes cannot
    # reuse either the previous success or its own uncommitted observation.
    def fail_after_writing(*, output_directory: Path, **kwargs: Any) -> dict[str, Any]:
        collect(output_directory=output_directory, **kwargs)
        raise RuntimeError("fresh acquisition failed")

    monkeypatch.setattr(preclose_roster, "_collect_research_lane_observed_sp500_membership", fail_after_writing)
    code, retry = _check_preclose_cli(mp_root, tf_root, out)
    retry_attempt = Path(retry["status_path"]).parent
    assert code == 2 and retry["status"] == "BLOCKED_ACQUISITION"
    assert not retry["eligible_for_live_capture"]
    assert retry_attempt != attempt
    assert list((retry_attempt / "acquisition").glob("sp500_observed_*/_manifest.json"))
    assert not (retry_attempt / "observed").exists()
    assert not (retry_attempt / "decision").exists()
    assert pointer.exists()


def test_preclose_cli_checks_xnys_early_close_before_acquisition(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_acquisition(**kwargs: Any) -> None:
        pytest.fail(f"Unexpected acquisition: {kwargs}")

    monkeypatch.setattr(preclose_roster, "_utc_now", lambda: datetime.fromisoformat("2026-11-27T17:40:00.000001+00:00"))
    monkeypatch.setattr(preclose_roster, "_collect_research_lane_observed_sp500_membership", unexpected_acquisition)
    code, status = _check_preclose_cli(tmp_path, tmp_path, tmp_path / "preclose", entry="2026-11-30")
    assert code == 2 and status["status"] == "BLOCKED_FREEZE_PASSED"
    assert status["prior_session_date"] == "2026-11-27"
    assert status["freeze_cutoff_utc"] == "2026-11-27T17:40:00+00:00"


def test_preclose_overlap_isolates_acquisitions_and_decisions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    _add_timely_december_snapshots(mp_root)
    source = mp_root / DEFAULT_SP500_OBSERVED_REL / "sp500_observed_20261201T203500Z"
    barrier = Barrier(2)
    clock = datetime.fromisoformat("2026-12-01T20:35:00+00:00")

    def collect(*, output_directory: Path, **kwargs: Any) -> dict[str, Any]:
        shutil.copytree(source, output_directory)
        if barrier.wait(timeout=10) == 0:
            raise RuntimeError("one acquisition failed")
        return json.loads((output_directory / "_manifest.json").read_bytes())

    def check() -> dict[str, Any]:
        return preclose_roster.check_preclose_roster(
            entry_session_date=date(2026, 12, 2),
            mp_root=mp_root, tf_root=tf_root, output_dir=tmp_path / "preclose", maximum_pages=12,
        )

    monkeypatch.setattr(preclose_roster, "_utc_now", lambda: clock)
    monkeypatch.setattr(preclose_roster, "_collect_research_lane_observed_sp500_membership", collect)
    with ThreadPoolExecutor(max_workers=2) as pool:
        attempts = [pool.submit(check) for _ in range(2)]
        blocked, eligible = sorted((attempt.result(timeout=30) for attempt in attempts), key=lambda s: s["eligible_for_live_capture"])
    assert blocked["status"] == "BLOCKED_ACQUISITION"
    assert eligible["eligible_for_live_capture"] is True
    assert not (Path(blocked["status_path"]).parent / "observed").exists()
    assert Path(eligible["observation_path"]).is_dir()


@pytest.mark.parametrize("pin", ["manifest_sha256", "membership_table_sha256", "authority_sha256", "universe_sha256"])
def test_d2_adapter_rejects_wrong_july_parent_pin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pin: str) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    _add_timely_december_snapshots(mp_root)
    parent_path = mp_root / DEFAULT_AUG15_MEMBERSHIP_REL / "_manifest.json"
    parent = json.loads(parent_path.read_bytes())
    parent["extension_parent"][pin] = "0" * 64
    parent_path.write_text(json.dumps(parent), encoding="utf-8")

    with pytest.raises(ValueError, match="July.*parent"):
        build_proposed_sp500_session_delta(entry_session_date=date(2026, 12, 2), mp_root=mp_root, tf_root=tf_root)


@pytest.mark.parametrize("mutation", ["missing_pending", "truncated_events", "wrong_event", "missing_receipt", "coordinated_strip"])
def test_d2_adapter_rejects_incomplete_observed_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mutation: str,
) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    _add_timely_december_snapshots(mp_root)
    observed = mp_root / DEFAULT_SP500_OBSERVED_REL / "sp500_observed_20261201T203500Z"
    if mutation == "missing_pending":
        (observed / "pending_changes.json").unlink()
    elif mutation == "missing_receipt":
        (observed / "release_outcomes.json").unlink()
    else:
        events_path = observed / "observed_events.json"
        events = json.loads(events_path.read_bytes())
        if mutation in {"truncated_events", "coordinated_strip"}:
            events = [event for event in events if event["ticker"] not in {"SN", "AES"}]
        else:
            next(event for event in events if event["ticker"] == "SN")["ticker"] = "ZZZ"
        events_path.write_text(json.dumps(events), encoding="utf-8")
        if mutation == "coordinated_strip":
            pending_path = observed / "pending_changes.json"
            _write_json(pending_path, [])
            outcomes_path = observed / "release_outcomes.json"
            outcomes = json.loads(outcomes_path.read_bytes())
            for outcome in outcomes:
                if "SharkNinja" in outcome["source_url"]:
                    outcome["event_count"] = 0
                    outcome["disposition"] = "no_membership_event_verified_by_anchor"
            _write_json(outcomes_path, outcomes)
            manifest = json.loads((observed / "_manifest.json").read_bytes())
            for key, path in (("event_artifact", events_path), ("pending_artifact", pending_path), ("outcome_artifact", outcomes_path)):
                manifest[key]["sha256"] = file_sha256(path)
            manifest["observed_event_count"] = len(events)
            manifest["pending_change_count"] = 0
            _seal_observed_snapshot(observed, manifest)

    with pytest.raises(ValueError, match="Observed S&P 500"):
        build_proposed_sp500_session_delta(entry_session_date=date(2026, 12, 2), mp_root=mp_root, tf_root=tf_root)


def test_d2_adapter_retry_revokes_the_published_roster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    _add_timely_december_snapshots(mp_root)
    observed = mp_root / DEFAULT_SP500_OBSERVED_REL / "sp500_observed_20261201T203500Z"
    late_observed = tmp_path / "late-observed"
    late_observed.mkdir()
    for snapshot in (mp_root / DEFAULT_SP500_OBSERVED_REL).iterdir():
        if "203500Z" not in snapshot.name:
            shutil.copytree(snapshot, late_observed / snapshot.name)
    session = date(2026, 12, 2)
    deltas = tmp_path / "deltas"
    rosters = tmp_path / "rosters"

    def publish(observed_root: Path) -> Any:
        return build_proposed_sp500_session_delta(
            entry_session_date=session, mp_root=mp_root, tf_root=tf_root,
            observed_root=observed_root, delta_output_dir=deltas, verified_roster_output_dir=rosters,
        )

    def read() -> Any:
        return build_sp500_prospective_manifests_for_sessions(
            session_dates=[session], mp_root=mp_root, tf_root=tf_root,
            constituent_changes_path=deltas / f"{session}.json",
        )[session]

    good = publish(observed.parent)
    assert read() == good.manifest and good.manifest.eligible_for_live_capture
    good_pointer = json.loads(good.decision_path.read_bytes())
    late = publish(late_observed)
    assert read() == late.manifest and not late.manifest.eligible_for_live_capture
    assert late.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"
    assert json.loads(late.decision_path.read_bytes())["roster_file_sha256"] is None
    assert late.verified_roster_path is None
    assert not (rosters / f"sp500_manifest_{session}.json").exists()

    regenerated = publish(observed.parent)
    assert read() == regenerated.manifest and regenerated.manifest.eligible_for_live_capture
    regenerated_pointer = json.loads(regenerated.decision_path.read_bytes())
    for generation, pointer in ((good, good_pointer), (regenerated, regenerated_pointer)):
        assert generation.verified_roster_path is not None and generation.verified_roster_path.is_file()
        assert pointer["roster_file_sha256"] == file_sha256(generation.verified_roster_path)
        assert pointer["delta_sha256"] == file_sha256(generation.delta_path) == generation.delta_sha256
        assert next(
            p["sha256"] for p in generation.manifest.input_provenance if p["category"] == "dated_sp500_constituent_changes"
        ) == file_sha256(generation.delta_path)
    assert good.delta_path != regenerated.delta_path
    with pytest.raises(ValueError, match="audit artifact"):
        build_sp500_prospective_manifest(
            entry_session_date=session, mp_root=mp_root, tf_root=tf_root, constituent_changes_path=good.delta_path,
        )

    raw = regenerated.delta_path.read_bytes()
    regenerated.delta_path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="delta hash"):
        read()
    regenerated.delta_path.write_bytes(raw)
    (regenerated.delta_path.parent / "manifest.json").write_bytes(b"{}\n")
    with pytest.raises(ValueError, match="manifest or delta provenance"):
        read()

    (observed / "pending_changes.json").unlink()
    with pytest.raises(ValueError, match="Observed S&P 500"):
        publish(observed.parent)
    with pytest.raises(ValueError, match="D2 session .*blocked"):
        read()

    prior_session = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 12, 1), mp_root=mp_root, tf_root=tf_root, delta_output_dir=deltas,
    )
    assert prior_session.manifest.eligible_for_live_capture


def test_d2_adapter_serializes_overlapping_session_retries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path, monkeypatch)
    late_observed = tmp_path / "late-observed"
    observed = mp_root / DEFAULT_SP500_OBSERVED_REL
    shutil.copytree(observed, late_observed)
    _add_timely_december_snapshots(mp_root)
    session = date(2026, 12, 2)
    deltas = tmp_path / "deltas"

    def publish(source: Path, day: date = session) -> d2_roster_adapter.D2SessionBuildResult:
        return build_proposed_sp500_session_delta(
            entry_session_date=day, mp_root=mp_root, tf_root=tf_root, observed_root=source, delta_output_dir=deltas,
        )

    first = publish(observed)
    original_pointer = first.decision_path.read_bytes()
    held = Event()
    release = Event()

    def hold_first_eligible_writer(**kwargs: Any) -> Any:
        manifest = _build_unpublished_d2_manifest(**kwargs)
        if kwargs["entry_session_date"] == session and manifest.eligible_for_live_capture and not held.is_set():
            held.set()
            assert release.wait(25), "test did not release the session writer"
        return manifest

    monkeypatch.setattr(d2_roster_adapter, "_build_unpublished_d2_manifest", hold_first_eligible_writer)
    with ThreadPoolExecutor(max_workers=1) as executor:
        writer = executor.submit(publish, observed)
        try:
            assert held.wait(25), "writer did not reach manifest staging"
            generations = first.delta_path.parent.parent
            existing_generations = set(generations.iterdir())
            with pytest.raises(ValueError, match="Another writer owns D2 session"):
                publish(late_observed)
            assert first.decision_path.read_bytes() == original_pointer
            assert set(generations.iterdir()) == existing_generations
            independent = publish(observed, date(2026, 12, 1))
            assert independent.manifest.eligible_for_live_capture
        finally:
            release.set()
        assert writer.result(timeout=25).manifest.eligible_for_live_capture

    late = publish(late_observed)
    assert late.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"
    current = build_sp500_prospective_manifests_for_sessions(session_dates=[session], constituent_changes_path=deltas)
    assert current[session] == late.manifest
    assert not current[session].eligible_for_live_capture


def test_d2_adapter_sn_addition_aes_deletion_dec2_and_expired_sn_cik_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify timely pre-freeze snapshots qualify Dec 1 (pre-SN/AES) and Dec 2 (SN=0001957132 added, AES removed)."""
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path / "env2", monkeypatch)
    _add_timely_december_snapshots(mp_root)

    deltas_dir = tmp_path / "deltas"
    rosters_dir = tmp_path / "rosters"

    # 1. Session BEFORE SN/AES (`2026-12-01`): AES active, SN not yet active, VMRK rename active, 500 CIKs / 503 lines
    res_dec1 = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 12, 1),
        mp_root=mp_root,
        tf_root=tf_root,
        delta_output_dir=deltas_dir,
        verified_roster_output_dir=rosters_dir,
    )
    assert res_dec1.manifest.eligible_for_live_capture is True
    assert res_dec1.verified_roster_path is not None and res_dec1.verified_roster_path.is_file()
    assert res_dec1.manifest.constituent_issuer_count == 500
    assert res_dec1.manifest.total_active_share_lines == 503
    assert res_dec1.manifest.resolve_ticker("AES")[0] is not None
    assert res_dec1.manifest.resolve_ticker("SN")[0] is None
    assert res_dec1.manifest.resolve_ticker("VMRK")[0] is not None
    assert res_dec1.manifest.resolve_ticker("EQR")[0] is None
    # Verify both BRK-B and BRK.B resolve to Berkshire's permanent CIK
    brk_dash = res_dec1.manifest.resolve_ticker("BRK-B")[0]
    brk_dot = res_dec1.manifest.resolve_ticker("BRK.B")[0]
    assert brk_dash is not None and brk_dash == brk_dot and brk_dash.sec_cik == "0001067983"
    # Verify GOOGL/GOOG, FOXA/FOX, NWSA/NWS remain deduplicated by issuer
    for prim, sec, cik10 in (("GOOGL", "GOOG", "0001652044"), ("FOXA", "FOX", "0001754301"), ("NWSA", "NWS", "0001564708")):
        c1 = res_dec1.manifest.resolve_ticker(prim)[0]
        c2 = res_dec1.manifest.resolve_ticker(sec)[0]
        assert c1 is not None and c1 == c2 and c1.sec_cik == cik10

    # 2. Session OF SN/AES (`2026-12-02`, effective `2026-12-02T05:00:00Z`):
    #    SN resolves to SharkNinja (`0001957132`), expired 2020 `0001528837` is explicitly rejected, AES is removed!
    runner = CliRunner()
    cli_res = runner.invoke(
        research_app,
        [
            "build-catalyst-lab-sp500-deltas",
            "--root",
            str(mp_root),
            "--trading-flow-root",
            str(tf_root),
            "--entry-session-date",
            "2026-12-02",
            "--delta-output-dir",
            str(deltas_dir),
            "--verified-roster-dir",
            str(rosters_dir),
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    cli_payload = json.loads(cli_res.stdout)
    assert cli_payload["sessions"][0]["eligible_for_live_capture"] is True
    assert Path(cli_payload["sessions"][0]["decision_path"]) == deltas_dir / "2026-12-02.json"

    delta_dec2 = json.loads(Path(cli_payload["sessions"][0]["delta_path"]).read_bytes())
    sn_changes = [c for c in delta_dec2["changes"] if c.get("ticker") == "SN"]
    assert len(sn_changes) == 1
    assert sn_changes[0]["sec_cik"] == "0001957132"
    assert sn_changes[0]["effective_from_utc"] == "2026-12-02T05:00:00+00:00"
    assert sn_changes[0]["announced_at_utc"] == "2026-11-27T18:20:19.365202+00:00"
    aes_changes = [c for c in delta_dec2["changes"] if c.get("ticker") == "AES"]
    assert len(aes_changes) == 1 and aes_changes[0]["sec_cik"] == "0000874761"
    assert aes_changes[0]["effective_from_utc"] == "2026-12-02T05:00:00+00:00"
    rejected_ciks = {r["cik"] for r in delta_dec2["expired_roster_span_conflicts_rejected"]}
    assert "0001528837" in rejected_ciks

    published_dec2 = build_sp500_prospective_manifest(
        entry_session_date=date(2026, 12, 2), constituent_changes_path=deltas_dir,
    )
    roster_dec2 = published_dec2.to_dict()
    assert roster_dec2["constituent_issuer_count"] == 500
    assert roster_dec2["total_active_share_lines"] == 503
    sn_const = [c for c in roster_dec2["constituents"] if c["primary_ticker"] == "SN"]
    assert len(sn_const) == 1 and sn_const[0]["sec_cik"] == "0001957132"
    assert [c for c in roster_dec2["constituents"] if c["primary_ticker"] == "AES"] == []
    for primary, secondary in (("GOOGL", "GOOG"), ("FOXA", "FOX"), ("NWSA", "NWS")):
        issuer = published_dec2.resolve_ticker(primary)[0]
        assert issuer is not None and issuer == published_dec2.resolve_ticker(secondary)[0]

    # 3. Tampering with August 15 security_exclusions.json MUST fail integrity check
    excl_p = mp_root / DEFAULT_AUG15_MEMBERSHIP_REL / "security_exclusions.json"
    excl_p.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_proposed_sp500_session_delta(
            entry_session_date=date(2026, 12, 2),
            mp_root=mp_root,
            tf_root=tf_root,
            delta_output_dir=deltas_dir,
        )
