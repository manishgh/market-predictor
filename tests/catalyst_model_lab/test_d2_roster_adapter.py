"""Regression tests for Owner Decision D2 S&P 500 post-archive roster adapter and per-session deltas."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from typer.testing import CliRunner

from market_predictor.catalyst_model_lab.d2_roster_adapter import (
    DEFAULT_AUG15_EVENTS_REL,
    DEFAULT_AUG15_MEMBERSHIP_REL,
    DEFAULT_AUG15_RAW_ARCHIVE_REL,
    DEFAULT_LIVE_ROSTER_SPANS_REL,
    DEFAULT_SP500_OBSERVED_REL,
    build_proposed_sp500_session_delta,
)
from market_predictor.catalyst_model_lab.hashing import file_sha256
from market_predictor.research_cli import app as research_app
from tests.catalyst_model_lab.test_prospective_manifest_and_collector import (
    BASELINE_SP500_MANIFEST_PATH,
    _materialize_manifest_archive_fixture,
)


def _build_synthetic_d2_mp_root(base_dir: Path) -> tuple[Path, Path]:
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
                "extension_parent": {"cutoff_date": "2026-07-08", "manifest_sha256": "097e" * 16},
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
        body_p = sdir / "bodies/sec_ct.json"
        body_p.write_bytes(ct_body)
        (sdir / "units/identity_anchor.json").write_text(
            json.dumps(
                {
                    "role": "identity_anchor",
                    "body_path": "bodies/sec_ct.json",
                    "body_sha256": file_sha256(body_p),
                    "retrieved_at_utc": obs_utc,
                }
            ),
            encoding="utf-8",
        )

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

        observed_events = [
            {
                "action": "addition",
                "ticker": "VYLR",
                "company": "Vylor",
                "sector": "Consumer Staples",
                "effective_at_utc": "2026-10-01T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": "953d" * 16,
                "source_url": vylr_url,
            },
            {
                "action": "addition",
                "ticker": "TWLO",
                "company": "Twilio",
                "sector": "Information Technology",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": "953d" * 16,
                "source_url": vylr_url,
            },
            {
                "action": "deletion",
                "ticker": "CTVA",
                "company": "Corteva",
                "sector": "Materials",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": "953d" * 16,
                "source_url": vylr_url,
            },
            {
                "action": "deletion",
                "ticker": "WBD",
                "company": "Warner Bros. Discovery",
                "sector": "Communication Services",
                "effective_at_utc": "2026-10-06T04:00:00+00:00",
                "source_published_date": "2026-10-01",
                "source_sha256": "953d" * 16,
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
                "source_sha256": "344c" * 16,
                "source_url": sn_url,
            },
            {
                "action": "deletion",
                "ticker": "AES",
                "company": "AES",
                "sector": "Utilities",
                "effective_at_utc": "2026-12-02T05:00:00+00:00",
                "source_published_date": "2026-11-23",
                "source_sha256": "344c" * 16,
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
                        "source_sha256": "953d" * 16,
                        "first_observed_at_utc": "2026-11-22T20:42:30.532909+00:00",
                        "disposition": "membership_event",
                        "event_count": 4,
                    },
                    {
                        "source_url": sn_url,
                        "published_date": "2026-11-23",
                        "source_sha256": "344c" * 16,
                        "first_observed_at_utc": "2026-11-27T18:20:19.365202+00:00",
                        "disposition": "membership_event",
                        "event_count": 2,
                    },
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        (sdir / "_manifest.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "observed_at_utc": obs_utc,
                    "effective_horizon_date": horizon_d,
                    "anchor_constituent_count": len(anc_rows),
                    "membership_sha256": file_sha256(obs_pq),
                    "production_ready": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # Snapshot 1: Nov 27 18:20:20Z (early observation of SN/AES pending change)
    _write_obs_snapshot("sp500_observed_20261127T182014Z", "2026-11-27T18:20:20.421745+00:00", "2026-11-27")
    # Snapshot 2: Nov 30 21:35:36Z (LATE for Dec 1's 20:40:00Z freeze!)
    _write_obs_snapshot("sp500_observed_20261130T213529Z", "2026-11-30T21:35:36.767007+00:00", "2026-11-30")
    return mp_root, tf_root


def test_d2_adapter_blocks_late_nov30_capture_for_dec1_and_same_day_oct1_without_intraday_proof(tmp_path: Path) -> None:
    """Verify Nov 30 21:35:36Z fails closed for Dec 1 (20:40Z freeze) and Oct 1 VYLR fails without pre-freeze proof."""
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path / "env1")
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

    # 3. Aug 5 (`FERG`/`EA` in closed archive retrieved 2026-08-16T06:58Z) fails closed without timely proof,
    #    and succeeds when explicit timestamped timely proof <= 2026-08-04T19:40:00Z is provided!
    res_aug5_unproven = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 8, 5),
        mp_root=mp_root,
        tf_root=tf_root,
        delta_output_dir=deltas_dir,
    )
    assert res_aug5_unproven.manifest.eligible_for_live_capture is False
    assert res_aug5_unproven.manifest.manifest_status == "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE"

    proof_p = tmp_path / "aug5_timely_proof.json"
    proof_p.write_text(
        json.dumps(
            {
                "proofs": [
                    {
                        "source_url": "interval://2026-07-09..2026-08-15",
                        "verified_available_at_utc": "2026-08-04T19:00:00+00:00",
                        "proof_reference": "archived-press-feed-20260804",
                    },
                    {
                        "source_url": "https://press.spglobal.com/2026-07-31-Ferguson-Set-to-Join-S-P-500",
                        "verified_available_at_utc": "2026-07-31T21:15:00+00:00",
                        "proof_reference": "spglobal-wire-20260731T2115Z",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    # Before Aug 5 (`2026-08-04`, with proof at `2026-08-03T19:00Z`): EA still active, FERG not yet active!
    proof_aug4 = tmp_path / "aug4_timely_proof.json"
    proof_aug4.write_text(
        json.dumps(
            {
                "proofs": [
                    {
                        "source_url": "interval://2026-07-09..2026-08-15",
                        "verified_available_at_utc": "2026-08-03T19:00:00+00:00",
                        "proof_reference": "archived-press-feed-20260803",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    res_aug4_ok = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 8, 4),
        mp_root=mp_root,
        tf_root=tf_root,
        timely_proof_path=proof_aug4,
        delta_output_dir=deltas_dir,
        verified_roster_output_dir=rosters_dir,
    )
    assert res_aug4_ok.manifest.eligible_for_live_capture is True
    assert res_aug4_ok.manifest.constituent_issuer_count == 500
    assert res_aug4_ok.manifest.total_active_share_lines == 503
    assert res_aug4_ok.manifest.resolve_ticker("EA")[0] is not None
    assert res_aug4_ok.manifest.resolve_ticker("FERG")[0] is None

    res_aug5_ok = build_proposed_sp500_session_delta(
        entry_session_date=date(2026, 8, 5),
        mp_root=mp_root,
        tf_root=tf_root,
        timely_proof_path=proof_p,
        delta_output_dir=deltas_dir,
        verified_roster_output_dir=rosters_dir,
    )
    assert res_aug5_ok.manifest.eligible_for_live_capture is True
    assert res_aug5_ok.manifest.constituent_issuer_count == 500
    assert res_aug5_ok.manifest.total_active_share_lines == 503
    assert res_aug5_ok.manifest.resolve_ticker("FERG")[0] is not None
    assert res_aug5_ok.manifest.resolve_ticker("EA")[0] is None


def test_d2_adapter_sn_addition_aes_deletion_dec2_and_expired_sn_cik_rejection(tmp_path: Path) -> None:
    """Verify timely pre-freeze snapshots qualify Dec 1 (pre-SN/AES) and Dec 2 (SN=0001957132 added, AES removed)."""
    mp_root, tf_root = _build_synthetic_d2_mp_root(tmp_path / "env2")

    # Add timely pre-freeze snapshots on Nov 30 at 20:35Z (<= 20:40Z freeze for Dec 1)
    # and Dec 1 at 20:35Z (<= 20:40Z freeze for Dec 2)!
    obs_root = mp_root / DEFAULT_SP500_OBSERVED_REL
    nov30_late = obs_root / "sp500_observed_20261130T213529Z"
    for snap_name, obs_ts, horizon_s in (
        ("sp500_observed_20261130T203500Z", "2026-11-30T20:35:00+00:00", "2026-11-30"),
        ("sp500_observed_20261201T203500Z", "2026-12-01T20:35:00+00:00", "2026-12-01"),
    ):
        dst = obs_root / snap_name
        dst.mkdir(parents=True, exist_ok=True)
        for sub in ("units", "bodies"):
            (dst / sub).mkdir(parents=True, exist_ok=True)
            for fp in (nov30_late / sub).iterdir():
                (dst / sub / fp.name).write_bytes(fp.read_bytes())
        for fn in ("memberships.parquet", "current_anchor.csv", "observed_events.json", "pending_changes.json", "release_outcomes.json"):
            (dst / fn).write_bytes((nov30_late / fn).read_bytes())
        man = json.loads((nov30_late / "_manifest.json").read_text(encoding="utf-8"))
        man["observed_at_utc"] = obs_ts
        man["effective_horizon_date"] = horizon_s
        (dst / "_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")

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

    delta_dec2 = json.loads((deltas_dir / "2026-12-02.json").read_text(encoding="utf-8"))
    sn_changes = [c for c in delta_dec2["changes"] if c.get("ticker") == "SN"]
    assert len(sn_changes) == 1
    assert sn_changes[0]["sec_cik"] == "0001957132"
    assert sn_changes[0]["effective_from_utc"] == "2026-12-02T05:00:00+00:00"
    assert sn_changes[0]["announced_at_utc"] == "2026-11-27T18:20:19.365202+00:00"
    rejected_ciks = {r["cik"] for r in delta_dec2["expired_roster_span_conflicts_rejected"]}
    assert "0001528837" in rejected_ciks

    roster_dec2 = json.loads((rosters_dir / "sp500_manifest_2026-12-02.json").read_text(encoding="utf-8"))
    assert roster_dec2["constituent_issuer_count"] == 500
    assert roster_dec2["total_active_share_lines"] == 503
    sn_const = [c for c in roster_dec2["constituents"] if c["primary_ticker"] == "SN"]
    assert len(sn_const) == 1 and sn_const[0]["sec_cik"] == "0001957132"
    assert [c for c in roster_dec2["constituents"] if c["primary_ticker"] == "AES"] == []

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
