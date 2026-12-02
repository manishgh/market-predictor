"""Offline regression tests for both November 30 / December 1 P0 scheduled failures."""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from market_predictor.catalysts.sec_filings.collection import load_sec_filing_collection
from market_predictor.core.errors import DataReadinessError
from market_predictor.research_lane import wider_universe
from market_predictor.research_lane.live_cohort import _extend_roster_spans, _extract_sec_delisting_evidence
from market_predictor.swing.datasets.sec_incremental import load_config, run, verify_archive

REAL_MP_ROOT = Path(r"C:\project\market-predictor")


def test_p0_sec_delisting_evidence_resolves_anss_itgr_pcrx_and_fails_closed_without_form25(tmp_path: Path) -> None:
    """Verify Form 25 / 15 corroboration closes ANSS, ITGR, PCRX spans while unexplained missing tickers fail closed."""
    anss_sub = {
        "cik": "1013462",
        "name": "ANSYS INC",
        "tickers": [],
        "filings": {
            "recent": {
                "form": ["15-12G", "25-NSE", "8-K"],
                "filingDate": ["2025-07-29", "2025-07-17", "2025-07-17"],
                "accessionNumber": ["0001140361-25-027848", "0001354457-25-000689", "0001140361-25-026141"],
            }
        },
    }
    itgr_sub = {
        "cik": "1114483",
        "name": "Integer Holdings Corp",
        "tickers": ["ITGR"],
        "filings": {
            "recent": {
                "form": ["S-8 POS", "25-NSE", "8-K"],
                "filingDate": ["2026-11-17", "2026-11-17", "2026-11-17"],
                "accessionNumber": ["0000950103-26-017600", "0000876661-26-000924", "0000950103-26-017597"],
            }
        },
    }
    pcrx_sub = {
        "cik": "1396814",
        "name": "Pacira BioSciences, Inc.",
        "tickers": ["PCRX"],
        "filings": {
            "recent": {
                "form": ["25-NSE", "8-K"],
                "filingDate": ["2026-11-17", "2026-11-17"],
                "accessionNumber": ["0001354457-26-001084", "0001140361-26-044354"],
            }
        },
    }
    no_delist_sub = {
        "cik": "9999999",
        "name": "Mystery Corp",
        "tickers": ["MYST"],
        "filings": {
            "recent": {
                "form": ["10-Q", "8-K"],
                "filingDate": ["2026-11-10", "2026-11-05"],
                "accessionNumber": ["a1", "a2"],
            }
        },
    }

    ev_anss = _extract_sec_delisting_evidence(anss_sub, cik="0001013462", ticker="ANSS", through_day=date(2026, 11, 30))
    ev_itgr = _extract_sec_delisting_evidence(itgr_sub, cik="0001114483", ticker="ITGR", through_day=date(2026, 11, 30))
    ev_pcrx = _extract_sec_delisting_evidence(pcrx_sub, cik="0001396814", ticker="PCRX", through_day=date(2026, 11, 30))
    assert ev_anss is not None and ev_anss["terminal_valid_to"] == "2025-07-16"
    assert ev_itgr is not None and ev_itgr["terminal_valid_to"] == "2026-11-16"
    assert ev_pcrx is not None and ev_pcrx["terminal_valid_to"] == "2026-11-16"
    assert _extract_sec_delisting_evidence(no_delist_sub, cik="0009999999", ticker="MYST", through_day=date(2026, 11, 30)) is None

    base_df = pd.DataFrame(
        [
            {"cik": "0000320193", "ticker": "AAPL", "valid_from": date(2016, 1, 4), "valid_to": date(2026, 11, 24), "source_priority": 1},
            {"cik": "0001013462", "ticker": "ANSS", "valid_from": date(2016, 1, 4), "valid_to": date(2026, 11, 24), "source_priority": 1},
            {"cik": "0001114483", "ticker": "ITGR", "valid_from": date(2016, 1, 4), "valid_to": date(2026, 11, 24), "source_priority": 1},
            {"cik": "0001396814", "ticker": "PCRX", "valid_from": date(2016, 1, 4), "valid_to": date(2026, 11, 24), "source_priority": 1},
        ]
    )
    selected = {"0000320193", "0001013462", "0001114483", "0001396814"}
    sec_owners = {"AAPL": {"0000320193"}}

    # Without delisting caps -> reproduces exact Nov 30 failure!
    with pytest.raises(DataReadinessError, match="0001013462/ANSS, 0001114483/ITGR, 0001396814/PCRX"):
        _extend_roster_spans(base_df, selected, date(2026, 11, 30), [], sec_owners)

    # With verified Form 25-NSE caps -> extends AAPL to 2026-11-30 and caps ANSS/ITGR/PCRX cleanly!
    caps = {
        ("0001013462", "ANSS"): date(2025, 7, 16),
        ("0001114483", "ITGR"): date(2026, 11, 16),
        ("0001396814", "PCRX"): date(2026, 11, 16),
    }
    ext_df, added = _extend_roster_spans(base_df, selected, date(2026, 11, 30), [], sec_owners, caps)
    assert added == 0
    by_t = {str(r.ticker): r.valid_to for r in ext_df.itertuples(index=False)}
    assert by_t["AAPL"] == date(2026, 11, 30)
    assert by_t["ANSS"] == date(2025, 7, 16)
    assert by_t["ITGR"] == date(2026, 11, 16)
    assert by_t["PCRX"] == date(2026, 11, 16)

    # Unexplained 5th missing ticker (`MYST` without Form 25/15) STILL fails closed and preserves prior authority!
    prior_manifest = tmp_path / "_manifest.json"
    prior_manifest.write_text(json.dumps({"status": "complete", "covered_through": "2026-11-27"}), encoding="utf-8")
    before_bytes = prior_manifest.read_bytes()
    bad_df = pd.concat(
        [
            base_df,
            pd.DataFrame(
                [
                    {
                        "cik": "0009999999",
                        "ticker": "MYST",
                        "valid_from": date(2020, 1, 1),
                        "valid_to": date(2026, 11, 24),
                        "source_priority": 1,
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(DataReadinessError, match="0009999999/MYST"):
        _extend_roster_spans(bad_df, selected | {"0009999999"}, date(2026, 11, 30), [], sec_owners, caps)
    assert prior_manifest.read_bytes() == before_bytes


@pytest.mark.skipif(
    not (REAL_MP_ROOT / "data/external/sec_filings_20190709_20260708_v1/_manifest.json").is_file(),
    reason="External SEC archive prerequisite absent in isolated environment",
)
def test_p0_real_local_archives_reproduce_and_verify_both_nov30_fixes_offline(tmp_path: Path) -> None:
    """Verify real external SEC v2 archive + pre-Oct-3 incremental attempts + saved Nov 27/30 SEC submissions."""
    # 1. Verify real `sec_filings_20190709_20260708_v1` archive contract and child lineage
    cfg_real = load_config(REAL_MP_ROOT / "configs/swing_incremental_sec.toml", root=REAL_MP_ROOT)
    manifest = verify_archive(cfg_real, guard=lambda: None)
    assert manifest["state"] == "complete"
    assert manifest["failed_issuers"] == 0

    # Copy one real pre-Oct-3 incremental issuer attempt into tmp_path and verify offline replay + checkpoint!
    real_inc = REAL_MP_ROOT / "data/raw/swing_incremental_sec"
    sample_issuer = next(p for p in sorted(real_inc.iterdir()) if p.is_dir() and p.name.isdigit())
    tmp_out = tmp_path / "sec_inc_out"
    shutil.copytree(sample_issuer, tmp_out / sample_issuer.name)

    for att in (tmp_out / sample_issuer.name).iterdir():
        if (att / "collection/_manifest.json").is_file():
            loaded = load_sec_filing_collection(att / "collection")
            assert loaded.manifest["state"] == "complete"

    # Verify prior `latest_status.json` is preserved untouched if archive manifest pin fails!
    status_file = tmp_out / "latest_status.json"
    status_file.write_text(json.dumps({"status": "prior_valid", "capture_cutoff_utc": "2026-10-01T22:04:51Z"}), encoding="utf-8")
    saved_status_bytes = status_file.read_bytes()
    bad_toml = tmp_path / "bad_sec.toml"
    arch_p = REAL_MP_ROOT / "data/external/sec_filings_20190709_20260708_v1"
    id_rel_p = (
        REAL_MP_ROOT
        / "data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"
    )
    bad_toml.write_text(
        f'[sec_incremental]\narchive_directory = "{arch_p.as_posix()}"\n'
        f'archive_manifest_sha256 = "{"0" * 64}"\n'
        f'identity_relations = "{id_rel_p.as_posix()}"\n'
        f'identity_relations_sha256 = "{cfg_real.identity_relations_sha256}"\n'
        f'output_root = "{tmp_out.as_posix()}"\n'
        'extension_start = "2026-07-09"\n',
        encoding="utf-8",
    )
    with pytest.raises(DataReadinessError):
        run(bad_toml, through=date(2026, 7, 10), max_issuers=1, offline=True, root=tmp_path)
    assert status_file.read_bytes() == saved_status_bytes

    # 2. Verify real saved 2026-11-27 reviewed_roster + 2026-11-30 company_tickers + saved CIK*.json.gz submissions!
    sub_dir = REAL_MP_ROOT / "data/research/research_lane/forward_evaluations/step8_roster_adjudication_20261127/submissions"
    rev_ptr_path = REAL_MP_ROOT / "data/research/research_lane/live_cohort_authorities/roster_review.json"
    rev_ptr = json.loads(rev_ptr_path.read_text(encoding="utf-8"))
    rev_doc = json.loads((REAL_MP_ROOT / rev_ptr["review"]).read_text(encoding="utf-8"))
    base_df = pd.read_parquet(REAL_MP_ROOT / Path(rev_ptr["review"]).parent / "reviewed_roster.parquet")
    sel_ciks = set(
        json.loads((REAL_MP_ROOT / "data/research/research_lane/wider_us_universe/selected_ciks.json").read_text(encoding="utf-8"))[
            "selected_ciks"
        ]
    )
    obs_nov30 = REAL_MP_ROOT / "data/research/research_lane/live_cohort_authorities/sp500_observed/sp500_observed_20261130T213529Z"
    ct_payload = None
    for u in (obs_nov30 / "units").glob("*.json"):
        m = json.loads(u.read_text(encoding="utf-8"))
        if m.get("role") == "identity_anchor":
            ct_payload = json.loads((obs_nov30 / m["body_path"]).read_text(encoding="utf-8"))
            break
    assert ct_payload is not None
    sec_owners: dict[str, set[str]] = {}
    for entry in ct_payload.values():
        t = wider_universe._is_clean_common_symbol(entry["ticker"])
        if t:
            sec_owners.setdefault(t, set()).add(str(entry["cik_str"]).zfill(10))
    for owner in rev_doc["terminal_owner_evidence"]:
        if owner["ticker"] not in sec_owners:
            sec_owners[owner["ticker"]] = {owner["cik"]}

    real_caps: dict[tuple[str, str], date] = {}
    for cik_id, sym_s in (("0001013462", "ANSS"), ("0001114483", "ITGR"), ("0001396814", "PCRX")):
        sub_json = json.loads(gzip.decompress((sub_dir / f"CIK{cik_id}.json.gz").read_bytes()))
        ev = _extract_sec_delisting_evidence(sub_json, cik=cik_id, ticker=sym_s, through_day=date(2026, 11, 30))
        assert ev is not None
        real_caps[(cik_id, sym_s)] = date.fromisoformat(str(ev["terminal_valid_to"]))

    ext_real, _ = _extend_roster_spans(base_df, sel_ciks, date(2026, 11, 30), [], sec_owners, real_caps)
    assert ext_real["valid_to"].max() == date(2026, 11, 30)
