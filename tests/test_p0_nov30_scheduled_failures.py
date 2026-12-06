"""Offline regression tests for both November 30 / December 1 P0 scheduled failures."""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from market_predictor.canonical.store import file_sha256
from market_predictor.catalysts.sec_filings.collection import load_sec_filing_collection
from market_predictor.core.errors import DataReadinessError
from market_predictor.research_lane import live_cohort, wider_universe
from market_predictor.research_lane.live_cohort import _extend_roster_spans, _extract_sec_delisting_evidence
from market_predictor.swing.datasets.sec_incremental import load_config, run, verify_archive

REAL_MP_ROOT = Path(r"C:\project\market-predictor")


@pytest.mark.parametrize("case", [
    "other_share_class", "blank_accession", "forged_accession", "tampered_filing", "unrelated_date",
    "negated_action", "wrong_effective_date", "partial_quote", "effective_date",
])
def test_refresh_delisting_requires_issue_specific_dated_filing(tmp_path, monkeypatch, case):
    cik = "0000000123"
    prior_day, target = date(2026, 11, 17), date(2026, 11, 20)
    parent_day = date(2026, 11, 16)
    missing = "BBB" if case == "other_share_class" else "AAA"
    accession, document = "0000000123-26-000001", "form8k.htm"
    base = pd.DataFrame([
        {"cik": cik, "ticker": ticker, "valid_from": date(2026, 7, 1), "valid_to": parent_day, "source_priority": 1}
        for ticker in ("AAA", "BBB")
    ])
    base_path = tmp_path / "base.parquet"
    base.to_parquet(base_path, index=False)
    wider = tmp_path / "wider"
    wider.mkdir()
    selected_file = wider / "selected_ciks.json"
    selected_file.write_text(json.dumps({"selected_ciks": [cik]}), encoding="utf-8")
    backfill = tmp_path / "backfill"
    backfill.mkdir()
    (tmp_path / live_cohort.COMPANY_FACTS_DIRECTORY / live_cohort.COMPANY_FACTS_SOURCES).mkdir(parents=True)
    monkeypatch.setenv("MARKET_PREDICTOR_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.setattr(live_cohort, "guard", lambda _: None)
    monkeypatch.setattr(live_cohort, "_inspect_latest_post_panel_sp500_membership", lambda *a, **k: (target, "fixture", None, None))
    monkeypatch.setattr(live_cohort, "_resolve_roster_parquet", lambda *a, **k: (base_path, "base.parquet", base))
    monkeypatch.setattr(live_cohort, "_fetch_name_change_transitions", lambda *a: ([], []))
    prior_mode = True

    def get_json(url):
        if url == live_cohort.SEC_COMPANY_TICKERS_URL:
            return {ticker: {"cik_str": 123, "ticker": ticker} for ticker in ("AAA", "BBB") if prior_mode or ticker != missing}
        assert url == f"https://data.sec.gov/submissions/CIK{cik}.json"
        return {"cik": 123, "tickers": ["AAA", "BBB"], "filings": {"recent": {
            "form": ["25-NSE", "8-K"], "filingDate": ["2026-11-19", "2026-11-19"],
            "accessionNumber": ["", {"blank_accession": "", "forged_accession": "0000000123-26-000003"}.get(case, accession)],
            "primaryDocument": ["xslF25X02/primary_doc.xml", document],
        }}}

    monkeypatch.setattr(live_cohort, "SecSource", lambda _: SimpleNamespace(
        client=SimpleNamespace(get_json=get_json), submissions_url="https://data.sec.gov/submissions/CIK{cik}.json",
        fetch_cik_company_facts=lambda _: (None, SimpleNamespace(body=b"{}")),
    ))

    def refresh(day):
        return live_cohort.refresh_live_mid_small_authorities(
            root=tmp_path, as_of_date=day, wider_rel=Path("wider"), sp500_backfill_rel=Path("backfill"),
            live_auth_rel=Path("authority"), settings=SimpleNamespace(sec_user_agent="Fixture owner@example.test"),
            clock_fn=lambda: datetime(day.year, day.month, day.day, 23, tzinfo=UTC),
        )

    prior = refresh(prior_day)
    auth = tmp_path / "authority"
    manifest, roster = auth / "_manifest.json", auth / prior["live_roster_parquet"]
    saved = manifest.read_bytes(), roster.read_bytes()
    review_dir = auth / "review"
    review_dir.mkdir()
    reviewed_roster = review_dir / "reviewed_roster.parquet"
    base.to_parquet(reviewed_roster, index=False)
    filing = review_dir / document
    quote = {
        "unrelated_date": "Class A Common Stock (AAA) paid a dividend on November 18, 2026.",
        "negated_action": "Class A Common Stock (AAA) was not delisted effective November 18, 2026.",
        "wrong_effective_date": (
            "Class A Common Stock (AAA) ceased trading effective November 19, 2026. The notice was dated November 18, 2026."
        ),
    }.get(case, "Class A Common Stock (AAA) ceased trading effective November 18, 2026.")
    paragraph = f"A false report stated that {quote}" if case == "partial_quote" else quote
    filing.write_text(f"<html><body><p>{paragraph}</p></body></html>", encoding="utf-8")
    review = review_dir / "review.json"
    review.write_text(json.dumps({
        "schema": "reviewed_roster.v1", "observed_at_utc": "2026-11-20T20:00:00Z", "covered_through": parent_day.isoformat(),
        "base_roster_sha256": file_sha256(base_path), "selected_ciks_sha256": file_sha256(selected_file),
        "roster_sha256": file_sha256(reviewed_roster), "terminal_owner_evidence": [],
        "terminal_delisting_evidence": [{
            "cik": cik, "ticker": "AAA", "share_class": "Class A Common Stock", "effective_date": "2026-11-18",
            "accession_number": accession, "filing_path": document, "filing_sha256": file_sha256(filing),
            "filing_url": f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}",
            "filing_excerpt": quote,
        }],
    }), encoding="utf-8")
    (auth / "roster_review.json").write_text(json.dumps({
        "review": review.relative_to(tmp_path).as_posix(), "sha256": file_sha256(review),
    }), encoding="utf-8")
    if case == "tampered_filing":
        filing.write_text(quote, encoding="utf-8")
    prior_mode = False
    if case != "effective_date":
        with pytest.raises(DataReadinessError, match=f"{cik}/{missing}"):
            refresh(target)
        assert (manifest.read_bytes(), roster.read_bytes()) == saved
        return

    report = refresh(target)
    spans = pd.read_parquet(auth / report["live_roster_parquet"]).set_index("ticker")
    assert spans.loc["AAA", "valid_to"] == prior_day
    assert spans.loc["BBB", "valid_to"] == target
    evidence = json.loads((auth / report["roster_inputs"]).read_text())["delisted_owners"][0]
    assert evidence["delisting_filing_date"] == "2026-11-19"
    assert evidence["delisting_effective_date"] == "2026-11-18"


@pytest.mark.skipif(
    not (REAL_MP_ROOT / "data/external/sec_filings_20190709_20260708_v1/_manifest.json").is_file(),
    reason="External SEC archive prerequisite absent in isolated environment",
)
def test_p0_real_local_archives_and_unresolved_nov30_delistings_offline(tmp_path: Path) -> None:
    """Verify the retained legacy SEC archive and reject metadata-only delisting candidates."""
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

    for cik, ticker, accession in (
        ("0001013462", "ANSS", "0001354457-25-000689"),
        ("0001114483", "ITGR", "0000876661-26-000924"),
        ("0001396814", "PCRX", "0001354457-26-001084"),
    ):
        submissions = json.loads(gzip.decompress((sub_dir / f"CIK{cik}.json.gz").read_bytes()))
        recent = submissions["filings"]["recent"]
        filing = recent["accessionNumber"].index(accession)
        assert recent["form"][filing] == "25-NSE"
        assert not recent["reportDate"][filing]
        assert _extract_sec_delisting_evidence(submissions, cik=cik, ticker=ticker, through_day=date(2026, 11, 30)) is None

    with pytest.raises(DataReadinessError, match="0001013462/ANSS, 0001114483/ITGR, 0001396814/PCRX"):
        _extend_roster_spans(base_df, sel_ciks, date(2026, 11, 30), [], sec_owners)
