"""Synthetic retained envelopes exercise identity bounds without price outcomes."""
from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from market_predictor.canonical.store import file_sha256
from market_predictor.core.errors import DataReadinessError
from market_predictor.evidence.hashing import json_sha256
from market_predictor.investment import stock_identity as identity
from market_predictor.investment.sec_document_evidence import RetainedSecDocument
from market_predictor.swing.contracts.holding_materialization import SourcePin
from tests.test_security_class_evidence import _context, _document, _extract, _issuer, _row

_CLASS_ANCHOR = identity._class_anchor


def _json(path: Path, value: dict[str, Any]) -> SourcePin:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return SourcePin(path=str(path), sha256=file_sha256(path))


@pytest.fixture
def scope(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setattr(identity, "guard", lambda *args, **kwargs: None)
    relation = {"security_id": "issuer:class-a", "ticker": "TEST", "sec_cik": "0001040971",
        "effective_from_utc": pd.Timestamp("2019-07-09T04:00:00Z"),
        "effective_to_utc": pd.Timestamp("2024-06-03T04:00:00Z")}
    relations = pd.DataFrame([relation])
    members = relations.drop(columns="sec_cik").copy()
    folder = tmp_path / "member"
    folder.mkdir()
    members.to_parquet(folder / "memberships.parquet", index=False)
    member_manifest = _json(folder / "_manifest.json", {"membership_artifact": {
        "path": "memberships.parquet", "sha256": file_sha256(folder / "memberships.parquet")}})
    member = _json(folder / "_authority.json", {"state": "membership_complete", "artifact": "_manifest.json",
        "artifact_sha256": member_manifest.sha256})
    sec = tmp_path / "sec"
    sec.mkdir()
    relations.to_parquet(sec / "relations.parquet", index=False)
    parent = {"membership_authority": {"authority_sha256": member.sha256}}
    request = {"schema": "edge_rebuild.sec_identity_request.v2", "parent_lineage": parent}
    request_sha = json_sha256(request)
    _json(sec / "_request.json", {**request, "request_sha256": request_sha})
    manifest = _json(sec / "_manifest.json", {"schema": "edge_rebuild.sec_identity_manifest.v2",
        "status": "complete", "request_sha256": request_sha, "parent_lineage": parent,
        "relation_artifact": {"path": "relations.parquet", "sha256": file_sha256(sec / "relations.parquet")}})
    authority = _json(sec / "_authority.json", {"schema": "edge_rebuild.sec_identity_authority.v2",
        "state": "identity_complete", "artifact": "_manifest.json", "artifact_sha256": manifest.sha256,
        "request_sha256": request_sha})
    dummy = SourcePin(path="synthetic-class-anchor.json", sha256="a" * 64)
    proof = identity.StockIdentityProof(security_id=relation["security_id"], ticker="TEST", sec_cik="0001040971",
        security_title="Common Stock, $0.01 par value", identity_authority=authority, membership_authority=member,
        anchor=identity.SecClassAnchor(collection_manifest=dummy, receipt_artifact=dummy, unit_id="class",
            body_sha256="b" * 64, filing_metadata=dummy))
    facts = _extract(tmp_path, _document(_context("base"), _issuer("base"), _row("base", ticker="TEST")), ticker="TEST")
    calls: list[str] = []

    def anchor(*args: Any, **kwargs: Any):
        calls.append("parse")
        source = tmp_path / "synthetic.zip"
        source.write_bytes(b"explicit synthetic class source")
        args[2][str(source)] = file_sha256(source)
        return facts, pd.Timestamp("2024-05-01T12:00:00Z"), pd.Timestamp("2026-11-09T10:00:00Z"), str(source)

    monkeypatch.setattr(identity, "_class_anchor", anchor)
    return {"root": tmp_path, "proof": proof, "relations": relations, "members": members, "calls": calls}


def replay(scope: dict[str, Any], *days: str, **kwargs: Any):
    return identity.replay_stock_identity(scope["root"], scope["proof"],
        sessions=tuple(date.fromisoformat(day) for day in days), source_files={},
        interpretation_sha256="c" * 64, **kwargs)


def test_anchor_is_not_a_lifetime_start_and_clocks_remain_current(scope):
    result = replay(scope, "2019-07-10", "2024-05-31", "2024-06-03")
    assert result.proven_sessions == (date(2019, 7, 10), date(2024, 5, 31))
    assert result.missing_reasons == ("stock_identity_session_unproven:2024-06-03",)
    assert result.anchor_accepted_at_utc.year == 2024
    assert result.anchor_retrieved_at_utc.year == 2026
    assert result.verified_at_utc >= result.anchor_retrieved_at_utc
    assert any(ref.retrieved_at == result.anchor_retrieved_at_utc for ref in result.evidence)
    assert any(ref.retrieved_at == result.verified_at_utc for ref in result.evidence)


def test_absent_index_membership_does_not_end_positive_relation(scope, monkeypatch):
    relations = scope["relations"]
    members = scope["members"].iloc[:0]
    monkeypatch.setattr(identity, "_authority_frames", lambda *args, **kwargs: (relations, members))
    assert replay(scope, "2024-05-31").missing_reasons == ()


@pytest.mark.parametrize("owner_kind", ["relation", "membership"])
def test_excluded_or_other_competing_owner_cannot_disappear(scope, monkeypatch, owner_kind):
    relations, members = scope["relations"].copy(), scope["members"].copy()
    target = relations if owner_kind == "relation" else members
    other = target.iloc[0].to_dict()
    other["security_id"] = "excluded:other-class"
    target.loc[len(target)] = other
    monkeypatch.setattr(identity, "_authority_frames", lambda *args, **kwargs: (relations, members))
    assert not replay(scope, "2024-05-31").proven_sessions


def test_partial_session_owner_is_not_a_full_session_owner(scope, monkeypatch):
    relations = scope["relations"].copy()
    relations.loc[0, "effective_to_utc"] = pd.Timestamp("2024-05-31T16:00:00Z")
    monkeypatch.setattr(identity, "_authority_frames", lambda *args, **kwargs: (relations, scope["members"]))
    assert replay(scope, "2024-05-31").proven_sessions == ()


def test_cik_alone_cannot_resolve_another_share_class(scope, monkeypatch):
    relations = scope["relations"].copy()
    other = relations.iloc[0].to_dict()
    other.update(ticker="TESTB", security_id="issuer:class-b")
    relations.loc[1] = other
    monkeypatch.setattr(identity, "_authority_frames", lambda *args, **kwargs: (relations, scope["members"]))
    assert replay(scope, "2024-05-31").competing_class_tickers == ("TESTB",)
    scope["proof"] = scope["proof"].model_copy(update={"security_id": "issuer:class-b"})
    with pytest.raises(DataReadinessError, match="exact retained security/ticker"):
        replay(scope, "2024-05-31")


def test_caller_cache_reuses_class_parsing_but_checks_each_interval(scope):
    cache = {}
    assert not replay(scope, "2024-05-31", cache=cache).missing_reasons
    assert replay(scope, "2024-06-03", cache=cache).missing_reasons
    assert scope["calls"] == ["parse"]


def test_same_context_jurisdiction_reuses_only_exact_class_proof_cache(scope, monkeypatch):
    root = scope["root"]
    proof = scope["proof"]
    tagged = '<ix:nonNumeric name="dei:EntityIncorporationStateCountryCode" contextRef="base">DE</ix:nonNumeric>'
    body = _document(_context("base"), _issuer("base") + tagged, _row("base", ticker="TEST")).encode()
    scope["proof"] = proof.model_copy(update={"anchor": proof.anchor.model_copy(update={"body_sha256": hashlib.sha256(body).hexdigest()})})
    physical = root / "cold-anchor.zip"
    physical.write_bytes(b"synthetic exact archived stock fixture")
    calls = []

    def document(_root, _anchor, _issuer, files, _cache, **_kwargs):
        calls.append("read")
        files[str(physical)] = file_sha256(physical)
        return RetainedSecDocument(body, physical, "member", physical, "index", "b" * 64, "8-K",
            pd.Timestamp("2024-05-01T12:00:00Z"), pd.Timestamp("2026-11-09T10:00:00Z"), pd.Timestamp("2026-11-09T10:00:00Z"))

    monkeypatch.setattr(identity, "_class_anchor", _CLASS_ANCHOR)
    monkeypatch.setattr(identity, "read_retained_sec_document", document)
    cache = {}
    assert replay(scope, "2024-05-30", cache=cache).issuer_incorporation_code == "DE"
    assert replay(scope, "2024-05-31", cache=cache).issuer_incorporation_code == "DE"
    assert calls == ["read"]


def test_mutated_authority_file_is_rejected_before_source_facts(scope):
    Path(scope["proof"].identity_authority.path).write_bytes(b"changed")
    with pytest.raises(DataReadinessError, match="source hash differs"):
        replay(scope, "2024-05-31")
    assert not scope["calls"]
