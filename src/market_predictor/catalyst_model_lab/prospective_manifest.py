"""Point-in-time S&P 500 constituent and permanent SEC CIK manifest builder (W5a / Owner Decision D2).

Builds a deterministic, SHA-256-bound point-in-time S&P 500 constituent and permanent SEC CIK
manifest frozen strictly before the prior XNYS closing option window (`prior_close_utc - 20m`).
Because the verified local membership archive ends `2026-07-08`, requests for `entry_session_date >
2026-07-08` fail closed (`BLOCKED_POST_ARCHIVE_GAP_REQUIRES_DATED_DELTA`) unless supplied with a
dated, causally announced constituent-changes delta file covering `2026-07-09 .. entry_session_date`.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import exchange_calendars as xcals
import pandas as pd

from market_predictor.catalyst_model_lab.archive_audit import (
    resolve_default_mp_root,
    resolve_default_tf_root,
)
from market_predictor.catalyst_model_lab.calendar_clock import ensure_utc, parse_utc_timestamp
from market_predictor.catalyst_model_lab.d2_session_decision import (
    D2_DECISION_SCHEMA_VERSION,
    D2_DELTA_SCHEMA_VERSION,
    read_session_decision,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, canonical_json_bytes, file_sha256, json_sha256
from market_predictor.catalyst_model_lab.historical_cohort import SECTOR_TO_ETF
from market_predictor.catalyst_model_lab.schemas import IssuerIdStatus, MembershipStatus

PROSPECTIVE_MANIFEST_SCHEMA_VERSION: Final = "catalyst_model_lab.sp500_prospective_manifest.v1"
VERIFIED_ARCHIVE_START_DATE: Final = date(2019, 7, 9)
VERIFIED_ARCHIVE_END_DATE: Final = date(2026, 7, 8)

# Deterministic primary voting common share class preference for dual-class S&P 500 issuers
_DUAL_CLASS_PRIMARY_PREFERENCE: Final[dict[str, str]] = {
    "0001652044": "GOOGL",  # Alphabet Class A over Class C (GOOG)
    "0001754301": "FOXA",  # Fox Class A over Class B (FOX)
    "0001564708": "NWSA",  # News Corp Class A over Class B (NWS)
}

_CIK_DIGITS_UP_TO_10_RE: Final = re.compile(r"^[0-9]{1,10}$")
_TICKER_RE: Final = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


def normalize_positive_sec_cik10(raw_cik: Any) -> str | None:
    """Validate a positive numeric SEC CIK representable in 10 digits BEFORE zero-padding."""
    if raw_cik is None or isinstance(raw_cik, bool):
        return None
    if type(raw_cik) is int:
        if 1 <= raw_cik <= 9_999_999_999:
            return f"{raw_cik:010d}"
        return None
    if isinstance(raw_cik, str):
        stripped = raw_cik.strip()
        if not stripped or not _CIK_DIGITS_UP_TO_10_RE.fullmatch(stripped):
            return None
        val = int(stripped)
        if val <= 0:
            return None
        return f"{val:010d}"
    return None


@dataclass(frozen=True, slots=True)
class ManifestConstituent:
    """One deduplicated S&P 500 issuer with permanent SEC CIK and primary listed common ticker."""

    issuer_id: str  # Permanent `cik:000...`
    sec_cik: str
    primary_ticker: str
    secondary_tickers: tuple[str, ...]
    company_name: str
    sector: str
    sector_etf: str
    liquidity_bucket: str
    market_cap_bucket: str
    membership_effective_from_utc: str
    identity_effective_from_utc: str
    tradable_in_security_master: bool | None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["secondary_tickers"] = list(self.secondary_tickers)
        return payload


@dataclass(frozen=True, slots=True)
class ProspectiveSp500Manifest:
    """Immutable point-in-time S&P 500 manifest frozen before the closing option capture window."""

    schema_version: str
    manifest_status: str
    eligible_for_live_capture: bool
    entry_session_date: str
    prior_session_date: str
    freeze_cutoff_utc: str
    prior_session_close_utc: str
    decision_cutoff_utc: str
    verified_archive_end_date: str
    constituent_issuer_count: int
    total_active_share_lines: int
    constituents: tuple[ManifestConstituent, ...]
    status_reason: str | None
    input_provenance: tuple[dict[str, Any], ...]
    constituents_sha256: str
    manifest_sha256: str

    def resolve_ticker(self, ticker: str) -> tuple[ManifestConstituent | None, IssuerIdStatus, MembershipStatus]:
        """Resolve a ticker (primary or dual-class secondary) against this frozen PIT manifest."""
        if not self.eligible_for_live_capture:
            return None, "missing_identity_mapping", "unverified_membership"
        t_up = ticker.strip().upper()
        t_canon = t_up.replace(".", "-")
        for c in self.constituents:
            if (
                c.primary_ticker == t_up
                or t_up in c.secondary_tickers
                or c.primary_ticker.replace(".", "-") == t_canon
                or any(st.replace(".", "-") == t_canon for st in c.secondary_tickers)
            ):
                return c, "verified_permanent_id", "verified_member"
        return None, "missing_identity_mapping", "not_member"

    def to_dict(self) -> dict[str, Any]:
        base = {
            "schema_version": self.schema_version,
            "manifest_status": self.manifest_status,
            "eligible_for_live_capture": self.eligible_for_live_capture,
            "entry_session_date": self.entry_session_date,
            "prior_session_date": self.prior_session_date,
            "freeze_cutoff_utc": self.freeze_cutoff_utc,
            "prior_session_close_utc": self.prior_session_close_utc,
            "decision_cutoff_utc": self.decision_cutoff_utc,
            "verified_archive_end_date": self.verified_archive_end_date,
            "constituent_issuer_count": self.constituent_issuer_count,
            "total_active_share_lines": self.total_active_share_lines,
            "constituents": [c.to_dict() for c in self.constituents],
            "status_reason": self.status_reason,
            "input_provenance": list(self.input_provenance),
            "constituents_sha256": self.constituents_sha256,
        }
        return {**base, "manifest_sha256": self.manifest_sha256}


def _load_tf_security_master_tradable_map(
    tf_root: Path,
) -> tuple[dict[str, bool], dict[str, Any] | None]:
    """Read-only lookup of USD US-equity tradability from TradingFlow catalog.db (6720a7d927)."""
    catalog_path = tf_root / "data/research/evidence/catalog.db"
    obj_root = tf_root / "data/research/evidence/objects"
    if not catalog_path.exists():
        return {}, None

    conn = sqlite3.connect(f"{catalog_path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        row = conn.execute(
            "SELECT dataset_id, canonical_json FROM datasets WHERE substr(dataset_id, 1, 10) = ?",
            ("6720a7d927",),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return {}, None

    dataset_id, cj_str = str(row[0]), str(row[1])
    partitions = json.loads(cj_str).get("partitions", [])
    if not partitions:
        return {}, None

    part = partitions[0]
    sha = str(part["artifact"]["content"]["sha256"])
    ns = str(part["artifact"]["objectNamespace"]["value"])
    blob_path = obj_root / ns / sha[:2] / sha / "content.bin"
    if not blob_path.exists():
        return {}, None

    df = pd.read_parquet(
        blob_path,
        columns=["symbol", "asset_class", "currency", "status", "tradable", "symbol_ambiguous_in_snapshot"],
    )
    sub = df[(df["asset_class"] == "us_equity") & (df["currency"] == "USD")]
    tradable_map: dict[str, bool] = {}
    for sym, status, trad, ambig in zip(
        sub["symbol"],
        sub["status"],
        sub["tradable"],
        sub["symbol_ambiguous_in_snapshot"],
        strict=True,
    ):
        s_up = str(sym).strip().upper()
        ok = bool(trad) and str(status) == "active" and not bool(ambig)
        tradable_map[s_up] = tradable_map.get(s_up, False) or ok

    prov = {
        "category": "tradingflow_security_master",
        "path": str(catalog_path),
        "dataset_id": dataset_id,
        "partition_sha256": sha,
        "us_equity_usd_symbols": len(tradable_map),
    }
    return tradable_map, prov


def _load_manifest_archive_inputs(
    *,
    mp_root: Path,
    tf_root: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], dict[str, bool]]:
    mp_data = mp_root / "data"
    mem_path = mp_data / "canonical/swing_memberships_verified_20190709_20260708_v2.parquet"
    id_path = mp_data / "canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet"

    mem_df = pd.read_parquet(mem_path)
    id_df = pd.read_parquet(id_path)
    base_provenance: list[dict[str, Any]] = [
        {
            "category": "sp500_pit_membership_archive",
            "path": str(mem_path),
            "sha256": file_sha256(mem_path),
            "rows": int(len(mem_df)),
            "verified_through_date": VERIFIED_ARCHIVE_END_DATE.isoformat(),
        },
        {
            "category": "sec_permanent_identity_archive",
            "path": str(id_path),
            "sha256": file_sha256(id_path),
            "rows": int(len(id_df)),
            "verified_through_date": VERIFIED_ARCHIVE_END_DATE.isoformat(),
        },
    ]
    tradable_map, sm_prov = _load_tf_security_master_tradable_map(tf_root)
    if sm_prov is not None:
        base_provenance.append(sm_prov)
    return mem_df, id_df, base_provenance, tradable_map


def _build_single_manifest_from_loaded(
    *,
    cal: Any,
    entry_session_date: date,
    mem_df: pd.DataFrame,
    id_df: pd.DataFrame,
    base_provenance: list[dict[str, Any]],
    tradable_map: dict[str, bool],
    constituent_changes_path: Path | None,
    delta_raw_bytes: bytes | None,
    freeze_cutoff_utc: datetime | None,
    output_path: Path | None,
) -> ProspectiveSp500Manifest:
    entry_ts = pd.Timestamp(entry_session_date)
    if not cal.is_session(entry_ts):
        raise ValueError(f"entry_session_date {entry_session_date.isoformat()} is not an XNYS trading session")

    prior_ts = cal.previous_session(entry_ts)
    prior_d = prior_ts.date()
    prior_close_utc = ensure_utc(cal.session_close(prior_ts).to_pydatetime())
    entry_open_utc = ensure_utc(cal.session_open(entry_ts).to_pydatetime())
    decision_cutoff_utc = ensure_utc(entry_open_utc + timedelta(minutes=5))

    effective_freeze_utc = (
        ensure_utc(freeze_cutoff_utc) if freeze_cutoff_utc is not None else ensure_utc(prior_close_utc - timedelta(minutes=20))
    )
    if effective_freeze_utc > prior_close_utc:
        raise ValueError("freeze_cutoff_utc must not exceed prior_session_close_utc")

    provenance: list[dict[str, Any]] = [dict(p) for p in base_provenance]

    def _finalize(
        status: str,
        eligible: bool,
        constituents_list: list[ManifestConstituent],
        share_line_count: int,
        reason: str | None,
    ) -> ProspectiveSp500Manifest:
        ordered = tuple(sorted(constituents_list, key=lambda c: (c.sec_cik, c.primary_ticker)))
        c_bytes = canonical_json_bytes([c.to_dict() for c in ordered])
        c_sha = bytes_sha256(c_bytes)
        draft = {
            "schema_version": PROSPECTIVE_MANIFEST_SCHEMA_VERSION,
            "manifest_status": status,
            "eligible_for_live_capture": eligible,
            "entry_session_date": entry_session_date.isoformat(),
            "prior_session_date": prior_d.isoformat(),
            "freeze_cutoff_utc": effective_freeze_utc.isoformat(),
            "prior_session_close_utc": prior_close_utc.isoformat(),
            "decision_cutoff_utc": decision_cutoff_utc.isoformat(),
            "verified_archive_end_date": VERIFIED_ARCHIVE_END_DATE.isoformat(),
            "constituent_issuer_count": len(ordered),
            "total_active_share_lines": share_line_count,
            "constituents": [c.to_dict() for c in ordered],
            "status_reason": reason,
            "input_provenance": provenance,
            "constituents_sha256": c_sha,
        }
        m_sha = json_sha256(draft)
        manifest = ProspectiveSp500Manifest(
            schema_version=PROSPECTIVE_MANIFEST_SCHEMA_VERSION,
            manifest_status=status,
            eligible_for_live_capture=eligible,
            entry_session_date=entry_session_date.isoformat(),
            prior_session_date=prior_d.isoformat(),
            freeze_cutoff_utc=effective_freeze_utc.isoformat(),
            prior_session_close_utc=prior_close_utc.isoformat(),
            decision_cutoff_utc=decision_cutoff_utc.isoformat(),
            verified_archive_end_date=VERIFIED_ARCHIVE_END_DATE.isoformat(),
            constituent_issuer_count=len(ordered),
            total_active_share_lines=share_line_count,
            constituents=ordered,
            status_reason=reason,
            input_provenance=tuple(provenance),
            constituents_sha256=c_sha,
            manifest_sha256=m_sha,
        )
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(json.dumps(manifest.to_dict(), indent=2, sort_keys=True).encode("utf-8") + b"\n")
        return manifest

    if entry_session_date < VERIFIED_ARCHIVE_START_DATE:
        return _finalize(
            "BLOCKED_PRE_ARCHIVE_START",
            False,
            [],
            0,
            f"entry_session_date {entry_session_date.isoformat()} precedes {VERIFIED_ARCHIVE_START_DATE.isoformat()}",
        )

    beyond_archive = entry_session_date > VERIFIED_ARCHIVE_END_DATE
    if beyond_archive and constituent_changes_path is None:
        return _finalize(
            "BLOCKED_POST_ARCHIVE_GAP_REQUIRES_DATED_DELTA",
            False,
            [],
            0,
            (
                f"entry_session_date {entry_session_date.isoformat()} exceeds verified local archive end "
                f"{VERIFIED_ARCHIVE_END_DATE.isoformat()}; supply --constituent-changes covering "
                f"2026-07-09..{entry_session_date.isoformat()} before starting capture (Owner Decision D2)."
            ),
        )

    archive_eval_start_utc = pd.Timestamp("2026-07-08T19:40:00Z") if beyond_archive else pd.Timestamp(prior_close_utc)
    archive_eval_end_utc = pd.Timestamp("2026-07-08T20:00:00Z") if beyond_archive else pd.Timestamp(decision_cutoff_utc)
    archive_avail_cutoff_utc = pd.Timestamp("2026-07-08T20:00:00Z") if beyond_archive else pd.Timestamp(effective_freeze_utc)

    id_by_ticker: dict[str, Any] = {}
    for r in id_df.itertuples(index=False):
        eff_from = r.effective_from_utc
        eff_to = r.effective_to_utc
        avail = r.available_at_utc
        if eff_from <= archive_eval_start_utc and (pd.isna(eff_to) or archive_eval_end_utc < eff_to):
            if avail <= archive_avail_cutoff_utc:
                id_by_ticker[str(r.ticker).strip().upper()] = r

    active_lines: dict[str, dict[str, Any]] = {}
    for m in mem_df.itertuples(index=False):
        eff_from = m.effective_from_utc
        eff_to = m.effective_to_utc
        avail = m.available_at_utc
        if eff_from <= archive_eval_start_utc and (pd.isna(eff_to) or archive_eval_end_utc < eff_to):
            if avail <= archive_avail_cutoff_utc:
                tkr = str(m.ticker).strip().upper()
                id_row = id_by_ticker.get(tkr)
                if id_row is None:
                    continue
                cik10 = str(id_row.sec_cik).zfill(10)
                sector = str(m.sector)
                active_lines[tkr] = {
                    "sec_cik": cik10,
                    "ticker": tkr,
                    "company_name": str(getattr(id_row, "proof_company_name", "") or tkr),
                    "sector": sector,
                    "sector_etf": str(getattr(m, "primary_benchmark", "") or SECTOR_TO_ETF.get(sector, "SPY")),
                    "liquidity_bucket": str(m.liquidity_bucket),
                    "market_cap_bucket": str(m.market_cap_bucket),
                    "membership_effective_from_utc": ensure_utc(eff_from.to_pydatetime()).isoformat(),
                    "identity_effective_from_utc": ensure_utc(id_row.effective_from_utc.to_pydatetime()).isoformat(),
                }

    # Apply dated post-2026-07-08 constituent deltas when provided, requiring full interval & source provenance
    manifest_status = "VERIFIED_PIT_MANIFEST"
    if constituent_changes_path is not None:
        raw_bytes = delta_raw_bytes if delta_raw_bytes is not None else constituent_changes_path.read_bytes()
        delta_sha = bytes_sha256(raw_bytes)
        try:
            delta_doc = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _finalize("BLOCKED_MALFORMED_DELTA_JSON", False, [], 0, f"Malformed delta JSON: {exc}")

        if not isinstance(delta_doc, dict):
            return _finalize("BLOCKED_MALFORMED_DELTA_JSON", False, [], 0, "Delta JSON root must be an object")

        raw_changes_field = delta_doc.get("changes") if "changes" in delta_doc else None
        provenance.append(
            {
                "category": "dated_sp500_constituent_changes",
                "path": str(constituent_changes_path),
                "sha256": delta_sha,
                "coverage_from_date": delta_doc.get("coverage_from_date"),
                "coverage_through_date": delta_doc.get("coverage_through_date"),
                "source": delta_doc.get("source"),
                "source_reference": delta_doc.get("source_reference"),
                "verified_at_utc": delta_doc.get("verified_at_utc"),
                "zero_changes_verified": delta_doc.get("zero_changes_verified"),
                "change_count": len(raw_changes_field) if isinstance(raw_changes_field, list) else None,
            }
        )

        from_d2_adapter = delta_doc.get("schema_version") == D2_DELTA_SCHEMA_VERSION
        if from_d2_adapter and delta_doc.get("target_entry_session_date") != entry_session_date.isoformat():
            return _finalize("BLOCKED_D2_DELTA_DATE_MISMATCH", False, [], 0, "D2 delta target date differs from the requested session")

        # 1. Explicit `changes` list is mandatory (an omitted/null change list never clears the roster gap)
        if "changes" not in delta_doc or not isinstance(delta_doc["changes"], list):
            return _finalize(
                "BLOCKED_MISSING_DELTA_CHANGES_LIST",
                False,
                [],
                0,
                "Delta document must explicitly provide a 'changes' list (missing or non-list rejected)",
            )

        # 2. Explicit interval coverage [coverage_from_date, coverage_through_date] bridging 2026-07-09..entry_session_date
        cov_from_raw = delta_doc.get("coverage_from_date")
        cov_through_raw = delta_doc.get("coverage_through_date")
        if not isinstance(cov_from_raw, str) or not isinstance(cov_through_raw, str):
            return _finalize(
                "BLOCKED_INVALID_DELTA_COVERAGE_DATE",
                False,
                [],
                0,
                "Delta document must provide string ISO dates for both 'coverage_from_date' and 'coverage_through_date'",
            )
        try:
            cov_from = date.fromisoformat(cov_from_raw)
            cov_through = date.fromisoformat(cov_through_raw)
        except ValueError:
            return _finalize(
                "BLOCKED_INVALID_DELTA_COVERAGE_DATE",
                False,
                [],
                0,
                f"Invalid coverage interval {cov_from_raw!r}..{cov_through_raw!r} in {constituent_changes_path}",
            )
        if cov_from > cov_through:
            return _finalize(
                "BLOCKED_INVALID_DELTA_COVERAGE_DATE",
                False,
                [],
                0,
                f"coverage_from_date {cov_from.isoformat()} exceeds coverage_through_date {cov_through.isoformat()}",
            )

        required_gap_start = VERIFIED_ARCHIVE_END_DATE + timedelta(days=1)
        if beyond_archive and cov_from > required_gap_start:
            return _finalize(
                "BLOCKED_DELTA_INTERVAL_GAP_AFTER_ARCHIVE",
                False,
                [],
                0,
                (
                    f"Delta coverage_from_date {cov_from.isoformat()} leaves an unverified roster gap after "
                    f"{VERIFIED_ARCHIVE_END_DATE.isoformat()} (must start on or before {required_gap_start.isoformat()})"
                ),
            )
        if beyond_archive and cov_through < entry_session_date:
            return _finalize(
                "BLOCKED_INCOMPLETE_DELTA_COVERAGE",
                False,
                [],
                0,
                (
                    f"Delta coverage_through_date {cov_through.isoformat()} precedes requested "
                    f"entry_session_date {entry_session_date.isoformat()}"
                ),
            )

        # 3. Explicit sourced provenance (`source`, `source_reference`, `verified_at_utc`)
        src_name = delta_doc.get("source")
        src_ref = delta_doc.get("source_reference")
        ver_utc = parse_utc_timestamp(delta_doc.get("verified_at_utc"))
        if not isinstance(src_name, str) or not src_name.strip() or not isinstance(src_ref, str) or not src_ref.strip() or ver_utc is None:
            return _finalize(
                "BLOCKED_UNSOURCED_DELTA_INTERVAL",
                False,
                [],
                0,
                "Delta document must include non-empty 'source', 'source_reference', and valid UTC 'verified_at_utc'",
            )

        # 4. Distinguish an explicit, sourced zero-change attestation from an unattested empty change list
        changes = list(delta_doc["changes"])
        zero_att = delta_doc.get("zero_changes_verified")
        if "zero_changes_verified" in delta_doc and not isinstance(zero_att, bool):
            return _finalize(
                "BLOCKED_INVALID_ZERO_CHANGE_ATTESTATION",
                False,
                [],
                0,
                "'zero_changes_verified' must be a strict boolean when provided",
            )
        if len(changes) == 0 and zero_att is not True:
            return _finalize(
                "BLOCKED_UNATTESTED_EMPTY_CHANGE_LIST",
                False,
                [],
                0,
                "Empty 'changes' list requires explicit 'zero_changes_verified': true backed by source provenance",
            )
        if len(changes) > 0 and zero_att is True:
            return _finalize(
                "BLOCKED_CONTRADICTORY_ZERO_CHANGE_ATTESTATION",
                False,
                [],
                0,
                "Non-empty 'changes' list contradicts 'zero_changes_verified': true",
            )

        # 5. Causal evidence cutoff: delta `verified_at_utc` MUST be <= `effective_freeze_utc` for BOTH delta types
        if ver_utc > effective_freeze_utc:
            return _finalize(
                "BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE",
                False,
                [],
                0,
                (
                    f"Delta verified_at_utc {ver_utc.isoformat()} arrived after roster "
                    f"freeze_cutoff_utc {effective_freeze_utc.isoformat()} for session {entry_session_date.isoformat()}"
                ),
            )

        if from_d2_adapter and delta_doc.get("observed_evidence_bound") is not True:
            return _finalize(
                "BLOCKED_UNBOUND_OBSERVED_D2_EVIDENCE", False, [], 0,
                "Observed S&P 500 evidence lacks immutable artifact SHA-256 bindings",
            )

        if len(changes) == 0:
            if beyond_archive:
                manifest_status = "VERIFIED_PIT_MANIFEST_WITH_SOURCED_ZERO_CHANGES"
        else:
            validated_changes: list[tuple[datetime, datetime, int, dict[str, Any]]] = []
            for idx_c, ch in enumerate(changes):
                if not isinstance(ch, dict):
                    return _finalize(
                        "BLOCKED_MALFORMED_DELTA_RECORD",
                        False,
                        [],
                        0,
                        f"Change index {idx_c} is not a JSON object",
                    )
                eff_utc = parse_utc_timestamp(ch.get("effective_from_utc"))
                ann_utc = parse_utc_timestamp(ch.get("announced_at_utc"))
                if eff_utc is None or ann_utc is None:
                    return _finalize(
                        "BLOCKED_INVALID_DELTA_TIMESTAMPS",
                        False,
                        [],
                        0,
                        f"Change index {idx_c} missing valid UTC effective_from_utc or announced_at_utc",
                    )
                is_hist_catchup = ch.get("historical_catchup_observed_after_effective") is True
                if ann_utc > eff_utc:
                    if not is_hist_catchup or max(eff_utc, ann_utc) > effective_freeze_utc:
                        return _finalize(
                            "BLOCKED_RETROACTIVE_DELTA_ANNOUNCEMENT",
                            False,
                            [],
                            0,
                            f"Change index {idx_c} has announced_at_utc > effective_from_utc without prior catchup clearance",
                        )

                action_pre = str(ch.get("action") or "").strip().lower()
                if action_pre == "add":
                    add_tkr_pre = str(ch.get("ticker") or "").strip().upper()
                    cik_norm_pre = normalize_positive_sec_cik10(ch.get("sec_cik") if "sec_cik" in ch else None)
                    sector_pre = str(ch.get("sector") or "").strip()
                    if not _TICKER_RE.match(add_tkr_pre) or cik_norm_pre is None or sector_pre not in SECTOR_TO_ETF:
                        return _finalize(
                            "BLOCKED_INVALID_ADDITION_RECORD",
                            False,
                            [],
                            0,
                            (
                                f"Change index {idx_c} (ticker={ch.get('ticker')!r}) addition has invalid "
                                f"ticker={add_tkr_pre!r}, sec_cik={ch.get('sec_cik')!r}, or sector={sector_pre!r}"
                            ),
                        )

                validated_changes.append((eff_utc, ann_utc, idx_c, ch))

            validated_changes.sort(key=lambda item: (item[0], item[1], item[2]))
            for eff_utc, ann_utc, idx_c, ch in validated_changes:
                action = str(ch.get("action") or "").strip().lower()
                if eff_utc > decision_cutoff_utc:
                    continue

                if ann_utc > effective_freeze_utc:
                    return _finalize(
                        "BLOCKED_UNANNOUNCED_EFFECTIVE_CHANGE_AT_FREEZE",
                        False,
                        [],
                        0,
                        (
                            f"Change index {idx_c} ({action}) takes effect {eff_utc.isoformat()} <= cutoff "
                            f"but was announced {ann_utc.isoformat()} > freeze_cutoff_utc {effective_freeze_utc.isoformat()}"
                        ),
                    )

                if action == "remove":
                    rem_tkr = str(ch.get("ticker") or "").strip().upper()
                    if not _TICKER_RE.match(rem_tkr) or rem_tkr not in active_lines:
                        return _finalize(
                            "BLOCKED_INVALID_REMOVAL_RECORD",
                            False,
                            [],
                            0,
                            f"Change index {idx_c} removal ticker {rem_tkr!r} invalid or not active",
                        )
                    active_lines.pop(rem_tkr, None)
                elif action == "add":
                    add_tkr = str(ch.get("ticker") or "").strip().upper()
                    cik_norm = normalize_positive_sec_cik10(ch.get("sec_cik") if "sec_cik" in ch else None)
                    sector_s = str(ch.get("sector") or "").strip()
                    if not _TICKER_RE.match(add_tkr) or cik_norm is None or sector_s not in SECTOR_TO_ETF:
                        return _finalize(
                            "BLOCKED_INVALID_ADDITION_RECORD",
                            False,
                            [],
                            0,
                            (
                                f"Change index {idx_c} (ticker={ch.get('ticker')!r}) addition has invalid "
                                f"ticker={add_tkr!r}, sec_cik={ch.get('sec_cik')!r}, or sector={sector_s!r}"
                            ),
                        )
                    active_lines[add_tkr] = {
                        "sec_cik": cik_norm,
                        "ticker": add_tkr,
                        "company_name": str(ch.get("company_name") or add_tkr),
                        "sector": sector_s,
                        "sector_etf": str(ch.get("sector_etf") or SECTOR_TO_ETF[sector_s]),
                        "liquidity_bucket": str(ch.get("liquidity_bucket") or "sp500_constituent"),
                        "market_cap_bucket": str(ch.get("market_cap_bucket") or "large_cap_sp500"),
                        "membership_effective_from_utc": max(eff_utc, ann_utc).isoformat(),
                        "identity_effective_from_utc": max(eff_utc, ann_utc).isoformat(),
                    }
                elif action == "rename":
                    old_tkr = str(ch.get("old_ticker") or "").strip().upper()
                    new_tkr = str(ch.get("new_ticker") or "").strip().upper()
                    if not _TICKER_RE.match(new_tkr) or old_tkr not in active_lines:
                        return _finalize(
                            "BLOCKED_INVALID_RENAME_RECORD",
                            False,
                            [],
                            0,
                            f"Change index {idx_c} rename from {old_tkr!r} to {new_tkr!r} invalid or source inactive",
                        )
                    prev_entry = dict(active_lines.pop(old_tkr))
                    prev_entry["ticker"] = new_tkr
                    if ch.get("company_name"):
                        prev_entry["company_name"] = str(ch["company_name"])
                    prev_entry["identity_effective_from_utc"] = eff_utc.isoformat()
                    active_lines[new_tkr] = prev_entry
                else:
                    return _finalize(
                        "BLOCKED_UNKNOWN_DELTA_ACTION",
                        False,
                        [],
                        0,
                        f"Unsupported delta action {action!r} at index {idx_c}",
                    )

            if beyond_archive:
                manifest_status = "VERIFIED_PIT_MANIFEST_WITH_DATED_DELTAS"

    lines_by_cik: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in active_lines.values():
        lines_by_cik[str(line["sec_cik"])].append(line)

    constituents: list[ManifestConstituent] = []
    for cik10, group in sorted(lines_by_cik.items()):
        pref_tkr = _DUAL_CLASS_PRIMARY_PREFERENCE.get(cik10)
        group_sorted = sorted(
            group,
            key=lambda item: (0 if item["ticker"] == pref_tkr else 1, str(item["ticker"])),
        )
        primary = group_sorted[0]
        secondaries = tuple(str(item["ticker"]) for item in group_sorted[1:])
        p_tkr = str(primary["ticker"])
        constituents.append(
            ManifestConstituent(
                issuer_id=f"cik:{cik10}",
                sec_cik=cik10,
                primary_ticker=p_tkr,
                secondary_tickers=secondaries,
                company_name=str(primary["company_name"]),
                sector=str(primary["sector"]),
                sector_etf=str(primary["sector_etf"]),
                liquidity_bucket=str(primary["liquidity_bucket"]),
                market_cap_bucket=str(primary["market_cap_bucket"]),
                membership_effective_from_utc=str(primary["membership_effective_from_utc"]),
                identity_effective_from_utc=str(primary["identity_effective_from_utc"]),
                tradable_in_security_master=tradable_map.get(p_tkr) if tradable_map else None,
            )
        )

    return _finalize(manifest_status, True, constituents, len(active_lines), None)


def _read_manifest_input(
    path: Path | None, entry_session_date: date,
) -> tuple[Path | None, bytes | None, ProspectiveSp500Manifest | None]:
    if path is None:
        return None, None, None
    if path.is_dir():
        path = path / f"{entry_session_date.isoformat()}.json"
        if not path.is_file() and entry_session_date <= VERIFIED_ARCHIVE_END_DATE:
            return None, None, None
    raw = path.read_bytes()
    try:
        parsed = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return path, raw, None  # The manifest builder records its malformed-delta diagnosis.
    if isinstance(parsed, dict):
        schema = parsed.get("schema_version")
        if schema == D2_DELTA_SCHEMA_VERSION:
            raise ValueError(f"D2 delta {path} is an audit artifact. Supply the published per-session decision file or its directory")
        if schema == D2_DECISION_SCHEMA_VERSION:
            payload = read_session_decision(path, raw, entry_session_date)
            constituents = tuple(
                ManifestConstituent(**{**row, "secondary_tickers": tuple(row["secondary_tickers"])})
                for row in payload["constituents"]
            )
            manifest = ProspectiveSp500Manifest(
                **{**payload, "constituents": constituents, "input_provenance": tuple(payload["input_provenance"])},
            )
            return None, None, manifest
    return path, raw, None


def _build_unpublished_d2_manifest(
    *, entry_session_date: date, mp_root: Path, tf_root: Path, delta_path: Path,
) -> ProspectiveSp500Manifest:
    """Prepare a manifest against its immutable delta before publishing the decision."""
    mem_df, id_df, base_provenance, tradable_map = _load_manifest_archive_inputs(mp_root=mp_root, tf_root=tf_root)
    return _build_single_manifest_from_loaded(
        cal=xcals.get_calendar("XNYS"),
        entry_session_date=entry_session_date,
        mem_df=mem_df,
        id_df=id_df,
        base_provenance=base_provenance,
        tradable_map=tradable_map,
        constituent_changes_path=delta_path,
        delta_raw_bytes=delta_path.read_bytes(),
        freeze_cutoff_utc=None,
        output_path=None,
    )


def build_sp500_prospective_manifest(
    *,
    entry_session_date: date,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    constituent_changes_path: Path | None = None,
    freeze_cutoff_utc: datetime | None = None,
    output_path: Path | None = None,
) -> ProspectiveSp500Manifest:
    """Build and optionally persist a SHA-256-bound point-in-time S&P 500 + permanent SEC CIK manifest."""
    delta_path, delta_bytes, published = _read_manifest_input(constituent_changes_path, entry_session_date)
    if published is not None:
        if freeze_cutoff_utc is not None and ensure_utc(freeze_cutoff_utc).isoformat() != published.freeze_cutoff_utc:
            raise ValueError("An override cannot change the freeze cutoff of a published D2 session decision")
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(json.dumps(published.to_dict(), indent=2, sort_keys=True).encode("utf-8") + b"\n")
        return published
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    cal = xcals.get_calendar("XNYS")
    mem_df, id_df, base_provenance, tradable_map = _load_manifest_archive_inputs(mp_root=resolved_mp, tf_root=resolved_tf)
    return _build_single_manifest_from_loaded(
        cal=cal,
        entry_session_date=entry_session_date,
        mem_df=mem_df,
        id_df=id_df,
        base_provenance=base_provenance,
        tradable_map=tradable_map,
        constituent_changes_path=delta_path,
        delta_raw_bytes=delta_bytes,
        freeze_cutoff_utc=freeze_cutoff_utc,
        output_path=output_path,
    )


def build_sp500_prospective_manifests_for_sessions(
    *,
    session_dates: Sequence[date],
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    constituent_changes_path: Path | None = None,
    freeze_cutoff_by_session: Mapping[date, datetime] | None = None,
) -> dict[date, ProspectiveSp500Manifest]:
    """Build one distinct, session-bound frozen S&P 500 manifest per XNYS session date."""
    if not session_dates:
        raise ValueError("session_dates must be non-empty")
    freeze_map = freeze_cutoff_by_session or {}
    inputs = {
        d: _read_manifest_input(constituent_changes_path, d) for d in sorted(set(session_dates))
    }
    out: dict[date, ProspectiveSp500Manifest] = {}
    pending: dict[date, tuple[Path | None, bytes | None]] = {}
    for d, (delta_path, delta_bytes, published) in inputs.items():
        if published is None:
            pending[d] = (delta_path, delta_bytes)
        else:
            if d in freeze_map and ensure_utc(freeze_map[d]).isoformat() != published.freeze_cutoff_utc:
                raise ValueError("An override cannot change the freeze cutoff of a published D2 session decision")
            out[d] = published
    if not pending:
        return out
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    cal = xcals.get_calendar("XNYS")
    mem_df, id_df, base_provenance, tradable_map = _load_manifest_archive_inputs(mp_root=resolved_mp, tf_root=resolved_tf)
    for d, (delta_path, delta_bytes) in pending.items():
        out[d] = _build_single_manifest_from_loaded(
            cal=cal,
            entry_session_date=d,
            mem_df=mem_df,
            id_df=id_df,
            base_provenance=base_provenance,
            tradable_map=tradable_map,
            constituent_changes_path=delta_path,
            delta_raw_bytes=delta_bytes,
            freeze_cutoff_utc=freeze_map.get(d),
            output_path=None,
        )
    return dict(sorted(out.items()))
