"""Owner Decision D2 S&P 500 post-archive roster adapter and per-session delta builder.

Bridges the frozen `2026-07-08` Catalyst Model Lab baseline (`497` issuers / `500` share lines)
through:
1. `data/canonical/index_membership/sp500_memberships_20180529_20260815_v2` (verifying parent
   hashes, `security_exclusions.json`, `spglobal_events_20180414_20260815_v3`, and actual HTTP
   retrieval timestamps in `spglobal_official_20180414_20260815_v2`, plus reconciling the `3`
   single-class lines `BRK-B`, `BF-B`, `FISV` from `500` -> `503` lines and `497` -> `500` CIKs
   while verifying `GOOGL/GOOG`, `FOXA/FOX`, and `NWSA/NWS` by permanent SEC CIK), and
2. `data/research/research_lane/live_cohort_authorities/sp500_observed/sp500_observed_*`
   (replaying observed releases, pending changes such as `SN` addition / `AES` deletion effective
   `2026-12-02T05:00:00+00:00`, and same-CIK ticker renames in effective order).

Causality & Fail-Closed Guarantees:
- Source release calendar dates (`source_published_date`) never establish intraday availability on
  their own. An optional proof index must match the retained source digest and observation time.
- Snapshot `observed_at_utc` after a session's `[prior_close - 20m]` `freeze_cutoff_utc` (e.g.
  `2026-11-30T21:35:36Z > 2026-11-30T20:40:00Z` for `2026-12-01`) CANNOT retroactively qualify
  that session: the proposed delta records the true `verified_at_utc` and fails closed.
- Permanent SEC CIKs for additions (e.g. `SN` -> `0001957132` SharkNinja, Inc.) are resolved from
  dated SEC `company_tickers.json` (`identity_anchor`) / verified membership evidence, explicitly
  ignoring expired historical ticker rows in `live_roster_spans.parquet` (`SN -> 0001528837` ended
  `2020-06-20`).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from uuid import uuid4

import exchange_calendars as xcals
import pandas as pd

from market_predictor.catalyst_model_lab.archive_audit import resolve_default_mp_root, resolve_default_tf_root
from market_predictor.catalyst_model_lab.calendar_clock import ensure_utc, parse_utc_timestamp
from market_predictor.catalyst_model_lab.d2_observed_evidence import load_observed_evidence
from market_predictor.catalyst_model_lab.d2_session_decision import (
    D2_DELTA_SCHEMA_VERSION,
    decision_generation_dir,
    publish_session_decision,
    write_artifact,
)
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, file_sha256
from market_predictor.catalyst_model_lab.historical_cohort import SECTOR_TO_ETF
from market_predictor.catalyst_model_lab.prospective_manifest import (
    VERIFIED_ARCHIVE_END_DATE,
    ProspectiveSp500Manifest,
    _build_unpublished_d2_manifest,
    build_sp500_prospective_manifest,
    normalize_positive_sec_cik10,
)
from market_predictor.locking import LockTimeout, file_lock

DEFAULT_JULY_MEMBERSHIP_REL: Final = Path("data/canonical/index_membership/sp500_memberships_20180529_20260708_v1")
DEFAULT_AUG15_MEMBERSHIP_REL: Final = Path("data/canonical/index_membership/sp500_memberships_20180529_20260815_v2")
DEFAULT_AUG15_EVENTS_REL: Final = Path("data/canonical/index_membership/spglobal_events_20180414_20260815_v3")
DEFAULT_AUG15_RAW_ARCHIVE_REL: Final = Path("data/raw/index_membership/spglobal_official_20180414_20260815_v2")
DEFAULT_SP500_OBSERVED_REL: Final = Path("data/research/research_lane/live_cohort_authorities/sp500_observed")
DEFAULT_LIVE_ROSTER_SPANS_REL: Final = Path("data/research/research_lane/live_cohort_authorities/live_roster_spans.parquet")
DEFAULT_DELTAS_OUT_REL: Final = Path("data/research/research_lane/live_cohort_authorities/catalyst_sp500_deltas")
D2_FREEZE_BEFORE_CLOSE: Final = timedelta(minutes=20)
_JULY_PARENT_PINS: Final = {
    "schema": "edge_rebuild.sp500_membership_extension_parent.v1",
    "start_date": "2018-05-29",
    "cutoff_date": "2026-07-08",
    "manifest_sha256": "097e10b2952dceca32af297a09fad3f30a681ff63c9ebd4ad533516d8e973984",
    "authority_sha256": "d12e7f1fc5d056fde68bda8337de5db3b2fd856fa3bb53f7e360d4a16d5bc49a",
    "membership_table_sha256": "c70b305cb64e54bda2c5664729bcb25ed766f6f7a56d3a57e3cf5875c06406c2",
    "universe_sha256": "e3dcb8679327e7d72eebcaa5f170feacfe81e40a98983640ba8237b38b7a3c08",
}

EXPECTED_DUAL_CLASS_ISSUERS: Final[dict[str, tuple[str, str]]] = {
    "0001652044": ("GOOGL", "GOOG"),
    "0001754301": ("FOXA", "FOX"),
    "0001564708": ("NWSA", "NWS"),
}


@dataclass(frozen=True, slots=True)
class D2SessionBuildResult:
    """Result of building a per-session proposed D2 delta and evaluating its frozen manifest."""

    entry_session_date: str
    freeze_cutoff_utc: str
    delta_path: Path
    delta_sha256: str
    delta_document: dict[str, Any]
    manifest: ProspectiveSp500Manifest
    verified_roster_path: Path | None
    decision_path: Path


def _canon_ticker(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-")


def _verify_july_parent(mp_root: Path, parent: Any) -> None:
    if parent != _JULY_PARENT_PINS:
        raise ValueError("July S&P 500 trusted parent pins differ from the August extension")
    root = mp_root / DEFAULT_JULY_MEMBERSHIP_REL
    for field, filename in (
        ("manifest_sha256", "_manifest.json"),
        ("authority_sha256", "_authority.json"),
        ("membership_table_sha256", "memberships.parquet"),
    ):
        path = root / filename
        if not path.is_file() or file_sha256(path) != _JULY_PARENT_PINS[field]:
            raise ValueError(f"July S&P 500 trusted parent file missing or SHA-256 mismatch: {path}")
    manifest = json.loads((root / "_manifest.json").read_bytes())
    authority = json.loads((root / "_authority.json").read_bytes())
    if (
        manifest.get("status") != "complete"
        or manifest.get("cutoff_date") != parent["cutoff_date"]
        or manifest.get("start_date") != parent["start_date"]
        or manifest.get("membership_artifact", {}).get("sha256") != parent["membership_table_sha256"]
        or manifest.get("universe_sha256") != parent["universe_sha256"]
        or authority.get("state") != "membership_complete"
        or authority.get("artifact_sha256") != parent["manifest_sha256"]
        or authority.get("universe_sha256") != parent["universe_sha256"]
    ):
        raise ValueError("July S&P 500 trusted parent manifest and authority do not bind the same membership universe")


def _verify_aug15_extension(
    mp_root: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]], dict[tuple[str, str], str], dict[str, Any]]:
    """Verify the 2026-07-09..2026-08-15 canonical extension against parent hashes and exclusions."""
    mem_dir = mp_root / DEFAULT_AUG15_MEMBERSHIP_REL
    ev_dir = mp_root / DEFAULT_AUG15_EVENTS_REL
    raw_dir = mp_root / DEFAULT_AUG15_RAW_ARCHIVE_REL

    mem_man_path = mem_dir / "_manifest.json"
    mem_pq_path = mem_dir / "memberships.parquet"
    excl_path = mem_dir / "security_exclusions.json"
    ev_man_path = ev_dir / "_manifest.json"
    ev_json_path = ev_dir / "events.json"
    raw_man_path = raw_dir / "_manifest.json"
    raw_authority_path = raw_dir / "_authority.json"

    for req_p in (mem_man_path, mem_pq_path, excl_path, ev_man_path, ev_json_path, raw_man_path, raw_authority_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required D2 S&P 500 extension authority file: {req_p}")

    mem_man = json.loads(mem_man_path.read_text(encoding="utf-8"))
    if mem_man.get("status") != "complete" or mem_man.get("cutoff_date") != "2026-08-15":
        raise ValueError(f"Invalid August 15 S&P 500 extension manifest status/cutoff in {mem_man_path}")

    parent = mem_man.get("extension_parent") or {}
    _verify_july_parent(mp_root, parent)

    mem_pq_sha = file_sha256(mem_pq_path)
    if mem_pq_sha != (mem_man.get("membership_artifact") or {}).get("sha256"):
        raise ValueError(f"August 15 memberships.parquet SHA-256 mismatch in {mem_dir}")

    excl_sha = file_sha256(excl_path)
    if excl_sha != (mem_man.get("exclusion_artifact") or {}).get("sha256"):
        raise ValueError(f"August 15 security_exclusions.json SHA-256 mismatch in {mem_dir}")
    exclusions = json.loads(excl_path.read_text(encoding="utf-8"))
    if not isinstance(exclusions, list) or len(exclusions) != int(mem_man.get("excluded_security_count", -1)):
        raise ValueError("August 15 security_exclusions.json count disagrees with manifest")

    ev_man = json.loads(ev_man_path.read_text(encoding="utf-8"))
    ev_sha = file_sha256(ev_json_path)
    if ev_man.get("status") != "complete" or ev_sha != ((ev_man.get("artifacts") or {}).get("events") or {}).get("sha256"):
        raise ValueError(f"Closed S&P Global events.json SHA-256 mismatch in {ev_dir}")
    closed_events = json.loads(ev_json_path.read_text(encoding="utf-8"))

    raw_man = json.loads(raw_man_path.read_text(encoding="utf-8"))
    raw_authority = json.loads(raw_authority_path.read_bytes())
    raw_manifest_sha = file_sha256(raw_man_path)
    if raw_man.get("discovery_complete") is not True or raw_man.get("failed_releases"):
        raise ValueError(f"Closed S&P Global raw official archive incomplete in {raw_dir}")
    if (
        raw_man.get("release_set_sha256") != ev_man.get("raw_release_set_sha256")
        or raw_authority.get("release_set_sha256") != raw_man.get("release_set_sha256")
        or raw_authority.get("state") != "raw_complete"
        or raw_authority.get("artifact_sha256") != raw_manifest_sha
    ):
        raise ValueError("Closed S&P Global raw_release_set_sha256 lineage mismatch")

    retrieved_by_source: dict[tuple[str, str], str] = {}
    for rel in raw_man.get("releases", []):
        if isinstance(rel, dict) and rel.get("url") and rel.get("sha256") and rel.get("retrieved_at_utc"):
            key = (str(rel["url"]), str(rel["sha256"]))
            ret_s = str(rel["retrieved_at_utc"])
            if key not in retrieved_by_source or ret_s < retrieved_by_source[key]:
                retrieved_by_source[key] = ret_s

    aug15_df = pd.read_parquet(mem_pq_path)
    evidence = {
        "aug15_manifest_path": str(mem_man_path),
        "aug15_manifest_sha256": file_sha256(mem_man_path),
        "aug15_memberships_sha256": mem_pq_sha,
        "aug15_exclusions_sha256": excl_sha,
        "aug15_excluded_securities": [str(x.get("ticker")) for x in exclusions if isinstance(x, dict)],
        "extension_parent": parent,
        "closed_events_sha256": ev_sha,
        "closed_raw_release_set_sha256": str(raw_man.get("release_set_sha256")),
        "closed_raw_manifest_sha256": raw_manifest_sha,
    }
    return aug15_df, closed_events, retrieved_by_source, evidence


def _check_timely_proof_index(
    path: Path | None, *, retained: dict[tuple[str, str], datetime],
    interval_digest: str, interval_observed_at: datetime,
) -> str | None:
    if path is None:
        return None
    proof_raw = path.read_bytes()
    doc = json.loads(proof_raw)
    proofs = doc.get("proofs") if isinstance(doc, dict) else None
    if not isinstance(proofs, list) or not proofs:
        raise ValueError("Timely proof index must list retained timestamped evidence")
    retained_index = {**retained, ("interval://2026-07-09..2026-08-15", interval_digest): interval_observed_at}
    for item in proofs:
        if not isinstance(item, dict):
            raise ValueError("Timely proof entry must reference retained timestamped evidence")
        url = item.get("source_url")
        digest = item.get("proof_sha256")
        observed_at = retained_index.get((url, digest)) if isinstance(url, str) and isinstance(digest, str) else None
        if observed_at is None or parse_utc_timestamp(item.get("verified_available_at_utc")) != observed_at:
            raise ValueError("Timely proof does not match the retained source digest and observation time")
    return bytes_sha256(proof_raw)


def _reconcile_baseline_500_to_503(
    *,
    mp_root: Path,
    tf_root: Path,
    aug15_df: pd.DataFrame,
    sec_company_map: dict[str, tuple[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reconcile 2026-07-08 baseline (497 issuers / 500 lines) to canonical 500 issuers / 503 lines."""
    base_man = build_sp500_prospective_manifest(
        entry_session_date=VERIFIED_ARCHIVE_END_DATE,
        mp_root=mp_root,
        tf_root=tf_root,
    )
    if not base_man.eligible_for_live_capture or base_man.constituent_issuer_count != 497 or base_man.total_active_share_lines != 500:
        raise ValueError("2026-07-08 baseline manifest failed expected 497-issuer / 500-share-line check")

    # Verify GOOGL/GOOG, FOXA/FOX, NWSA/NWS by permanent SEC CIK on baseline
    by_cik = {c.sec_cik: c for c in base_man.constituents}
    for cik10, (prim, sec) in EXPECTED_DUAL_CLASS_ISSUERS.items():
        c_match = by_cik.get(cik10)
        if c_match is None or c_match.primary_ticker != prim or sec not in c_match.secondary_tickers:
            raise ValueError(f"Dual-class issuer verification failed for CIK {cik10} ({prim}/{sec})")

    base_canon_tickers = {_canon_ticker(c.primary_ticker) for c in base_man.constituents} | {
        _canon_ticker(st) for c in base_man.constituents for st in c.secondary_tickers
    }

    t_jul9 = pd.Timestamp("2026-07-09T00:00:00Z")
    active_jul9 = aug15_df[
        (aug15_df["effective_from_utc"] <= t_jul9) & (aug15_df["effective_to_utc"].isna() | (t_jul9 < aug15_df["effective_to_utc"]))
    ].copy()
    if len(active_jul9) != 503:
        raise ValueError(f"Expected 503 active share lines at 2026-07-09T00:00:00Z in August 15 table, got {len(active_jul9)}")

    bridge_rows: list[dict[str, Any]] = []
    for r in active_jul9.sort_values("ticker").itertuples(index=False):
        t_canon = _canon_ticker(str(r.ticker))
        if t_canon in base_canon_tickers:
            continue
        sid = str(r.security_id)
        if not sid.startswith("cik:"):
            raise ValueError(f"Baseline bridge ticker {t_canon} lacks permanent CIK security_id: {sid}")
        bridge_cik10 = normalize_positive_sec_cik10(sid.split(":", 1)[1])
        if bridge_cik10 is None:
            raise ValueError(f"Invalid CIK on baseline bridge ticker {t_canon}: {sid}")
        sec_info = sec_company_map.get(t_canon) or sec_company_map.get(t_canon.replace("-", "."))
        comp_name = sec_info[1] if sec_info is not None else t_canon
        sector = str(r.sector)
        bridge_rows.append(
            {
                "ticker": t_canon,
                "sec_cik": bridge_cik10,
                "company_name": comp_name,
                "sector": sector,
                "sector_etf": SECTOR_TO_ETF[sector],
                "effective_from_utc": "2026-07-09T00:00:00+00:00",
                "reconciliation_reason": (
                    "punctuation_alias_in_jul8_identity_join"
                    if t_canon in {"BRK-B", "BF-B"}
                    else "fi_to_fisv_transition_boundary_restored_in_aug15_v2"
                ),
            }
        )

    if len(bridge_rows) != 3:
        raise ValueError(f"Expected exactly 3 share lines reconciling 500 -> 503, got {len(bridge_rows)}: {bridge_rows}")

    summary = {
        "baseline_20260708_issuers": 497,
        "baseline_20260708_share_lines": 500,
        "reconciled_canonical_issuers": 500,
        "reconciled_canonical_share_lines": 503,
        "dual_class_issuers_verified": {
            cik: {"primary_ticker": prim, "secondary_ticker": sec}
            for cik, (prim, sec) in EXPECTED_DUAL_CLASS_ISSUERS.items()
        },
        "bridged_single_class_issuers": bridge_rows,
    }
    return bridge_rows, summary


def _load_verified_observed_snapshots(
    observed_root: Path, *, base_membership_sha256: str, closed_events_sha256: str,
    prior_session: date, freeze_cutoff: datetime,
) -> list[dict[str, Any]]:
    if not observed_root.is_dir():
        return []
    snapshots: list[dict[str, Any]] = []
    relevance_cutoff: datetime | None = None
    for child in sorted(observed_root.iterdir()):
        if not child.is_dir() or not child.name.startswith("sp500_observed_"):
            continue
        captured_start = datetime.strptime(child.name.removeprefix("sp500_observed_").split("_")[0], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        # A collection started after a verified covering snapshot and the freeze cannot
        # contribute to the decision or to the earliest diagnostic showing why it was late.
        if relevance_cutoff is not None and captured_start > relevance_cutoff:
            break
        snapshot = load_observed_evidence(
            child, base_membership_sha256=base_membership_sha256, closed_events_sha256=closed_events_sha256,
        )
        observed_at = snapshot["observed_at_utc"]
        if observed_at < captured_start:
            raise ValueError(f"Observed S&P 500 receipt predates the snapshot collection start in {child}")
        if snapshot["effective_horizon_date"] >= prior_session:
            bound = max(observed_at, freeze_cutoff)
            relevance_cutoff = bound if relevance_cutoff is None else min(relevance_cutoff, bound)
        sec_map: dict[str, tuple[str, str]] = {}
        for item in snapshot.pop("sec_identity").values():
            if not isinstance(item, dict) or not isinstance(item.get("ticker"), str):
                raise ValueError(f"Observed S&P 500 SEC identity record is malformed in {child}")
            c10 = normalize_positive_sec_cik10(item.get("cik_str"))
            ticker = _canon_ticker(item["ticker"])
            if c10 is None or not ticker:
                raise ValueError(f"Observed S&P 500 SEC identity record is malformed in {child}")
            title = str(item.get("title") or ticker)
            if ticker in sec_map and sec_map[ticker][0] != c10:
                raise ValueError(f"Observed S&P 500 SEC identity is ambiguous for {ticker} in {child}")
            sec_map[ticker] = (c10, title)
        snapshots.append({**snapshot, "name": child.name, "sec_company_map": sec_map})
    return sorted(snapshots, key=lambda snap: snap["observed_at_utc"])


def _inspect_expired_roster_span_conflicts(
    mp_root: Path,
    *,
    ticker: str,
    effective_date: date,
) -> list[dict[str, Any]]:
    """Record any expired historical ticker rows in `live_roster_spans.parquet` (e.g. 2020 SN row) so they are never misused."""
    lrs_path = mp_root / DEFAULT_LIVE_ROSTER_SPANS_REL
    if not lrs_path.is_file():
        return []
    lrs = pd.read_parquet(lrs_path)
    t_canon = _canon_ticker(ticker)
    sub = lrs[lrs["ticker"].astype(str).str.upper().str.replace(".", "-", regex=False) == t_canon]
    expired: list[dict[str, Any]] = []
    for r in sub.itertuples(index=False):
        v_to = r.valid_to if isinstance(r.valid_to, date) else date.fromisoformat(str(r.valid_to))
        v_from = r.valid_from if isinstance(r.valid_from, date) else date.fromisoformat(str(r.valid_from))
        if v_to < effective_date:
            expired.append(
                {
                    "cik": str(r.cik).zfill(10),
                    "ticker": str(r.ticker),
                    "valid_from": v_from.isoformat(),
                    "valid_to": v_to.isoformat(),
                    "disposition": "rejected_expired_historical_ticker_reuse",
                }
            )
    return expired


def build_proposed_sp500_session_delta(
    *,
    entry_session_date: date,
    mp_root: Path | None = None,
    tf_root: Path | None = None,
    observed_root: Path | None = None,
    timely_proof_path: Path | None = None,
    delta_output_dir: Path | None = None,
    verified_roster_output_dir: Path | None = None,
    before_eligible_publish: Callable[[], None] | None = None,
) -> D2SessionBuildResult:
    """Stage and publish a new authoritative D2 decision, including for blocked retries."""
    resolved_mp = mp_root if mp_root is not None else resolve_default_mp_root()
    resolved_tf = tf_root if tf_root is not None else resolve_default_tf_root(resolved_mp)
    obs_dir = observed_root if observed_root is not None else (resolved_mp / DEFAULT_SP500_OBSERVED_REL)
    out_deltas_dir = delta_output_dir if delta_output_dir is not None else (resolved_mp / DEFAULT_DELTAS_OUT_REL)
    cal = xcals.get_calendar("XNYS")
    entry_ts = pd.Timestamp(entry_session_date)
    if not cal.is_session(entry_ts):
        raise ValueError(f"entry_session_date {entry_session_date.isoformat()} is not an XNYS trading session")
    if entry_session_date <= VERIFIED_ARCHIVE_END_DATE:
        raise ValueError(
            f"entry_session_date {entry_session_date.isoformat()} is within the frozen 2026-07-08 archive; no post-archive delta needed"
        )
    decision_path = out_deltas_dir / f"{entry_session_date.isoformat()}.json"
    try:
        with file_lock(decision_path.parent.resolve() / decision_path.name, timeout=0.0):
            try:
                return _build_session_generation(
                    entry_session_date=entry_session_date, resolved_mp=resolved_mp, resolved_tf=resolved_tf,
                    obs_dir=obs_dir, timely_proof_path=timely_proof_path, decision_path=decision_path,
                    verified_roster_output_dir=verified_roster_output_dir,
                    before_eligible_publish=before_eligible_publish,
                )
            except (ValueError, KeyError, TypeError, OSError) as exc:
                generation = uuid4().hex
                generation_dir = decision_generation_dir(decision_path, generation)
                generation_dir.mkdir(parents=True, exist_ok=False)
                sha = write_artifact(generation_dir / "delta.json", {
                    "schema_version": D2_DELTA_SCHEMA_VERSION,
                    "target_entry_session_date": entry_session_date.isoformat(),
                    "evidence_error": str(exc),
                })
                publish_session_decision(
                    decision_path, generation=generation, delta_sha256=sha, manifest=None,
                    manifest_file_sha256=None, error=str(exc),
                )
                raise
    except LockTimeout as exc:
        raise ValueError(f"Another writer owns D2 session {entry_session_date} at {decision_path}") from exc


def _build_session_generation(
    *, entry_session_date: date, resolved_mp: Path, resolved_tf: Path, obs_dir: Path,
    timely_proof_path: Path | None, decision_path: Path, verified_roster_output_dir: Path | None,
    before_eligible_publish: Callable[[], None] | None,
) -> D2SessionBuildResult:
    cal = xcals.get_calendar("XNYS")
    entry_ts = pd.Timestamp(entry_session_date)
    prior_ts = cal.previous_session(entry_ts)
    prior_d = prior_ts.date()
    prior_close_utc = ensure_utc(cal.session_close(prior_ts).to_pydatetime())
    freeze_cutoff_utc = ensure_utc(prior_close_utc - D2_FREEZE_BEFORE_CLOSE)
    entry_open_utc = ensure_utc(cal.session_open(entry_ts).to_pydatetime())
    decision_cutoff_utc = ensure_utc(entry_open_utc + timedelta(minutes=5))

    aug15_df, closed_events, closed_retrieved_at, aug15_evidence = _verify_aug15_extension(resolved_mp)
    snapshots = (
        _load_verified_observed_snapshots(
            obs_dir, base_membership_sha256=aug15_evidence["aug15_memberships_sha256"],
            closed_events_sha256=aug15_evidence["closed_events_sha256"], prior_session=prior_d, freeze_cutoff=freeze_cutoff_utc,
        ) if entry_session_date > date(2026, 8, 15) else []
    )

    # Earliest local observation timestamp per press-release URL across timely snapshots (or all up to selected)
    timely_snapshots = [s for s in snapshots if s["observed_at_utc"] <= freeze_cutoff_utc]
    qualifying_timely = [s for s in timely_snapshots if s["effective_horizon_date"] >= prior_d]

    selected_snapshot: dict[str, Any] | None = None
    if qualifying_timely:
        selected_snapshot = qualifying_timely[-1]
    elif entry_session_date > date(2026, 8, 15):
        # Select earliest snapshot that at least covers `prior_d` (e.g. Nov 30 21:35:36Z for Dec 1),
        # or latest available snapshot if none reaches `prior_d`, preserving true timestamps so manifest fails closed!
        covering_any_time = [s for s in snapshots if s["effective_horizon_date"] >= prior_d]
        if covering_any_time:
            selected_snapshot = covering_any_time[0]
        elif snapshots:
            selected_snapshot = snapshots[-1]

    # Build consolidated SEC CIK directory from dated evidence (never trusting expired live_roster_spans)
    consolidated_sec_map: dict[str, tuple[str, str]] = {}
    for snap in (timely_snapshots if selected_snapshot in timely_snapshots else snapshots):
        consolidated_sec_map.update(snap["sec_company_map"])
        if snap is selected_snapshot:
            break

    # Also index CIKs from verified `aug15_df` and `selected_snapshot` anchor
    anchor_cik_by_ticker: dict[str, tuple[str, str, str]] = {}
    if selected_snapshot is not None and not selected_snapshot["anchor_df"].empty:
        for r in selected_snapshot["anchor_df"].itertuples(index=False):
            c10 = normalize_positive_sec_cik10(getattr(r, "cik", None))
            t_raw = str(getattr(r, "ticker", "")).strip().upper()
            if c10 and t_raw:
                comp = str(getattr(r, "company", t_raw))
                sec = str(getattr(r, "sector", ""))
                anchor_cik_by_ticker[t_raw] = (c10, comp, sec)
                anchor_cik_by_ticker[_canon_ticker(t_raw)] = (c10, comp, sec)

    aug15_cik_by_ticker: dict[str, tuple[str, str]] = {}
    for r in aug15_df.itertuples(index=False):
        sid = str(r.security_id)
        if sid.startswith("cik:"):
            c10 = normalize_positive_sec_cik10(sid.split(":", 1)[1])
            if c10:
                aug15_cik_by_ticker[_canon_ticker(str(r.ticker))] = (c10, str(r.sector))

    bridge_rows, reconciliation_summary = _reconcile_baseline_500_to_503(
        mp_root=resolved_mp,
        tf_root=resolved_tf,
        aug15_df=aug15_df,
        sec_company_map=consolidated_sec_map,
    )

    earliest_obs_by_source: dict[tuple[str, str], datetime] = {}
    for key, ret_s in closed_retrieved_at.items():
        dt_r = parse_utc_timestamp(ret_s)
        if dt_r is not None:
            earliest_obs_by_source[key] = dt_r
    if not earliest_obs_by_source:
        raise ValueError("Closed S&P Global raw archive lacks timestamped release receipts")
    closed_archive_observed_at = max(earliest_obs_by_source.values())

    snaps_for_urls = snapshots if selected_snapshot is None else [
        s for s in snapshots if s["observed_at_utc"] <= selected_snapshot["observed_at_utc"]
    ]
    for snap in snaps_for_urls:
        for out_item in snap["release_outcomes"]:
            if isinstance(out_item, dict) and out_item.get("source_url") and out_item.get("first_observed_at_utc"):
                key = (out_item["source_url"], out_item["source_sha256"])
                fo_dt = parse_utc_timestamp(out_item["first_observed_at_utc"])
                if fo_dt is not None:
                    cur = earliest_obs_by_source.get(key)
                    if cur is None or fo_dt < cur:
                        earliest_obs_by_source[key] = fo_dt

    timely_proof_sha = _check_timely_proof_index(
        timely_proof_path, retained=earliest_obs_by_source,
        interval_digest=aug15_evidence["closed_raw_manifest_sha256"], interval_observed_at=closed_archive_observed_at,
    )

    def _resolve_announced_utc(source_url: str, source_sha256: str) -> tuple[datetime, str]:
        first_observed = earliest_obs_by_source.get((source_url, source_sha256))
        if first_observed is None:
            raise ValueError(f"No timestamped observation receipt found for S&P 500 source URL: {source_url}")
        return first_observed, "local_archive_first_observed_utc"

    def _resolve_addition_identity(
        ticker: str, fallback_company: str, fallback_sector: str, eff_d: date
    ) -> tuple[str, str, str, list[dict[str, Any]]]:
        t_can = _canon_ticker(ticker)
        expired_conflicts = _inspect_expired_roster_span_conflicts(resolved_mp, ticker=t_can, effective_date=eff_d)
        # Priority 1: Dated SEC company_tickers.json (`identity_anchor`)
        sec_hit = consolidated_sec_map.get(t_can) or consolidated_sec_map.get(ticker.strip().upper())
        anc_hit = anchor_cik_by_ticker.get(t_can) or anchor_cik_by_ticker.get(ticker.strip().upper())
        aug_hit = aug15_cik_by_ticker.get(t_can)

        cik10: str | None = None
        company_name = fallback_company or t_can
        sector = fallback_sector

        if sec_hit is not None:
            cik10, company_name = sec_hit[0], sec_hit[1]
            if anc_hit is not None and anc_hit[0] != cik10:
                raise ValueError(f"Conflicting SEC CIK vs anchor CIK for {t_can}: {cik10} vs {anc_hit[0]}")
        elif anc_hit is not None:
            cik10, company_name = anc_hit[0], anc_hit[1]
        elif aug_hit is not None:
            cik10 = aug_hit[0]

        if not sector and anc_hit is not None and anc_hit[2]:
            sector = anc_hit[2]
        if not sector and aug_hit is not None and aug_hit[1]:
            sector = aug_hit[1]

        if cik10 is None or sector not in SECTOR_TO_ETF:
            raise ValueError(
                f"Cannot resolve verified permanent SEC CIK and GICS sector for addition {t_can!r} (cik={cik10!r}, sector={sector!r})"
            )
        return cik10, company_name, sector, expired_conflicts

    # Assemble chronological post-2026-07-08 changes through `decision_cutoff_utc`
    raw_event_records: dict[tuple[str, str, str], dict[str, Any]] = {}

    # 1. Closed post-July-8 events from `spglobal_events_20180414_20260815_v3`
    for ev_item in closed_events:
        if not isinstance(ev_item, dict):
            continue
        eff_dt = parse_utc_timestamp(ev_item.get("effective_at_utc"))
        if eff_dt is None or eff_dt <= datetime(2026, 7, 8, 23, 59, 59, tzinfo=ensure_utc(prior_close_utc).tzinfo):
            continue
        if eff_dt > decision_cutoff_utc:
            continue
        srcs = ev_item.get("supporting_sources") or []
        if not srcs:
            continue
        s0 = srcs[0]
        act_norm = "add" if str(ev_item.get("action")) == "addition" else "remove"
        t_can = _canon_ticker(str(ev_item.get("ticker") or ""))
        comps = ev_item.get("companies") or [t_can]
        raw_event_records[(eff_dt.isoformat(), act_norm, t_can)] = {
            "action": act_norm,
            "ticker": t_can,
            "company": str(comps[0] if comps else t_can),
            "sector": str(ev_item.get("sector") or ""),
            "effective_dt": eff_dt,
            "source_url": str(s0["source_url"]),
            "source_published_date": str(s0["source_published_date"]),
            "source_sha256": str(s0["source_sha256"]),
        }

    # 2. Observed events & pending changes from `selected_snapshot`
    if selected_snapshot is not None:
        for src_list in (selected_snapshot["observed_events"], selected_snapshot["pending_changes"]):
            for o_item in src_list:
                if not isinstance(o_item, dict):
                    continue
                eff_dt = parse_utc_timestamp(o_item.get("effective_at_utc"))
                if eff_dt is None or eff_dt <= datetime(2026, 7, 8, 23, 59, 59, tzinfo=ensure_utc(prior_close_utc).tzinfo):
                    continue
                if eff_dt > decision_cutoff_utc:
                    continue
                act_norm = "add" if str(o_item.get("action")) == "addition" else "remove"
                t_can = _canon_ticker(str(o_item.get("ticker") or ""))
                event_key = (eff_dt.isoformat(), act_norm, t_can)
                if event_key not in raw_event_records:
                    raw_event_records[event_key] = {
                        "action": act_norm,
                        "ticker": t_can,
                        "company": str(o_item.get("company") or t_can),
                        "sector": str(o_item.get("sector") or ""),
                        "effective_dt": eff_dt,
                        "source_url": str(o_item["source_url"]),
                        "source_published_date": str(o_item["source_published_date"]),
                        "source_sha256": str(o_item["source_sha256"]),
                    }

    # Determine verification timestamp and coverage horizon honestly (never fabricating early timestamps!)
    if entry_session_date <= date(2026, 8, 15):
        # Closed archive was retrieved 2026-08-16T06:58Z unless separate timely proof covers the interval
        verified_at_dt = closed_archive_observed_at
        cov_through_d = date(2026, 8, 15)
        source_name = "spglobal_official_closed_extension_20260815_v2"
        source_ref = f"{DEFAULT_AUG15_MEMBERSHIP_REL.as_posix()}@{aug15_evidence['aug15_manifest_sha256'][:16]}"
    elif selected_snapshot is not None:
        verified_at_dt = selected_snapshot["observed_at_utc"]
        snap_horizon_d: date = selected_snapshot["effective_horizon_date"]
        # A snapshot whose horizon >= prior_d AND observed_at_utc <= freeze_cutoff_utc covers entry_session_date
        # (because S&P 500 overnight additions/deletions for entry_session_date are in pending_changes).
        if snap_horizon_d >= prior_d and verified_at_dt <= freeze_cutoff_utc:
            cov_through_d = max(snap_horizon_d, entry_session_date)
        elif snap_horizon_d >= prior_d:
            # Late observation (e.g. Nov 30 21:35:36Z > 20:40:00Z for Dec 1): record horizon through entry_session_date
            # while preserving the late `verified_at_utc` so `build_sp500_prospective_manifest` blocks specifically on
            # `BLOCKED_LATE_DELTA_VERIFICATION_AFTER_FREEZE`!
            cov_through_d = max(snap_horizon_d, entry_session_date)
        else:
            cov_through_d = snap_horizon_d
        source_name = "spglobal_official_and_sec_observed_authority"
        source_ref = f"{selected_snapshot['name']}@{selected_snapshot['manifest_sha256'][:16]}"
    else:
        verified_at_dt = datetime.max.replace(tzinfo=ensure_utc(prior_close_utc).tzinfo)
        cov_through_d = date(2026, 8, 15)
        source_name = "spglobal_official_closed_extension_20260815_v2"
        source_ref = "missing_post_aug15_observed_snapshot"

    changes_out: list[dict[str, Any]] = []
    expired_span_rejections: list[dict[str, Any]] = []

    # Include the 3 baseline-reconciliation share lines (`BRK-B`, `BF-B`, `FISV`) when bridging to the 503-line canonical state
    bridge_ann_dt = min(verified_at_dt, freeze_cutoff_utc) if verified_at_dt <= freeze_cutoff_utc else verified_at_dt
    for br in bridge_rows:
        br_eff = parse_utc_timestamp(br["effective_from_utc"])
        assert br_eff is not None
        is_catchup = bridge_ann_dt > br_eff and max(br_eff, bridge_ann_dt) <= freeze_cutoff_utc
        changes_out.append(
            {
                "action": "add",
                "ticker": br["ticker"],
                "sec_cik": br["sec_cik"],
                "company_name": br["company_name"],
                "sector": br["sector"],
                "sector_etf": br["sector_etf"],
                "effective_from_utc": br["effective_from_utc"],
                "announced_at_utc": bridge_ann_dt.isoformat(),
                "historical_catchup_observed_after_effective": is_catchup,
                "change_category": "baseline_500_to_503_reconciliation",
                "reconciliation_reason": br["reconciliation_reason"],
                "source_sha256": aug15_evidence["aug15_memberships_sha256"],
            }
        )

    for _, rec in sorted(raw_event_records.items(), key=lambda kv: (kv[0][0], 0 if kv[0][1] == "remove" else 1, kv[0][2])):
        eff_dt = rec["effective_dt"]
        ann_dt, ann_basis = _resolve_announced_utc(rec["source_url"], rec["source_sha256"])
        is_catchup = ann_dt > eff_dt and max(eff_dt, ann_dt) <= freeze_cutoff_utc
        entry_obj: dict[str, Any] = {
            "action": rec["action"],
            "ticker": rec["ticker"],
            "effective_from_utc": eff_dt.isoformat(),
            "announced_at_utc": ann_dt.isoformat(),
            "announcement_evidence_basis": ann_basis,
            "historical_catchup_observed_after_effective": is_catchup,
            "source_url": rec["source_url"],
            "source_published_date": rec["source_published_date"],
            "source_sha256": rec["source_sha256"],
        }
        if rec["action"] == "add":
            cik10, comp_name, sector, exp_conf = _resolve_addition_identity(
                rec["ticker"],
                rec["company"],
                rec["sector"],
                eff_dt.date(),
            )
            expired_span_rejections.extend(exp_conf)
            entry_obj["sec_cik"] = cik10
            entry_obj["company_name"] = comp_name
            entry_obj["sector"] = sector
            entry_obj["sector_etf"] = SECTOR_TO_ETF[sector]
        else:
            deletion = _canon_ticker(rec["ticker"])
            sec_hit = consolidated_sec_map.get(deletion)
            august_hit = aug15_cik_by_ticker.get(deletion)
            if august_hit is not None:
                if sec_hit is not None and sec_hit[0] != august_hit[0]:
                    raise ValueError(f"Observed S&P 500 deletion for {deletion} conflicts with its archived issuer identity")
                entry_obj["sec_cik"] = august_hit[0]
            if rec["company"]:
                entry_obj["company_name"] = rec["company"]
            if rec["sector"]:
                entry_obj["sector"] = rec["sector"]
        changes_out.append(entry_obj)

    # 3. Detect same-CIK ticker renames in `selected_snapshot` (`source == "spglobal_current_anchor_sec_identity"`)
    if selected_snapshot is not None:
        m_obs = selected_snapshot["memberships_df"]
        ren_new = m_obs[m_obs["source"].astype(str) == "spglobal_current_anchor_sec_identity"]
        for r_new in ren_new.sort_values("ticker").itertuples(index=False):
            sid = str(r_new.security_id)
            new_t = _canon_ticker(str(r_new.ticker))
            ren_eff = ensure_utc(pd.Timestamp(r_new.effective_from_utc).to_pydatetime())
            if ren_eff > decision_cutoff_utc:
                continue
            closed_same_sid = m_obs[
                (m_obs["security_id"].astype(str) == sid)
                & (m_obs["ticker"].astype(str) != str(r_new.ticker))
                & (m_obs["effective_to_utc"] == r_new.effective_from_utc)
            ]
            if len(closed_same_sid) == 1:
                old_t = _canon_ticker(str(closed_same_sid.iloc[0]["ticker"]))
                cik10_ren = normalize_positive_sec_cik10(sid.split(":", 1)[1]) if sid.startswith("cik:") else None
                anc_hit = anchor_cik_by_ticker.get(new_t)
                rename_seen_at = selected_snapshot["observed_at_utc"]
                changes_out.append(
                    {
                        "action": "rename",
                        "old_ticker": old_t,
                        "new_ticker": new_t,
                        "sec_cik": cik10_ren,
                        "company_name": anc_hit[1] if anc_hit is not None else new_t,
                        "sector": str(r_new.sector),
                        "effective_from_utc": ren_eff.isoformat(),
                        "announced_at_utc": rename_seen_at.isoformat(),
                        "announcement_evidence_basis": "observed_anchor_sec_cik_continuity",
                        "historical_catchup_observed_after_effective": ren_eff < rename_seen_at <= freeze_cutoff_utc,
                        "source_sha256": selected_snapshot["artifact_sha256s"]["membership_artifact"],
                    }
                )

    zero_changes = len(changes_out) == 0
    delta_doc: dict[str, Any] = {
        "schema_version": D2_DELTA_SCHEMA_VERSION,
        "target_entry_session_date": entry_session_date.isoformat(),
        "prior_session_date": prior_d.isoformat(),
        "freeze_cutoff_utc": freeze_cutoff_utc.isoformat(),
        "coverage_from_date": "2026-07-09",
        "coverage_through_date": cov_through_d.isoformat(),
        "source": source_name,
        "source_reference": source_ref,
        "verified_at_utc": verified_at_dt.isoformat(),
        "observed_evidence_bound": selected_snapshot is None or selected_snapshot["artifacts_bound"],
        "zero_changes_verified": zero_changes,
        "research_only": True,
        "production_ready": False,
        "coverage_limitations": [
            "Research-only point-in-time S&P 500 constituent authority for Catalyst Model Lab.",
            "Source release calendar dates never establish intraday availability without timestamped UTC receipt.",
            "Observations after freeze_cutoff_utc (prior XNYS close minus 20m) fail closed without retroactive qualification.",
        ],
        "baseline_reconciliation": reconciliation_summary,
        "expired_roster_span_conflicts_rejected": expired_span_rejections,
        "upstream_evidence": {
            **aug15_evidence,
            "selected_observed_snapshot": (
                {
                    "name": selected_snapshot["name"],
                    "manifest_sha256": selected_snapshot["manifest_sha256"],
                    "membership_sha256": selected_snapshot["artifact_sha256s"]["membership_artifact"],
                    "observed_at_utc": selected_snapshot["observed_at_utc"].isoformat(),
                    "effective_horizon_date": selected_snapshot["effective_horizon_date"].isoformat(),
                    "sec_identity_anchor_sha256": selected_snapshot["sec_identity_anchor_sha256"],
                    "request_sha256": selected_snapshot["request_sha256"],
                    "authority_sha256": selected_snapshot.get("authority_sha256"),
                    "membership_manifest_sha256": selected_snapshot["membership_manifest_sha256"],
                    "raw_unit_set_sha256": selected_snapshot["raw_unit_set_sha256"],
                    "artifact_sha256s": selected_snapshot["artifact_sha256s"],
                }
                if selected_snapshot is not None
                else None
            ),
            "timely_proof_sha256": timely_proof_sha,
        },
        "changes": changes_out,
    }

    generation = uuid4().hex
    generation_dir = decision_generation_dir(decision_path, generation)
    generation_dir.mkdir(parents=True, exist_ok=False)
    delta_path = generation_dir / "delta.json"
    delta_sha = write_artifact(delta_path, delta_doc)

    manifest = _build_unpublished_d2_manifest(
        entry_session_date=entry_session_date,
        mp_root=resolved_mp,
        tf_root=resolved_tf,
        delta_path=delta_path,
    )
    manifest_body = manifest.to_dict()
    manifest_path = generation_dir / "manifest.json"
    manifest_file_sha = write_artifact(manifest_path, manifest_body)

    roster_out_path: Path | None = None
    if manifest.eligible_for_live_capture:
        roster_out_path = manifest_path
        if verified_roster_output_dir is not None:
            export_dir = verified_roster_output_dir / entry_session_date.isoformat() / generation
            export_dir.mkdir(parents=True, exist_ok=False)
            roster_out_path = export_dir / "manifest.json"
            write_artifact(roster_out_path, manifest_body)
    publish_session_decision(
        decision_path, generation=generation, delta_sha256=delta_sha,
        manifest=manifest_body, manifest_file_sha256=manifest_file_sha,
        before_eligible_publish=before_eligible_publish,
    )

    return D2SessionBuildResult(
        entry_session_date=entry_session_date.isoformat(),
        freeze_cutoff_utc=freeze_cutoff_utc.isoformat(),
        delta_path=delta_path,
        delta_sha256=delta_sha,
        delta_document=delta_doc,
        manifest=manifest,
        verified_roster_path=roster_out_path,
        decision_path=decision_path,
    )
