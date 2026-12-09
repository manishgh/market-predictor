"""Point-in-time `mid_small_ex_sp500` cohort builder & authority verifier (`R2`).

Rebuilds the decision-date `mid_small_ex_sp500` cohort from `EvidencePaths`, `roster_spans.parquet`
(or `extended_roster_spans.parquet`), `cik_sectors.json`, and point-in-time S&P 500 membership
authorities, applying issuer CIK identity, effective ticker spans (including ticker renames), S&P 500
constituent exclusions, unadjusted price (`>= $5.00`), `252`-session warm-up, and `60`-session
dollar-volume Top-`1,200` eligibility before any peer calculation.

Fails closed (`DataReadinessError`) naming the missing authority and affected date whenever S&P 500
membership or SEC roster span coverage ends before `as_of_date` or was observed after `source_cutoff_utc`.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import time as time_mod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from typing import Any, Final, cast
from uuid import uuid4

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from market_predictor.canonical.audits import CanonicalAuditReport, audit_universe_memberships
from market_predictor.canonical.store import write_canonical_artifact
from market_predictor.config import Settings, get_settings
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.hashing import json_sha256
from market_predictor.evidence.io import read_json_object
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.heavy_jobs import heavy_job_lease, heavy_job_runtime_dir
from market_predictor.process_memory import release_unused_process_memory
from market_predictor.research_lane import beta_neutral, sealed_holdout, wider_universe
from market_predictor.research_lane.company_facts import (
    COMPANY_FACTS_DIRECTORY,
    COMPANY_FACTS_FILE,
    COMPANY_FACTS_SOURCES,
)
from market_predictor.research_lane.free_backfill import (
    BACKFILL_DIRECTORY,
    EXTRA_FACTS_DIR,
    SEC_IDENTITY_RELATIONS,
    _fetch_alpaca_daily_batch,
    _read_panel_membership,
    existing_company_facts_paths,
    resolve_all_sp500_ciks,
)
from market_predictor.research_lane.panel import (
    DEFAULT_DEVELOPMENT_END,
    PANEL_DIRECTORY,
    PRICE_FIELDS,
    ResearchPanel,
    SealedPeriodError,
    check_development_end,
    file_sha256,
)
from market_predictor.research_lane.prospective_contracts import (
    latest_settled_xnys_session,
    parse_utc_timestamp,
    resolve_xnys_session_clock,
)
from market_predictor.research_lane.run_config import (
    ExclusionEntry,
    ExclusionsRunConfig,
    load_run_config,
)
from market_predictor.research_lane.sec_filings import FILINGS_DIRECTORY, FILINGS_FILE
from market_predictor.research_lane.wider_universe import (
    TOP_LIQUID_COUNT,
    WIDER_UNIVERSE_DIRECTORY,
    compute_pit_liquidity_eligibility,
)
from market_predictor.sources.alpaca import AlpacaSource
from market_predictor.sources.http import HttpClient
from market_predictor.sources.sec import SecSource, validated_submission_columns
from market_predictor.sources.spglobal import observed_membership_collection as observed_source
from market_predictor.universe.sp500 import observed_membership_authority as oma
from market_predictor.universe.sp500.membership_authority import verify_membership_namespace_extension
from market_predictor.universe.sp500.membership_history import (
    SECTOR_BENCHMARKS,
    IndexChange,
    IndexChangeSource,
    parse_sp500_changes,
)
from market_predictor.universe.sp500.observed_membership_authority import (
    ObservedMembershipConfig,
    collect_observed_sp500_membership_authority,
)

CANONICAL_INDEX_MEMBERSHIP_REL: Final = Path("data/canonical/index_membership")
OBSERVED_INDEX_MEMBERSHIP_REL: Final = Path("data/raw/index_membership")
LIVE_COHORT_AUTHORITIES_REL: Final = Path("data/research/research_lane/live_cohort_authorities")
LIVE_ROSTER_PARQUET_NAME: Final = "live_roster_spans.parquet"
REFRESH_LIVE_AUTHORITIES_COMMAND: Final = "refresh-live-research-authorities"
SEC_COMPANY_TICKERS_URL: Final = "https://www.sec.gov/files/company_tickers.json"
# Independently observed November 29. This pins issuer identity, not tradability
# or any price. Every use requires fresh positive provider evidence.
SUPPLEMENTAL_OWNER_ASSETS: Final = {
    ("0001124804", "MDRX"): {
        "id": "8df729b2-2345-460d-809c-59f6c7980c17",
        "name": "VERADIGM INC COM",
        "issuer_name": "Veradigm Inc.",
    },
}
DEFAULT_SP500_BASE_MEMBERSHIP_REL: Final = Path("data/canonical/index_membership/sp500_memberships_20180529_20260815_v2")
DEFAULT_SP500_CLOSED_ARCHIVE_REL: Final = Path("data/raw/index_membership/spglobal_official_20180414_20260815_v2")
DEFAULT_SP500_CLOSED_EVENTS_REL: Final = Path("data/canonical/index_membership/spglobal_events_20180414_20260815_v3")
DEFAULT_EXCLUSIONS_REL: Final = Path("configs/runs/exclusions.toml")


def _load_exclusions(
    root: Path,
    exclusions_path: Path | None,
) -> tuple[ExclusionsRunConfig | None, Path | None]:
    """Load dated forward security exclusions; fail closed when an explicit path is provided."""
    if exclusions_path is not None:
        resolved = exclusions_path if exclusions_path.is_absolute() else root / exclusions_path
        return load_run_config(resolved, ExclusionsRunConfig), resolved
    candidate = root / DEFAULT_EXCLUSIONS_REL
    if candidate.is_file():
        return load_run_config(candidate, ExclusionsRunConfig), candidate
    return None, None


def _format_exclusion_audit_record(entry: ExclusionEntry, *, terminal_valid_to: date) -> dict[str, Any]:
    """Build a canonical JSON-serializable audit record for an applied forward exclusion."""
    record: dict[str, Any] = {
        "cik": entry.cik,
        "ticker": entry.ticker,
        "excluded_from_date": entry.excluded_from_date.isoformat(),
        "terminal_valid_to": terminal_valid_to.isoformat(),
        "reason_code": entry.reason_code,
    }
    if entry.detail:
        record["detail"] = entry.detail
    return record


def _applied_exclusions(
    base: pd.DataFrame,
    selected_ciks: set[str],
    transitions: list[tuple[date, str, str]],
    active_exclusions: dict[tuple[str, str], ExclusionEntry],
) -> list[dict[str, Any]]:
    """Collect audit records for active exclusions applied to terminal spans of ``base``."""
    if not active_exclusions or base.empty:
        return []
    last_day: date = max(base["valid_to"])
    selected_norm = {str(c).zfill(10) for c in selected_ciks}
    outgoing: dict[date, dict[str, str]] = {}
    for day, old, new in transitions:
        if old != new:
            outgoing.setdefault(day, {})[old] = new
    dates = sorted(outgoing)
    applied_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in base.to_dict(orient="records"):
        cik = str(rec["cik"]).zfill(10)
        symbol = str(rec["ticker"]).upper().strip()
        if rec["valid_to"] != last_day or cik not in selected_norm:
            continue
        for day in dates:
            replacement = outgoing[day].get(symbol)
            if replacement is not None:
                symbol = replacement
        key = (cik, symbol)
        excl = active_exclusions.get(key)
        if excl is not None and key not in applied_by_key:
            cap_to = min(last_day, excl.excluded_from_date - timedelta(days=1))
            applied_by_key[key] = _format_exclusion_audit_record(excl, terminal_valid_to=cap_to)
    return [applied_by_key[k] for k in sorted(applied_by_key)]


@dataclass(frozen=True)
class DecisionDateMidSmallCohort:
    """Verified decision-date `mid_small_ex_sp500` cohort, auxiliary inputs, and ticker bridge."""

    panel: ResearchPanel
    unadjusted_close: npt.NDArray[np.float64]
    releases_202: pd.DataFrame
    all_8k_events: pd.DataFrame
    non8k_events: pd.DataFrame
    security_cik_map: dict[str, str]
    company_facts_paths: dict[str, Path]
    active_ticker_by_security_id: dict[str, str]
    security_id_by_active_ticker: dict[str, str]
    authority_report: dict[str, Any]


def _resolve_roster_parquet(
    paths: EvidencePaths,
    *,
    as_of_date: date,
    observation_cutoff_utc: datetime | None = None,
    wider_rel: Path = WIDER_UNIVERSE_DIRECTORY,
    ext_rel: Path = sealed_holdout.SEALED_EXTENSION_DIR,
    live_auth_rel: Path = LIVE_COHORT_AUTHORITIES_REL,
) -> tuple[Path, str, pd.DataFrame]:
    """Select the dated base, sealed extension or verified live roster available at the observation cutoff."""
    wider_dir = paths.directory(wider_rel)
    base_roster_pq = wider_dir / "roster_spans.parquet"
    if not base_roster_pq.is_file():
        raise DataReadinessError(
            f"missing SEC wider roster authority for {as_of_date.isoformat()}: {base_roster_pq} does not exist"
        )

    chosen_pq = base_roster_pq
    chosen_label = (wider_rel / "roster_spans.parquet").as_posix()
    if as_of_date > DEFAULT_DEVELOPMENT_END:
        try:
            ext_dir = paths.directory(ext_rel)
            ext_pq = ext_dir / "extended_roster_spans.parquet"
            if ext_pq.is_file():
                chosen_pq = ext_pq
                chosen_label = (ext_rel / "extended_roster_spans.parquet").as_posix()
        except Exception:
            pass

    if as_of_date > sealed_holdout.SEALED_HOLDOUT_END:
        live_dir = paths.write(live_auth_rel)
        current = live_dir / "_manifest.json"
        manifests = [current] if current.is_file() else []
        manifests.extend((live_dir / "roster_history").glob("*.json"))
        best: tuple[date, datetime] | None = None
        for manifest in manifests:
            record = read_json_object(manifest, "live roster manifest")
            if record.get("status") != "complete" or not record.get("name_change_page_sha256"):
                continue  # Legacy pages were never verified through their terminal token.
            observed = parse_utc_timestamp(record.get("observed_at_utc"))
            if observed is None:
                raise DataReadinessError(f"missing roster observation timestamp in {manifest}")
            if observation_cutoff_utc is not None and observed > observation_cutoff_utc:
                continue
            covered = date.fromisoformat(record["covered_through"])
            rank = (min(covered, as_of_date), observed)
            if best is None or rank > best:
                best = rank
                name = record["live_roster_parquet"]
                chosen_pq = paths.read_child(live_auth_rel, name)
                if file_sha256(chosen_pq) != record["live_roster_sha256"]:
                    raise DataReadinessError(f"roster digest mismatch in {manifest}")
                chosen_label = (live_auth_rel / name).as_posix()

    df = cast(Any, pq).read_table(chosen_pq, use_threads=False).to_pandas()
    if df.empty:
        raise DataReadinessError(f"roster authority {chosen_label} is empty for {as_of_date.isoformat()}")
    df["cik"] = df["cik"].astype(str).str.zfill(10)
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    df["valid_from"] = pd.to_datetime(df["valid_from"]).dt.date
    df["valid_to"] = pd.to_datetime(df["valid_to"]).dt.date
    return chosen_pq, chosen_label, df


def _inspect_latest_post_panel_sp500_membership(
    paths: EvidencePaths,
    *,
    source_cutoff_utc: datetime,
) -> tuple[date | None, str, Path | None, datetime | None]:
    """Inspect canonical & observed S&P 500 membership authorities strictly observed `<= source_cutoff_utc`."""
    best_date: date | None = None
    best_label = "none"
    best_dir: Path | None = None
    later_post_cutoff_obs: datetime | None = None

    for rel_parent, date_key in (
        (CANONICAL_INDEX_MEMBERSHIP_REL, "cutoff_date"),
        (OBSERVED_INDEX_MEMBERSHIP_REL, "effective_horizon_date"),
        (LIVE_COHORT_AUTHORITIES_REL / "sp500_observed", "effective_horizon_date"),
    ):
        try:
            abs_parent = paths.directory(rel_parent)
        except Exception:
            continue
        if not abs_parent.is_dir():
            continue
        for child in sorted(abs_parent.iterdir()):
            if not child.is_dir():
                continue
            man_path = child / "_manifest.json"
            mem_pq = child / "memberships.parquet"
            if not (man_pq_ok := (man_path.is_file() and mem_pq.is_file())):
                _ = man_pq_ok
                continue
            try:
                man = json.loads(man_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(man, dict) or man.get("status") != "complete":
                continue
            obs_raw = man.get("observed_at_utc")
            if obs_raw is not None:
                obs_dt = parse_utc_timestamp(obs_raw)
                if obs_dt is None:
                    continue
                if obs_dt > source_cutoff_utc:
                    if later_post_cutoff_obs is None or obs_dt < later_post_cutoff_obs:
                        later_post_cutoff_obs = obs_dt
                    continue
            cov_str = man.get(date_key) or man.get("cutoff_date")
            if not isinstance(cov_str, str) or len(cov_str) != 10:
                continue
            cov_day = date.fromisoformat(cov_str)
            if best_date is None or cov_day >= best_date:
                best_date = cov_day
                best_label = (rel_parent / child.name).as_posix()
                best_dir = child
    return best_date, best_label, best_dir, later_post_cutoff_obs


def _effective_observation_cutoff_utc(
    as_of_date: date,
    source_cutoff_utc: datetime,
    *,
    live_prospective: bool,
    observation_cutoff_utc: datetime | None = None,
) -> datetime:
    """Resolve the causal observation deadline (`source_cutoff_utc` for replay; `< next_tradable_open_utc` for live)."""
    if not live_prospective:
        return source_cutoff_utc
    pre_entry_limit = resolve_xnys_session_clock(as_of_date).next_tradable_open_utc - timedelta(microseconds=1)
    if observation_cutoff_utc is not None:
        return min(observation_cutoff_utc.astimezone(UTC), pre_entry_limit)
    return max(source_cutoff_utc, pre_entry_limit)


def verify_mid_small_cohort_authorities(
    paths: EvidencePaths,
    *,
    as_of_date: date,
    source_cutoff_utc: datetime,
    observation_cutoff_utc: datetime | None = None,
    live_prospective: bool = False,
    panel_rel: Path = PANEL_DIRECTORY,
    wider_rel: Path = WIDER_UNIVERSE_DIRECTORY,
    ext_rel: Path = sealed_holdout.SEALED_EXTENSION_DIR,
    live_auth_rel: Path = LIVE_COHORT_AUTHORITIES_REL,
    unseal_final_test_period: bool = False,
) -> tuple[pd.DataFrame, Path | None, dict[str, Any]]:
    """Verify that both S&P 500 membership and SEC roster spans causally cover `as_of_date`."""
    wider_dir = paths.directory(wider_rel)
    selected_path = wider_dir / "selected_ciks.json"
    sectors_path = wider_dir / "cik_sectors.json"
    if not selected_path.is_file():
        raise DataReadinessError(f"missing wider selected_ciks.json authority: {selected_path}")
    if not sectors_path.is_file():
        raise DataReadinessError(f"missing wider cik_sectors.json sector authority: {sectors_path}")

    obs_cutoff_utc = _effective_observation_cutoff_utc(
        as_of_date,
        source_cutoff_utc,
        live_prospective=live_prospective,
        observation_cutoff_utc=observation_cutoff_utc,
    )
    _, roster_label, roster_df = _resolve_roster_parquet(
        paths,
        as_of_date=as_of_date,
        observation_cutoff_utc=obs_cutoff_utc,
        wider_rel=wider_rel,
        ext_rel=ext_rel,
        live_auth_rel=live_auth_rel,
    )
    roster_max_to: date = max(roster_df["valid_to"])

    panel_dir = paths.directory(panel_rel)
    panel_probe_end = min(as_of_date, sealed_holdout.SEALED_HOLDOUT_END)
    allow_panel_read = unseal_final_test_period or (as_of_date > sealed_holdout.SEALED_HOLDOUT_END)
    mem_panel = _read_panel_membership(
        panel_dir, panel_probe_end, unseal_final_test_period=allow_panel_read,
    )
    panel_max_day = pd.Timestamp(mem_panel["session"].max()).date()

    sp500_authority_label = (panel_rel / "final/panel/feature_profile=technical_market").as_posix()
    sp500_covered_through = panel_max_day
    post_panel_mem_dir: Path | None = None

    if as_of_date <= panel_max_day:
        on_day = mem_panel.loc[
            (mem_panel["session"] == np.datetime64(as_of_date, "D"))
            & (mem_panel["membership_available_at_utc"] <= mem_panel["decision_time_utc"]).fillna(False)
        ]
        if on_day.empty:
            raise DataReadinessError(
                f"missing S&P 500 point-in-time membership authority for {as_of_date.isoformat()}: "
                f"{sp500_authority_label} has zero causal membership rows on {as_of_date.isoformat()}"
            )
    else:
        ext_cov_day, ext_label, ext_mem_dir, post_cutoff_obs = _inspect_latest_post_panel_sp500_membership(
            paths, source_cutoff_utc=obs_cutoff_utc,
        )
        if ext_cov_day is not None and ext_cov_day > sp500_covered_through:
            sp500_covered_through = ext_cov_day
            sp500_authority_label = ext_label
            post_panel_mem_dir = ext_mem_dir

        if sp500_covered_through < as_of_date:
            post_note = (
                f" (a snapshot observed at {post_cutoff_obs.isoformat()} after cutoff {obs_cutoff_utc.isoformat()} "
                "was rightly excluded to prevent lookahead)"
                if post_cutoff_obs is not None
                else ""
            )
            roster_gap_note = (
                f"; SEC roster authority {roster_label} also ends at {roster_max_to.isoformat()}"
                if roster_max_to < as_of_date
                else ""
            )
            raise DataReadinessError(
                f"missing S&P 500 point-in-time membership authority for decision date {as_of_date.isoformat()}: "
                f"latest causal authority {sp500_authority_label} ends at {sp500_covered_through.isoformat()} "
                f"(< {as_of_date.isoformat()}){post_note}{roster_gap_note}"
            )

    if roster_max_to < as_of_date:
        raise DataReadinessError(
            f"missing SEC roster span coverage for decision date {as_of_date.isoformat()}: "
            f"{roster_label} ends at {roster_max_to.isoformat()} (< {as_of_date.isoformat()})"
        )

    return roster_df, post_panel_mem_dir, {
        "as_of_date": as_of_date.isoformat(),
        "source_cutoff_utc": source_cutoff_utc.isoformat(),
        "observation_cutoff_utc": obs_cutoff_utc.isoformat(),
        "roster_authority": roster_label,
        "roster_covered_through": roster_max_to.isoformat(),
        "sp500_membership_authority": sp500_authority_label,
        "sp500_covered_through": sp500_covered_through.isoformat(),
    }


def _active_ticker_maps_on_date(
    roster_df: pd.DataFrame,
    security_ids: tuple[str, ...],
    as_of_date: date,
) -> tuple[dict[str, str], dict[str, str]]:
    """Map `cik:0000123456 <-> active ticker on as_of_date` from quarantined `roster_df`."""
    ciks_wanted = {sid.removeprefix("cik:") for sid in security_ids if sid.startswith("cik:")}
    active = roster_df.loc[
        roster_df["cik"].isin(ciks_wanted)
        & (roster_df["valid_from"] <= as_of_date)
        & (roster_df["valid_to"] >= as_of_date)
    ].sort_values(["source_priority", "valid_to"], kind="stable")
    sid_to_tk: dict[str, str] = {}
    tk_to_sid: dict[str, str] = {}
    for rec in active.to_dict(orient="records"):
        sid = f"cik:{str(rec['cik']).zfill(10)}"
        tk = str(rec["ticker"]).upper().strip()
        if sid not in sid_to_tk and tk:
            sid_to_tk[sid] = tk
            tk_to_sid[tk] = sid
    return sid_to_tk, tk_to_sid


def load_decision_date_mid_small_cohort(
    paths: EvidencePaths,
    *,
    as_of_date: date,
    source_cutoff_utc: datetime,
    observation_cutoff_utc: datetime | None = None,
    panel_rel: Path = PANEL_DIRECTORY,
    sp500_backfill_rel: Path = BACKFILL_DIRECTORY,
    wider_rel: Path = WIDER_UNIVERSE_DIRECTORY,
    ext_rel: Path = sealed_holdout.SEALED_EXTENSION_DIR,
    live_auth_rel: Path = LIVE_COHORT_AUTHORITIES_REL,
    live_prospective: bool = False,
    unseal_final_test_period: bool = False,
    exclusions_path: Path | None = None,
    settings: Settings | None = None,
) -> DecisionDateMidSmallCohort:
    """Build or load the verified `mid_small_ex_sp500` cohort and SEC inputs through `as_of_date`."""
    if not live_prospective:
        check_development_end(as_of_date, unseal_final_test_period=unseal_final_test_period)
    elif as_of_date <= sealed_holdout.SEALED_HOLDOUT_END and not unseal_final_test_period:
        raise SealedPeriodError(
            f"live_prospective cohort refuses sealed date {as_of_date.isoformat()} <= "
            f"{sealed_holdout.SEALED_HOLDOUT_END.isoformat()}"
        )

    roster_df, post_panel_mem_dir, auth_report = verify_mid_small_cohort_authorities(
        paths,
        as_of_date=as_of_date,
        source_cutoff_utc=source_cutoff_utc,
        observation_cutoff_utc=observation_cutoff_utc,
        live_prospective=live_prospective,
        panel_rel=panel_rel,
        wider_rel=wider_rel,
        ext_rel=ext_rel,
        live_auth_rel=live_auth_rel,
        unseal_final_test_period=unseal_final_test_period,
    )
    wider_dir = paths.directory(wider_rel)
    cutoff_ts = pd.Timestamp(source_cutoff_utc).tz_convert("UTC")
    obs_cutoff_ts = pd.Timestamp(
        _effective_observation_cutoff_utc(
            as_of_date,
            source_cutoff_utc,
            live_prospective=live_prospective,
            observation_cutoff_utc=observation_cutoff_utc,
        )
    ).tz_convert("UTC")

    if as_of_date <= DEFAULT_DEVELOPMENT_END:
        wdata = wider_universe.load_wider_universe_data(
            paths,
            development_end=as_of_date,
            subset="mid_small_ex_sp500",
            panel_rel=panel_rel,
            sp500_backfill_rel=sp500_backfill_rel,
            wider_rel=wider_rel,
            unseal_final_test_period=unseal_final_test_period,
        )
        all_8k = wdata.all_8k_events
        if len(all_8k):
            all_8k = all_8k.loc[pd.to_datetime(all_8k["available_at_utc"], utc=True) <= cutoff_ts].copy()
        rel_202 = wdata.releases_202
        if len(rel_202):
            rel_202 = rel_202.loc[pd.to_datetime(rel_202["available_at_utc"], utc=True) <= cutoff_ts].copy()

        non8k_pq = wider_dir / beta_neutral.NON8K_CATALYST_PARQUET
        if non8k_pq.is_file():
            non8k = cast(Any, pq).read_table(non8k_pq, use_threads=False).to_pandas()
            if len(non8k):
                non8k["available_at_utc"] = pd.to_datetime(non8k["available_at_utc"], utc=True)
                non8k = non8k.loc[non8k["available_at_utc"] <= cutoff_ts].copy()
        else:
            non8k = pd.DataFrame(
                columns=["security_id", "sec_cik", "accession_number", "sec_form", "catalyst_family", "available_at_utc"]
            )
        sid_to_tk, tk_to_sid = _active_ticker_maps_on_date(roster_df, wdata.panel.security_ids, as_of_date)
        return DecisionDateMidSmallCohort(
            panel=wdata.panel,
            unadjusted_close=wdata.unadjusted_close,
            releases_202=rel_202,
            all_8k_events=all_8k,
            non8k_events=non8k,
            security_cik_map=wdata.security_cik_map,
            company_facts_paths=wdata.company_facts_paths,
            active_ticker_by_security_id=sid_to_tk,
            security_id_by_active_ticker=tk_to_sid,
            authority_report=auth_report,
        )

    if as_of_date <= sealed_holdout.SEALED_HOLDOUT_END:
        ext_dir = paths.directory(ext_rel)
        ext_files = {
            "ext_roster_parquet": ext_dir / "extended_roster_spans.parquet",
            "bars_adj_parquet": ext_dir / "bars_adj_20240528_20260708.parquet",
            "bars_raw_parquet": ext_dir / "bars_raw_20240528_20260708.parquet",
            "holdout_8k_parquet": ext_dir / "mid_small_8k_20240529_20260708.parquet",
            "holdout_non8k_parquet": ext_dir / "mid_small_non8k_20240529_20260708.parquet",
        }
        wdata_u, non8k_u = sealed_holdout.load_unsealed_mid_small_through_date(
            paths,
            ext_files,
            as_of_date=as_of_date,
            source_cutoff_utc=cutoff_ts,
            panel_rel=panel_rel,
            sp500_backfill_rel=sp500_backfill_rel,
            wider_rel=wider_rel,
        )
        sid_to_tk, tk_to_sid = _active_ticker_maps_on_date(roster_df, wdata_u.panel.security_ids, as_of_date)
        return DecisionDateMidSmallCohort(
            panel=wdata_u.panel,
            unadjusted_close=wdata_u.unadjusted_close,
            releases_202=wdata_u.releases_202,
            all_8k_events=wdata_u.all_8k_events,
            non8k_events=non8k_u,
            security_cik_map=wdata_u.security_cik_map,
            company_facts_paths=wdata_u.company_facts_paths,
            active_ticker_by_security_id=sid_to_tk,
            security_id_by_active_ticker=tk_to_sid,
            authority_report=auth_report,
        )

    # Live post-2026-07-08 path: trailing `450` calendar days (`>= 253` trading sessions) serve solely as
    # causal warm-up history (`AGENTS.md` Â§3.10) for scoring the single post-holdout decision row `as_of_date`.
    exclusions_cfg, _ = _load_exclusions(paths.project_root, exclusions_path)
    active_exclusions = exclusions_cfg.active_for_date(as_of_date) if exclusions_cfg is not None else {}
    cfg = settings or get_settings()
    alpaca = AlpacaSource(cfg)
    selected_ciks = tuple(
        sorted(json.loads((wider_dir / "selected_ciks.json").read_text(encoding="utf-8"))["selected_ciks"])
    )
    cik_sectors: dict[str, str] = json.loads((wider_dir / "cik_sectors.json").read_text(encoding="utf-8"))
    start_day = as_of_date - timedelta(days=450)

    sub_rost = roster_df.loc[
        roster_df["cik"].isin(selected_ciks) & (roster_df["valid_to"] >= start_day)
    ].copy()
    stock_syms = sorted(set(sub_rost["ticker"].astype(str)) - {"SPY", "QQQ"})
    rt_base = heavy_job_runtime_dir()
    bar_cache_dir = (rt_base if rt_base.is_absolute() else paths.project_root / rt_base) / f"live_bars_{as_of_date.isoformat()}"
    bar_cache_dir.mkdir(parents=True, exist_ok=True)
    bench_pq = bar_cache_dir / "bench.parquet"
    if bench_pq.is_file():
        bench_df = cast(Any, pq).read_table(bench_pq, use_threads=False).to_pandas()
    else:
        bench_df = _fetch_alpaca_daily_batch(
            alpaca,
            ["SPY", "QQQ"],
            start_day,
            as_of_date,
            adjustment="all",
            asof_day=as_of_date,
            unseal_final_test_period=True,
        )
        if len(bench_df):
            cast(Any, pq).write_table(pa.Table.from_pandas(bench_df, preserve_index=False), bench_pq)

    spy_df = bench_df.loc[bench_df["ticker"] == "SPY"].sort_values("session_date").drop_duplicates("session_date", keep="last")
    qqq_df = bench_df.loc[bench_df["ticker"] == "QQQ"].sort_values("session_date").drop_duplicates("session_date", keep="last")
    sessions = pd.to_datetime(spy_df["session_date"]).to_numpy().astype("datetime64[D]")
    qqq_al = pd.DataFrame({"session_date": spy_df["session_date"].tolist()}).merge(
        qqq_df[["session_date", "open", "close"]], on="session_date", how="left",
    )

    n_sess, n_sec = len(sessions), len(selected_ciks)
    col_of_cik = {c: idx for idx, c in enumerate(selected_ciks)}
    in_span = np.zeros((n_sess, n_sec), dtype=bool)
    tk_ivs: dict[str, list[tuple[int, int, int]]] = {}
    for rec in sub_rost.to_dict(orient="records"):
        c_i = col_of_cik[str(rec["cik"])]
        r0 = int(np.searchsorted(sessions, np.datetime64(rec["valid_from"], "D"), side="left"))
        r1 = int(np.searchsorted(sessions, np.datetime64(rec["valid_to"], "D"), side="right"))
        if r0 < r1:
            in_span[r0:r1, c_i] = True
            tk_ivs.setdefault(str(rec["ticker"]), []).append((r0, r1, c_i))

    exclusions_applied: list[dict[str, Any]] = []
    if active_exclusions:
        for (ex_cik, _ex_ticker), ex_entry in sorted(active_exclusions.items()):
            if ex_cik not in col_of_cik:
                continue
            c_i = col_of_cik[ex_cik]
            r_ex = int(np.searchsorted(sessions, np.datetime64(ex_entry.excluded_from_date, "D"), side="left"))
            if r_ex < n_sess:
                in_span[r_ex:, c_i] = False
            exclusions_applied.append(
                _format_exclusion_audit_record(
                    ex_entry,
                    terminal_valid_to=ex_entry.excluded_from_date - timedelta(days=1),
                )
            )
    auth_report = {
        **auth_report,
        "exclusions_config_sha256": exclusions_cfg.config_sha256() if exclusions_cfg is not None else None,
        "exclusions_applied": exclusions_applied,
    }

    matrices: dict[str, npt.NDArray[np.float32]] = {
        f: np.full((n_sess, n_sec), np.nan, dtype=np.float32) for f in PRICE_FIELDS
    }
    unadj = np.full((n_sess, n_sec), np.nan, dtype=np.float64)

    for off_sym in range(0, len(stock_syms), 180):
        chunk_syms = stock_syms[off_sym : off_sym + 180]
        chunk_key = json_sha256(chunk_syms)
        chunk_adj_pq = bar_cache_dir / f"adj_{chunk_key}.parquet"
        if chunk_adj_pq.is_file():
            chunk_adj = cast(Any, pq).read_table(chunk_adj_pq, use_threads=False).to_pandas()
        else:
            chunk_adj = _fetch_alpaca_daily_batch(
                alpaca,
                chunk_syms,
                start_day,
                as_of_date,
                adjustment="all",
                asof_day=as_of_date,
                unseal_final_test_period=True,
            )
            cast(Any, pq).write_table(pa.Table.from_pandas(chunk_adj, preserve_index=False), chunk_adj_pq)
        if len(chunk_adj):
            chunk_adj["session"] = pd.to_datetime(chunk_adj["session_date"]).to_numpy().astype("datetime64[D]")
            for tk_a, grp_a in chunk_adj.groupby("ticker", sort=False):
                ivs = tk_ivs.get(str(tk_a))
                if not ivs:
                    continue
                b_s = grp_a["session"].to_numpy().astype("datetime64[D]")
                rc = np.searchsorted(sessions, b_s)
                ok = (rc < n_sess) & (sessions[np.minimum(rc, n_sess - 1)] == b_s)
                if not bool(ok.any()):
                    continue
                rr_a = rc[ok]
                idx_a = np.flatnonzero(ok)
                for r0, r1, col_i in ivs:
                    wm = (rr_a >= r0) & (rr_a < r1)
                    if bool(wm.any()):
                        for f_k in PRICE_FIELDS:
                            matrices[f_k][rr_a[wm], col_i] = grp_a[f_k].to_numpy(dtype=np.float32)[idx_a[wm]]
        del chunk_adj

        chunk_raw_pq = bar_cache_dir / f"raw_{chunk_key}.parquet"
        if chunk_raw_pq.is_file():
            chunk_raw = cast(Any, pq).read_table(chunk_raw_pq, use_threads=False).to_pandas()
        else:
            chunk_raw = _fetch_alpaca_daily_batch(
                alpaca,
                chunk_syms,
                start_day,
                as_of_date,
                adjustment="raw",
                asof_day=as_of_date,
                unseal_final_test_period=True,
            )
            raw_keep = chunk_raw[["ticker", "session_date", "close"]] if len(chunk_raw) else chunk_raw
            cast(Any, pq).write_table(pa.Table.from_pandas(raw_keep, preserve_index=False), chunk_raw_pq)
        if len(chunk_raw):
            chunk_raw["session"] = pd.to_datetime(chunk_raw["session_date"]).to_numpy().astype("datetime64[D]")
            for tk_r, grp_r in chunk_raw.groupby("ticker", sort=False):
                ivs = tk_ivs.get(str(tk_r))
                if not ivs:
                    continue
                b_s = grp_r["session"].to_numpy().astype("datetime64[D]")
                rc = np.searchsorted(sessions, b_s)
                ok = (rc < n_sess) & (sessions[np.minimum(rc, n_sess - 1)] == b_s)
                if not bool(ok.any()):
                    continue
                rr_r = rc[ok]
                cl_r = grp_r["close"].to_numpy(dtype=np.float64)[ok]
                for r0, r1, col_i in ivs:
                    wm = (rr_r >= r0) & (rr_r < r1)
                    if bool(wm.any()):
                        unadj[rr_r[wm], col_i] = cl_r[wm]
        del chunk_raw
        gc.collect()
        release_unused_process_memory()

    # Point-in-time S&P 500 constituent exclusion from verified post-panel membership authority
    sp500_mask = np.zeros((n_sess, n_sec), dtype=bool)
    if post_panel_mem_dir is not None and (post_panel_mem_dir / "memberships.parquet").is_file():
        m_tbl = cast(Any, pq).read_table(post_panel_mem_dir / "memberships.parquet", use_threads=False).to_pandas()
        sp_sec_ids = tuple(sorted(m_tbl["security_id"].astype(str).unique()))
        sp_cik_map, _ = resolve_all_sp500_ciks(
            sp_sec_ids,
            identity_relations_path=paths.read(SEC_IDENTITY_RELATIONS),
            filings_path=paths.read(FILINGS_DIRECTORY / FILINGS_FILE),
            development_end=sealed_holdout.SEALED_HOLDOUT_END,
            unseal_final_test_period=True,
        )
        anchor_csv = post_panel_mem_dir / "current_anchor.csv"
        anchor_cik_by_tk: dict[str, str] = {}
        if anchor_csv.is_file():
            try:
                anc_df = pd.read_csv(anchor_csv, dtype=str)
                for _, ar in anc_df.iterrows():
                    tk_anc = str(ar.get("ticker") or "").upper().strip()
                    cik_anc = str(ar.get("cik") or "").strip().zfill(10)
                    if tk_anc and cik_anc.isdigit():
                        anchor_cik_by_tk[tk_anc] = cik_anc
            except Exception:
                pass
        eff_from = pd.to_datetime(m_tbl["effective_from_utc"], utc=True)
        eff_to = pd.to_datetime(m_tbl["effective_to_utc"], utc=True)
        avail = pd.to_datetime(m_tbl["available_at_utc"], utc=True)
        for idx_m, row_m in m_tbl.iterrows():
            sid_m = str(row_m["security_id"])
            tk_m = str(row_m.get("ticker") or "").upper().strip()
            cik_m = sp_cik_map.get(sid_m) or anchor_cik_by_tk.get(tk_m)
            if cik_m is None or cik_m not in col_of_cik:
                continue
            if pd.notna(avail.loc[idx_m]) and avail.loc[idx_m] > obs_cutoff_ts:
                continue
            d0 = eff_from.loc[idx_m].tz_convert("America/New_York").date()
            d1 = eff_to.loc[idx_m].tz_convert("America/New_York").date() if pd.notna(eff_to.loc[idx_m]) else as_of_date
            r0 = int(np.searchsorted(sessions, np.datetime64(d0, "D"), side="left"))
            r1 = int(np.searchsorted(sessions, np.datetime64(d1, "D"), side="right"))
            if r0 < r1:
                sp500_mask[r0:r1, col_of_cik[cik_m]] = True

    elig_top1200 = compute_pit_liquidity_eligibility(
        matrices["close"],
        matrices["volume"],
        unadj,
        in_span,
        sessions,
        decision_start=pd.Timestamp(sessions[0]).date() if n_sess else as_of_date,
        top_n=TOP_LIQUID_COUNT,
    )
    eligible = elig_top1200 & (~sp500_mask)
    keep_cols = np.flatnonzero(eligible.any(axis=0))
    if keep_cols.size == 0:
        # Keep non-S&P active in-span columns with `eligible = all False` so caller can report exact warmup/history gap
        keep_cols = np.flatnonzero((in_span & (~sp500_mask)).any(axis=0))
    kept_ciks = tuple(selected_ciks[int(i)] for i in keep_cols)
    sec_ids_live = tuple(f"cik:{c}" for c in kept_ciks)
    for f_k in PRICE_FIELDS:
        matrices[f_k] = np.ascontiguousarray(matrices[f_k][:, keep_cols])
    unadj = np.ascontiguousarray(unadj[:, keep_cols])
    eligible = np.ascontiguousarray(eligible[:, keep_cols])

    sec_per_col = [str(cik_sectors.get(c, "Industrials")) for c in kept_ciks]
    sec_names_live = tuple(sorted(set(sec_per_col))) if sec_per_col else ("Industrials",)
    sec_codes_live = (
        pd.Index(sec_names_live).get_indexer(sec_per_col).astype(np.int16)
        if sec_per_col
        else np.zeros(0, dtype=np.int16)
    )
    sector_mat_live = np.broadcast_to(sec_codes_live[None, :], (n_sess, len(kept_ciks))).copy()

    live_panel = ResearchPanel(
        sessions=sessions,
        security_ids=sec_ids_live,
        open=matrices["open"],
        high=matrices["high"],
        low=matrices["low"],
        close=matrices["close"],
        volume=matrices["volume"],
        eligible=eligible,
        sector=sector_mat_live,
        sector_names=sec_names_live,
        spy_open=spy_df["open"].to_numpy(dtype=np.float32),
        spy_close=spy_df["close"].to_numpy(dtype=np.float32),
        qqq_open=qqq_al["open"].to_numpy(dtype=np.float32),
        qqq_close=qqq_al["close"].to_numpy(dtype=np.float32),
        development_end=as_of_date,
        load_report={
            "mode": "live_prospective_mid_small_ex_sp500",
            "as_of_date": as_of_date.isoformat(),
            "authority_report": auth_report,
        },
    )

    sp500_bf_dir = paths.directory(sp500_backfill_rel)
    extra_f: Path | None = None
    try:
        cand_extra = paths.directory(EXTRA_FACTS_DIR)
        if cand_extra.is_dir():
            extra_f = cand_extra
    except Exception:
        pass
    facts_paths_live = existing_company_facts_paths(
        set(kept_ciks),
        primary_sources=paths.directory(COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES),
        extra_sources=extra_f,
        backfill_sources=sp500_bf_dir / "company_facts",
    )
    w_facts_dir = wider_dir / "company_facts"
    live_facts_dir: Path | None = None
    try:
        cand_live_dir = paths.directory(live_auth_rel) / "company_facts"
        if cand_live_dir.is_dir():
            live_facts_dir = cand_live_dir
    except Exception:
        pass
    for c_id in kept_ciks:
        pw = w_facts_dir / c_id / COMPANY_FACTS_FILE
        if pw.is_file():
            cur_p = facts_paths_live.get(c_id)
            if cur_p is None or pw.stat().st_mtime >= cur_p.stat().st_mtime:
                facts_paths_live[c_id] = pw
        if live_facts_dir is not None:
            pl = live_facts_dir / c_id / COMPANY_FACTS_FILE
            if pl.is_file():
                facts_paths_live[c_id] = pl

    sid_to_tk, tk_to_sid = _active_ticker_maps_on_date(roster_df, sec_ids_live, as_of_date)
    empty_8k = pd.DataFrame(columns=["security_id", "accession_number", "item_codes", "accepted_at_utc", "available_at_utc"])
    empty_202 = pd.DataFrame(columns=["security_id", "accession_number", "accepted_at_utc", "available_at_utc"])
    empty_n8 = pd.DataFrame(columns=["security_id", "sec_cik", "accession_number", "sec_form", "catalyst_family", "available_at_utc"])
    return DecisionDateMidSmallCohort(
        panel=live_panel,
        unadjusted_close=unadj,
        releases_202=empty_202,
        all_8k_events=empty_8k,
        non8k_events=empty_n8,
        security_cik_map={f"cik:{c}": c for c in kept_ciks if c in facts_paths_live},
        company_facts_paths=facts_paths_live,
        active_ticker_by_security_id=sid_to_tk,
        security_id_by_active_ticker=tk_to_sid,
        authority_report={**auth_report, "utc_checked": datetime.now(UTC).isoformat()},
    )


def _fetch_name_change_transitions(
    settings: Settings,
    start_day: date,
    end_day: date,
) -> tuple[list[tuple[date, str, str]], list[dict[str, Any]]]:
    """Return the dated transitions and their source pages only after an explicit terminal response."""
    if not settings.has_alpaca:
        raise DataReadinessError("Alpaca credentials are required to verify roster changes")
    source = AlpacaSource(settings)
    params: dict[str, Any] = {"types": "name_change", "start": start_day.isoformat(),
                              "end": end_day.isoformat(), "limit": 1000}
    tokens: set[str] = set()
    transitions: set[tuple[date, str, str]] = set()
    pages: list[dict[str, Any]] = []
    while True:
        page = len(pages) + 1
        try:
            payload = source.client.get_json(source.corporate_actions_url, params=params, headers=source.headers)
            actions = payload["corporate_actions"]
            token = payload["next_page_token"]
            if not isinstance(actions, dict) or set(actions).difference({"name_changes"}):
                raise ValueError("invalid corporate_actions object")
            rows = actions.get("name_changes", [])
            if not isinstance(rows, list):
                raise ValueError("invalid name_changes array")
            for row in rows:
                day = date.fromisoformat(row.get("process_date") or row["ex_date"])
                old, new = row["old_symbol"], row["new_symbol"]
                if not (isinstance(old, str) and old.strip() and isinstance(new, str) and new.strip()):
                    raise ValueError("missing old or new symbol")
                if not start_day <= day <= end_day:
                    raise ValueError(f"transition outside requested dates: {day}")
                transitions.add((day, old.strip().upper().replace(".", "-"), new.strip().upper().replace(".", "-")))
            pages.append(payload)
            if token is None:
                return sorted(transitions), pages
            if not isinstance(token, str) or not token.strip() or token in tokens:
                raise ValueError("invalid or repeated continuation token")
            tokens.add(token)
            params["page_token"] = token
        except Exception as exc:
            raise DataReadinessError(f"incomplete Alpaca name-change page {page} for {start_day}..{end_day}: {exc}") from exc


SEC_DELISTING_FORMS: Final = frozenset({
    "25",
    "25-NSE",
    "25/A",
    "25-NSE/A",
    "15",
    "15/A",
    "15-12G",
    "15-12G/A",
    "15-12B",
    "15-12B/A",
    "15-15D",
    "15-15D/A",
    "8-K",
    "8-K/A",
    "6-K",
    "6-K/A",
})


def _extract_sec_delisting_evidence(
    submissions: dict[str, Any], *, cik: str, ticker: str, through_day: date,
    review: dict[str, Any] | None = None, filing_bytes: bytes | None = None,
) -> dict[str, Any] | None:
    """Verify a reviewed first unlisted date against an explicit security-level statement in a pinned EDGAR filing.

    The review excerpt must be a complete statement naming the share class and ticker, an affirmative removal or
    cessation of trading, and the date governing that action. A filing signature, unrelated date or quoted fragment is insufficient.
    """
    if review is None or filing_bytes is None or (review.get("cik"), review.get("ticker")) != (cik, ticker):
        return None
    if str(submissions.get("cik", "")).zfill(10) != cik or sha256(filing_bytes).hexdigest() != review.get("filing_sha256"):
        return None
    accession, share_class, excerpt = (review.get(key) for key in ("accession_number", "share_class", "filing_excerpt"))
    if not isinstance(accession, str) or re.fullmatch(r"[0-9]{10}-[0-9]{2}-[0-9]{6}", accession) is None:
        return None
    if not isinstance(share_class, str) or not share_class.strip() or not isinstance(excerpt, str) or not excerpt.strip():
        return None
    try:
        effective = date.fromisoformat(str(review.get("effective_date")))
    except ValueError:
        return None
    if not date.min < effective <= through_day:
        return None
    filings = submissions.get("filings")
    recent = filings.get("recent") if isinstance(filings, dict) else None
    if not isinstance(recent, dict):
        return None
    try:
        columns = validated_submission_columns(
            recent, {"accessionNumber", "form", "filingDate", "primaryDocument"}, expected_count=None, source_name=f"CIK{cik}",
        )
        matches = [index for index, value in enumerate(columns["accessionNumber"]) if value == accession]
        if len(matches) != 1:
            return None
        index = matches[0]
        filing_date = date.fromisoformat(str(columns["filingDate"][index]))
    except (RuntimeError, ValueError):
        return None
    form, document = columns["form"][index], columns["primaryDocument"][index]
    if (
        not isinstance(form, str) or form not in SEC_DELISTING_FORMS or filing_date > through_day
        or not isinstance(document, str) or re.fullmatch(r"(?:[A-Za-z0-9_-]+/)?[A-Za-z0-9_-]+\.[A-Za-z0-9]+", document) is None
    ):
        return None
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{document}"
    if review.get("filing_url") != url:
        return None

    quote = " ".join(excerpt.split()).casefold()
    title = re.escape(" ".join(share_class.split()).casefold())
    symbol = re.escape(ticker.casefold())
    date_texts = (effective.isoformat(), f"{effective:%B} {effective.day}, {effective.year}")
    date_pattern = "|".join(re.escape(value.casefold()) for value in date_texts)
    action = (
        r"was delisted|was removed from (?:exchange )?listing|ceased trading"
        r"|was permanently suspended from trading|was terminated from otc trading"
    )
    claim = rf"(?:the )?{title} ?\( ?{symbol} ?\) (?:{action}) (?:effective|as of|on) (?:{date_pattern}) ?\.?"
    if re.fullmatch(claim, quote) is None:
        return None

    from bs4 import BeautifulSoup

    filing = BeautifulSoup(filing_bytes, "html.parser")
    paragraphs = filing.find_all(("p", "div", "body"))
    if not any(" ".join(paragraph.get_text(" ", strip=True).split()).casefold() == quote for paragraph in paragraphs):
        return None
    return {
        "cik": cik,
        "ticker": ticker,
        "share_class": share_class,
        "delisting_filing_date": filing_date.isoformat(),
        "delisting_effective_date": effective.isoformat(),
        "delisting_form": form,
        "accession_number": accession,
        "filing_url": url,
        "filing_sha256": review["filing_sha256"],
        "filing_excerpt": excerpt,
        "terminal_valid_to": (effective - timedelta(days=1)).isoformat(),
        "submissions_sha256": json_sha256(submissions),
    }


def _extend_roster_spans(
    base: pd.DataFrame, selected_ciks: set[str], target: date,
    transitions: list[tuple[date, str, str]], sec_owners: dict[str, set[str]],
    delisted_valid_to_by_cik_symbol: dict[tuple[str, str], date] | None = None,
    forward_exclusions: dict[tuple[str, str], ExclusionEntry] | None = None,
) -> tuple[pd.DataFrame, int]:
    """Follow dated transitions from the sealed roster and corroborate each terminal symbol with SEC."""
    last_day = max(base["valid_to"])
    rows: list[dict[str, Any]] = []
    unresolved: list[str] = []
    added = 0
    delisted_caps = delisted_valid_to_by_cik_symbol or {}
    active_exclusions: dict[tuple[str, str], ExclusionEntry] = {
        (entry.cik, entry.ticker): entry
        for entry in (forward_exclusions or {}).values()
        if entry.excluded_from_date <= target
    }
    # Apply same-day actions together. Sorting conflicting A->B and A->C rows
    # must never decide which issuer gets the symbol.
    outgoing: dict[date, dict[str, set[str]]] = {}
    incoming: dict[date, dict[str, set[str]]] = {}
    for day, old, new in transitions:
        if old != new:
            outgoing.setdefault(day, {}).setdefault(old, set()).add(new)
            incoming.setdefault(day, {}).setdefault(new, set()).add(old)
    dates = sorted(outgoing)
    for rec in base.to_dict(orient="records"):
        cik, symbol = str(rec["cik"]), str(rec["ticker"])
        if rec["valid_to"] != last_day or cik not in selected_ciks:
            rows.append(rec)
            continue
        start = rec["valid_from"]
        for day in dates:
            replacements = outgoing[day].get(symbol, set())
            if not replacements and symbol not in incoming[day]:
                continue
            if len(replacements) != 1 or symbol in incoming[day]:
                unresolved.append(f"{cik}/{symbol} conflicting transition on {day}")
                break
            new = next(iter(replacements))
            if len(incoming[day][new]) != 1 or new in outgoing[day]:
                unresolved.append(f"{cik}/{new} ambiguous successor on {day}")
                break
            rows.append({**rec, "ticker": symbol, "valid_from": start, "valid_to": day - timedelta(days=1)})
            start, symbol = day, new
            added += 1
        else:
            excl = active_exclusions.get((cik.zfill(10), symbol.upper().strip()))
            if excl is not None:
                cap_to = min(last_day, excl.excluded_from_date - timedelta(days=1))
                if cap_to >= start:
                    rows.append({**rec, "ticker": symbol, "valid_from": start, "valid_to": cap_to})
            elif sec_owners.get(symbol) == {cik}:
                rows.append({**rec, "ticker": symbol, "valid_from": start, "valid_to": target})
            elif (cik, symbol) in delisted_caps:
                cap_to = min(target, delisted_caps[(cik, symbol)])
                if cap_to < start:
                    unresolved.append(f"{cik}/{symbol} delisting precedes its current span")
                    continue
                rows.append({**rec, "ticker": symbol, "valid_from": start, "valid_to": cap_to})
            else:
                unresolved.append(f"{cik}/{symbol}")
    if unresolved:
        raise DataReadinessError(
            f"cannot extend roster to {target}: {len(unresolved)} unresolved issuer/ticker spans; "
            f"first 10: {', '.join(unresolved[:10])}"
        )
    result = pd.DataFrame(rows)
    if result.empty or result["valid_to"].max() != target or (result["valid_from"] > result["valid_to"]).any():
        raise DataReadinessError(f"roster has no valid coverage through {target}")
    return result, added


def _reviewed_roster_parent(
    paths: EvidencePaths, live_auth_rel: Path, base_file: Path, selected_file: Path,
    target: date, now: datetime,
) -> tuple[Path, Path, dict[str, Any]] | None:
    """Use a source-pinned review only for decisions following its roster checkpoint."""
    pointer = paths.write(live_auth_rel / "roster_review.json")
    if not pointer.is_file():
        return None
    ref = read_json_object(pointer)
    review_rel = Path(ref["review"])
    review_file = paths.read(review_rel)
    if file_sha256(review_file) != ref["sha256"]:
        raise DataReadinessError("reviewed roster decision ledger digest mismatch")
    review = read_json_object(review_file)
    observed = parse_utc_timestamp(review.get("observed_at_utc"))
    if observed is None or review.get("schema") != "reviewed_roster.v1":
        raise DataReadinessError("invalid reviewed roster metadata")
    if observed > now or target <= date.fromisoformat(review["covered_through"]):
        return None
    roster_rel = review_rel.parent / "reviewed_roster.parquet"
    roster_file = paths.read(roster_rel)
    if (file_sha256(base_file) != review["base_roster_sha256"]
            or file_sha256(selected_file) != review["selected_ciks_sha256"]
            or file_sha256(roster_file) != review["roster_sha256"]):
        raise DataReadinessError("reviewed roster or its sealed parent inputs changed")
    return roster_file, roster_rel, review


def _resolve_sp500_observed_parents(paths: EvidencePaths) -> tuple[Path, Path, Path]:
    """Locate the base S&P 500 membership, archive, and event parent directories for observed collection."""
    try:
        base_m = paths.directory(DEFAULT_SP500_BASE_MEMBERSHIP_REL)
        arch_d = paths.directory(DEFAULT_SP500_CLOSED_ARCHIVE_REL)
        ev_d = paths.directory(DEFAULT_SP500_CLOSED_EVENTS_REL)
        if base_m.is_dir() and arch_d.is_dir() and ev_d.is_dir():
            return base_m, arch_d, ev_d
    except Exception:
        pass

    obs_parent = paths.directory(OBSERVED_INDEX_MEMBERSHIP_REL)
    if obs_parent.is_dir():
        for child in sorted(obs_parent.iterdir(), reverse=True):
            req_p = child / "_request.json"
            if child.is_dir() and req_p.is_file():
                try:
                    req = json.loads(req_p.read_text(encoding="utf-8"))
                    b_p = Path(str(req.get("base_membership_directory") or ""))
                    a_p = Path(str(req.get("closed_archive_directory") or ""))
                    e_p = Path(str(req.get("closed_event_directory") or ""))
                    if b_p.is_dir() and a_p.is_dir() and e_p.is_dir():
                        return b_p, a_p, e_p
                except Exception:
                    continue
    raise DataReadinessError(
        "cannot locate S&P 500 base membership / closed archive / closed event parents for observed membership refresh"
    )


def _parse_research_lane_observed_changes(
    root: Path,
    units: list[dict[str, object]],
) -> tuple[tuple[IndexChange, ...], list[dict[str, object]]]:
    """Parse observed S&P releases; non-S&P-500 releases (e.g. Case-Shiller) are verified via 503-ticker anchor check."""
    identities: dict[tuple[datetime, str, str], IndexChange] = {}
    outcomes: list[dict[str, object]] = []
    for unit in units:
        html = observed_source.load_release_html(root, unit)
        disposition = "no_membership_event"
        try:
            parsed = parse_sp500_changes(
                html,
                source_url=str(unit["source_url"]),
                published_date=date.fromisoformat(str(unit["published_date"])),
                source_sha256=str(unit["body_sha256"]),
                allow_verified_no_membership_event=True,
                source_title=str(unit.get("title", "")),
            )
            if parsed:
                disposition = "membership_event"
        except DataReadinessError as exc:
            if "Official announcement contains no structured S&P 500 change rows" not in str(exc):
                raise
            parsed = []
            disposition = "no_membership_event_verified_by_anchor"
        for item in parsed:
            key = (item.effective_at_utc, item.action, item.ticker)
            existing = identities.get(key)
            if existing is not None and oma._change_record(existing) != oma._change_record(item):
                raise DataReadinessError("observed S&P releases conflict")
            identities[key] = item
        outcomes.append({
            "source_url": str(unit["source_url"]),
            "published_date": str(unit["published_date"]),
            "source_sha256": str(unit["body_sha256"]),
            "first_observed_at_utc": str(unit["retrieved_at_utc"]),
            "disposition": disposition,
            "event_count": len(parsed),
        })
    ordered = tuple(sorted(identities.values(), key=lambda item: (item.effective_at_utc, item.action, item.ticker)))
    return ordered, sorted(outcomes, key=lambda item: str(item["source_url"]))


def _extend_research_lane_memberships(
    base: pd.DataFrame,
    *,
    base_cutoff: date,
    observed_at: datetime,
    closed_changes: tuple[IndexChange, ...],
    observed_changes: tuple[IndexChange, ...],
    anchor: pd.DataFrame,
    sec_identities: dict[str, str],
) -> pd.DataFrame:
    """Extend S&P 500 memberships allowing multi-day spin-off batches while enforcing exact anchor reconciliation."""
    horizon_date = observed_at.astimezone(oma.NEW_YORK).date()
    if horizon_date < base_cutoff:
        raise DataReadinessError("observed membership horizon predates closed authority")
    data = base.copy()
    for column in ("effective_from_utc", "effective_to_utc", "available_at_utc"):
        data[column] = pd.to_datetime(data[column], utc=True, errors="coerce")
    boundary = pd.Timestamp(base_cutoff, tz="UTC") + pd.Timedelta(days=1)
    active = data[data["effective_from_utc"].lt(boundary) & (data["effective_to_utc"].isna() | data["effective_to_utc"].ge(boundary))]
    active_index = {str(row.ticker): int(row.Index) for row in active.itertuples()}
    active_by_cik: dict[str, str] = {}
    ambiguous_active_ciks: set[str] = set()
    for ticker, row_index in active_index.items():
        cik = oma._security_cik(str(data.loc[row_index, "security_id"]))
        if cik is None:
            continue
        if cik in active_by_cik and active_by_cik[cik] != ticker:
            ambiguous_active_ciks.add(cik)
        else:
            active_by_cik[cik] = ticker
    for cik in ambiguous_active_ciks:
        active_by_cik.pop(cik, None)

    normalized_anchor = anchor.copy()
    for row_index, record in normalized_anchor.iterrows():
        inherited_ticker = active_by_cik.get(str(record["cik"]))
        observed_ticker = str(record["ticker"])
        if inherited_ticker is not None and oma._punctuation_alias(inherited_ticker, observed_ticker):
            normalized_anchor.loc[row_index, "ticker"] = inherited_ticker
    anchor_index = normalized_anchor.set_index("ticker", drop=False).to_dict("index")
    cik_identities: dict[str, set[str]] = {}
    for identity in data["security_id"].astype(str).unique():
        cik = oma._security_cik(identity)
        if cik is not None:
            cik_identities.setdefault(cik, set()).add(identity)

    event_sources: dict[tuple[datetime, str, str], tuple[IndexChange, datetime]] = {}
    for item in closed_changes:
        effective_date = item.effective_at_utc.astimezone(oma.NEW_YORK).date()
        if base_cutoff < effective_date and item.effective_at_utc <= observed_at:
            event_sources[(item.effective_at_utc, item.action, item.ticker)] = (item, item.effective_at_utc)
    for item in observed_changes:
        effective_date = item.effective_at_utc.astimezone(oma.NEW_YORK).date()
        if effective_date <= base_cutoff:
            raise DataReadinessError("newly observed S&P event predates closed authority")
        if item.effective_at_utc <= observed_at:
            event_sources[(item.effective_at_utc, item.action, item.ticker)] = (item, observed_at)

    events_by_time: dict[datetime, list[tuple[IndexChange, datetime]]] = {}
    for value in event_sources.values():
        events_by_time.setdefault(value[0].effective_at_utc, []).append(value)

    snapshot_id = f"sp500-observed-{oma._json_sha256(observed_at.isoformat())[:20]}"
    for effective_at in sorted(events_by_time):
        group = events_by_time[effective_at]
        deletions = [value for value in group if value[0].action == "deletion"]
        additions = [value for value in group if value[0].action == "addition"]
        for item, _ in deletions:
            deletion_row_index = active_index.get(item.ticker)
            if deletion_row_index is None:
                raise DataReadinessError(f"observed S&P deletion is not active: {item.ticker}")
            del active_index[item.ticker]
            data.loc[deletion_row_index, "effective_to_utc"] = pd.Timestamp(effective_at)
        for item, availability in additions:
            if item.ticker in active_index:
                raise DataReadinessError(f"observed S&P addition is already active: {item.ticker}")
            anchor_row = anchor_index.get(item.ticker)
            if anchor_row is not None:
                cik_str = str(anchor_row["cik"])
                sector = str(anchor_row["sector"])
                industry = str(anchor_row["industry"])
            else:
                cik_fb = sec_identities.get(item.ticker)
                if cik_fb is None:
                    raise DataReadinessError(f"observed S&P addition missing from anchor and SEC map: {item.ticker}")
                cik_str = str(cik_fb)
                sector = item.sector or "Industrials"
                industry = sector
            identities = cik_identities.get(cik_str, set())
            if len(identities) > 1:
                raise DataReadinessError(f"observed S&P addition has ambiguous CIK identity: {item.ticker}")
            security_id = next(iter(identities), f"cik:{cik_str}")
            row = {
                "ticker": item.ticker,
                "security_id": security_id,
                "effective_from_utc": pd.Timestamp(effective_at),
                "effective_to_utc": pd.NaT,
                "available_at_utc": pd.Timestamp(max(effective_at, availability)),
                "sector": sector,
                "industry": industry,
                "market_cap_bucket": "large_cap_sp500",
                "liquidity_bucket": "sp500_constituent",
                "primary_benchmark": SECTOR_BENCHMARKS.get(sector, "SPY"),
                "universe_snapshot_id": snapshot_id,
                "source": oma.OFFICIAL_MEMBERSHIP_SOURCE,
                "availability_policy": oma.OBSERVED_AVAILABILITY_POLICY,
                "schema_version": oma.MEMBERSHIP_SCHEMA_VERSION,
            }
            data = pd.concat([data, pd.DataFrame([row])], ignore_index=True)
            active_index[item.ticker] = len(data) - 1
            cik_identities.setdefault(cik_str, set()).add(security_id)

    active_tickers = set(active_index)
    anchor_tickers = set(anchor_index)
    missing_tickers = anchor_tickers.difference(active_tickers)
    extra_tickers = active_tickers.difference(anchor_tickers)
    pending_event_tickers = {item.ticker for item in (*closed_changes, *observed_changes) if item.effective_at_utc > observed_at}
    missing_by_cik: dict[str, list[str]] = {}
    extra_by_cik: dict[str, list[str]] = {}
    for ticker in missing_tickers:
        missing_by_cik.setdefault(str(anchor_index[ticker]["cik"]), []).append(ticker)
    for ticker in extra_tickers:
        cik = oma._security_cik(str(data.loc[active_index[ticker], "security_id"]))
        if cik is not None:
            extra_by_cik.setdefault(cik, []).append(ticker)
    for cik in sorted(set(missing_by_cik).intersection(extra_by_cik)):
        successors = missing_by_cik[cik]
        predecessors = extra_by_cik[cik]
        if len(successors) != 1 or len(predecessors) != 1:
            continue
        successor_ticker = successors[0]
        predecessor_ticker = predecessors[0]
        if {successor_ticker, predecessor_ticker}.intersection(pending_event_tickers):
            continue
        predecessor_index = active_index.pop(predecessor_ticker)
        security_id = str(data.loc[predecessor_index, "security_id"])
        data.loc[predecessor_index, "effective_to_utc"] = pd.Timestamp(observed_at)
        anchor_row = anchor_index[successor_ticker]
        successor = {
            "ticker": successor_ticker,
            "security_id": security_id,
            "effective_from_utc": pd.Timestamp(observed_at),
            "effective_to_utc": pd.NaT,
            "available_at_utc": pd.Timestamp(observed_at),
            "sector": str(anchor_row["sector"]),
            "industry": str(anchor_row["industry"]),
            "market_cap_bucket": "large_cap_sp500",
            "liquidity_bucket": "sp500_constituent",
            "primary_benchmark": SECTOR_BENCHMARKS.get(str(anchor_row["sector"]), "SPY"),
            "universe_snapshot_id": snapshot_id,
            "source": oma.OBSERVED_IDENTITY_SOURCE,
            "availability_policy": oma.OBSERVED_AVAILABILITY_POLICY,
            "schema_version": oma.MEMBERSHIP_SCHEMA_VERSION,
        }
        data = pd.concat([data, pd.DataFrame([successor])], ignore_index=True)
        active_index[successor_ticker] = len(data) - 1

    active_tickers = set(active_index)
    if active_tickers != anchor_tickers:
        missing_f = sorted(anchor_tickers.difference(active_tickers))
        extra_f = sorted(active_tickers.difference(anchor_tickers))
        raise DataReadinessError(
            f"observed S&P state differs from independent anchor: missing={missing_f[:20]} extra={extra_f[:20]}"
        )
    data["universe_snapshot_id"] = snapshot_id
    return data.sort_values(["ticker", "effective_from_utc", "security_id"], kind="stable").reset_index(drop=True)


def _collect_research_lane_observed_sp500_membership(
    *,
    base_membership_directory: Path,
    closed_event_directory: Path,
    output_directory: Path,
    config: ObservedMembershipConfig,
    user_agent: str | None = None,
) -> dict[str, Any]:
    """Collect research-lane observed S&P 500 membership from SHA-256-verified retained parent tables."""
    base_man_path = base_membership_directory / "_manifest.json"
    base_mem_pq = base_membership_directory / "memberships.parquet"
    if not (base_man_path.is_file() and base_mem_pq.is_file()):
        raise DataReadinessError(f"missing base S&P 500 membership files in {base_membership_directory}")
    base_man = json.loads(base_man_path.read_text(encoding="utf-8"))
    expected_mem_sha = str((base_man.get("membership_artifact") or {}).get("sha256") or "")
    if base_man.get("status") != "complete" or not expected_mem_sha or file_sha256(base_mem_pq) != expected_mem_sha:
        raise DataReadinessError(f"base S&P 500 memberships.parquet SHA-256 mismatch in {base_membership_directory}")
    base_df = cast(Any, pq).read_table(base_mem_pq, use_threads=False).to_pandas()
    base_cutoff = date.fromisoformat(str(base_man["cutoff_date"]))

    ev_man_path = closed_event_directory / "_manifest.json"
    ev_json_path = closed_event_directory / "events.json"
    if not (ev_man_path.is_file() and ev_json_path.is_file()):
        raise DataReadinessError(f"missing closed S&P 500 event files in {closed_event_directory}")
    ev_man = json.loads(ev_man_path.read_text(encoding="utf-8"))
    expected_ev_sha = str(((ev_man.get("artifacts") or {}).get("events") or {}).get("sha256") or "")
    if ev_man.get("status") != "complete" or not expected_ev_sha or file_sha256(ev_json_path) != expected_ev_sha:
        raise DataReadinessError(f"closed S&P 500 events.json SHA-256 mismatch in {closed_event_directory}")
    ev_raw = json.loads(ev_json_path.read_text(encoding="utf-8"))
    closed_changes_list: list[IndexChange] = []
    for item in ev_raw if isinstance(ev_raw, list) else []:
        if not isinstance(item, dict):
            continue
        eff_dt = parse_utc_timestamp(item.get("effective_at_utc"))
        if eff_dt is None:
            continue
        srcs_raw = item.get("supporting_sources") or []
        srcs = tuple(
            IndexChangeSource(
                source_url=str(s["source_url"]),
                source_published_date=date.fromisoformat(str(s["source_published_date"])),
                source_sha256=str(s["source_sha256"]),
            )
            for s in srcs_raw
            if isinstance(s, dict) and s.get("source_url") and s.get("source_published_date") and s.get("source_sha256")
        )
        if not srcs:
            continue
        comps = item.get("companies") or [""]
        closed_changes_list.append(
            IndexChange(
                effective_at_utc=eff_dt,
                action=str(item["action"]),
                ticker=str(item["ticker"]),
                company=str(comps[0] if comps else ""),
                sector=str(item.get("sector") or ""),
                source_url=srcs[0].source_url,
                source_published_date=srcs[0].source_published_date,
                source_sha256=srcs[0].source_sha256,
                supporting_sources=srcs,
            )
        )
    closed_changes = tuple(closed_changes_list)

    try:
        output_directory.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise DataReadinessError(f"observed S&P membership output already exists: {output_directory}") from exc
    req_payload = {
        "schema": "market_predictor.research_lane.sp500_observed_request.v1",
        "base_membership_directory": str(base_membership_directory),
        "base_membership_table_sha256": expected_mem_sha,
        "closed_cutoff_date": base_cutoff.isoformat(),
        "closed_events_sha256": expected_ev_sha,
        "maximum_pages": config.maximum_pages,
    }
    request_sha256 = sha256(
        json.dumps(req_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    oma._atomic_json(output_directory / "_request.json", {**req_payload, "request_sha256": request_sha256})

    ua = (user_agent or "").strip() or "market-predictor/0.1 observed-sp500-membership"
    client = cast(observed_source.BytesHttpClient, HttpClient(user_agent=ua))
    first_pages, announcements, _ = observed_source.collect_official_release_prefix(
        client,
        output_directory=output_directory,
        base_cutoff=base_cutoff,
        config=config,
        request_sha256=request_sha256,
    )
    release_units = observed_source.collect_release_documents(
        client,
        output_directory=output_directory,
        announcements=announcements,
        config=config,
        request_sha256=request_sha256,
        role="release",
    )
    anchor_unit = observed_source.fetch_observation_unit(
        client,
        url=observed_source.ANCHOR_URL,
        params=None,
        role="anchor",
        unit_id="independent-anchor",
        output_directory=output_directory,
        request_sha256=request_sha256,
        config=config,
        expected_host="en.wikipedia.org",
        exact_path="/wiki/List_of_S%26P_500_companies",
    )
    identity_unit = observed_source.fetch_observation_unit(
        client,
        url=observed_source.SEC_IDENTITY_URL,
        params=None,
        role="identity_anchor",
        unit_id="independent-identity-anchor",
        output_directory=output_directory,
        request_sha256=request_sha256,
        config=config,
        expected_host="www.sec.gov",
        exact_path="/files/company_tickers.json",
    )
    anchor_source = observed_source.parse_constituent_anchor_source(output_directory, anchor_unit)
    sec_identities = observed_source.parse_sec_company_identities(output_directory, identity_unit)
    identity_fallback_units = observed_source.collect_identity_fallback_documents(
        client,
        output_directory=output_directory,
        requests=oma._required_identity_fallbacks(
            base_df,
            base_cutoff=base_cutoff,
            anchor=anchor_source,
            sec_identities=sec_identities,
        ),
        config=config,
        request_sha256=request_sha256,
    )
    units = [*first_pages, *release_units, anchor_unit, identity_unit, *identity_fallback_units]
    observed_at = max(observed_source.observation_time(unit) for unit in units)
    anchor = oma._parse_anchor(output_directory, anchor_unit, identity_unit, identity_fallback_units)
    observed_changes, release_outcomes = _parse_research_lane_observed_changes(output_directory, release_units)
    merged_sec_ids = dict(sec_identities)
    merged_sec_ids.update(observed_source.parse_sec_submission_identities(output_directory, identity_fallback_units))
    memberships = _extend_research_lane_memberships(
        base_df,
        base_cutoff=base_cutoff,
        observed_at=observed_at,
        closed_changes=closed_changes,
        observed_changes=observed_changes,
        anchor=anchor,
        sec_identities=merged_sec_ids,
    )
    horizon_date = observed_at.astimezone(oma.NEW_YORK).date()
    verify_membership_namespace_extension(
        base_df,
        memberships,
        base_cutoff_date=base_cutoff.isoformat(),
        current_cutoff_date=horizon_date.isoformat(),
    )
    anchor_path = output_directory / oma.ANCHOR_FILE
    event_path = output_directory / oma.EVENT_FILE
    outcome_path = output_directory / oma.OUTCOME_FILE
    pending_path = output_directory / oma.PENDING_FILE
    anchor.to_csv(anchor_path, index=False, lineterminator="\n")
    oma._atomic_json(event_path, [oma._change_record(c) for c in observed_changes])
    oma._atomic_json(outcome_path, release_outcomes)
    pending_changes = oma._pending_changes(closed_changes, observed_changes, observed_at=observed_at)
    oma._atomic_json(pending_path, [oma._change_record(c) for c in pending_changes])

    membership_path = output_directory / oma.MEMBERSHIP_FILE
    checks = audit_universe_memberships(memberships, require_observed=False)
    audit = CanonicalAuditReport(checks=checks)
    if not audit.passed:
        failures = [check.name for check in checks if check.status != "pass"]
        raise DataReadinessError(f"research-lane observed S&P membership audit failed: {failures}")
    write_canonical_artifact(
        memberships,
        membership_path,
        artifact_type="memberships",
        audit=audit,
        inputs={
            "request_sha256": request_sha256,
            "base_membership_table_sha256": expected_mem_sha,
            "observation_unit_set_sha256": oma._json_sha256(units),
        },
        production_ready=False,
    )
    membership_artifact = oma._artifact_record(membership_path)
    manifest_out: dict[str, Any] = {
        "schema": "market_predictor.research_lane.sp500_observed_manifest.v1",
        "status": "complete",
        "request_sha256": request_sha256,
        "closed_cutoff_date": base_cutoff.isoformat(),
        "observed_at_utc": observed_at.isoformat(),
        "effective_horizon_date": horizon_date.isoformat(),
        "official_search_page_count": len(first_pages),
        "new_release_count": len(release_units),
        "observed_event_count": len(observed_changes),
        "pending_change_count": len(pending_changes),
        "anchor_constituent_count": len(anchor),
        "membership_intervals": len(memberships),
        "security_count": int(memberships["security_id"].nunique()),
        "ticker_count": int(memberships["ticker"].nunique()),
        "membership_sha256": membership_artifact["sha256"],
        "membership_artifact": membership_artifact,
        "anchor_artifact": oma._artifact_record(anchor_path),
        "event_artifact": oma._artifact_record(event_path),
        "outcome_artifact": oma._artifact_record(outcome_path),
        "pending_artifact": oma._artifact_record(pending_path),
        "production_ready": False,
        "training_eligible": False,
        "serving_eligible": False,
    }
    manifest_path = output_directory / "_manifest.json"
    oma._atomic_json(manifest_path, manifest_out)

    # The retained D2 reader strictly replays the raw release and anchor data.
    # Operational fallback choices can complete the wider roster without that authority.
    identity_columns = ["ticker", "company", "sector", "industry", "cik"]
    normalized_anchor = anchor[identity_columns].assign(ticker=anchor["ticker"].str.replace("-", ".", regex=False))
    if (
        base_cutoff == date(2026, 8, 15)
        and not identity_fallback_units
        and not any(outcome["disposition"] == "no_membership_event_verified_by_anchor" for outcome in release_outcomes)
        and pending_changes == oma._pending_changes((), observed_changes, observed_at=observed_at)
        and anchor_source[identity_columns].equals(
            normalized_anchor.sort_values("ticker", kind="stable").reset_index(drop=True)
        )
    ):
        oma._atomic_json(output_directory / "_authority.json", {
            "schema": "market_predictor.research_lane.sp500_observed_authority.v1",
            "state": "observed_membership_complete",
            "artifact": manifest_path.name,
            "artifact_sha256": file_sha256(manifest_path),
            "request_sha256": request_sha256,
        })
    return manifest_out


def _fresh_supplemental_owner(
    cfg: Settings, sec_client: SecSource, owner: dict[str, Any], target: date, observed_at: datetime,
) -> dict[str, Any]:
    """Renew a reviewed identity with a fresh, UUID-pinned OTC security record.

    The unchanged SEC submissions digest preserves the reviewed issuer/filing
    association. New filings need another review until their cover is checked.
    This never certifies a price, model eligibility or broker tradability.
    """
    if target > latest_settled_xnys_session(observed_at).as_of_date:
        raise DataReadinessError("supplemental ownership cannot cover an unsettled future session")
    cik, ticker = str(owner["cik"]), str(owner["ticker"])
    anchor = SUPPLEMENTAL_OWNER_ASSETS.get((cik, ticker))
    if anchor is None:
        raise DataReadinessError(f"no independent security identity anchor for {cik}/{ticker}")
    submissions = sec_client.client.get_json(sec_client.submissions_url.format(cik=cik))
    def normalize(value: Any) -> str:
        return "".join(ch for ch in str(value).upper() if ch.isalnum())
    if not (
        str(submissions.get("cik", "")).zfill(10) == cik
        and normalize(submissions.get("name")) == normalize(anchor["issuer_name"])
        and json_sha256(submissions) == owner["submissions_sha256"]
    ):
        raise DataReadinessError(f"fresh SEC filings require another ownership review for {cik}/{ticker}")
    if not cfg.has_alpaca:
        raise DataReadinessError(f"Alpaca credentials are required to renew OTC supplemental ownership for {cik}/{ticker}")
    alpaca = AlpacaSource(cfg)
    asset_url = f"{alpaca.assets_url}/{ticker}"
    asset = alpaca.client.get_json(asset_url, headers=alpaca.headers)
    if not (
        isinstance(asset, dict)
        and asset.get("id") == anchor["id"]
        and asset.get("symbol") == ticker
        and normalize(asset.get("name")) == normalize(anchor["name"])
        and asset.get("class") == "us_equity"
        and asset.get("exchange") == "OTC"
        and asset.get("status") == "active"
        and isinstance(asset.get("tradable"), bool)
    ):
        status_val = asset.get("status") if isinstance(asset, dict) else None
        exchange_val = asset.get("exchange") if isinstance(asset, dict) else None
        raise DataReadinessError(
            f"fresh independent OTC security identity differs for {cik}/{ticker} "
            f"(status={status_val!r}, exchange={exchange_val!r}); reviewed OTC termination or ownership update is required"
        )
    return {
        **owner,
        "verified_through": target.isoformat(),
        "observed_at_utc": observed_at.isoformat(),
        "renewal_basis": "unchanged reviewed SEC issuer plus fresh UUID-pinned active OTC asset; identity only",
        "sec_issuer": {key: submissions.get(key) for key in ("cik", "name", "tickers", "exchanges")},
        "asset_url": asset_url,
        "asset_sha256": json_sha256(asset),
        "asset": asset,
    }


def refresh_live_mid_small_authorities(
    *,
    root: Path,
    as_of_date: date | None = None,
    data_root: Path | None = None,
    panel_rel: Path = PANEL_DIRECTORY,
    sp500_backfill_rel: Path = BACKFILL_DIRECTORY,
    wider_rel: Path = WIDER_UNIVERSE_DIRECTORY,
    ext_rel: Path = sealed_holdout.SEALED_EXTENSION_DIR,
    live_auth_rel: Path = LIVE_COHORT_AUTHORITIES_REL,
    refresh_facts_max_age_days: int = 14,
    maximum_spglobal_pages: int = 10,
    exclusions_path: Path | None = None,
    settings: Settings | None = None,
    clock_fn: Callable[[], datetime] | None = None,
) -> dict[str, Any]:
    """Refresh observed S&P 500 membership, live SEC `roster_spans`, and stale `company_facts` through `as_of_date`."""
    now_fn = clock_fn or (lambda: datetime.now(UTC))
    paths = EvidencePaths(root, data_root)
    root = paths.project_root
    runtime = heavy_job_runtime_dir()

    with heavy_job_lease(
        REFRESH_LIVE_AUTHORITIES_COMMAND,
        runtime_dir=runtime if runtime.is_absolute() else root / runtime,
    ):
        guard("refresh live research authorities start")
        cfg = settings or get_settings()
        now_utc = now_fn().astimezone(UTC)
        settled = latest_settled_xnys_session(now_utc).as_of_date
        target_day = as_of_date or settled
        if target_day > settled:
            raise DataReadinessError(f"roster target {target_day} is beyond the latest settled XNYS session {settled}")
        if target_day <= sealed_holdout.SEALED_HOLDOUT_END:
            raise SealedPeriodError(
                f"refresh_live_mid_small_authorities only applies after {sealed_holdout.SEALED_HOLDOUT_END.isoformat()}, "
                f"got {target_day.isoformat()}"
            )
        exclusions_cfg, _ = _load_exclusions(root, exclusions_path)
        active_exclusions = exclusions_cfg.active_for_date(target_day) if exclusions_cfg is not None else {}

        # 1. Refresh observed S&P 500 membership authority when coverage ends before `target_day`
        sp_cov_day, sp_label, sp_dir, _ = _inspect_latest_post_panel_sp500_membership(
            paths, source_cutoff_utc=now_utc + timedelta(seconds=5),
        )
        sp_refreshed = False
        if sp_cov_day is None or sp_cov_day < target_day:
            base_m, arch_d, ev_d = _resolve_sp500_observed_parents(paths)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            obs_out = paths.write(
                paths.identity(live_auth_rel / "sp500_observed" / f"sp500_observed_{stamp}")
            )
            obs_cfg = ObservedMembershipConfig(maximum_pages=maximum_spglobal_pages)
            ua_obs = cfg.sec_user_agent.strip() or "market-predictor/0.1 observed-sp500-membership"
            try:
                collect_observed_sp500_membership_authority(
                    base_membership_directory=base_m,
                    closed_archive_directory=arch_d,
                    closed_event_directory=ev_d,
                    output_directory=obs_out,
                    client_factory=lambda: cast(observed_source.BytesHttpClient, HttpClient(user_agent=ua_obs)),
                    config=obs_cfg,
                )
            except DataReadinessError as exc:
                if "S&P membership authority envelope is invalid" not in str(exc):
                    if obs_out.exists():
                        shutil.rmtree(obs_out, ignore_errors=True)
                    raise
                if obs_out.exists():
                    shutil.rmtree(obs_out, ignore_errors=True)
                try:
                    _collect_research_lane_observed_sp500_membership(
                        base_membership_directory=base_m,
                        closed_event_directory=ev_d,
                        output_directory=obs_out,
                        config=obs_cfg,
                        user_agent=ua_obs,
                    )
                except Exception:
                    if obs_out.exists():
                        shutil.rmtree(obs_out, ignore_errors=True)
                    raise
            sp_refreshed = True
            sp_cov_day, sp_label, sp_dir, _ = _inspect_latest_post_panel_sp500_membership(
                paths, source_cutoff_utc=datetime.now(UTC) + timedelta(seconds=5),
            )
            if sp_cov_day is None or sp_cov_day < target_day:
                raise DataReadinessError(
                    f"observed S&P 500 refresh completed ({sp_label}) at {sp_cov_day}, still < {target_day.isoformat()}"
                )

        # 2. Extend the sealed roster from dated name changes and verified terminal ownership.
        wider_dir = paths.directory(wider_rel)
        selected_ciks = sorted(json.loads((wider_dir / "selected_ciks.json").read_text(encoding="utf-8"))["selected_ciks"])
        base_file, base_roster_label, base_roster_df = _resolve_roster_parquet(
            paths,
            as_of_date=sealed_holdout.SEALED_HOLDOUT_END,
            wider_rel=wider_rel,
            ext_rel=ext_rel,
            live_auth_rel=live_auth_rel,
        )
        reviewed = _reviewed_roster_parent(
            paths, live_auth_rel, base_file, wider_dir / "selected_ciks.json", target_day, now_utc,
        )
        if reviewed is not None:
            base_file, roster_rel, review = reviewed
            base_roster_label = roster_rel.as_posix()
            base_roster_df = cast(Any, pq).read_table(base_file, use_threads=False).to_pandas()
            if max(base_roster_df["valid_to"]) != date.fromisoformat(review["covered_through"]):
                raise DataReadinessError("reviewed roster end date differs from its ledger")
        base_max_to: date = max(base_roster_df["valid_to"])

        transitions, pages = _fetch_name_change_transitions(cfg, base_max_to + timedelta(days=1), target_day)
        if not cfg.sec_user_agent.strip():
            raise DataReadinessError("SEC issuer/ticker evidence is required to extend the live roster")
        sec_client = SecSource(cfg)
        ct_payload = sec_client.client.get_json(SEC_COMPANY_TICKERS_URL)
        if not isinstance(ct_payload, dict) or not ct_payload:
            raise DataReadinessError("missing SEC issuer/ticker directory")
        sec_owners: dict[str, set[str]] = {}
        for entry in ct_payload.values():
            if not isinstance(entry, dict) or not isinstance(entry.get("ticker"), str) or not str(entry.get("cik_str")).isdigit():
                raise DataReadinessError("malformed SEC issuer/ticker directory")
            ticker = wider_universe._is_clean_common_symbol(entry["ticker"])
            if ticker:
                sec_owners.setdefault(ticker, set()).add(str(entry["cik_str"]).zfill(10))
        # The reviewed roster ledger names supplemental OTC owners and any pinned SEC delisting/termination filings.
        supplemental_owners: list[dict[str, Any]] = []
        delisted_owners: list[dict[str, Any]] = []
        delisted_caps: dict[tuple[str, str], date] = {}
        sel_set = set(selected_ciks)
        if reviewed is not None:
            owner_evidence = review.get("terminal_owner_evidence", [])
            if not isinstance(owner_evidence, list) or not all(isinstance(item, dict) for item in owner_evidence):
                raise DataReadinessError("reviewed terminal_owner_evidence must be a list of issuer records")
            reviews = review.get("terminal_delisting_evidence", [])
            if not isinstance(reviews, list) or not all(isinstance(item, dict) for item in reviews):
                raise DataReadinessError("reviewed delisting evidence must be a list of filing records")
            reviewed_by_security: dict[tuple[str, str], list[dict[str, Any]]] = {}
            for record in reviews:
                key = str(record.get("cik", "")).zfill(10), str(record.get("ticker", "")).upper().strip()
                reviewed_by_security.setdefault(key, []).append(record)
            review_directory = reviewed[1].parent
            for owner in owner_evidence:
                ticker = str(owner["ticker"]).upper().strip()
                cik = str(owner["cik"]).zfill(10)
                if ticker in sec_owners or (cik, ticker) in active_exclusions:
                    continue
                otc_term_records = reviewed_by_security.get((cik, ticker), [])
                if otc_term_records:
                    if len(otc_term_records) != 1 or not isinstance(otc_term_records[0].get("filing_path"), str):
                        raise DataReadinessError(f"invalid reviewed OTC termination evidence for {cik}/{ticker}")
                    term_record = otc_term_records[0]
                    try:
                        term_effective = date.fromisoformat(str(term_record.get("effective_date")))
                    except ValueError as exc:
                        raise DataReadinessError(
                            f"invalid reviewed OTC termination effective_date for {cik}/{ticker}"
                        ) from exc
                    if term_effective <= target_day:
                        try:
                            filing = paths.read_child(review_directory, term_record["filing_path"])
                            submissions = sec_client.client.get_json(sec_client.submissions_url.format(cik=cik))
                            filing_bytes = filing.read_bytes()
                        except Exception as exc:
                            raise DataReadinessError(
                                f"reviewed OTC termination evidence unreadable for {cik}/{ticker}: {exc}"
                            ) from exc
                        verified_term = (
                            _extract_sec_delisting_evidence(
                                submissions,
                                cik=cik,
                                ticker=ticker,
                                through_day=target_day,
                                review=term_record,
                                filing_bytes=filing_bytes,
                            )
                            if isinstance(submissions, dict)
                            else None
                        )
                        if verified_term is None:
                            raise DataReadinessError(
                                f"reviewed OTC termination evidence failed verification for {cik}/{ticker}"
                            )
                        delisted_caps[(cik, ticker)] = date.fromisoformat(verified_term["terminal_valid_to"])
                        delisted_owners.append({
                            **verified_term,
                            "filing_path": (review_directory / term_record["filing_path"]).as_posix(),
                            "termination_basis": "reviewed_otc_termination",
                        })
                        continue
                if target_day > date.fromisoformat(owner["verified_through"]):
                    renewed = _fresh_supplemental_owner(cfg, sec_client, owner, target_day, now_fn().astimezone(UTC))
                else:
                    payload = sec_client.client.get_json(sec_client.submissions_url.format(cik=cik))
                    if json_sha256(payload) != owner["submissions_sha256"]:
                        raise DataReadinessError(f"fresh SEC filings require another ownership review for {cik}/{ticker}")
                    renewed = owner
                supplemental_owners.append(renewed)
                sec_owners[ticker] = {cik}
            missing: set[tuple[str, str]] = set()
            for span in base_roster_df.to_dict(orient="records"):
                cik, symbol = str(span["cik"]), str(span["ticker"])
                if span["valid_to"] == base_max_to and cik in sel_set:
                    for _, old, new in transitions:
                        if old == symbol:
                            symbol = new
                    if sec_owners.get(symbol) != {cik}:
                        missing.add((cik, symbol))
            for cik, ticker in sorted(missing):
                if (cik, ticker) in delisted_caps or (cik, ticker) in active_exclusions:
                    continue
                records = reviewed_by_security.get((cik, ticker), [])
                if len(records) != 1 or not isinstance(records[0].get("filing_path"), str):
                    continue
                record = records[0]
                try:
                    filing = paths.read_child(review_directory, record["filing_path"])
                    submissions = sec_client.client.get_json(sec_client.submissions_url.format(cik=cik))
                    filing_bytes = filing.read_bytes()
                except Exception:
                    continue
                if isinstance(submissions, dict):
                    verified = _extract_sec_delisting_evidence(
                        submissions, cik=cik, ticker=ticker, through_day=target_day, review=record, filing_bytes=filing_bytes,
                    )
                    if verified is not None:
                        delisted_caps[(cik, ticker)] = date.fromisoformat(verified["terminal_valid_to"])
                        delisted_owners.append({**verified, "filing_path": (review_directory / record["filing_path"]).as_posix()})

        live_roster_df, rename_spans_added = _extend_roster_spans(
            base_roster_df,
            sel_set,
            target_day,
            transitions,
            sec_owners,
            delisted_caps,
            forward_exclusions=active_exclusions,
        )
        applied_exclusions = _applied_exclusions(base_roster_df, sel_set, transitions, active_exclusions)
        exclusions_sha256 = exclusions_cfg.config_sha256() if exclusions_cfg is not None else None
        live_auth_dir = paths.write(live_auth_rel)
        live_auth_dir.mkdir(parents=True, exist_ok=True)

        # 3. Incrementally refresh `company_facts.json` for active non-S&P 500 `selected_ciks` older than threshold
        sp500_active_ciks: set[str] = set()
        if sp_dir is not None and (sp_dir / "current_anchor.csv").is_file():
            try:
                anc_df = pd.read_csv(sp_dir / "current_anchor.csv", dtype=str)
                for c_val in anc_df.get("cik", []):
                    c_str = str(c_val or "").strip().zfill(10)
                    if c_str.isdigit():
                        sp500_active_ciks.add(c_str)
            except Exception:
                pass

        active_roster_ciks = set(
            live_roster_df.loc[live_roster_df["valid_to"] >= target_day, "cik"].astype(str).tolist()
        )
        target_mid_ciks = sorted((set(selected_ciks) - sp500_active_ciks) & active_roster_ciks)

        prior_man_path = live_auth_dir / "_manifest.json"
        prior_man = (
            json.loads(prior_man_path.read_text(encoding="utf-8"))
            if prior_man_path.is_file()
            else {}
        )
        sec_404_ciks: set[str] = set(prior_man.get("sec_404_ciks", [])) if isinstance(prior_man, dict) else set()

        sp500_bf_dir = paths.directory(sp500_backfill_rel)
        extra_f: Path | None = None
        try:
            cand_extra = paths.directory(EXTRA_FACTS_DIR)
            if cand_extra.is_dir():
                extra_f = cand_extra
        except Exception:
            pass
        base_facts = existing_company_facts_paths(
            set(target_mid_ciks),
            primary_sources=paths.directory(COMPANY_FACTS_DIRECTORY / COMPANY_FACTS_SOURCES),
            extra_sources=extra_f,
            backfill_sources=sp500_bf_dir / "company_facts",
        )
        w_facts_dir = wider_dir / "company_facts"
        live_facts_dir = live_auth_dir / "company_facts"
        live_facts_dir.mkdir(parents=True, exist_ok=True)

        now_epoch = time_mod.time()
        max_age_sec = max(0, int(refresh_facts_max_age_days)) * 86400.0
        facts_refreshed = 0
        for c_id in target_mid_ciks:
            candidates_p: list[Path] = []
            if c_id in base_facts and base_facts[c_id].is_file():
                candidates_p.append(base_facts[c_id])
            pw = w_facts_dir / c_id / COMPANY_FACTS_FILE
            if pw.is_file():
                candidates_p.append(pw)
            pl = live_facts_dir / c_id / COMPANY_FACTS_FILE
            if pl.is_file():
                candidates_p.append(pl)

            if candidates_p:
                newest_mtime = max(p.stat().st_mtime for p in candidates_p)
                if (now_epoch - newest_mtime) <= max_age_sec:
                    continue
            elif c_id in sec_404_ciks:
                continue

            try:
                _, raw_resp = sec_client.fetch_cik_company_facts(c_id)
            except Exception as exc:
                if "404" in str(exc):
                    sec_404_ciks.add(c_id)
                    continue
                raise
            dest_f = live_facts_dir / c_id / COMPANY_FACTS_FILE
            dest_f.parent.mkdir(parents=True, exist_ok=True)
            tmp_f = dest_f.with_suffix(".json.tmp")
            tmp_f.write_bytes(raw_resp.body)
            tmp_f.replace(dest_f)
            facts_refreshed += 1
            if facts_refreshed % 25 == 0:
                release_unused_process_memory()
                guard("refresh live company_facts")


        observed_done_utc = datetime.now(UTC)
        if clock_fn is not None:
            observed_done_utc = now_fn().astimezone(UTC)
        # Freeze the provider inputs and roster before exposing any of them through the manifest.
        evidence: dict[str, Any] = {
            "corporate_action_pages": pages,
            "sec_company_tickers": ct_payload,
            "delisted_owners": delisted_owners,
            "exclusions": applied_exclusions,
            "exclusions_config_sha256": exclusions_sha256,
        }
        if reviewed is not None:
            evidence.update(reviewed_roster_ledger_sha256=json_sha256(review), supplemental_owners=supplemental_owners)
        evidence_name = f"roster_inputs/{json_sha256(evidence)}.json"
        evidence_file = live_auth_dir / evidence_name
        if not evidence_file.exists():
            oma._atomic_json(evidence_file, evidence)
        elif json_sha256(read_json_object(evidence_file)) != json_sha256(evidence):
            raise DataReadinessError(f"roster input digest mismatch: {evidence_file}")
        tmp_pq = live_auth_dir / f".roster.{uuid4().hex}.tmp"
        try:
            cast(Any, pq).write_table(pa.Table.from_pandas(live_roster_df, preserve_index=False), tmp_pq)
            if cast(Any, pq).read_metadata(tmp_pq).num_rows != len(live_roster_df):
                raise DataReadinessError("staged live roster row count mismatch")
            digest = file_sha256(tmp_pq)
            roster_name = f"live_roster_{digest}.parquet"
            roster_file = live_auth_dir / roster_name
            if roster_file.exists():
                if file_sha256(roster_file) != digest:
                    raise DataReadinessError(f"roster digest mismatch: {roster_file}")
            else:
                tmp_pq.replace(roster_file)
        finally:
            tmp_pq.unlink(missing_ok=True)
        manifest_payload: dict[str, Any] = {
            "schema": "market_predictor.research_lane.live_cohort_authorities.v1",
            "status": "complete",
            "observed_at_utc": observed_done_utc.isoformat(),
            "covered_through": target_day.isoformat(),
            "base_roster_authority": base_roster_label,
            "base_roster_sha256": file_sha256(base_file),
            "live_roster_parquet": roster_name,
            "live_roster_sha256": digest,
            "name_change_start": (base_max_to + timedelta(days=1)).isoformat(),
            "roster_inputs": evidence_name,
            "name_change_page_sha256": [json_sha256(page) for page in pages],
            "sec_tickers_sha256": json_sha256(ct_payload),
            "live_roster_rows": len(live_roster_df),
            "rename_spans_added": rename_spans_added,
            "exclusions": applied_exclusions,
            "exclusions_config_sha256": exclusions_sha256,
            "sp500_membership_authority": sp_label,
            "sp500_covered_through": sp_cov_day.isoformat() if sp_cov_day is not None else None,
            "sp500_refreshed_in_run": sp_refreshed,
            "active_non_sp500_ciks_checked": len(target_mid_ciks),
            "company_facts_refreshed_in_run": facts_refreshed,
            "refresh_facts_max_age_days": refresh_facts_max_age_days,
            "sec_404_ciks": sorted(sec_404_ciks),
        }
        if prior_man:
            archive = live_auth_dir / "roster_history" / f"{json_sha256(prior_man)}.json"
            if not archive.exists():
                oma._atomic_json(archive, prior_man)
        oma._atomic_json(prior_man_path, manifest_payload)
        return manifest_payload


__all__ = [
    "CANONICAL_INDEX_MEMBERSHIP_REL",
    "DEFAULT_EXCLUSIONS_REL",
    "DecisionDateMidSmallCohort",
    "LIVE_COHORT_AUTHORITIES_REL",
    "LIVE_ROSTER_PARQUET_NAME",
    "OBSERVED_INDEX_MEMBERSHIP_REL",
    "REFRESH_LIVE_AUTHORITIES_COMMAND",
    "load_decision_date_mid_small_cohort",
    "refresh_live_mid_small_authorities",
    "verify_mid_small_cohort_authorities",
]
