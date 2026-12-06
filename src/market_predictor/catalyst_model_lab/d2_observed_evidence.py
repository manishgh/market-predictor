"""Verify observed S&P 500 evidence before it can extend the D2 roster."""

from __future__ import annotations

import json
from collections import Counter
from datetime import date
from io import BytesIO
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

import pandas as pd

from market_predictor.catalyst_model_lab.calendar_clock import parse_utc_timestamp
from market_predictor.catalyst_model_lab.hashing import bytes_sha256, file_sha256, json_sha256
from market_predictor.core.errors import DataReadinessError
from market_predictor.sources.spglobal import observed_membership_collection as source
from market_predictor.sources.spglobal.archive import decode_spglobal_http_entity
from market_predictor.universe.sp500.membership_history import parse_sp500_changes
from market_predictor.universe.sp500.observed_membership_authority import (
    MANIFEST_SCHEMA as CURRENT_MANIFEST_SCHEMA,
)
from market_predictor.universe.sp500.observed_membership_authority import (
    load_observed_sp500_membership_authority,
)

_ARTIFACTS: Final = {
    "membership_artifact": "memberships.parquet",
    "anchor_artifact": "current_anchor.csv",
    "event_artifact": "observed_events.json",
    "outcome_artifact": "release_outcomes.json",
    "pending_artifact": "pending_changes.json",
}
_NY: Final = ZoneInfo("America/New_York")
_RETAINED_MANIFEST_SCHEMA: Final = "market_predictor.research_lane.sp500_observed_manifest.v1"


def _json_object(raw: bytes) -> dict[str, Any]:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("retained evidence JSON must be an object")
    return value


def load_observed_evidence(
    root: Path, *, base_membership_sha256: str, closed_events_sha256: str,
) -> dict[str, Any]:
    """Bind the observed change file, pending subset, and identity to saved capture receipts."""
    try:
        return _load_observed_evidence(
            root, base_membership_sha256=base_membership_sha256, closed_events_sha256=closed_events_sha256,
        )
    except (OSError, ValueError, KeyError, TypeError, DataReadinessError) as exc:
        raise ValueError(f"Observed S&P 500 evidence is incomplete or inconsistent in {root}: {exc}") from exc


def _read_receipts(root: Path, request_sha256: str) -> tuple[list[dict[str, Any]], dict[str, bytes]]:
    units = []
    bodies = {}
    for path in sorted((root / "units").glob("*.json")):
        unit = _json_object(path.read_bytes())
        body_path = (root / unit["body_path"]).resolve()
        if (
            unit.get("schema") != source.RAW_UNIT_SCHEMA
            or unit.get("unit_id") != path.stem
            or unit.get("request_sha256") != request_sha256
            or unit.get("status_code") != 200
            or parse_utc_timestamp(unit.get("retrieved_at_utc")) is None
            or not body_path.is_relative_to(root.resolve())
        ):
            raise ValueError(f"invalid response receipt {path.name}")
        body = body_path.read_bytes()
        if len(body) != unit.get("body_length") or bytes_sha256(body) != unit.get("body_sha256"):
            raise ValueError(f"response body SHA-256 or length differs for {path.name}")
        units.append(unit)
        if unit.get("role") in ("anchor", "identity_anchor"):
            bodies[unit["role"]] = body
    return units, bodies


def _event_key(event: dict[str, Any]) -> tuple[str, str, str]:
    when = parse_utc_timestamp(event.get("effective_at_utc"))
    if when is None or event.get("action") not in {"addition", "deletion"} or not event.get("ticker"):
        raise ValueError("membership event lacks time, supported action or ticker")
    return when.isoformat(), event["action"], event["ticker"]


def _check_event_evidence(
    events: list[dict[str, Any]], pending: list[dict[str, Any]], outcomes: list[dict[str, Any]],
    releases: dict[str, dict[str, Any]], observed_iso: str,
) -> None:
    indexed = {_event_key(event): event for event in events}
    pending_index = {_event_key(event): event for event in pending}
    if (
        len(indexed) != len(events) or len(pending_index) != len(pending)
        or pending_index != {key: event for key, event in indexed.items() if key[0] > observed_iso}
    ):
        raise ValueError("pending changes do not equal the complete future-effective observed event subset")

    matched_events: Counter[str] = Counter()
    for event in events:
        supports = event.get("supporting_sources") or [event]
        if not any(all(event.get(key) == item.get(key) for key in (
            "source_url", "source_published_date", "source_sha256",
        )) for item in supports):
            raise ValueError("event primary release is missing from supporting sources")
        if len({item["source_url"] for item in supports}) != len(supports):
            raise ValueError("event repeats a supporting source")
        for item in supports:
            url = item["source_url"]
            receipt = releases.get(url, {})
            if (item.get("source_sha256") != receipt.get("body_sha256")
                    or item.get("source_published_date") != receipt.get("published_date") or not receipt):
                raise ValueError(f"event has no matching retained official release receipt for {url}")
            matched_events[url] += 1

    if len(outcomes) != len(releases) or {outcome["source_url"] for outcome in outcomes} != set(releases):
        raise ValueError("release outcomes do not cover the complete release receipt inventory")
    for outcome in outcomes:
        url = outcome["source_url"]
        receipt = releases[url]
        if (
            outcome.get("source_sha256") != receipt["body_sha256"]
            or outcome.get("published_date") != receipt["published_date"]
            or parse_utc_timestamp(outcome.get("first_observed_at_utc")) != parse_utc_timestamp(receipt["retrieved_at_utc"])
            or type(outcome.get("event_count")) is not int
            or outcome["event_count"] != matched_events[url]
            or (outcome.get("disposition") == "membership_event") != (matched_events[url] > 0)
        ):
            raise ValueError(f"release outcome digest, time or event count differs for {url}")


def _replay_bound_legacy_evidence(
    root: Path, *, units: list[dict[str, Any]], releases: dict[str, dict[str, Any]],
    events: list[dict[str, Any]], anchor: pd.DataFrame, anchor_unit: dict[str, Any],
) -> None:
    pages = sorted((unit for unit in units if unit["role"] == "search_page"), key=lambda unit: unit["page_number"])
    previous_url: str | None = None
    seen_urls: set[str] = set()
    release_dates: dict[str, str] = {}
    closed_date = date(2026, 8, 15)
    for number, unit in enumerate(pages):
        if unit["page_number"] != number:
            raise ValueError("retained search pages are not consecutive")
        announcements, dated_urls = source.parse_search_unit(root, unit)
        source.validate_search_page_overlap(number, dated_urls, previous_url, seen_urls=seen_urls)
        previous_url = dated_urls[-1][1]
        release_dates.update({item.url: item.published_date.isoformat() for item in announcements if item.published_date > closed_date})
    if dated_urls[-1][0] > closed_date or release_dates != {url: unit["published_date"] for url, unit in releases.items()}:
        raise ValueError("retained search pages do not cover the closed cutoff and complete release inventory")

    declared_events = {
        (*_event_key(event), event.get("company"), event.get("sector"), item["source_url"])
        for event in events for item in (event.get("supporting_sources") or [event])
    }
    replayed_events = set()
    for url, unit in releases.items():
        replayed_events.update({
            (item.effective_at_utc.isoformat(), item.action, item.ticker, item.company, item.sector, url)
            for item in parse_sp500_changes(
                source.load_release_html(root, unit), source_url=url, published_date=date.fromisoformat(unit["published_date"]),
                source_sha256=unit["body_sha256"], allow_verified_no_membership_event=True, source_title=unit.get("title", ""),
            )
        })
    if replayed_events != declared_events:
        raise ValueError("derived changes do not match the retained official release bodies")

    raw_anchor = source.parse_constituent_anchor_source(root, anchor_unit)
    identity_columns = ["ticker", "company", "sector", "industry", "cik"]
    normalized_anchor = anchor[identity_columns].assign(ticker=anchor["ticker"].str.replace("-", ".", regex=False))
    if not raw_anchor[identity_columns].equals(normalized_anchor.sort_values("ticker", kind="stable").reset_index(drop=True)):
        raise ValueError("derived anchor does not match the retained independent anchor body")


def _load_observed_evidence(
    root: Path, *, base_membership_sha256: str, closed_events_sha256: str,
) -> dict[str, Any]:
    manifest_raw = (root / "_manifest.json").read_bytes()
    man = _json_object(manifest_raw)
    request_raw = (root / "_request.json").read_bytes()
    request = _json_object(request_raw)
    if man.get("schema") == CURRENT_MANIFEST_SCHEMA:
        return _load_current_observed_evidence(
            root, man=man, request=request, manifest_sha256=bytes_sha256(manifest_raw),
            base_membership_sha256=base_membership_sha256, closed_events_sha256=closed_events_sha256,
        )
    request_digest = request.pop("request_sha256")
    observed_at = parse_utc_timestamp(man.get("observed_at_utc"))
    horizon = date.fromisoformat(man["effective_horizon_date"])
    if (
        man.get("schema") != _RETAINED_MANIFEST_SCHEMA or man.get("status") != "complete"
        or observed_at is None or horizon != observed_at.astimezone(_NY).date()
        or request_digest != json_sha256(request) or man.get("request_sha256") != request_digest
        or request.get("base_membership_table_sha256") != base_membership_sha256
        or request.get("closed_cutoff_date") != "2026-08-15"
        or man.get("closed_cutoff_date") != "2026-08-15"
        or request.get("closed_events_sha256") != closed_events_sha256
    ):
        raise ValueError("snapshot request, closed August parent, or observation horizon does not match")

    sidecar_raw = (root / "memberships.parquet.manifest.json").read_bytes()
    sidecar = _json_object(sidecar_raw)
    units, anchor_bodies = _read_receipts(root, request_digest)
    roles = Counter(unit["role"] for unit in units)
    if (
        roles["anchor"] != 1 or roles["identity_anchor"] != 1 or roles["search_page"] < 1
        or roles["search_page"] != man.get("official_search_page_count")
        or roles["release"] != man.get("new_release_count")
        or max(source.observation_time(unit) for unit in units) != observed_at
    ):
        raise ValueError("snapshot does not have the full search, release, anchor and SEC receipt inventory")
    role_order = {role: i for i, role in enumerate(("search_page", "release", "anchor", "identity_anchor"))}
    if set(roles) - set(role_order):
        raise ValueError("unexpected raw unit role")
    ordered_units = sorted(units, key=lambda unit: (role_order[unit["role"]], unit.get("source_url", unit["unit_id"])))
    # The retained research-lane writer used json.dumps with ASCII escaping.
    units_digest = bytes_sha256(json.dumps(ordered_units, sort_keys=True, separators=(",", ":")).encode())
    if sidecar.get("inputs") != {
        "base_membership_table_sha256": base_membership_sha256,
        "request_sha256": request_digest,
        "observation_unit_set_sha256": units_digest,
    }:
        raise ValueError("membership canonical receipt does not bind the snapshot's complete raw unit inventory")

    artifacts = {key: (root / filename).read_bytes() for key, filename in _ARTIFACTS.items()}
    artifact_digests = {key: bytes_sha256(raw) for key, raw in artifacts.items()}
    for key, filename in _ARTIFACTS.items():
        if key in man and not (
            isinstance(man[key], dict) and man[key].get("path") == filename
            and man[key].get("sha256") == artifact_digests[key]
        ):
            raise ValueError(f"{filename} SHA-256 differs from the snapshot manifest")
    if (
        man.get("membership_sha256") != artifact_digests["membership_artifact"]
        or sidecar.get("artifact_sha256") != artifact_digests["membership_artifact"]
    ):
        raise ValueError("memberships.parquet SHA-256 differs from the snapshot or canonical receipt")

    memberships = pd.read_parquet(BytesIO(artifacts["membership_artifact"]))
    anchor = pd.read_csv(BytesIO(artifacts["anchor_artifact"]), dtype=str)
    events = json.loads(artifacts["event_artifact"])
    pending = json.loads(artifacts["pending_artifact"])
    outcomes = json.loads(artifacts["outcome_artifact"])
    if (
        not all(isinstance(items, list) and all(isinstance(item, dict) for item in items) for items in (events, pending, outcomes))
        or len(events) != man.get("observed_event_count") or len(pending) != man.get("pending_change_count")
        or len(outcomes) != man.get("new_release_count") or len(anchor) != man.get("anchor_constituent_count")
        or len(memberships) != man.get("membership_intervals") or len(memberships) != sidecar.get("rows")
        or int(memberships["security_id"].nunique()) != man.get("security_count")
        or int(memberships["ticker"].nunique()) != man.get("ticker_count")
    ):
        raise ValueError("required membership, anchor, event, release or pending counts differ")
    releases = {unit["source_url"]: unit for unit in units if unit["role"] == "release"}
    if len(releases) != roles["release"]:
        raise ValueError("release receipt URLs are duplicated")
    _check_event_evidence(events, pending, outcomes, releases, observed_at.isoformat())
    sec_unit = next(unit for unit in units if unit["role"] == "identity_anchor")
    anchor_unit = next(unit for unit in units if unit["role"] == "anchor")
    if sec_unit.get("final_url") != source.SEC_IDENTITY_URL or anchor_unit.get("final_url") != source.ANCHOR_URL:
        raise ValueError("anchor or SEC identity URL differs from the retained authority")
    pinned_manifest = (root / "_authority.json").is_file()
    authority_sha256 = None
    if pinned_manifest:
        authority_raw = (root / "_authority.json").read_bytes()
        authority = _json_object(authority_raw)
        if (
            authority.get("state") != "observed_membership_complete"
            or authority.get("artifact") != "_manifest.json"
            or authority.get("artifact_sha256") != bytes_sha256(manifest_raw)
            or authority.get("request_sha256") != request_digest
        ):
            raise ValueError("observed snapshot authority does not bind its manifest and request")
        authority_sha256 = bytes_sha256(authority_raw)
    artifacts_bound = pinned_manifest and all(key in man for key in _ARTIFACTS)
    if artifacts_bound:
        _replay_bound_legacy_evidence(root, units=units, releases=releases, events=events, anchor=anchor, anchor_unit=anchor_unit)

    return {
        "manifest": man,
        "manifest_sha256": bytes_sha256(manifest_raw),
        "request_sha256": request_digest,
        "authority_sha256": authority_sha256,
        "membership_manifest_sha256": bytes_sha256(sidecar_raw),
        "raw_unit_set_sha256": units_digest,
        "artifact_sha256s": artifact_digests,
        # Retained legacy snapshots are usable to explain historical timing. They lack the
        # artifact pins required for a live-eligible decision.
        "artifacts_bound": artifacts_bound,
        "observed_at_utc": observed_at,
        "effective_horizon_date": horizon,
        "release_outcomes": outcomes,
        "observed_events": events,
        "pending_changes": pending,
        "anchor_df": anchor,
        "memberships_df": memberships,
        "sec_identity_anchor_sha256": sec_unit["body_sha256"],
        "sec_identity": _json_object(
            decode_spglobal_http_entity(anchor_bodies["identity_anchor"], sec_unit.get("content_encoding") or ""),
        ),
    }


def _load_current_observed_evidence(
    root: Path, *, man: dict[str, Any], request: dict[str, Any], manifest_sha256: str,
    base_membership_sha256: str, closed_events_sha256: str,
) -> dict[str, Any]:
    verified = load_observed_sp500_membership_authority(root)
    if (
        request.get("base_membership_table_sha256") != base_membership_sha256
        or request.get("closed_cutoff_date") != "2026-08-15"
        or file_sha256(Path(request["closed_event_directory"]) / "events.json") != closed_events_sha256
        or verified.manifest != man or file_sha256(root / "_manifest.json") != manifest_sha256
    ):
        raise ValueError("snapshot does not descend from the verified closed August membership and events")
    sec_unit = next(unit for unit in man["raw_units"] if unit["role"] == "identity_anchor")
    artifacts = {key: (root / filename).read_bytes() for key, filename in _ARTIFACTS.items() if key != "membership_artifact"}
    artifact_digests = {key: man[key]["sha256"] for key in _ARTIFACTS}
    if any(bytes_sha256(raw) != artifact_digests[key] for key, raw in artifacts.items()):
        raise ValueError("an observed evidence artifact changed during verification")
    sec_body = source.load_observation_body(root, sec_unit)
    return {
        "manifest": man,
        "manifest_sha256": manifest_sha256,
        "request_sha256": request["request_sha256"],
        "authority_sha256": verified.parent["authority_sha256"],
        "membership_manifest_sha256": man["membership_manifest_sha256"],
        "raw_unit_set_sha256": man["raw_unit_set_sha256"],
        "artifact_sha256s": artifact_digests,
        "artifacts_bound": True,
        "observed_at_utc": source.parse_utc_timestamp(man["observed_at_utc"]),
        "effective_horizon_date": date.fromisoformat(man["effective_horizon_date"]),
        "release_outcomes": json.loads(artifacts["outcome_artifact"]),
        "observed_events": json.loads(artifacts["event_artifact"]),
        "pending_changes": json.loads(artifacts["pending_artifact"]),
        "anchor_df": pd.read_csv(BytesIO(artifacts["anchor_artifact"]), dtype=str),
        "memberships_df": verified.memberships,
        "sec_identity_anchor_sha256": sec_unit["body_sha256"],
        "sec_identity": _json_object(decode_spglobal_http_entity(sec_body, sec_unit.get("content_encoding") or "")),
    }
