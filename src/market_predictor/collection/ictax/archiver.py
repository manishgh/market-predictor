"""Resumable ICTax archival collection orchestration and immutable archive verification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from market_predictor.collection.ictax.capture import (
    AnonymousICTaxSession,
    capture_or_replay_endpoint,
    check_detail_payload_status,
    extract_unique_valor,
    load_archived_directory,
    parse_strict_ictax_json,
    pin_artifact_path,
    read_capture_checkpoint,
    read_pinned_source,
    verify_retained_pair,
)
from market_predictor.collection.ictax.models import (
    HTML_URL,
    MAXIMUM_REQUEST_BYTES,
    SCHEMA,
    SEARCH_URL,
    STRUCTURED_URL,
    ICTaxArchiveRequest,
    detail_request,
)
from market_predictor.core.errors import DataReadinessError
from market_predictor.core.runtime_memory import guard
from market_predictor.evidence.contracts import SourcePin
from market_predictor.evidence.hashing import file_sha256, json_sha256
from market_predictor.evidence.io import inside, read_json_object, write_json_object
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.evidence.publication import (
    NON_ACTIONABLE_RESEARCH_FLAGS,
    publish_immutable_artifact,
)
from market_predictor.heavy_jobs import heavy_job_lease, heavy_job_runtime_dir
from market_predictor.sources import http as http_source
from market_predictor.sources.http import HttpClient


def _implementation_paths() -> tuple[Path, ...]:
    return (
        Path(__file__).resolve(),
        Path(__file__).with_name("capture.py").resolve(),
        Path(__file__).with_name("models.py").resolve(),
        Path(http_source.__file__).resolve(),
    )


def _read_request_policy(
    root: Path, path: Path, digest: str, pins: dict[str, str], *, paths: EvidencePaths | None = None
) -> ICTaxArchiveRequest:
    paths = paths or EvidencePaths(root)
    pin = SourcePin(path=paths.relative(path).as_posix(), sha256=digest)
    raw = read_pinned_source(root, pin, pins, MAXIMUM_REQUEST_BYTES, paths=paths)
    return ICTaxArchiveRequest.model_validate_json(raw)


def _collect_or_replay_records(
    root: Path,
    output: Path,
    policy: ICTaxArchiveRequest,
    job_sha256: str,
    pins: dict[str, str],
    session: AnonymousICTaxSession | None = None,
    *,
    paths: EvidencePaths | None = None,
) -> list[dict[str, Any]]:
    def capture(directory: Path, url: str, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        if session is None:
            return read_capture_checkpoint(root, directory, url, request, job_sha256, pins, paths=paths)
        return capture_or_replay_endpoint(
            root, directory, url, request, job_sha256, session, pins, memory_guard=guard
        )

    retained = {(p.symbol, p.year): p for p in policy.retained}
    rows: list[dict[str, Any]] = []
    for fund in policy.funds:
        lookup: tuple[Path, int | None] | None = None
        for year in fund.years:
            guard("ICTax fund-year checkpoint")
            if (fund.symbol, year) in retained:
                rows.append(verify_retained_pair(root, retained[fund.symbol, year], fund, pins, paths=paths))
                continue
            if lookup is None or lookup[1] is None:
                search = {"max": 100, "fetch": 10, "offset": 0, "isin": fund.isin, "year": year, "lang": "en"}
                lookup_directory = output / "lookups" / fund.isin / str(year)
                _, payload = capture(lookup_directory, SEARCH_URL, search)
                lookup = lookup_directory, extract_unique_valor(payload, fund.isin)
            lookup_directory, valor = lookup
            row: dict[str, Any] = {
                "symbol": fund.symbol,
                "isin": fund.isin,
                "year": year,
                "lookup": pin_artifact_path(root, lookup_directory / "_manifest.json", paths=paths),
            }
            if valor is None:
                rows.append({**row, "status": "source_gap", "reasons": ["lookup_unavailable"]})
                continue
            detail = detail_request(fund, year, valor)
            sources: dict[str, Any] = {}
            gaps: list[str] = []
            for name, url in (("structured", STRUCTURED_URL), ("gross_context", HTML_URL)):
                archived, payload = capture(output / "units" / f"{fund.symbol}-{year}" / name, url, detail)
                sources[name] = archived.get("source")
                reason = check_detail_payload_status(payload, detail, html=name == "gross_context")
                if reason:
                    gaps.append(name + ":" + str(archived.get("gap_reason", archived.get("error_type", reason))))
            rows.append(
                {
                    **row,
                    "status": "source_gap" if gaps else "responses_archived",
                    "request": detail,
                    "sources": sources,
                    "reasons": gaps,
                }
            )
    return rows


def collect_ictax_archive(
    *, root: Path, request: Path, request_sha256: str, output: Path, client: HttpClient | None = None
) -> dict[str, Any]:
    """Archive requested fund-years serially; failures never admit currency facts."""
    root = root.resolve()
    request, output = inside(root, request), inside(root, output)
    with heavy_job_lease("collect-ictax-distribution-sources", runtime_dir=root / heavy_job_runtime_dir()):
        guard("ICTax archive inputs")
        if (output / "final").exists():
            raise FileExistsError("completed ICTax archive is immutable")
        pins: dict[str, str] = {}
        policy = _read_request_policy(root, request, request_sha256, pins)
        for path in _implementation_paths():
            pins[str(path.resolve())] = file_sha256(path)
        job = {
            "schema": SCHEMA + ".job",
            "request": pin_artifact_path(root, request),
            "policy": policy.model_dump(mode="json", by_alias=True),
            "implementation": dict(pins),
        }
        job_sha256 = json_sha256(job)
        output.mkdir(parents=True, exist_ok=True)
        job_path = output / "_job.json"
        if job_path.exists():
            if read_json_object(job_path) != job:
                raise DataReadinessError("ICTax resume request or implementation differs")
        else:
            write_json_object(job_path, job)
        pins[str(job_path)] = file_sha256(job_path)
        owned_client = client is None
        transport = client or HttpClient(
            timeout=policy.timeout_seconds, before_request=lambda: guard("ICTax HTTP attempt")
        )
        session = AnonymousICTaxSession(transport, policy, memory_guard=guard)
        try:
            rows = _collect_or_replay_records(root, output, policy, job_sha256, pins, session)
        finally:
            session.token = None
            if owned_client:
                transport.session.close()
        report = {
            "schema": SCHEMA,
            "status": "archive_complete_with_gaps" if any(r["status"] == "source_gap" for r in rows) else "archive_complete",
            "job_sha256": job_sha256,
            "job": pin_artifact_path(root, job_path),
            "requested_fund_years": len(rows),
            "source_gap_fund_years": sum(r["status"] == "source_gap" for r in rows),
            "retained_fund_years": len(policy.retained),
            "source_files": pins,
            "availability_basis": "actual_capture_only_no_historical_backdating",
            **NON_ACTIONABLE_RESEARCH_FLAGS,
        }
        return publish_immutable_artifact(
            output / "final",
            report,
            pins,
            lambda path: write_json_object(path / "records.json", {"records": rows}),
            memory_guard=guard,
        )


def verify_ictax_archive(
    *, root: Path, manifest: Path, manifest_sha256: str, paths: EvidencePaths | None = None
) -> dict[str, Any]:
    """Verify immutable request, response bytes and receipts without admitting events."""
    root = root.resolve()
    paths = paths or EvidencePaths(root)
    with heavy_job_lease("verify-ictax-distribution-sources", runtime_dir=paths.project_root / heavy_job_runtime_dir()):
        guard("ICTax archive verification")
        manifest = paths.read(manifest)
        pins: dict[str, str] = {}
        report = parse_strict_ictax_json(
            read_pinned_source(
                root,
                SourcePin(path=paths.relative(manifest).as_posix(), sha256=manifest_sha256),
                pins,
                paths=paths,
            )
        )
        if report.get("schema") != SCHEMA or report.get("status") not in {"archive_complete", "archive_complete_with_gaps"}:
            raise DataReadinessError("not a completed ICTax archive")
        source_files = report.get("source_files")
        if not isinstance(source_files, dict):
            raise DataReadinessError("ICTax source inventory missing")
        for name, digest in source_files.items():
            guard("ICTax source verification")
            read_pinned_source(root, SourcePin(path=name, sha256=digest), pins, MAXIMUM_REQUEST_BYTES, paths=paths)
        load_archived_directory(root, manifest.parent, pins, paths=paths)
        records = read_json_object(paths.read_child(manifest.parent, "records.json")).get("records")
        if not isinstance(records, list) or len(records) != report.get("requested_fund_years"):
            raise DataReadinessError("ICTax fund-year accounting differs")
        output = manifest.parent.parent
        job = read_json_object(paths.read_child(output, "_job.json"))
        if (
            json_sha256(job) != report.get("job_sha256")
            or job.get("schema") != SCHEMA + ".job"
            or report.get("job") != pin_artifact_path(root, output / "_job.json", paths=paths)
        ):
            raise DataReadinessError("ICTax archive job hash differs")
        request_pin = SourcePin.model_validate(job["request"])
        policy = _read_request_policy(root, paths.read(request_pin.path), request_pin.sha256, pins, paths=paths)
        if policy.model_dump(mode="json", by_alias=True) != job.get("policy"):
            raise DataReadinessError("ICTax archive policy differs from pinned request")
        expected = _collect_or_replay_records(root, output, policy, report["job_sha256"], pins, paths=paths)
        if (
            records != expected
            or report.get("retained_fund_years") != len(policy.retained)
            or report.get("source_gap_fund_years") != sum(r["status"] == "source_gap" for r in expected)
            or any(report.get(key) is not False for key in NON_ACTIONABLE_RESEARCH_FLAGS)
            or report.get("status")
            != ("archive_complete_with_gaps" if any(r["status"] == "source_gap" for r in expected) else "archive_complete")
        ):
            raise DataReadinessError("ICTax replayed fund-year records differ")
        return {**report, "records": records}


__all__ = [
    "collect_ictax_archive",
    "verify_ictax_archive",
]
