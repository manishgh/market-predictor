"""HTTP capture, CSRF-leak screening, and pinned checkpoint replay for ICTax sources."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from market_predictor.collection.http_records import http_response_from_record, http_response_record
from market_predictor.collection.ictax.models import (
    HTML_URL,
    MAXIMUM_RESPONSE_BYTES,
    SCHEMA,
    SESSION_URL,
    STRUCTURED_URL,
    ICTaxArchiveRequest,
    RetainedTaxPair,
    TaxFund,
    detail_request,
)
from market_predictor.core.errors import DataReadinessError, MemoryBudgetError
from market_predictor.core.runtime_memory import guard as default_guard
from market_predictor.evidence.contracts import SourcePin
from market_predictor.evidence.hashing import bytes_sha256, file_sha256
from market_predictor.evidence.io import read_json_object, write_json_object
from market_predictor.evidence.paths import EvidencePaths
from market_predictor.evidence.publication import (
    NON_ACTIONABLE_RESEARCH_FLAGS,
    publish_immutable_artifact,
)
from market_predictor.sources.http import HttpClient


def read_pinned_source(
    root: Path,
    pin: SourcePin,
    pins: dict[str, str],
    maximum: int = MAXIMUM_RESPONSE_BYTES,
    *,
    paths: EvidencePaths | None = None,
) -> bytes:
    """Read a repository-contained ICTax file and verify its byte budget and SHA-256 digest."""
    paths = paths or EvidencePaths(root)
    path = paths.read(pin.path)
    if path.stat().st_size > maximum:
        raise DataReadinessError("ICTax pinned source hash or byte bound differs")
    raw = path.read_bytes()
    if len(raw) > maximum or bytes_sha256(raw) != pin.sha256:
        raise DataReadinessError("ICTax pinned source hash or byte bound differs")
    pins[str(paths.identity(path))] = pin.sha256
    return raw


def parse_strict_ictax_json(raw: bytes) -> dict[str, Any]:
    """Decode an ICTax JSON object while rejecting duplicate keys and non-finite constants."""
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON field")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=lambda _v: _invalid_constant())
    if not isinstance(value, dict):
        raise ValueError("ICTax response is not an object")
    return value


def _invalid_constant() -> None:
    raise ValueError("nonfinite JSON field")


def _contains_token(value: object, token: str) -> bool:
    if isinstance(value, str):
        return token in value
    if isinstance(value, dict):
        return any(_contains_token(key, token) or _contains_token(item, token) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_contains_token(item, token) for item in value)
    return False


def _unsafe_response(body: bytes, metadata: dict[str, object], token: str) -> bool:
    if token.encode("utf-8") in body or _contains_token(metadata, token):
        return True
    try:
        # Preserve duplicate object members during screening, even though the
        # source parser subsequently refuses them as malformed source evidence.
        return _contains_token(json.loads(body, object_pairs_hook=lambda pairs: pairs), token)
    except (ValueError, UnicodeError):
        return False


def _validate_capture_clock(value: object) -> None:
    if not isinstance(value, str):
        raise DataReadinessError("ICTax capture clock missing")
    try:
        clock = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise DataReadinessError("ICTax capture clock invalid") from exc
    if clock.utcoffset() is None or clock > datetime.now(UTC):
        raise DataReadinessError("ICTax capture clock must be aware and not in the future")


def pin_artifact_path(root: Path, path: Path, *, paths: EvidencePaths | None = None) -> dict[str, str]:
    """Build a relative POSIX path + SHA-256 pin dictionary for a file inside ``root``."""
    paths = paths or EvidencePaths(root)
    return {"path": paths.relative(path).as_posix(), "sha256": file_sha256(paths.read(path))}


def load_archived_directory(
    root: Path, directory: Path, pins: dict[str, str], *, paths: EvidencePaths | None = None
) -> dict[str, Any]:
    """Load and SHA-256 verify a staged ICTax checkpoint directory and all declared files."""
    paths = paths or EvidencePaths(root)
    manifest = paths.read_child(directory, "_manifest.json")
    payload = parse_strict_ictax_json(
        read_pinned_source(root, SourcePin(**pin_artifact_path(root, manifest, paths=paths)), pins, paths=paths)
    )
    files = payload.get("files")
    if not isinstance(files, dict):
        raise DataReadinessError("ICTax archive file inventory missing")
    for name, digest in files.items():
        if Path(name).name != name:
            raise DataReadinessError("ICTax checkpoint file path differs")
        read_pinned_source(
            root,
            SourcePin(path=paths.relative(directory / name).as_posix(), sha256=digest),
            pins,
            paths=paths,
        )
    return payload


def read_capture_checkpoint(
    root: Path,
    directory: Path,
    url: str,
    request: dict[str, Any],
    job_sha256: str,
    pins: dict[str, str],
    *,
    paths: EvidencePaths | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Replay and verify one archived ICTax HTTP capture directory."""
    paths = paths or EvidencePaths(root)
    unit = load_archived_directory(root, directory, pins, paths=paths)
    if (
        unit.get("schema") != SCHEMA + ".capture"
        or unit.get("job_sha256") != job_sha256
        or unit.get("url") != url
        or unit.get("request") != request
    ):
        raise DataReadinessError("ICTax capture request identity differs")
    if unit.get("status") == "transport_error":
        if unit["files"] or not isinstance(unit.get("error_type"), str):
            raise DataReadinessError("ICTax transport failure checkpoint differs")
        return unit, None
    if unit.get("status") != "response_archived" or set(unit["files"]) != {"response.bin", "receipt.json"}:
        raise DataReadinessError("ICTax response checkpoint differs")
    body = paths.read_child(directory, "response.bin").read_bytes()
    receipt = read_json_object(paths.read_child(directory, "receipt.json"))
    response = http_response_from_record(receipt, body)
    if (
        receipt.get("url") != url
        or receipt.get("method") != "POST"
        or receipt.get("request") != request
        or receipt.get("sha256") != response.sha256
        or receipt.get("bytes") != len(body)
        or response.requested_url != url
        or response.final_url != url
        or response.redirect_chain
        or response.content_encoding not in (None, "", "identity")
    ):
        raise DataReadinessError("ICTax receipt/request/transport binding differs")
    _validate_capture_clock(receipt.get("retrieved_at"))
    if receipt.get("retrieved_at") != receipt.get("retrieved_at_utc"):
        raise DataReadinessError("ICTax response capture clocks differ")
    unit["source"] = {
        "body": pin_artifact_path(root, directory / "response.bin", paths=paths),
        "receipt": pin_artifact_path(root, directory / "receipt.json", paths=paths),
    }
    if response.status_code != 200:
        unit["gap_reason"] = f"http_status_{response.status_code}"
        return unit, None
    try:
        return unit, parse_strict_ictax_json(body)
    except (ValueError, UnicodeError):
        unit["gap_reason"] = "invalid_response_json"
        return unit, None


class AnonymousICTaxSession:
    """Ephemeral anonymous CSRF session holder; tokens are never persisted to disk."""

    def __init__(
        self,
        client: HttpClient,
        policy: ICTaxArchiveRequest,
        *,
        memory_guard: Callable[[str], None] = default_guard,
    ) -> None:
        self.client = client
        self.policy = policy
        self.memory_guard = memory_guard
        self.token: str | None = None

    def headers(self) -> dict[str, str]:
        if self.token is None:
            self.memory_guard("ICTax anonymous session")
            response = self.client.get_bytes_with_metadata(
                SESSION_URL,
                retries=self.policy.retry_attempts,
                pause=self.policy.pause_seconds,
                maximum_body_bytes=MAXIMUM_RESPONSE_BYTES,
                allow_redirects=False,
            )
            if (
                response.status_code != 200
                or response.final_url != SESSION_URL
                or response.content_encoding not in (None, "", "identity")
            ):
                raise RuntimeError("ICTax session unavailable")
            payload = parse_strict_ictax_json(response.body)
            data = payload.get("data")
            token = data.get("csrfToken") if isinstance(data, dict) else None
            if payload.get("status") != "SUCCESS" or not isinstance(token, str) or not token or len(token) > 4096:
                raise RuntimeError("ICTax anonymous session missing token")
            self.token = token
        return {"X-CSRF-TOKEN": self.token, "Accept": "application/json"}


def capture_or_replay_endpoint(
    root: Path,
    directory: Path,
    url: str,
    request: dict[str, Any],
    job_sha256: str,
    session: AnonymousICTaxSession,
    pins: dict[str, str],
    *,
    memory_guard: Callable[[str], None] = default_guard,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Capture one ICTax POST endpoint atomically if absent, then replay and verify it."""
    if not directory.exists():
        memory_guard("ICTax source request")
        report: dict[str, Any] = {
            "schema": SCHEMA + ".capture",
            "job_sha256": job_sha256,
            "url": url,
            "request": request,
            **NON_ACTIONABLE_RESEARCH_FLAGS,
        }
        try:
            response = session.client.post_bytes_with_metadata(
                url,
                payload=request,
                headers=session.headers(),
                retries=session.policy.retry_attempts,
                pause=session.policy.pause_seconds,
                maximum_body_bytes=MAXIMUM_RESPONSE_BYTES,
                allow_redirects=False,
                raise_for_status=False,
            )
        except MemoryBudgetError:
            raise
        except (OSError, ValueError, RuntimeError) as exc:
            # Exception text can contain headers/session payloads. Persist only its type.
            report.update(status="transport_error", error_type=type(exc).__name__)
            publish_immutable_artifact(directory, report, pins, memory_guard=memory_guard)
        else:
            token = session.token
            if response.content_encoding not in (None, "", "identity") or (
                token is not None and _unsafe_response(response.body, http_response_record(response), token)
            ):
                report.update(status="transport_error", error_type="UnsafeSessionResponse")
                publish_immutable_artifact(directory, report, pins, memory_guard=memory_guard)
                return read_capture_checkpoint(root, directory, url, request, job_sha256, pins)
            report["status"] = "response_archived"
            receipt = {
                **http_response_record(response),
                "url": url,
                "method": "POST",
                "request": request,
                "sha256": response.sha256,
                "bytes": len(response.body),
                "retrieved_at": response.retrieved_at_utc.isoformat(),
            }

            def save(path: Path) -> None:
                (path / "response.bin").write_bytes(response.body)
                write_json_object(path / "receipt.json", receipt)

            publish_immutable_artifact(directory, report, pins, save, memory_guard=memory_guard)
    return read_capture_checkpoint(root, directory, url, request, job_sha256, pins)


def extract_unique_valor(payload: dict[str, Any] | None, isin: str) -> int | None:
    """Extract the unique ICTax valor number ``vn`` matching ``isin``, or None when absent."""
    if payload is None:
        return None
    records = payload.get("security")
    if records is None or (records == [] and payload.get("total") == 0):
        return None
    if (
        not isinstance(records, list)
        or len(records) != 1
        or payload.get("total") != 1
        or payload.get("count") != 1
        or not isinstance(records[0], dict)
        or records[0].get("isin") != isin
    ):
        raise DataReadinessError("ICTax lookup does not uniquely identify requested ISIN")
    valor = records[0].get("vn")
    if type(valor) is not int or valor <= 0:
        raise DataReadinessError("ICTax lookup valor identity differs")
    return valor


def check_detail_payload_status(payload: dict[str, Any] | None, request: dict[str, Any], *, html: bool) -> str | None:
    """Return None when an ICTax detail response is valid for ``request``, else a gap code."""
    if payload is None:
        return "response_unavailable"
    if payload.get("status") != "SUCCESS" or payload.get("error") is not None:
        return "provider_response_unsuccessful"
    data = payload.get("data")
    if not isinstance(data, dict):
        return "response_data_missing"
    if html:
        return None if isinstance(data.get("html"), str) and data["html"] else "gross_context_missing"
    calculation = data.get("calculation")
    if not isinstance(calculation, dict):
        return "calculation_missing"
    if any(calculation.get(name) != request[name] for name in ("isin", "valorNumber", "referenceDate", "language")):
        raise DataReadinessError("ICTax response security/year identity differs")
    return None


def verify_retained_pair(
    root: Path, pair: RetainedTaxPair, fund: TaxFund, pins: dict[str, str], *, paths: EvidencePaths | None = None
) -> dict[str, Any]:
    """Verify a previously captured ICTax structured/HTML pair without inventing missing receipt fields."""
    captured: dict[str, dict[str, Any]] = {}
    requests: list[dict[str, Any]] = []
    has_http_status: list[bool] = []
    for name, source, url in (("structured", pair.structured, STRUCTURED_URL), ("gross_context", pair.gross_context, HTML_URL)):
        raw = read_pinned_source(root, source.body, pins, paths=paths)
        receipt = parse_strict_ictax_json(read_pinned_source(root, source.receipt, pins, paths=paths))
        if (
            receipt.get("url") != url
            or receipt.get("method") != "POST"
            or receipt.get("sha256") != source.body.sha256
            or receipt.get("bytes") != len(raw)
            or receipt.get("status_code", 200) != 200
        ):
            raise DataReadinessError("retained ICTax receipt binding differs")
        _validate_capture_clock(receipt.get("retrieved_at"))
        request = receipt.get("request")
        if not isinstance(request, dict) or type(request.get("valorNumber")) is not int or request["valorNumber"] <= 0:
            raise DataReadinessError("retained ICTax request identity missing")
        if request != detail_request(fund, pair.year, request["valorNumber"]):
            raise DataReadinessError("retained ICTax request year/security differs")
        if check_detail_payload_status(parse_strict_ictax_json(raw), request, html=name == "gross_context") is not None:
            raise DataReadinessError("retained ICTax source was not successful")
        requests.append(request)
        has_http_status.append("status_code" in receipt)
        captured[name] = source.model_dump()
    if requests[0] != requests[1]:
        raise DataReadinessError("retained ICTax pair requests differ")
    return {
        "symbol": fund.symbol,
        "isin": fund.isin,
        "year": pair.year,
        "status": "retained_sources_verified",
        "request": requests[0],
        "sources": captured,
        "transport_status_basis": (
            "original_receipts_http_status" if all(has_http_status) else "original_legacy_receipts_no_http_status"
        ),
    }


__all__ = [
    "AnonymousICTaxSession",
    "capture_or_replay_endpoint",
    "check_detail_payload_status",
    "extract_unique_valor",
    "load_archived_directory",
    "parse_strict_ictax_json",
    "pin_artifact_path",
    "read_capture_checkpoint",
    "read_pinned_source",
    "verify_retained_pair",
]
