"""Compressed per-issuer SEC company-facts projections retained between Stage 2a builds.

Each issuer's full ``company_facts.json`` is parsed once per build loop iteration. Anything that must outlive that
iteration (the slim classify/numeric subsets reused by later horizons, and the ``NEEDED_UNITS`` rows used by the
quality build) is kept only as zlib-compressed compact JSON bytes and decoded on use, so no parsed payload objects
stay pinned in the Python heap across ~2,000 issuers. JSON round-trips the parsed SEC values exactly (str, int,
float via shortest repr, bool, null), so decoded data equals the original projection and every causal
``filed``/``end`` filter is still applied by the unchanged consumers at each decision date.
"""

from __future__ import annotations

import json
import zlib
from typing import Any, Final

_COMPRESSION_LEVEL: Final[int] = 1


def compress_facts(document: Any) -> bytes:
    """Encode a JSON-compatible facts projection as compact, zlib-compressed bytes."""
    return zlib.compress(json.dumps(document, separators=(",", ":")).encode("utf-8"), _COMPRESSION_LEVEL)


def decompress_facts(blob: bytes) -> Any:
    """Decode bytes produced by :func:`compress_facts` back to the identical JSON structure."""
    return json.loads(zlib.decompress(blob).decode("utf-8"))


def compress_slim_facts(slim_classify: dict[str, Any] | None, slim_numeric: dict[str, Any] | None) -> bytes:
    """Encode the ``(classify, numeric)`` pair from ``_slim_company_facts_for_date_queries``."""
    return compress_facts([slim_classify, slim_numeric])


def decompress_slim_facts(blob: bytes) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Decode a pair encoded by :func:`compress_slim_facts`."""
    slim_classify, slim_numeric = decompress_facts(blob)
    return slim_classify, slim_numeric


__all__ = ["compress_facts", "compress_slim_facts", "decompress_facts", "decompress_slim_facts"]
