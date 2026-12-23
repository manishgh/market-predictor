"""Canonical Finviz auth-token redaction and Finviz Elite news CSV parsing."""

from __future__ import annotations

import re
from typing import Final
from urllib.parse import urlsplit, urlunsplit

MARKET_TIMEZONE: Final[str] = "America/New_York"


def redact_url_query(url: str) -> str:
    """Replace the entire query string of ``url`` with ``<REDACTED>``."""
    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "<REDACTED>", parts.fragment))


def redact_finviz_auth(value: object, token: str | None = None) -> str:
    """Scrub ``auth=`` query tokens and explicit secret strings from transport errors or URLs."""
    text = re.sub(r"(?i)(auth=)[^&\s\"']+", r"\1<REDACTED>", str(value))
    if token:
        text = text.replace(token, "<REDACTED>")
    return text


__all__ = ["MARKET_TIMEZONE", "redact_finviz_auth", "redact_url_query"]
