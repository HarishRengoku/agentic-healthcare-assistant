"""In-memory TTL cache and PII sanitizer utilities for external clinical API tools."""

from __future__ import annotations

import re
import threading
import time
from typing import Any


class TTLCache:
    """Thread-safe in-memory TTL cache for clinical API responses."""

    def __init__(self, ttl_seconds: float = 1800.0, max_entries: int = 256) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._store: dict[str, tuple[float, Any]] = {}
        self._lock = threading.RLock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            expires_at, value = item
            if time.monotonic() > expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            if len(self._store) >= self.max_entries:
                oldest_key = min(self._store.items(), key=lambda kv: kv[1][0])[0]
                self._store.pop(oldest_key, None)
            self._store[key] = (time.monotonic() + self.ttl_seconds, value)


_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+?\d[\d\-\s().]{7,}\d)")


def sanitize_outbound_query(text: str, forbidden_terms: list[str] | None = None) -> str:
    """Strip emails, phone numbers, and explicit patient identifiers before external API calls."""
    cleaned = _EMAIL_RE.sub("", text)
    cleaned = _PHONE_RE.sub("", cleaned)
    if forbidden_terms:
        for term in forbidden_terms:
            if term and len(term.strip()) >= 2:
                cleaned = re.sub(re.escape(term.strip()), "", cleaned, flags=re.IGNORECASE)
    return " ".join(cleaned.split())

