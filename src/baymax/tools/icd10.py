"""NIH ClinicalTables ICD-10-CM standardized diagnosis code lookup."""

from __future__ import annotations

import logging

import httpx

from baymax.config import Settings, get_settings
from baymax.schemas import ICD10Code
from baymax.tools._common import TTLCache, sanitize_outbound_query

logger = logging.getLogger(__name__)

ICD10_API_URL = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search"


class ICD10Client:
    """Resolves clinical condition names to standardized ICD-10-CM codes."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self._cache = TTLCache(ttl_seconds=86400.0)

    def lookup(self, condition: str, max_results: int = 3) -> list[ICD10Code]:
        clean = sanitize_outbound_query(condition)
        if not clean:
            return []

        cache_key = f"icd10:{clean.lower()}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        params = {
            "sf": "code,name",
            "terms": clean,
            "maxList": max_results,
        }
        try:
            client = self._http_client or httpx.Client(timeout=self.settings.http_timeout_seconds)
            close_after = self._http_client is None
            try:
                resp = client.get(ICD10_API_URL, params=params)
                resp.raise_for_status()
                payload = resp.json()
                # ClinicalTables format: [total, codes, extra, [[code, name], ...]]
                pairs = payload[3] if isinstance(payload, list) and len(payload) >= 4 else []
                codes = [
                    ICD10Code(code=str(pair[0]), description=str(pair[1]))
                    for pair in pairs
                    if isinstance(pair, list) and len(pair) >= 2
                ]
                self._cache.set(cache_key, codes)
                return codes
            finally:
                if close_after:
                    client.close()
        except Exception as exc:
            logger.warning("ICD-10 lookup failed for %r: %s", clean, exc)
            return []

    def resolve_best_code(self, condition: str) -> str:
        """Return best-matching ICD-10 disease code (preferring primary clinical codes over Z-screening codes)."""
        hits = self.lookup(condition, max_results=10)
        if not hits:
            return ""
        non_z = [h for h in hits if not h.code.upper().startswith("Z")]
        pool = non_z or hits
        cond_low = condition.strip().lower()
        # Prefer descriptions that directly start with the condition name (e.g. 'Pneumonia, unspecified' over 'Typhoid pneumonia')
        exact_prefix = [h for h in pool if h.description.lower().startswith(cond_low)]
        if exact_prefix:
            unspec = [h for h in exact_prefix if "unspecified" in h.description.lower()]
            return unspec[0].code if unspec else exact_prefix[0].code
        return pool[0].code

