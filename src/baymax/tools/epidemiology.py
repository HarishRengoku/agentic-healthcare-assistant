"""Authoritative regional epidemiological intelligence & clinical evidence router."""

from __future__ import annotations

import logging
from datetime import datetime

from baymax.tools._common import TTLCache, sanitize_outbound_query
from baymax.tools.medical_research import MedicalResearchClient

logger = logging.getLogger(__name__)


class EpidemiologyClient:
    """Queries WHO DON official API, Europe PMC, and trusted clinical authorities (no raw web junk)."""

    def __init__(self, research: MedicalResearchClient | None = None) -> None:
        self._cache = TTLCache(ttl_seconds=3600.0)
        self.research = research or MedicalResearchClient()

    def search_regional_context(
        self,
        region: str,
        symptoms: str = "",
        max_results_per_query: int = 3,
    ) -> str:
        clean_region = sanitize_outbound_query(region)
        if not clean_region:
            return "No geographic region specified."

        clean_symptoms = sanitize_outbound_query(symptoms)[:100]
        current_year = datetime.now().year
        cache_key = f"epi:{clean_region.lower()}:{clean_symptoms.lower()}:{current_year}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        sections: list[str] = []

        # 1. Official WHO Disease Outbreak News JSON API
        who_hits = self.research.search_who_outbreaks(
            region=clean_region,
            disease=clean_symptoms,
            limit=max_results_per_query,
        )
        if who_hits:
            lines = [f"- [WHO DON {h['date']}] {h['title']}: {h['summary']} ({h['url']})" for h in who_hits]
            sections.append("WHO Disease Outbreak News:\n" + "\n".join(lines))

        # 2. Peer-reviewed regional endemic / outbreak literature via Europe PMC
        epmc_query = f"({clean_region}) AND ({clean_symptoms or 'endemic infectious disease outbreak'})"
        epmc_hits = self.research.search_europe_pmc(epmc_query, max_results=max_results_per_query)
        if epmc_hits:
            lines = [
                f"- [EuropePMC {h['year']}] {h['title']} [{h['journal']}]: {h['abstract'][:240]} ({h['url']})"
                for h in epmc_hits
            ]
            sections.append("Regional Peer-Reviewed Epidemiology (Europe PMC):\n" + "\n".join(lines))

        # 3. Domain-scoped secondary fallback ONLY if official APIs returned sparse hits
        if not sections:
            scoped_q = (
                f"site:who.int OR site:cdc.gov OR site:icmr.gov.in OR site:mohfw.gov.in "
                f"endemic infectious disease outbreak {clean_region} {current_year}"
            )
            ddg_hits = self._run_ddg_search(scoped_q, max_results=max_results_per_query)
            if ddg_hits:
                sections.append("Trusted Health Authority Search:\n" + "\n".join(ddg_hits))

        output = (
            "\n\n".join(sections)
            if sections
            else f"No live WHO DON or regional epidemiology alerts found for {clean_region}."
        )
        self._cache.set(cache_key, output)
        return output

    def search_clinical_guidelines(self, query: str, max_results: int = 4) -> str:
        """Search authoritative clinical guidance via NIH MedlinePlus + Europe PMC + full page read."""
        clean_q = sanitize_outbound_query(query)[:140]
        if not clean_q:
            return ""
        cache_key = f"guideline:{clean_q.lower()}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        output = self.research.search_clinical_evidence(
            clean_q, max_results=max_results, fetch_top_page=True
        )
        if not output:
            # Domain-restricted fallback (only trusted clinical domains, never random blogs)
            scoped = (
                f"site:nhs.uk OR site:merckmanuals.com OR site:mayoclinic.org "
                f"OR site:cdc.gov OR site:who.int {clean_q}"
            )
            hits = self._run_ddg_search(scoped, max_results=max_results)
            output = "\n".join(hits) if hits else ""
        self._cache.set(cache_key, output)
        return output

    @staticmethod
    def _run_ddg_search(query: str, max_results: int = 3) -> list[str]:
        """Run domain-scoped search using `ddgs` (with fallback to `duckduckgo_search`)."""
        ddgs_cls = None
        try:
            from ddgs import DDGS as _DDGS
            ddgs_cls = _DDGS
        except ImportError:
            try:
                from duckduckgo_search import DDGS as _LegacyDDGS
                ddgs_cls = _LegacyDDGS
            except ImportError:
                logger.warning("Neither ddgs nor duckduckgo_search is installed.")
                return []

        try:
            with ddgs_cls() as ddgs:
                raw_results = list(ddgs.text(query, max_results=max_results))
            lines: list[str] = []
            for item in raw_results:
                title = str(item.get("title", "")).strip()
                body = str(item.get("body", "")).strip()[:240]
                href = str(item.get("href", "")).strip()
                if title or body:
                    lines.append(f"- {title}: {body}" + (f" ({href})" if href else ""))
            return lines
        except Exception as exc:
            if "no results found" in str(exc).lower():
                logger.debug("No search results for %r", query)
            else:
                logger.warning("Domain search error for %r: %s", query, exc)
            return []
