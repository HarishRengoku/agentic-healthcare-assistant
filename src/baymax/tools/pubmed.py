"""PubMed / NCBI E-utilities clinical literature search client."""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET

import httpx

from baymax.config import Settings, get_settings
from baymax.schemas import PubMedArticle
from baymax.tools._common import TTLCache, sanitize_outbound_query

logger = logging.getLogger(__name__)

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


class PubMedClient:
    """Queries NCBI E-utilities for peer-reviewed clinical studies and abstracts."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self._cache = TTLCache(ttl_seconds=3600.0)

    def search(self, query: str, max_results: int = 4) -> list[PubMedArticle]:
        """Search PubMed and return structured article summaries with PMIDs."""
        clean_query = sanitize_outbound_query(query)
        if not clean_query:
            return []

        cache_key = f"pubmed:{clean_query}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        params: dict[str, str | int] = {
            "db": "pubmed",
            "term": clean_query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance",
        }
        if self.settings.ncbi_api_key:
            params["api_key"] = self.settings.ncbi_api_key

        try:
            client = self._http_client or httpx.Client(timeout=self.settings.http_timeout_seconds)
            close_after = self._http_client is None
            try:
                resp = client.get(ESEARCH_URL, params=params)
                resp.raise_for_status()
                id_list = resp.json().get("esearchresult", {}).get("idlist", [])
                if not id_list:
                    self._cache.set(cache_key, [])
                    return []

                fetch_params: dict[str, str] = {
                    "db": "pubmed",
                    "id": ",".join(id_list),
                    "retmode": "xml",
                }
                if self.settings.ncbi_api_key:
                    fetch_params["api_key"] = self.settings.ncbi_api_key

                xml_resp = client.get(EFETCH_URL, params=fetch_params)
                xml_resp.raise_for_status()
                articles = _parse_pubmed_xml(xml_resp.text)
                self._cache.set(cache_key, articles)
                return articles
            finally:
                if close_after:
                    client.close()
        except Exception as exc:
            logger.warning("PubMed search failed for %r: %s", clean_query, exc)
            return []


def _parse_pubmed_xml(xml_text: str) -> list[PubMedArticle]:
    """Parse NCBI efetch XML payload into PubMedArticle objects."""
    articles: list[PubMedArticle] = []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    for art in root.findall(".//PubmedArticle"):
        pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
        title = "".join(art.find(".//ArticleTitle").itertext()).strip() if art.find(".//ArticleTitle") is not None else ""
        journal = (art.findtext(".//Journal/Title") or "").strip()
        year = (art.findtext(".//JournalIssue/PubDate/Year") or art.findtext(".//JournalIssue/PubDate/MedlineDate") or "").strip()
        abstract_parts = [
            "".join(el.itertext()).strip()
            for el in art.findall(".//Abstract/AbstractText")
        ]
        abstract = " ".join(p for p in abstract_parts if p)[:650]
        if pmid and title:
            articles.append(
                PubMedArticle(
                    pmid=pmid,
                    title=title,
                    journal=journal,
                    pub_date=year,
                    abstract=abstract,
                    url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                )
            )
    return articles

