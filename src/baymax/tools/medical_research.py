"""Authoritative Medical Research Client: NIH MedlinePlus, Europe PMC, WHO DON, NLM DailyMed & Trusted-Domain Reader."""

from __future__ import annotations

import html
import logging
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpx

from baymax.config import Settings, get_settings
from baymax.tools._common import TTLCache, sanitize_outbound_query
from baymax.tools.pubmed import PubMedClient

logger = logging.getLogger(__name__)

MEDLINEPLUS_URL = "https://wsearch.nlm.nih.gov/ws/query"
EUROPE_PMC_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
WHO_DON_URL = "https://www.who.int/api/news/diseaseoutbreaknews"
DAILYMED_SPL_URL = "https://dailymed.nlm.nih.gov/dailymed/services/v2/spls.json"

TRUSTED_MEDICAL_DOMAINS: tuple[str, ...] = (
    "who.int",
    "cdc.gov",
    "nih.gov",
    "ncbi.nlm.nih.gov",
    "medlineplus.gov",
    "dailymed.nlm.nih.gov",
    "nhs.uk",
    "nice.org.uk",
    "mayoclinic.org",
    "merckmanuals.com",
    "msdmanuals.com",
    "icmr.gov.in",
    "mohfw.gov.in",
    "europepmc.org",
    "cochranelibrary.com",
    "bmj.com",
    "thelancet.com",
    "nejm.org",
)

_REGION_COUNTRY_ALIASES: dict[str, tuple[str, ...]] = {
    "bangalore": ("india", "south-east asia", "karnataka"),
    "bengaluru": ("india", "south-east asia", "karnataka"),
    "mumbai": ("india", "south-east asia", "maharashtra"),
    "delhi": ("india", "south-east asia"),
    "chennai": ("india", "south-east asia"),
    "hyderabad": ("india", "south-east asia"),
    "kolkata": ("india", "south-east asia"),
    "india": ("india", "south-east asia"),
    "vegas": ("united states", "united states of america"),
    "detroit": ("united states", "united states of america"),
    "chicago": ("united states", "united states of america"),
    "york": ("united states", "united states of america"),
    "angeles": ("united states", "united states of america"),
    "miami": ("united states", "united states of america"),
    "boston": ("united states", "united states of america"),
    "seattle": ("united states", "united states of america"),
    "houston": ("united states", "united states of america"),
    "dallas": ("united states", "united states of america"),
    "texas": ("united states", "united states of america"),
    "california": ("united states", "united states of america"),
    "florida": ("united states", "united states of america"),
    "usa": ("united states", "united states of america"),
    "london": ("united kingdom",),
    "manchester": ("united kingdom",),
}

_NON_GEO_PREFIXES = frozenset(
    {
        "las", "los", "san", "santa", "new", "fort", "saint", "city",
        "north", "south", "east", "west", "the", "del", "state", "county", "usa", "uk",
    }
)

_GENERIC_MEDLINE_TOKENS = frozenset(
    {
        "with", "from", "acute", "chronic", "clinical", "treatment", "guidelines",
        "penetrating", "blunt", "severe", "sudden", "possible", "suspected",
        "left", "right", "mild", "moderate", "symptom", "symptoms",
    }
)


class _ReadableHTMLParser(HTMLParser):
    """Lightweight stdlib HTML-to-text extractor skipping boilerplate tags."""

    _SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "aside", "noscript", "svg"})
    _BLOCK_TAGS = frozenset({"p", "h1", "h2", "h3", "h4", "li", "dt", "dd", "tr", "div", "section"})

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif t in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = html.unescape(" ".join(self._parts))
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        meaningful = [line for line in lines if len(line) > 25]
        return "\n".join(meaningful)


def is_trusted_medical_url(url: str) -> bool:
    """Verify URL uses http(s) and targets an allowlisted clinical/governmental domain."""
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(host == domain or host.endswith(f".{domain}") for domain in TRUSTED_MEDICAL_DOMAINS)


def _strip_tags(text: str) -> str:
    return " ".join(re.sub(r"<[^>]+>", " ", html.unescape(text or "")).split())


class MedicalResearchClient:
    """Structured medical API & authoritative-page research client."""

    def __init__(self, settings: Settings | None = None, pubmed: PubMedClient | None = None) -> None:
        self.settings = settings or get_settings()
        self._cache = TTLCache(ttl_seconds=1800.0)
        self._epmc_disabled_until: float = 0.0
        self._pubmed = pubmed or PubMedClient(settings=self.settings)

    def search_medlineplus(self, query: str, max_results: int = 4) -> list[dict[str, str]]:
        """Query NIH MedlinePlus official Health Topics XML web service."""
        clean_q = sanitize_outbound_query(query)[:140]
        if not clean_q:
            return []
        cache_key = f"mlp:{clean_q.lower()}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        def _query_mlp(term: str) -> list[dict[str, str]]:
            resp = httpx.get(
                MEDLINEPLUS_URL,
                params={"db": "healthTopics", "term": term, "retmax": max_results},
                timeout=self.settings.http_timeout_seconds,
            )
            resp.raise_for_status()
            root = ET.fromstring(resp.text)
            hits: list[dict[str, str]] = []
            for doc in root.findall(".//document"):
                url = doc.attrib.get("url", "")
                title = ""
                summary = ""
                for content in doc.findall("content"):
                    cname = content.attrib.get("name", "")
                    val = _strip_tags("".join(content.itertext()))
                    if cname == "title" and not title:
                        title = val
                    elif cname == "FullSummary" and not summary:
                        summary = val[:600]
                if title or summary:
                    hits.append({"title": title, "url": url, "summary": summary, "source": "NIH MedlinePlus"})
            return hits

        try:
            results = _query_mlp(clean_q)
            if not results:
                # MedlinePlus indexes concise disease/region terms; avoid falling back onto bare adjectives like 'penetrating'
                tokens = [
                    t
                    for t in re.findall(r"[A-Za-z0-9\-]{4,}", clean_q)
                    if t.lower() not in _GENERIC_MEDLINE_TOKENS
                ]
                if len(tokens) >= 2:
                    results = _query_mlp(f"{tokens[-2]} {tokens[-1]}")
                if not results and tokens:
                    results = _query_mlp(tokens[-1])
            self._cache.set(cache_key, results[:max_results])
            return results[:max_results]
        except Exception as exc:
            logger.warning("MedlinePlus query failed for %r: %s", clean_q, exc)
            return []

    def search_europe_pmc(self, query: str, max_results: int = 4) -> list[dict[str, str]]:
        """Query Europe PMC REST API for peer-reviewed studies and guidelines."""
        clean_q = sanitize_outbound_query(query)[:160]
        if not clean_q:
            return []
        cache_key = f"epmc:{clean_q.lower()}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        if time.monotonic() < self._epmc_disabled_until:
            return []

        try:
            resp = httpx.get(
                EUROPE_PMC_URL,
                params={
                    "query": clean_q,
                    "format": "json",
                    "resultType": "core",
                    "pageSize": max_results,
                },
                timeout=min(self.settings.http_timeout_seconds, 5.0),
            )
            resp.raise_for_status()
            data = resp.json()
            raw_list = data.get("resultList", {}).get("result", [])
            articles: list[dict[str, str]] = []
            for item in raw_list[:max_results]:
                pmid = str(item.get("pmid", "")).strip()
                pmcid = str(item.get("pmcid", "")).strip()
                url = (
                    f"https://europepmc.org/article/MED/{pmid}"
                    if pmid
                    else (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid else "")
                )
                articles.append(
                    {
                        "title": _strip_tags(str(item.get("title", ""))),
                        "journal": str(item.get("journalTitle", "")),
                        "year": str(item.get("pubYear", "")),
                        "pmid": pmid,
                        "cited_by": str(item.get("citedByCount", 0)),
                        "url": url,
                        "abstract": _strip_tags(str(item.get("abstractText", "")))[:600],
                        "source": "Europe PMC",
                    }
                )
            self._cache.set(cache_key, articles)
            return articles
        except Exception as exc:
            # Trip 60s circuit breaker so repeated timeouts do not stall consultations
            self._epmc_disabled_until = time.monotonic() + 60.0
            logger.warning("Europe PMC query failed for %r (%s); pausing Europe PMC for 60s.", clean_q, exc)
            return []

    def search_who_outbreaks(
        self,
        region: str = "",
        disease: str = "",
        limit: int = 5,
    ) -> list[dict[str, str]]:
        """Query official WHO Disease Outbreak News JSON feed and filter by region/disease."""
        clean_region = sanitize_outbound_query(region).lower()
        clean_disease = sanitize_outbound_query(disease).lower()
        cache_key = f"whodon:{clean_region}:{clean_disease}:{limit}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        region_terms: list[str] = []
        for token in re.split(r"[\s,;/]+", clean_region):
            if len(token) >= 3 and token not in _NON_GEO_PREFIXES:
                region_terms.append(token)
            region_terms.extend(_REGION_COUNTRY_ALIASES.get(token, ()))
        region_terms = list(dict.fromkeys(region_terms))

        disease_terms = [t for t in re.split(r"[\s,;/]+", clean_disease) if len(t) >= 4]

        def _matches_region(text: str) -> bool:
            if not region_terms:
                return True
            return any(re.search(rf"\b{re.escape(rt)}\b", text) for rt in region_terms)

        try:
            resp = httpx.get(
                WHO_DON_URL,
                params={"$orderby": "PublicationDate desc", "$top": 40},
                timeout=self.settings.http_timeout_seconds,
            )
            resp.raise_for_status()
            items = resp.json().get("value", [])
            matched: list[dict[str, str]] = []
            for item in items:
                title = str(item.get("Title", "")).strip()
                summary = _strip_tags(str(item.get("Summary", "") or item.get("Overview", "")))
                haystack = f"{title} {summary}".lower()
                # Match country/region strictly against the WHO bulletin Title so agency mentions (e.g. 'US CDC') in prose don't false-match
                region_ok = _matches_region(title.lower())
                disease_ok = not disease_terms or any(re.search(rf"\b{re.escape(dt)}\b", haystack) for dt in disease_terms)
                if region_ok and (disease_ok or not disease_terms):
                    slug = str(item.get("UrlName", "")).strip()
                    matched.append(
                        {
                            "title": title,
                            "date": str(item.get("PublicationDate", ""))[:10],
                            "summary": summary[:450],
                            "url": f"https://www.who.int/emergencies/disease-outbreak-news/item/{slug}" if slug else "",
                            "source": "WHO Disease Outbreak News",
                        }
                    )
                    if len(matched) >= limit:
                        break
            # If strict region+disease didn't match, retry region-only so active local alerts aren't missed
            if not matched and region_terms and disease_terms:
                for item in items:
                    title = str(item.get("Title", "")).strip()
                    summary = _strip_tags(str(item.get("Summary", "") or item.get("Overview", "")))
                    if _matches_region(title.lower()):
                        slug = str(item.get("UrlName", "")).strip()
                        matched.append(
                            {
                                "title": title,
                                "date": str(item.get("PublicationDate", ""))[:10],
                                "summary": summary[:450],
                                "url": f"https://www.who.int/emergencies/disease-outbreak-news/item/{slug}" if slug else "",
                                "source": "WHO Disease Outbreak News",
                            }
                        )
                        if len(matched) >= limit:
                            break
            self._cache.set(cache_key, matched)
            return matched
        except Exception as exc:
            logger.warning("WHO DON query failed: %s", exc)
            return []

    def search_dailymed(self, drug_name: str, max_results: int = 3) -> list[dict[str, str]]:
        """Query NLM DailyMed FDA structured product labels."""
        clean_drug = sanitize_outbound_query(drug_name)[:80]
        if not clean_drug:
            return []
        cache_key = f"dailymed:{clean_drug.lower()}:{max_results}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            resp = httpx.get(
                DAILYMED_SPL_URL,
                params={"drug_name": clean_drug, "pagesize": max_results},
                timeout=self.settings.http_timeout_seconds,
            )
            resp.raise_for_status()
            rows = resp.json().get("data", [])
            out: list[dict[str, str]] = []
            for row in rows[:max_results]:
                setid = str(row.get("setid", "")).strip()
                out.append(
                    {
                        "title": str(row.get("title", "")).strip(),
                        "setid": setid,
                        "published_date": str(row.get("published_date", "")),
                        "url": f"https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid={setid}" if setid else "",
                        "source": "NLM DailyMed",
                    }
                )
            self._cache.set(cache_key, out)
            return out
        except Exception as exc:
            logger.warning("DailyMed lookup failed for %r: %s", clean_drug, exc)
            return []

    def fetch_authoritative_page(self, url: str, max_chars: int = 2500) -> str:
        """Safely fetch and extract readable clinical text from an allowlisted medical domain."""
        if not is_trusted_medical_url(url):
            return (
                f"Refused to fetch untrusted domain ({url}). "
                f"Allowed domains: {', '.join(TRUSTED_MEDICAL_DOMAINS[:8])}..."
            )
        cache_key = f"page:{url}:{max_chars}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        try:
            resp = httpx.get(
                url,
                timeout=min(self.settings.http_timeout_seconds, 10.0),
                follow_redirects=True,
                headers={"User-Agent": "BAYMAX-Clinical-Reference/3.0"},
            )
            resp.raise_for_status()
            raw_html = resp.text[:524288]
            parser = _ReadableHTMLParser()
            parser.feed(raw_html)
            extracted = parser.get_text()[:max_chars].strip()
            output = extracted or "No readable clinical paragraphs extracted from page."
            self._cache.set(cache_key, output)
            return output
        except Exception as exc:
            logger.warning("Failed fetching authoritative page %s: %s", url, exc)
            return f"Unable to fetch authoritative page ({exc})."

    def search_clinical_evidence(
        self,
        query: str,
        max_results: int = 4,
        fetch_top_page: bool = True,
    ) -> str:
        """Search NIH MedlinePlus + Europe PMC concurrently, plus full-page extraction when available."""
        clean_q = sanitize_outbound_query(query)[:150]
        if not clean_q:
            return ""
        cache_key = f"evidence:{clean_q.lower()}:{max_results}:{fetch_top_page}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        with ThreadPoolExecutor(max_workers=2) as pool:
            f_mlp = pool.submit(self.search_medlineplus, clean_q, max_results)
            f_epmc = pool.submit(self.search_europe_pmc, clean_q, max_results)
            mlp_hits = f_mlp.result()
            epmc_hits = f_epmc.result()

        sections: list[str] = []
        top_page_url = ""
        if mlp_hits:
            lines = []
            for h in mlp_hits:
                if not top_page_url and h.get("url"):
                    top_page_url = h["url"]
                lines.append(f"- [MedlinePlus] {h['title']} ({h['url']})\n  {h['summary']}")
            sections.append("NIH MedlinePlus Health Topics:\n" + "\n".join(lines))

        if epmc_hits:
            lines = []
            for h in epmc_hits:
                meta = ", ".join(x for x in (h.get("journal"), h.get("year"), f"PMID {h['pmid']}" if h.get("pmid") else "") if x)
                snippet = h.get("abstract") or ""
                lines.append(f"- [EuropePMC] {h['title']} ({meta}) — {h['url']}\n  {snippet[:320]}")
            sections.append("Europe PMC Literature:\n" + "\n".join(lines))
        else:
            # Supplement with NCBI PubMed E-utilities whenever Europe PMC is unavailable/empty
            pub_hits = self._pubmed.search(clean_q, max_results=min(max_results, 3))
            if pub_hits:
                lines = [
                    f"- [PubMed PMID {a.pmid}] {a.title} ({a.journal}, {a.pub_date}) — {a.url}\n  {a.abstract[:280]}"
                    for a in pub_hits
                ]
                sections.append("NCBI PubMed Literature:\n" + "\n".join(lines))

        if fetch_top_page and top_page_url and is_trusted_medical_url(top_page_url):
            page_text = self.fetch_authoritative_page(top_page_url, max_chars=1400)
            if page_text and not page_text.startswith(("Unable to fetch", "Refused")):
                sections.append(f"Full Clinical Page Extract ({top_page_url}):\n{page_text}")

        output = "\n\n".join(sections)
        self._cache.set(cache_key, output)
        return output
