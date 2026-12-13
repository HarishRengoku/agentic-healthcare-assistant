"""Unit tests for MedicalResearchClient (NIH MedlinePlus, Europe PMC, WHO DON, DailyMed, Page Reader)."""

import httpx
import respx

from baymax.tools.medical_research import (
    DAILYMED_SPL_URL,
    EUROPE_PMC_URL,
    MEDLINEPLUS_URL,
    WHO_DON_URL,
    MedicalResearchClient,
    is_trusted_medical_url,
)


def test_trusted_medical_domain_allowlist():
    assert is_trusted_medical_url("https://medlineplus.gov/migraine.html") is True
    assert is_trusted_medical_url("https://www.who.int/emergencies/disease-outbreak-news") is True
    assert is_trusted_medical_url("https://www.icmr.gov.in/guidelines.html") is True
    assert is_trusted_medical_url("https://random-health-blog.example.com/cure") is False
    assert is_trusted_medical_url("http://127.0.0.1:8000/secret") is False
    assert is_trusted_medical_url("file:///C:/Windows/win.ini") is False


@respx.mock
def test_medlineplus_europe_pmc_who_don_and_page_reader():
    mlp_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <nlmSearchResult>
      <list>
        <document rank="0" url="https://medlineplus.gov/migraine.html">
          <content name="title">Migraine</content>
          <content name="FullSummary">&lt;p&gt;Migraine is a recurring headache disorder with possible visual aura.&lt;/p&gt;</content>
        </document>
      </list>
    </nlmSearchResult>
    """
    respx.get(MEDLINEPLUS_URL).mock(return_value=httpx.Response(200, text=mlp_xml))

    respx.get(EUROPE_PMC_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "resultList": {
                    "result": [
                        {
                            "pmid": "39000001",
                            "title": "Acute Migraine Management Guideline",
                            "journalTitle": "Cephalalgia",
                            "pubYear": "2025",
                            "citedByCount": 42,
                            "abstractText": "Triptans and NSAIDs are first-line therapies for acute migraine.",
                        }
                    ]
                }
            },
        )
    )

    respx.get(WHO_DON_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "value": [
                    {
                        "Title": "Dengue situation in India",
                        "PublicationDate": "2026-10-12T00:00:00Z",
                        "Summary": "<p>Increased dengue serotype 2 activity reported in Karnataka.</p>",
                        "UrlName": "2026-DON-india-dengue",
                    }
                ]
            },
        )
    )

    respx.get(DAILYMED_SPL_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"title": "SUMATRIPTAN SUCCINATE TABLET", "setid": "abc-123", "published_date": "2025-05-01"}
                ]
            },
        )
    )

    respx.get("https://medlineplus.gov/migraine.html").mock(
        return_value=httpx.Response(
            200,
            text="<html><head><script>alert(1)</script></head><body><nav>Nav links here should skip</nav>"
            "<main><h1>Migraine</h1><p>Visual aura symptoms typically precede headache and last 20 to 60 minutes.</p>"
            "<p>Triptans should be avoided in patients with coronary artery disease.</p></main></body></html>",
        )
    )

    client = MedicalResearchClient()
    evidence = client.search_clinical_evidence("migraine visual aura", max_results=2, fetch_top_page=True)
    assert "[MedlinePlus] Migraine" in evidence
    assert "[EuropePMC] Acute Migraine Management Guideline" in evidence
    assert "Visual aura symptoms typically precede headache" in evidence
    assert "Nav links" not in evidence
    assert "alert(1)" not in evidence

    who = client.search_who_outbreaks(region="Bangalore, India", disease="dengue")
    assert len(who) == 1
    assert "India" in who[0]["title"]

    dm = client.search_dailymed("sumatriptan")
    assert len(dm) == 1
    assert dm[0]["setid"] == "abc-123"

    blocked = client.fetch_authoritative_page("http://localhost:11434/api/tags")
    assert "Refused" in blocked

