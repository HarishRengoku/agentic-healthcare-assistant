"""Unit tests for PubMed, OpenFDA, ICD-10, and Epidemiology tools using respx mocks."""

import httpx
import respx

from baymax.tools.epidemiology import EpidemiologyClient
from baymax.tools.icd10 import ICD10Client
from baymax.tools.openfda import OPENFDA_LABEL_URL, OpenFDAClient
from baymax.tools.pubmed import EFETCH_URL, ESEARCH_URL, PubMedClient


@respx.mock
def test_pubmed_client_parses_esearch_and_efetch():
    respx.get(ESEARCH_URL).mock(
        return_value=httpx.Response(200, json={"esearchresult": {"idlist": ["12345678"]}})
    )
    xml_body = """
    <PubmedArticleSet>
      <PubmedArticle>
        <MedlineCitation>
          <PMID>12345678</PMID>
          <Article>
            <Journal>
              <JournalIssue><PubDate><Year>2025</Year></PubDate></JournalIssue>
              <Title>Lancet Infectious Diseases</Title>
            </Journal>
            <ArticleTitle>Dengue Clinical Management Update</ArticleTitle>
            <Abstract><AbstractText>Early fluid management reduces mortality.</AbstractText></Abstract>
          </Article>
        </MedlineCitation>
      </PubmedArticle>
    </PubmedArticleSet>
    """
    respx.get(EFETCH_URL).mock(return_value=httpx.Response(200, text=xml_body))

    with httpx.Client() as http_client:
        client = PubMedClient(http_client=http_client)
        articles = client.search("dengue management", max_results=2)

    assert len(articles) == 1
    assert articles[0].pmid == "12345678"
    assert "Dengue Clinical Management" in articles[0].title


@respx.mock
def test_openfda_detects_allergy_cross_reactivity_and_pairwise_interaction():
    respx.get(OPENFDA_LABEL_URL).mock(
        side_effect=[
            httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "boxed_warning": ["Bleeding risk in elderly patients."],
                            "drug_interactions": ["Concurrent warfarin increases hemorrhage risk significantly."],
                        }
                    ]
                },
            ),
            httpx.Response(
                200,
                json={"results": [{"drug_interactions": ["Avoid NSAIDs such as ibuprofen."]}]},
            ),
            httpx.Response(404, json={"error": "Not found"}),
        ]
    )

    with httpx.Client() as http_client:
        fda = OpenFDAClient(http_client=http_client)
        alerts = fda.check_drug_safety(
            medications=["ibuprofen", "warfarin", "amoxicillin"],
            allergies=["penicillin"],
        )

    assert any("Cross-reactivity" in a.warning and a.severity == "HIGH" for a in alerts)
    assert any("warfarin" in (a.interacting_with or "").lower() for a in alerts)
    assert any("Boxed Warning" in a.warning for a in alerts)


@respx.mock
def test_icd10_lookup_parses_clinicaltables_payload_and_prefers_non_z():
    respx.get("https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search").mock(
        return_value=httpx.Response(
            200,
            json=[
                2,
                ["Z15.060", "C18.9"],
                None,
                [
                    ["Z15.060", "Genetic susceptibility to malignant neoplasm of colon"],
                    ["C18.9", "Malignant neoplasm of colon, unspecified"],
                ],
            ],
        )
    )
    with httpx.Client() as http_client:
        icd = ICD10Client(http_client=http_client)
        assert icd.resolve_best_code("colorectal cancer") == "C18.9"


def test_epidemiology_client_handles_empty_and_mocked_search(monkeypatch):
    epi = EpidemiologyClient()
    assert epi.search_regional_context("") == "No geographic region specified."

    monkeypatch.setattr(epi.research, "search_who_outbreaks", lambda **kw: [])
    monkeypatch.setattr(epi.research, "search_europe_pmc", lambda q, max_results=3: [])
    monkeypatch.setattr(
        epi,
        "_run_ddg_search",
        lambda q, max_results=3: [f"- WHO Report: Dengue endemic in query ({q[:25]})"],
    )
    res = epi.search_regional_context("Chennai", "fever")
    assert "Dengue endemic" in res

