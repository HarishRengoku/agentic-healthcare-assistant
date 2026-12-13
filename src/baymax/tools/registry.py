"""Central clinical tool registry exposing unified tools and LangChain @tool bindings."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.tools import tool

from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.tools.calculators import list_calculators, run_clinical_calculator
from baymax.tools.epidemiology import EpidemiologyClient
from baymax.tools.icd10 import ICD10Client
from baymax.tools.medical_research import MedicalResearchClient
from baymax.tools.openfda import OpenFDAClient
from baymax.tools.pubmed import PubMedClient


class ClinicalToolRegistry:
    """Aggregates all clinical tools for the LangGraph agent, FastAPI gateway, and MCP server."""

    def __init__(
        self,
        retriever: HybridMedicalRetriever | None = None,
        pubmed: PubMedClient | None = None,
        openfda: OpenFDAClient | None = None,
        icd10: ICD10Client | None = None,
        epidemiology: EpidemiologyClient | None = None,
        research: MedicalResearchClient | None = None,
    ) -> None:
        self.retriever = retriever or HybridMedicalRetriever()
        self.pubmed = pubmed or PubMedClient()
        self.openfda = openfda or OpenFDAClient()
        self.icd10 = icd10 or ICD10Client()
        self.research = research or MedicalResearchClient(pubmed=self.pubmed)
        self.epidemiology = epidemiology or EpidemiologyClient(research=self.research)

    def build_langchain_tools(self) -> list:
        """Create LangChain @tool wrappers bound to this registry's instances."""
        registry = self

        @tool
        def search_medical_textbooks(query: str, k: int = 6) -> str:
            """Search the medical textbook Hybrid RAG database (Harrison's, Tintinalli's, Katzung, Oxford, etc.)."""
            hits = registry.retriever.retrieve(query, k=k)
            return registry.retriever.format_citations_for_prompt(hits)

        @tool
        def search_clinical_research(query: str, max_results: int = 4) -> str:
            """Search NIH MedlinePlus, Europe PMC peer-reviewed studies, and extract authoritative clinical guidance."""
            out = registry.research.search_clinical_evidence(query, max_results=max_results)
            return out or "No clinical research results found."

        @tool
        def fetch_medical_page(url: str) -> str:
            """Fetch and extract readable text from an allowlisted authoritative medical URL (WHO, CDC, NIH, NHS, Merck)."""
            return registry.research.fetch_authoritative_page(url)

        @tool
        def search_pubmed(query: str, max_results: int = 4) -> str:
            """Search peer-reviewed PubMed clinical studies and return PMIDs and abstracts."""
            articles = registry.pubmed.search(query, max_results=max_results)
            if not articles:
                return "No PubMed articles found."
            return "\n\n".join(
                f"PMID {a.pmid} ({a.pub_date}) — {a.title} [{a.journal}]\n{a.abstract}"
                for a in articles
            )

        @tool
        def check_drug_safety(medications: list[str], allergies: list[str] | None = None) -> str:
            """Check OpenFDA drug labels for boxed warnings, drug-drug interactions, and allergies."""
            alerts = registry.openfda.check_drug_safety(medications, allergies=allergies)
            if not alerts:
                return "No drug interactions or allergy conflicts detected."
            return "\n".join(
                f"[{a.severity}] {a.drug_name}"
                + (f" + {a.interacting_with}" if a.interacting_with else "")
                + f": {a.warning} ({a.source})"
                for a in alerts
            )

        @tool
        def lookup_icd10(condition: str) -> str:
            """Look up standardized ICD-10-CM diagnosis codes for a medical condition."""
            codes = registry.icd10.lookup(condition)
            if not codes:
                return "No matching ICD-10-CM codes found."
            return "\n".join(f"{c.code}: {c.description}" for c in codes)

        @tool
        def search_regional_epidemiology(region: str, symptoms: str = "") -> str:
            """Search WHO Disease Outbreak News and regional endemic studies for a geographic area."""
            return registry.epidemiology.search_regional_context(region, symptoms=symptoms)

        @tool
        def calculate_clinical_score(calculator: str, params: dict[str, Any] | None = None) -> str:
            """Compute deterministic clinical scores/doses. Calculators & key params: curb65(confusion,bun_mg_dl,respiratory_rate,systolic_bp,diastolic_bp,age), qsofa(respiratory_rate,altered_mentation,systolic_bp), heart(history_suspicion,ecg,age,risk_factor_count,troponin_level), centor(fever_gt_38,tonsillar_exudates,tender_anterior_cervical_nodes,absence_of_cough,age), wells_dvt, wells_pe, cha2ds2_vasc, egfr(creatinine_mg_dl,age,sex), bmi(weight_kg,height_cm), pediatric_dose(weight_kg,drug)."""
            try:
                res = run_clinical_calculator(calculator, params or {})
                return json.dumps(res.model_dump(), indent=2)
            except ValueError as exc:
                return f"Calculator validation error: {exc}. Valid calculators: {', '.join(list_calculators())}"

        return [
            search_medical_textbooks,
            search_clinical_research,
            fetch_medical_page,
            search_pubmed,
            check_drug_safety,
            lookup_icd10,
            search_regional_epidemiology,
            calculate_clinical_score,
        ]
