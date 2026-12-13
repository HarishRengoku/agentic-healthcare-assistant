"""Tests for BAYMAX v2.3 clinical accuracy, OpenFDA regimen auditing, and UX fixes."""

import json

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from baymax.agents.graph import ClinicalAgentGraph
from baymax.config import Settings
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.schemas import ClinicalReport, CriticReview, PubMedArticle, TriageLevel
from baymax.tools.icd10 import ICD10Client
from baymax.tools.openfda import OpenFDAClient
from baymax.tools.registry import ClinicalToolRegistry


def test_critic_review_coerces_single_string_fields():
    review = CriticReview.model_validate(
        {
            "is_grounded": True,
            "groundedness_score": 0.9,
            "missing_considerations": "Consideration of potential drug interactions.",
            "safety_issues": "None",
        }
    )
    assert review.missing_considerations == ["Consideration of potential drug interactions."]
    assert review.safety_issues == ["None"]


def test_openfda_audits_mismatched_loperamide_for_migraine():
    alerts = OpenFDAClient.audit_regimen_relevance(
        medications=["Ibuprofen", "Loperamide"],
        primary_diagnosis="Migraine with Visual Aura",
        active_symptoms="Headache and light sensitivity with central scotoma",
    )
    assert len(alerts) == 1
    assert alerts[0].drug_name == "Loperamide"
    assert alerts[0].severity == "HIGH"
    assert alerts[0].source == "Clinical Regimen Auditor"


def test_case_store_ignores_undifferentiated_and_rejects_unrelated_migraine_vs_gi(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    store = CaseStore(cfg, use_ollama_embeddings=False)

    fallback_rep = ClinicalReport(
        primary_diagnosis="Undifferentiated Clinical Presentation (Requires In-Person Evaluation)"
    )
    saved_fb = store.store_case("default_patient", "headache and fever", fallback_rep)
    assert saved_fb.verified is False

    gi_rep = ClinicalReport(primary_diagnosis="Gastroenteritis", icd10_code="A09")
    store.store_case(
        "default_patient",
        "I have stomach pain, diahhrea, head ache and a mild fever, vomiting too",
        gi_rep,
    )
    # Migraine complaint should NOT match GI case (~0.47 < 0.48 threshold)
    matches = store.find_similar_cases("i HAVE a irritating headache and my eyes are sensitive to light")
    assert matches == []


def test_build_session_context_does_not_bleed_prior_symptoms(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    mem = PatientWorkspaceMemory(cfg)
    gi_rep = ClinicalReport(primary_diagnosis="Gastroenteritis", icd10_code="A09", triage_level=TriageLevel.ROUTINE)
    mem.append_daily_log("p1", "Stomach pain, watery diarrhea, vomiting", gi_rep)

    ctx = mem.build_session_context("p1")
    assert "Gastroenteritis" in ctx
    assert "watery diarrhea" not in ctx


def test_propose_profile_updates_never_extracts_acute_symptoms_as_allergies(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=GenericFakeChatModel(messages=iter([]))),
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )

    proposal = graph._propose_profile_updates(
        {
            "patient_profile": graph.memory.load_profile("p_clean"),
            "initial_symptoms": "I have an irritating headache and my eyes are sensitive to light",
            "conversation_history": [
                ("Any visual changes?", "My vision was obstructed in the middle of my eye"),
            ],
            "region": "unset",
        }
    )
    assert proposal is None

    proposal_real = graph._propose_profile_updates(
        {
            "patient_profile": graph.memory.load_profile("p_clean"),
            "initial_symptoms": "Headache and I am allergic to penicillin",
            "conversation_history": [("Any chronic conditions?", "I have asthma and I take sumatriptan")],
            "region": "Bangalore India",
        }
    )
    assert proposal_real is not None
    assert proposal_real.region == "Bangalore India"
    assert "penicillin" in proposal_real.new_allergies
    assert "Asthma" in proposal_real.new_chronic_conditions
    assert "sumatriptan" in proposal_real.new_medications


def test_final_synthesis_triggers_pubmed_for_top_bayesian_hypothesis(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    qexp = json.dumps({"clinical_terms": ["photophobia", "migraine"], "expanded_query": "photophobia migraine"})
    router = json.dumps(
        {
            "use_textbook_rag": True,
            "rag_query": "migraine visual aura photophobia",
            "use_condition_search": False,
            "use_epidemiology": False,
            "use_pubmed": False,
            "use_openfda": False,
            "reasoning": "Migraine aura workup",
        }
    )
    hyp_q1 = json.dumps(
        {
            "hypotheses": [
                {"condition": "Migraine with Aura", "probability": 80.0, "key_evidence": "Scotoma + photophobia"},
                {"condition": "Optic Neuritis", "probability": 20.0, "key_evidence": "Central visual field defect"},
            ],
            "need_more_info": True,
            "next_question": "Did the visual spot shimmer or expand over 20 minutes?",
            "information_gain_rationale": "Separate migraine aura from optic neuritis",
        }
    )
    dx = json.dumps(
        {
            "primary_diagnosis": "Migraine with Visual Aura",
            "confidence": "High",
            "medication_regimen": [
                {
                    "name": "Ibuprofen",
                    "category": "OTC / First-Line",
                    "typical_adult_dosage": "400 mg",
                    "frequency": "Every 6-8 hours as needed",
                    "duration": "Up to 3 days",
                    "purpose": "Abortive migraine headache relief",
                    "cautions": "Take with food; avoid >1200 mg/day OTC",
                }
            ],
        }
    )
    critic = json.dumps({"is_grounded": True, "groundedness_score": 0.94})
    verify_ok = json.dumps({"is_valid": True, "confidence": 0.95, "reason": "Relevant visual aura history"})

    fake = GenericFakeChatModel(messages=iter([qexp, router, hyp_q1, verify_ok, hyp_q1, qexp, router, dx, critic]))
    llm = LLMClient(settings=cfg, chat_model=fake)
    icd = ICD10Client(settings=cfg)
    icd.resolve_best_code = lambda cond: "G43.109" if "migraine" in cond.lower() else ""
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False), icd10=icd)
    tools.openfda.fetch_drug_label = lambda d: {}
    tools.research.search_clinical_evidence = lambda q, max_results=4, fetch_top_page=True: ""

    pubmed_queries = []
    tools.pubmed.search = lambda q, max_results=3: (
        pubmed_queries.append(q)
        or [PubMedArticle(pmid="999999", title="Migraine Aura Management", journal="Neurology", pub_date="2025")]
    )

    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=llm,
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    graph.start_consultation("s-mig", "Headache and sensitive to light", patient_id="p_mig")
    graph.submit_answer("s-mig", "Yes, shimmering blind spot lasted 20 minutes before headache")
    fin = graph.finalize_consultation("s-mig")

    assert len(pubmed_queries) >= 1
    assert "Migraine with Aura" in pubmed_queries[0]
    assert fin["report"].primary_diagnosis == "Migraine with Visual Aura"
    assert fin["report"].icd10_code == "G43.109"
    assert len(fin["report"].pubmed_references) == 1
