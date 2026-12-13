"""Integration tests for LangGraph ClinicalAgentGraph and FastAPI Gateway."""

import json

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.multimodal import LabAndPrescriptionAnalyzer
from baymax.config import Settings
from baymax.gateway.api import create_app
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.tools.icd10 import ICD10Client
from baymax.tools.registry import ClinicalToolRegistry


def _make_test_graph(tmp_path, fake_responses: list[str]) -> ClinicalAgentGraph:
    cfg = Settings(workspace_dir=tmp_path)
    fake_chat = GenericFakeChatModel(messages=iter(fake_responses))
    llm = LLMClient(settings=cfg, chat_model=fake_chat)

    retriever = HybridMedicalRetriever(settings=cfg, enable_dense=False)
    icd = ICD10Client(settings=cfg)
    # Stub external network calls so tests are 100% deterministic offline
    icd.resolve_best_code = lambda cond: "A90" if "dengue" in cond.lower() else "R50.9"
    icd.lookup = lambda cond, max_results=3: []

    tools = ClinicalToolRegistry(retriever=retriever, icd10=icd)
    tools.epidemiology.search_regional_context = lambda r, s="": f"Dengue & typhoid endemic in {r}"
    tools.pubmed.search = lambda q, max_results=4: []
    tools.openfda.fetch_drug_label = lambda d: {}
    tools.research.search_clinical_evidence = lambda q, max_results=4, fetch_top_page=True: ""

    return ClinicalAgentGraph(
        settings=cfg,
        llm_client=llm,
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )


def test_graph_emergency_short_circuit_skips_llm(tmp_path):
    graph = _make_test_graph(tmp_path, fake_responses=[])
    app = create_app(graph_service=graph)
    client = TestClient(app)

    resp = client.post(
        "/v1/consult/start",
        json={"symptoms": "Crushing chest pain radiating to left arm and can't breathe", "patient_id": "p_emerg"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "emergency"
    assert body["triage"]["level"] == "EMERGENCY"
    assert body["triage"]["bypass_interview"] is True
    assert body["report"]["triage_level"] == "EMERGENCY"


def test_graph_full_interactive_consultation_and_critic_loop(tmp_path):
    qexp_json = json.dumps(
        {
            "clinical_terms": ["retro-orbital headache", "dengue fever"],
            "expanded_query": "high fever retro-orbital headache dengue fever",
            "lay_to_clinical_map": {"headache behind eyes": "retro-orbital headache"},
        }
    )
    router_json = json.dumps(
        {
            "use_textbook_rag": True,
            "rag_query": "dengue fever retro-orbital headache",
            "use_condition_search": True,
            "condition_search_query": "dengue fever clinical management",
            "use_epidemiology": True,
            "epidemiology_focus": "fever rash",
            "use_pubmed": False,
            "use_openfda": False,
            "medications_to_check": [],
            "reasoning": "Regional fever workup",
        }
    )
    q1_json = json.dumps(
        {
            "hypotheses": [
                {"condition": "Dengue Fever", "probability": 65.0, "key_evidence": "Fever + retro-orbital pain"},
                {"condition": "Influenza", "probability": 35.0, "key_evidence": "Acute fever"},
            ],
            "need_more_info": True,
            "next_question": "How many days have you had this fever?",
            "information_gain_rationale": "Clarify fever timeline",
        }
    )
    q2_json = json.dumps(
        {
            "hypotheses": [
                {"condition": "Dengue Fever", "probability": 75.0, "key_evidence": "3-day fever"},
                {"condition": "Influenza", "probability": 25.0, "key_evidence": "Fever"},
            ],
            "need_more_info": True,
            "next_question": "Do you have a skin rash or joint pain?",
            "information_gain_rationale": "Check dengue arthralgia/rash",
        }
    )
    dx_json = json.dumps(
        {
            "primary_diagnosis": "Dengue Fever",
            "icd10_code": "A90",
            "confidence": "High",
            "triage_level": "ROUTINE",
            "differentials": [{"condition": "Chikungunya Fever", "likelihood": "Medium"}],
            "key_supporting_features": ["High fever", "Retro-orbital headache"],
            "regional_considerations": "Endemic in Chennai",
            "recommended_workup": ["NS1 antigen test", "CBC with platelet count"],
            "medication_regimen": [
                {
                    "name": "Acetaminophen (Paracetamol)",
                    "category": "OTC / First-Line",
                    "typical_adult_dosage": "500 mg",
                    "frequency": "Every 6 hours as needed",
                    "duration": "3-5 days",
                    "purpose": "Fever and pain control",
                    "cautions": "Avoid NSAIDs/ibuprofen in suspected dengue",
                }
            ],
            "supportive_care_and_otc_options": ["Oral rehydration", "Paracetamol (avoid NSAIDs)"],
            "clinician_discussion_medications": [],
            "red_flags": ["Bleeding gums", "Persistent vomiting"],
        }
    )
    critic_json = json.dumps(
        {
            "is_grounded": True,
            "groundedness_score": 0.92,
            "safety_issues": [],
            "missing_considerations": [],
            "revision_instructions": "",
        }
    )
    graph = _make_test_graph(
        tmp_path,
        fake_responses=[qexp_json, router_json, q1_json, q2_json, qexp_json, router_json, dx_json, critic_json],
    )
    app = create_app(graph_service=graph, lab_analyzer=LabAndPrescriptionAnalyzer(llm_client=graph.llm))
    client = TestClient(app)

    has_local_db = (graph.settings.chroma_db_dir / "chroma.sqlite3").exists()
    health = client.get("/health")
    assert health.status_code == 200
    if has_local_db:
        assert health.json()["textbook_chunks"] >= 109030
    else:
        assert health.json()["textbook_chunks"] >= 0
    assert health.json()["mcp_tools_count"] == 11

    calc = client.post("/v1/calculate", json={"calculator": "bmi", "params": {"weight_kg": 70, "height_cm": 175}})
    assert calc.status_code == 200
    assert calc.json()["score"] == "22.9 kg/m²"

    mermaid = client.get("/v1/graph/mermaid")
    assert mermaid.status_code == 200
    assert "triage" in mermaid.json()["mermaid"]

    start = client.post(
        "/v1/consult/start",
        json={"symptoms": "High fever and headache behind eyes", "patient_id": "p_dengue", "region": "Chennai"},
    ).json()
    assert start["status"] == "question"
    sid = start["session_id"]

    # Submit answer and finalize
    reply = client.post("/v1/consult/reply", json={"session_id": sid, "answer": "3 days"})
    assert reply.status_code == 200
    fin = client.post("/v1/consult/diagnose", json={"session_id": sid}).json()
    assert fin["status"] == "completed"
    assert fin["report"]["primary_diagnosis"] == "Dengue Fever"
    assert fin["report"]["icd10_code"] == "A90"
    if has_local_db:
        assert len(fin["report"]["citations"]) > 0
    assert (tmp_path / "live_trace.jsonl").exists()


def test_non_infectious_travel_does_not_force_epidemiology_and_coerces_med_regimen(tmp_path):
    from baymax.schemas import ClinicalReportDraft

    draft = ClinicalReportDraft.model_validate(
        {
            "primary_diagnosis": "Hemorrhoids",
            "medication_regimen": [
                {
                    "name": "Psyllium husk",
                    "category": "OTC / First-Line",
                    "typical_adult_dosage": "5 g in 250 mL water",
                    "frequency": "1-2 times daily",
                    "duration": "7-14 days",
                    "purpose": "Softens stool",
                    "cautions": "Drink plenty of fluids",
                },
                "Hydrocortisone 1% topical cream",
            ],
        }
    )
    assert len(draft.medication_regimen) == 2
    assert draft.medication_regimen[0].frequency == "1-2 times daily"
    assert draft.medication_regimen[1].name == "Hydrocortisone 1% topical cream"

    qexp_non_inf = json.dumps(
        {
            "clinical_terms": ["hematochezia", "internal hemorrhoids"],
            "expanded_query": "bright red blood dripping hard stool hematochezia internal hemorrhoids",
        }
    )
    router_non_inf = json.dumps(
        {
            "use_textbook_rag": True,
            "rag_query": "painless rectal bleeding hard stool hemorrhoids",
            "use_condition_search": True,
            "condition_search_query": "hemorrhoids rectal bleeding treatment",
            "use_epidemiology": False,
            "use_pubmed": False,
            "use_openfda": False,
            "reasoning": "Mechanical anorectal bleeding, not infectious.",
        }
    )
    q1 = json.dumps(
        {
            "hypotheses": [
                {"condition": "Internal Hemorrhoids", "probability": 75.0},
                {"condition": "Anal Fissure", "probability": 25.0},
            ],
            "need_more_info": True,
            "next_question": "Are you on any blood thinners?",
            "information_gain_rationale": "Rule out anticoagulation risk",
        }
    )
    dx = json.dumps(
        {
            "primary_diagnosis": "Hemorrhoids",
            "confidence": "High",
            "medication_regimen": [
                {
                    "name": "Psyllium husk",
                    "category": "OTC / First-Line",
                    "typical_adult_dosage": "5 g in water",
                    "frequency": "Twice daily",
                    "duration": "14 days",
                    "purpose": "Stool softening",
                    "cautions": "Maintain hydration",
                }
            ],
        }
    )
    critic = json.dumps({"is_grounded": True, "groundedness_score": 0.9})

    graph = _make_test_graph(
        tmp_path,
        fake_responses=[qexp_non_inf, router_non_inf, q1, dx, critic],
    )
    epi_called = []
    graph.tools.epidemiology.search_regional_context = lambda r, s="": epi_called.append(r) or ""
    graph.tools.epidemiology.search_clinical_guidelines = lambda q: "NHS guidance: fiber + sitz baths"

    state = graph.start_consultation(
        session_id="s-hem-1",
        initial_symptoms="Bright red blood dripping after hard stool following travel",
        patient_id="p_hem",
        region="Bangalore, India",
    )
    assert epi_called == []
    assert state["condition_guidelines"] == "NHS guidance: fiber + sitz baths"
    fin = graph.finalize_consultation("s-hem-1")
    assert fin["report"].medication_regimen[0].frequency == "Twice daily"
    assert (tmp_path / "live_trace.jsonl").exists()

