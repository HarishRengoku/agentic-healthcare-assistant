"""Comprehensive regression tests for BAYMAX v2.4 deep-dive bug fixes and clinical safety hardening."""

import json
from concurrent.futures import ThreadPoolExecutor

import httpx
import respx
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.multimodal import screen_critical_lab_values
from baymax.agents.triage import TriageInterceptor
from baymax.config import Settings
from baymax.gateway.api import create_app
from baymax.llm import LLMClient, _extract_json_object
from baymax.mcp_server.server import run_emergency_triage
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.schemas import LabValue, TriageLevel
from baymax.telemetry import TelemetryEmitter, TelemetryEvent
from baymax.tools._common import TTLCache
from baymax.tools.icd10 import ICD10Client
from baymax.tools.openfda import (
    OPENFDA_LABEL_URL,
    OpenFDAClient,
    is_likely_medication,
    normalize_drug_name,
)
from baymax.tools.registry import ClinicalToolRegistry


def test_negation_aware_triage_prevents_false_emergencies():
    triage = TriageInterceptor()

    res_neg = triage.assess("I have a mild headache, no chest pain and no shortness of breath.")
    assert res_neg.level == TriageLevel.ROUTINE
    assert res_neg.bypass_interview is False

    res_neg_men = triage.assess("Headache for 2 days, no stiff neck, no fever, no confusion.")
    assert res_neg_men.level == TriageLevel.ROUTINE


def test_triage_does_not_trigger_on_doctor_questions(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    qexp = json.dumps({"clinical_terms": ["headache"], "expanded_query": "headache"})
    router = json.dumps({"use_textbook_rag": True, "rag_query": "headache", "use_condition_search": False})
    # Doctor asks about stiff neck / light sensitivity (classic meningitis red-flag words!)
    q1 = json.dumps(
        {
            "hypotheses": [{"condition": "Tension Headache", "probability": 80.0}],
            "need_more_info": True,
            "next_question": "Do you have severe headache with stiff neck or sensitivity to light?",
        }
    )
    q2 = json.dumps({"hypotheses": [{"condition": "Tension Headache", "probability": 90.0}], "need_more_info": False})
    dx = json.dumps({"primary_diagnosis": "Tension Headache", "confidence": "High"})
    critic = json.dumps({"is_grounded": True, "groundedness_score": 0.9})

    fake = GenericFakeChatModel(messages=iter([qexp, router, q1, q2, dx, critic]))
    icd = ICD10Client(settings=cfg)
    icd.resolve_best_code = lambda c: "G44.209"
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False), icd10=icd)
    tools.pubmed.search = lambda q, max_results=3: []
    tools.openfda.fetch_drug_label = lambda d: {}

    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=fake),
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    graph.start_consultation("s-docq", "Mild aching forehead", patient_id="p_docq")
    # Patient replies "no" to the doctor's meningitis question -> MUST NOT false-escalate!
    _, after = graph.submit_answer("s-docq", "no")
    assert after["triage"].level == TriageLevel.ROUTINE
    assert after["triage"].bypass_interview is False


def test_new_emergency_red_flag_rules():
    triage = TriageInterceptor()
    cases = [
        "Sudden tearing chest pain radiating to upper back",
        "My brother is having convulsions and won't wake up",
        "I am vomiting blood since an hour",
        "Sudden vision loss in one eye like a curtain falling over vision",
        "Sudden severe testicular pain with vomiting",
        "Newborn baby 1 month old with fever",
        "My child swallowed bleach 5 minutes ago",
    ]
    for text in cases:
        res = triage.assess(text)
        assert res.level == TriageLevel.EMERGENCY, f"Failed to flag emergency: {text}"
        assert res.bypass_interview is True


@respx.mock
def test_openfda_filters_lifestyle_normalizes_brands_and_audits_populations():
    assert is_likely_medication("Oral rehydration solution") is False
    assert is_likely_medication("Warm sitz bath") is False
    assert normalize_drug_name("Dolo 650 mg") == "acetaminophen"
    assert normalize_drug_name("Paracetamol (Crocin)") == "acetaminophen"

    respx.get(OPENFDA_LABEL_URL).mock(return_value=httpx.Response(404))
    with httpx.Client() as http_client:
        fda = OpenFDAClient(http_client=http_client)
        # Placeholder allergy 'none' must not produce false alerts; lifestyle 'hydration' skipped
        assert fda.check_drug_safety(["Hydration", "Rest"], allergies=["none", "NKDA"]) == []
        # Cross-reactivity for Tylenol/Paracetamol with acetaminophen allergy
        aceta_alerts = fda.check_drug_safety(["Paracetamol 500mg"], allergies=["acetaminophen"])
        assert any(a.severity == "HIGH" for a in aceta_alerts)

    # Pediatric aspirin Reye's syndrome check
    ped_alerts = OpenFDAClient.audit_regimen_relevance(["Aspirin 325mg"], "Viral Fever", "fever", patient_age=10)
    assert any("Reye" in a.warning for a in ped_alerts)

    # Pregnancy NSAID check
    preg_alerts = OpenFDAClient.audit_regimen_relevance(["Ibuprofen"], "Back Pain", "I am pregnant 2nd trimester")
    assert any("pregnancy" in a.warning.lower() for a in preg_alerts)

    # Triptan CAD check
    trip_alerts = OpenFDAClient.audit_regimen_relevance(["Sumatriptan"], "Headache", "history of coronary artery disease")
    assert any("coronary" in a.warning.lower() for a in trip_alerts)

    # Antibiotic misuse for migraine
    abx_alerts = OpenFDAClient.audit_regimen_relevance(["Amoxicillin"], "Migraine with Aura", "headache")
    assert any("inappropriate" in a.warning.lower() for a in abx_alerts)


def test_thread_safety_of_ttl_cache_and_telemetry_emitter(tmp_path):
    cache = TTLCache(ttl_seconds=60.0)
    emitter = TelemetryEmitter(tmp_path / "trace.jsonl")

    def _worker(idx: int) -> None:
        cache.set(f"k{idx}", idx)
        _ = cache.get(f"k{idx}")
        emitter.emit("TOOL", f"Worker {idx}", session_id="concurrent")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(40)))

    lines = (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 40
    for line in lines:
        TelemetryEvent.model_validate_json(line)


def test_resilient_json_extractor_handles_trailing_commas_and_extra_braces():
    noisy = 'Sure! Here is your JSON: {"a": 1, "b": ["x",],} Note: {ignore this brace}.'
    parsed = _extract_json_object(noisy)
    assert parsed == {"a": 1, "b": ["x"]}


def test_critical_lab_panic_screener():
    values = [
        LabValue(test_name="Serum Potassium (K+)", value="6.8", unit="mEq/L", status="CRITICAL"),
        LabValue(test_name="Blood Glucose", value="42", unit="mg/dL", status="LOW"),
        LabValue(test_name="Hemoglobin", value="6.2", unit="g/dL", status="LOW"),
        LabValue(test_name="Platelets", value="28", unit="10^9/L", status="LOW"),
        LabValue(test_name="Troponin I", value="Positive (1.4)", unit="ng/mL", status="HIGH"),
    ]
    alerts = screen_critical_lab_values(values)
    assert len(alerts) == 5
    assert any("Potassium" in a for a in alerts)
    assert any("Troponin" in a for a in alerts)


def test_defense_in_depth_strips_offending_drug_after_max_revisions(tmp_path):
    cfg = Settings(workspace_dir=tmp_path, max_critic_revisions=1, min_follow_up_questions=0)
    qexp = json.dumps({"clinical_terms": ["migraine"], "expanded_query": "migraine"})
    router = json.dumps({"use_textbook_rag": True, "rag_query": "migraine", "use_condition_search": False})
    q1 = json.dumps({"hypotheses": [{"condition": "Migraine", "probability": 90.0}], "need_more_info": False})
    bad_dx = json.dumps(
        {
            "primary_diagnosis": "Migraine",
            "confidence": "High",
            "medication_regimen": [
                {"name": "Ibuprofen", "typical_adult_dosage": "400 mg", "frequency": "PRN"},
                {"name": "Loperamide", "typical_adult_dosage": "4 mg", "frequency": "Once"},
            ],
        }
    )
    critic_ok = json.dumps({"is_grounded": True, "groundedness_score": 0.9})

    # Even if LLM proposes Loperamide on both initial synthesis AND revision, defense-in-depth strips it!
    fake = GenericFakeChatModel(
        messages=iter([qexp, router, q1, bad_dx, critic_ok, bad_dx, critic_ok])
    )
    icd = ICD10Client(settings=cfg)
    icd.resolve_best_code = lambda c: "G43.909"
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False), icd10=icd)
    tools.pubmed.search = lambda q, max_results=3: []
    tools.openfda.fetch_drug_label = lambda d: {}

    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=fake),
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    state = graph.start_consultation("s-strip", "Throbbing headache and light sensitivity", patient_id="p_strip")
    med_names = [m.name for m in state["report"].medication_regimen]
    assert "Ibuprofen" in med_names
    assert "Loperamide" not in med_names


def test_gateway_returns_404_for_unknown_session_and_9_mcp_tools(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    icd = ICD10Client(settings=cfg)
    icd.resolve_best_code = lambda c: "R51"
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False), icd10=icd)
    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=GenericFakeChatModel(messages=iter([]))),
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    app = create_app(graph_service=graph)
    client = TestClient(app)

    health = client.get("/health").json()
    assert health["version"] == "3.0.0"
    assert health["mcp_tools_count"] == 11

    r404_reply = client.post("/v1/consult/reply", json={"session_id": "missing-id", "answer": "yes"})
    assert r404_reply.status_code == 404

    r404_diag = client.post("/v1/consult/diagnose", json={"session_id": "missing-id"})
    assert r404_diag.status_code == 404

    mcp_res = json.loads(run_emergency_triage("No chest pain, mild cough"))
    assert mcp_res["level"] == "ROUTINE"

