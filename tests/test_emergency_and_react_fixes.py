"""Regression tests for emergency trauma/stroke triage, first-aid steps, WHO DON word boundaries, MedlinePlus fallback, unknown calculator guard, ReAct deduplication, and session isolation."""

import json

import httpx
import pytest
import respx
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.triage import TriageInterceptor
from baymax.config import Settings
from baymax.gateway.api import create_app
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.schemas import ClinicalReport, TriageLevel
from baymax.tools.calculators import run_clinical_calculator
from baymax.tools.icd10 import ICD10Client
from baymax.tools.medical_research import MEDLINEPLUS_URL, WHO_DON_URL, MedicalResearchClient
from baymax.tools.registry import ClinicalToolRegistry


def test_gunshot_hemorrhage_facial_sag_and_heart_attack_triage_and_actionable_steps():
    triage = TriageInterceptor()

    gunshot = triage.assess("I've been shot in the thigh. Blood is gushing out")
    assert gunshot.level == TriageLevel.EMERGENCY
    assert gunshot.bypass_interview is True
    steps_text = " ".join(gunshot.immediate_steps).lower()
    do_not_text = " ".join(gunshot.do_not_do).lower()
    assert "direct pressure" in steps_text
    assert "tourniquet" in steps_text
    assert "do not remove" in do_not_text

    bleeding_faint = triage.assess("bleeding heavily and feeling faint", "Detroit")
    assert bleeding_faint.level == TriageLevel.EMERGENCY
    assert bleeding_faint.bypass_interview is True

    facial_sag = triage.assess("My friend's half face is sagging and not reacting")
    assert facial_sag.level == TriageLevel.EMERGENCY
    assert facial_sag.bypass_interview is True
    assert any("stroke" in f.lower() for f in facial_sag.red_flags_detected)
    assert any("exact clock time" in s.lower() for s in facial_sag.immediate_steps)
    assert any("do not give aspirin" in d.lower() for d in facial_sag.do_not_do)

    heart = triage.assess("Crushing chest pain radiating to left arm and sweating")
    assert heart.level == TriageLevel.EMERGENCY
    assert any("300-325 mg" in s for s in heart.immediate_steps)
    assert any("cpr" in s.lower() for s in heart.immediate_steps)
    assert any("do not drive" in d.lower() for d in heart.do_not_do)


def test_llm_nuance_catches_novel_non_regex_emergency(tmp_path):
    novel_triage_json = json.dumps(
        {
            "level": "EMERGENCY",
            "red_flags_detected": ["Open Long-Bone Fracture / Severe Fall Trauma"],
            "immediate_action": "Call 911 immediately and immobilize the limb without pushing the bone back in.",
            "immediate_steps": [
                "Call emergency services (911 / 112) immediately.",
                "Control nearby bleeding with sterile gauze around the wound without pressing directly on protruding bone.",
                "Keep the person completely still and warm until EMS arrives.",
            ],
            "do_not_do": [
                "Do NOT attempt to push protruding bone back under the skin or straighten the limb.",
                "Do NOT give food or water due to likely emergency surgery.",
            ],
            "rationale": "Severe fall with exposed bone is a limb-threatening trauma emergency.",
            "bypass_interview": True,
        }
    )

    class _FakeFastModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "fake-fast"

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=novel_triage_json))])

    cfg = Settings(workspace_dir=tmp_path)
    llm = LLMClient(settings=cfg, chat_model=_FakeFastModel())
    triage = TriageInterceptor(llm_client=llm, use_llm_nuance=True)
    res = triage.assess("My brother fell off a 3rd story roof and his leg bone is sticking out")
    assert res.level == TriageLevel.EMERGENCY
    assert res.bypass_interview is True
    assert len(res.immediate_steps) == 3
    assert len(res.do_not_do) == 2


@respx.mock
def test_who_don_word_boundary_ignores_las_in_last_and_medlineplus_skips_adjective():
    respx.get(WHO_DON_URL).mock(
        return_value=httpx.Response(
            200,
            json={
                "value": [
                    {
                        "Title": "Ebola disease caused by Bundibugyo virus - Democratic Republic of the Congo",
                        "PublicationDate": "2026-12-04T00:00:00Z",
                        "Summary": "<p>Since the last update in November 2026, cases continue in DRC.</p>",
                        "UrlName": "2026-DON-drc-ebola",
                    }
                ]
            },
        )
    )

    mlp_empty = """<?xml version="1.0" encoding="UTF-8"?><nlmSearchResult><list></list></nlmSearchResult>"""
    mlp_hit = """<?xml version="1.0" encoding="UTF-8"?>
    <nlmSearchResult><list>
      <document rank="0" url="https://medlineplus.gov/woundsandinjuries.html">
        <content name="title">Wounds and Injuries</content>
        <content name="FullSummary">Control severe bleeding with direct pressure.</content>
      </document>
    </list></nlmSearchResult>"""

    seen_terms: list[str] = []

    def _mlp_handler(request: httpx.Request) -> httpx.Response:
        term = request.url.params.get("term", "")
        seen_terms.append(term)
        if term == "thigh trauma" or term == "trauma":
            return httpx.Response(200, text=mlp_hit)
        return httpx.Response(200, text=mlp_empty)

    respx.get(MEDLINEPLUS_URL).mock(side_effect=_mlp_handler)

    client = MedicalResearchClient()
    who = client.search_who_outbreaks(region="Las Vegas", disease="facial paralysis")
    assert who == []

    mlp = client.search_medlineplus("penetrating thigh trauma")
    assert len(mlp) == 1
    assert seen_terms == ["penetrating thigh trauma", "thigh trauma"]


def test_calculator_handles_unknown_strings_cleanly():
    with pytest.raises(ValueError, match="No known clinical parameters"):
        run_clinical_calculator(
            "curb65",
            {"age": "unknown", "bun_mg_dl": "unknown", "confusion": "unknown", "systolic_bp": "unknown"},
        )


def test_react_deduplicates_repeated_tool_calls_and_durable_profile_no_bleed(tmp_path):
    cfg = Settings(workspace_dir=tmp_path, min_follow_up_questions=0)
    mem = PatientWorkspaceMemory(cfg)
    mem.append_daily_log(
        "p_iso",
        "Crushing chest pain",
        ClinicalReport(primary_diagnosis="Acute Coronary Syndrome", triage_level=TriageLevel.EMERGENCY),
    )
    durable = mem.build_durable_profile_context("p_iso")
    assert "Acute Coronary Syndrome" not in durable

    calls_executed: list[str] = []

    class _FakeDupReActModel(BaseChatModel):
        def __init__(self) -> None:
            super().__init__()
            self._idx = 0
            self._msgs = [
                AIMessage(content=json.dumps({"clinical_terms": ["sprain"], "expanded_query": "ankle sprain"})),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "lookup_icd10", "args": {"condition": "ankle sprain"}, "id": "c1"}],
                ),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "lookup_icd10", "args": {"condition": "ankle sprain"}, "id": "c2"}],
                ),
                AIMessage(
                    content=json.dumps(
                        {
                            "hypotheses": [{"condition": "Ankle Sprain", "probability": 90.0}],
                            "need_more_info": False,
                            "next_question": "",
                            "information_gain_rationale": "Clear",
                        }
                    )
                ),
                AIMessage(content=json.dumps({"primary_diagnosis": "Ankle Sprain", "confidence": "High"})),
                AIMessage(content=json.dumps({"is_grounded": True, "groundedness_score": 0.95})),
            ]

        @property
        def _llm_type(self) -> str:
            return "fake-dup"

        def bind_tools(self, tools, **kwargs):  # type: ignore[override]
            return self

        def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
            m = self._msgs[self._idx] if self._idx < len(self._msgs) else AIMessage(content="{}")
            self._idx += 1
            return ChatResult(generations=[ChatGeneration(message=m)])

    icd = ICD10Client(settings=cfg)
    icd.lookup = lambda cond, max_results=3: calls_executed.append(cond) or []
    icd.resolve_best_code = lambda cond: "S93.409A"
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False), icd10=icd)
    tools.pubmed.search = lambda q, max_results=4: []
    tools.research.search_clinical_evidence = lambda q, max_results=4, fetch_top_page=True: ""

    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=_FakeDupReActModel()),
        tools=tools,
        workspace_memory=mem,
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    st = graph.start_consultation("s-dup", "Twisted my ankle while running", patient_id="p_iso")
    assert st["report"].primary_diagnosis == "Ankle Sprain"
    # lookup_icd10 called ONLY ONCE despite two identical ReAct calls
    assert calls_executed == ["ankle sprain"]


def test_drowning_not_breathing_triggers_instant_protocol_and_live_emergency_coach(tmp_path):
    triage = TriageInterceptor()
    prompt = "MY FRIEND DROWNED AND WE JUST PULLED HIM OUTTA WATER HE'S NOT BREATHING"

    fast_res = triage.assess_fast(prompt)
    assert fast_res.level == TriageLevel.EMERGENCY
    assert fast_res.bypass_interview is True
    steps_low = " ".join(fast_res.immediate_steps).lower()
    do_not_low = " ".join(fast_res.do_not_do).lower()
    assert "5 initial rescue breaths" in steps_low
    assert "30 chest compressions" in steps_low
    assert "dry the chest" in steps_low
    assert "do not try to pump or press water" in do_not_low

    cfg = Settings(workspace_dir=tmp_path)
    coach_fake = GenericFakeChatModel(
        messages=iter(
            [
                "1. Place heel of one hand center of chest, interlock fingers.\n2. Push 5-6 cm deep at 100-120/min.",
                "Turn him onto his side (recovery position) immediately so water/vomit drains without entering his airway.",
            ]
        )
    )
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False))
    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=coach_fake),
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    app = create_app(graph_service=graph)
    client = TestClient(app)

    start = client.post("/v1/consult/start", json={"symptoms": prompt, "patient_id": "p_drown"}).json()
    assert start["status"] == "emergency"
    sid = start["session_id"]

    # Interactive coaching via dedicated endpoint
    c1 = client.post("/v1/emergency/coach", json={"session_id": sid, "message": "How deep should I push for CPR?"})
    assert c1.status_code == 200
    assert "5-6 cm" in c1.json()["reply"]
    assert c1.json()["turn_number"] == 1

    # Interactive coaching seamlessly via /v1/consult/reply as well
    c2 = client.post("/v1/consult/reply", json={"session_id": sid, "answer": "He just coughed up water and started breathing!"})
    assert c2.status_code == 200
    assert c2.json()["status"] == "emergency_coaching"
    assert "recovery position" in c2.json()["next_question"].lower()

    # Unknown session returns 404
    c404 = client.post("/v1/emergency/coach", json={"session_id": "missing", "message": "hello"})
    assert c404.status_code == 404


