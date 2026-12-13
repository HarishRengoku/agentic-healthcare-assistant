"""Tests for EmergencyCoachEngine playbooks, offline fallback, clean emergency commit, Europe PMC circuit breaker, and Windows SQLite handle cleanup."""

import tempfile
from pathlib import Path

import httpx
import respx
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from baymax.agents.emergency_coach import EmergencyCoachEngine, match_procedure_playbook
from baymax.agents.graph import ClinicalAgentGraph
from baymax.cli.app import _short_model_label
from baymax.config import Settings
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.schemas import ClinicalReport, TriageLevel
from baymax.tools.medical_research import EUROPE_PMC_URL, MedicalResearchClient
from baymax.tools.registry import ClinicalToolRegistry


def test_all_nine_emergency_playbooks_match_accurately():
    samples = [
        ("i DONT KNOW HOW TO DO CPR", "Step-by-Step CPR"),
        ("he just coughed up water and started breathing", "Recovery Position"),
        ("the shirt is soaked in blood and I don't have a tourniquet", "Tourniquet"),
        ("someone brought an AED defibrillator", "AED"),
        ("she is choking and can't swallow", "Choking"),
        ("how do I inject the EpiPen?", "EpiPen"),
        ("he is having a seizure and shaking uncontrollably", "Seizure"),
        ("should I give aspirin for chest pain?", "Heart Attack"),
        ("his leg bone is sticking out from an open fracture", "Severe Burns & Open Fractures"),
    ]
    for msg, expected_title in samples:
        hits = match_procedure_playbook(msg)
        assert hits, f"Expected playbook match for: {msg}"
        assert any(expected_title in t for t, _ in hits), f"Expected {expected_title} in {[t for t, _ in hits]}"


def test_emergency_coach_prompt_structure_and_offline_fallback(tmp_path):
    seen_prompts: list[str] = []

    class _CapturingLLM(LLMClient):
        def invoke_text(self, prompt, system_prompt=None, temperature=None, tier="deep"):
            seen_prompts.append(prompt)
            assert tier == "tool"
            return "1. Kneel beside him and put the heel of one hand center of chest.\n2. Push 5-6 cm deep at 100-120/min."

    cfg = Settings(workspace_dir=tmp_path)
    coach = EmergencyCoachEngine(_CapturingLLM(cfg))
    reply = coach.reply(
        emergency_title="Drowning / Submersion / Cardiac Arrest (Not Breathing / No Pulse)",
        initial_symptoms="My friend drowned and is not breathing",
        user_message="i DONT KNOW HOW TO DO CPR",
        coach_history=[],
    )
    assert "heel of one hand" in reply
    assert seen_prompts
    assert "VERIFIED PHYSICAL GUIDE" in seen_prompts[0]
    assert "CORE PROTOCOL ALREADY SHOWN" not in seen_prompts[0]

    # Offline / LLM error fallback returns verified deterministic playbook directly
    class _FailingLLM(LLMClient):
        def invoke_text(self, prompt, system_prompt=None, temperature=None, tier="deep"):
            raise RuntimeError("Ollama offline")

    offline_coach = EmergencyCoachEngine(_FailingLLM(cfg))
    fallback = offline_coach.reply(
        emergency_title="Drowning / Submersion",
        initial_symptoms="pulled from water",
        user_message="i DONT KNOW HOW TO DO CPR",
        coach_history=[],
    )
    assert "5-6 cm" in fallback
    assert "5 steady rescue breaths" in fallback


def test_emergency_bypass_commit_is_unverified_and_proposes_no_profile_update(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    tools = ClinicalToolRegistry(retriever=HybridMedicalRetriever(cfg, enable_dense=False))
    store = CaseStore(cfg, use_ollama_embeddings=False)
    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=LLMClient(cfg, chat_model=GenericFakeChatModel(messages=iter([]))),
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=store,
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )
    st = graph.start_consultation(
        session_id="emerg-clean",
        initial_symptoms="I've been shot in the thigh. Blood is gushing out",
        patient_id="p_gunshot",
        region="Detroit",
    )
    assert st["report"].triage_level == TriageLevel.EMERGENCY
    assert st["profile_proposal"] is None
    assert st["scheduled_heartbeat_id"] is None
    # Emergency bypass does NOT pollute verified diagnostic case count
    assert store.get_statistics()["total_cases"] == 0


@respx.mock
def test_europe_pmc_circuit_breaker_skips_repeated_timeouts():
    route = respx.get(EUROPE_PMC_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
    client = MedicalResearchClient()
    assert client.search_europe_pmc("migraine") == []
    assert client.search_europe_pmc("pneumonia") == []
    # Circuit breaker tripped after first timeout -> only 1 HTTP attempt total
    assert route.call_count == 1


def test_sqlite_handles_close_cleanly_on_windows_tempdir():
    with tempfile.TemporaryDirectory() as td:
        cfg = Settings(workspace_dir=Path(td))
        cs = CaseStore(cfg, use_ollama_embeddings=False)
        hb = HeartbeatScheduler(cfg)
        rep = ClinicalReport(primary_diagnosis="Test URI", triage_level=TriageLevel.ROUTINE)
        cs.store_case("p1", "cough", rep)
        hb.schedule_for_report("p1", rep)
        assert cs.get_statistics()["total_cases"] == 1
        assert len(hb.list_upcoming("p1")) == 1

    assert _short_model_label("hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M") == "medgemma-4b-it:Q4_K_M"
    assert _short_model_label("qwen2.5:7b") == "qwen2.5:7b"


def test_telemetry_resets_between_cases_and_monitor_detects_truncation(tmp_path, monkeypatch):
    from baymax.cli import monitor
    from baymax.telemetry import TelemetryEmitter

    trace_file = tmp_path / "live_trace.jsonl"
    emitter = TelemetryEmitter(trace_file)

    # Simulate an old case with multiple events
    emitter.emit("TRIAGE", "Old Case 1", session_id="old-1111")
    emitter.emit("SYNTHESIS", "Old Diagnosis", session_id="old-1111")
    assert len(trace_file.read_text(encoding="utf-8").splitlines()) == 2

    # Starting a new case must truncate old lines and write a single RESET marker
    emitter.reset_for_new_case(session_id="new-2222", chief_complaint="Chest tightness")
    emitter.emit("TRIAGE", "New Case Triage", session_id="new-2222")
    lines = trace_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert "old-1111" not in trace_file.read_text(encoding="utf-8")
    assert '"stage":"RESET"' in lines[0]

    # Verify monitor.tail_trace renders RESET -> clears screen -> renders TRIAGE without stalling
    cleared = []
    rendered_titles = []
    monkeypatch.setattr(monitor.console, "clear", lambda: cleared.append(True))
    orig_render = monitor._render_event

    def spy_render(ev, trace_path=None):
        rendered_titles.append((ev.stage, ev.title))
        orig_render(ev, trace_path=trace_path)

    monkeypatch.setattr(monitor, "_render_event", spy_render)
    monitor.tail_trace(trace_file, from_start=True, poll_seconds=0.01, max_polls=2)

    assert len(cleared) >= 1
    assert ("RESET", "New Consultation Started") in rendered_titles
    assert ("TRIAGE", "New Case Triage") in rendered_titles


