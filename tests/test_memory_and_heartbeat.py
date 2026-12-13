"""Tests for OpenClaw-style tiered patient memory, SQLite CaseStore, and HeartbeatScheduler."""

from datetime import datetime, timedelta

from baymax.config import Settings
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.schemas import ClinicalReport, PatientProfile, TriageLevel


def test_patient_workspace_markdown_and_pii_sanitization(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    mem = PatientWorkspaceMemory(cfg)

    profile = PatientProfile(
        patient_id="harish_01",
        age=24,
        sex="male",
        region="Chennai",
        allergies=["penicillin"],
        chronic_conditions=["asthma"],
        active_medications=["albuterol"],
        notes="Harish",
    )
    mem.save_profile(profile)
    loaded = mem.load_profile("harish_01")
    assert loaded.age == 24
    assert loaded.region == "Chennai"
    assert "penicillin" in loaded.allergies
    assert "albuterol" in loaded.active_medications

    report = ClinicalReport(
        primary_diagnosis="Viral URI",
        icd10_code="J06.9",
        confidence="High",
        triage_level=TriageLevel.ROUTINE,
        red_flags=["Shortness of breath"],
    )
    mem.append_daily_log("harish_01", "Sore throat and low fever", report)
    ctx = mem.build_session_context("harish_01")
    assert "penicillin" in ctx
    assert "Viral URI" in ctx

    sanitized = mem.sanitize_for_external_search(
        "Harish harish@example.com +91 9876543210 dengue Chennai",
        patient_id="harish_01",
    )
    assert "harish@example.com" not in sanitized
    assert "9876543210" not in sanitized
    assert "dengue" in sanitized


def test_case_store_and_heartbeat_lifecycle(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    store = CaseStore(cfg, use_ollama_embeddings=False)
    hb = HeartbeatScheduler(cfg)

    report = ClinicalReport(
        primary_diagnosis="Dengue Fever",
        icd10_code="A90",
        confidence="High",
        triage_level=TriageLevel.ROUTINE,
        red_flags=["Bleeding gums", "Severe abdominal pain"],
    )
    saved = store.store_case("p1", "High fever, retro-orbital headache, joint pain", report, region="Chennai")
    assert saved.case_id == 1

    similar = store.find_similar_cases("High fever and pain behind eyes with joint ache", top_k=2)
    assert len(similar) == 1
    assert similar[0][0].primary_diagnosis == "Dengue Fever"

    due_past = hb.schedule_custom(
        patient_id="p1",
        condition_context="Dengue Fever",
        watch_red_flags=["Bleeding gums"],
        due_at=datetime.now() - timedelta(hours=1),
        case_id=saved.case_id,
    )
    due_list = hb.get_due_heartbeats(patient_id="p1")
    assert len(due_list) == 1
    assert due_list[0].heartbeat_id == due_past.heartbeat_id

    hb.complete_heartbeat(due_past.heartbeat_id, "Fever resolved")
    assert hb.get_due_heartbeats(patient_id="p1") == []


def test_case_store_rejects_low_similarity_dense_vectors(tmp_path):
    import numpy as np

    cfg = Settings(workspace_dir=tmp_path)
    store = CaseStore(cfg, use_ollama_embeddings=False)

    # Simulate 1024-dim dense embeddings (like mxbai-embed-large)
    v_dengue = np.zeros(1024, dtype=np.float32)
    v_dengue[0] = 1.0
    v_unrelated = np.zeros(1024, dtype=np.float32)
    v_unrelated[0] = 0.55
    v_unrelated[1] = 0.835  # cosine similarity ~0.55 (< 0.74 threshold)

    store._embed_text = lambda text: v_dengue.tolist() if "dengue" in text.lower() else v_unrelated.tolist()
    report = ClinicalReport(primary_diagnosis="Dengue Fever", icd10_code="A90")
    store.store_case("p1", "dengue fever", report)

    assert store.find_similar_cases("rectal bleeding hemorrhoids") == []
    assert len(store.find_similar_cases("dengue fever")) == 1

