"""Tests for BAYMAX v2.2 flagship upgrades: dual-model tiering, Bayesian differential, query expansion, longitudinal escalation, SOAP export, and ablation."""

from datetime import date, timedelta

from baymax.agents.graph import _normalize_and_diff_hypotheses
from baymax.cli.app import export_soap_note
from baymax.config import PREFERRED_FAST_LOCAL_MODELS, Settings
from baymax.eval.benchmark import evaluate_ablation
from baymax.eval.dataset import CLINICAL_VIGNETTES
from baymax.llm import LLMClient
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.query_expansion import expand_clinical_query
from baymax.schemas import (
    ClinicalReport,
    DifferentialHypothesis,
    MedicationGuidance,
    PatientProfile,
    ProfileUpdateProposal,
    TriageLevel,
)


def test_dual_model_tiering_resolves_fast_and_deep_models(monkeypatch):
    monkeypatch.setattr(
        "baymax.llm.list_ollama_models",
        lambda base_url: ["qwen2.5:7b", "llama3.2:3b", "mxbai-embed-large:latest"],
    )
    client = LLMClient(Settings())
    assert client.model_name == "qwen2.5:7b"
    assert client.fast_model_name == "llama3.2:3b"
    assert "llama3.2:3b" in PREFERRED_FAST_LOCAL_MODELS


def test_medical_query_expansion_maps_lay_terms_to_clinical():
    exp = expand_clinical_query(
        "There is bright red blood dripping from my anus and I have hard stool",
        use_llm=False,
    )
    terms_low = " ".join(exp.clinical_terms).lower()
    assert "hematochezia" in terms_low
    assert "internal hemorrhoids" in terms_low
    assert "constipation" in terms_low
    assert "hematochezia" in exp.expanded_query.lower()


def test_bayesian_differential_normalizes_and_computes_deltas():
    prev = [
        DifferentialHypothesis(condition="Internal Hemorrhoids", probability=60.0),
        DifferentialHypothesis(condition="Anal Fissure", probability=40.0),
    ]
    raw_new = [
        DifferentialHypothesis(condition="Internal Hemorrhoids", probability=80.0),
        DifferentialHypothesis(condition="Anal Fissure", probability=20.0),
    ]
    updated = _normalize_and_diff_hypotheses(raw_new, prev)
    assert round(sum(h.probability for h in updated), 1) == 100.0
    assert updated[0].condition == "Internal Hemorrhoids"
    assert updated[0].delta == 20.0
    assert updated[1].delta == -20.0


def test_longitudinal_escalation_and_profile_proposal_merge(tmp_path):
    cfg = Settings(workspace_dir=tmp_path)
    mem = PatientWorkspaceMemory(cfg)
    report = ClinicalReport(primary_diagnosis="Hemorrhoids", icd10_code="K64.8", triage_level=TriageLevel.ROUTINE)

    today = date.today()
    mem.append_daily_log("p_long", "Rectal bleeding after hard stool", report, day=today - timedelta(days=2))
    mem.append_daily_log("p_long", "Persistent rectal bleeding and stool straining", report, day=today - timedelta(days=1))

    alert = mem.detect_longitudinal_escalation("p_long", "Still having rectal bleeding with stool today")
    assert alert is not None
    assert "2 prior days" in alert

    proposal = ProfileUpdateProposal(
        region="Bangalore, India",
        new_allergies=["penicillin"],
        new_medications=["psyllium"],
    )
    updated_prof = mem.apply_profile_proposal("p_long", proposal)
    assert updated_prof.region == "Bangalore, India"
    assert updated_prof.allergies == ["penicillin"]
    assert updated_prof.active_medications == ["psyllium"]


def test_soap_note_export_contains_all_clinical_sections(tmp_path):
    report = ClinicalReport(
        primary_diagnosis="Internal Hemorrhoids",
        icd10_code="K64.8",
        confidence="High",
        triage_level=TriageLevel.ROUTINE,
        key_supporting_features=["Painless bright red dripping blood", "Hard stools"],
        medication_regimen=[
            MedicationGuidance(
                name="Psyllium husk",
                category="OTC / First-Line",
                typical_adult_dosage="5 g in 250 mL water",
                frequency="2 times daily",
                duration="14 days",
                purpose="Stool softening",
                cautions="Drink extra water",
            )
        ],
        red_flags=["Dizziness or syncope"],
    )
    prof = PatientProfile(patient_id="p_soap", age=25, sex="male", region="Bangalore")
    out_file = tmp_path / "soap.md"
    export_soap_note(report, "Blood dripping after stool", [("Painful?", "No")], prof, out_file)

    text = out_file.read_text(encoding="utf-8")
    assert "## S — Subjective" in text
    assert "## O — Objective" in text
    assert "## A — Assessment" in text
    assert "## P — Plan" in text
    assert "K64.8" in text
    assert "2 times daily" in text


def test_ablation_runner_executes_cleanly_on_sample_vignettes():
    res = evaluate_ablation(vignettes=CLINICAL_VIGNETTES[:5], k=3)
    assert res["mode"] == "ablation"
    assert len(res["configs"]) == 3
    assert res["triage"]["emergency_recall"] == 1.0

