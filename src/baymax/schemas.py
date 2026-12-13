"""Strict Pydantic v2 schemas for BAYMAX clinical workflows, tools, and memory."""

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class TriageLevel(str, Enum):
    EMERGENCY = "EMERGENCY"
    URGENT = "URGENT"
    ROUTINE = "ROUTINE"
    SELF_CARE = "SELF_CARE"


def _normalize_level(value: object) -> str:
    txt = str(value or "").strip().title()
    return txt if txt in {"High", "Medium", "Low"} else "Medium"


def _normalize_triage(value: object) -> TriageLevel:
    if isinstance(value, TriageLevel):
        return value
    norm = str(value or "ROUTINE").strip().upper().replace(" ", "_").replace("-", "_")
    for lvl in TriageLevel:
        if norm == lvl.value:
            return lvl
    return TriageLevel.ROUTINE


class TriageResult(BaseModel):
    level: TriageLevel = TriageLevel.ROUTINE
    red_flags_detected: list[str] = Field(default_factory=list)
    immediate_action: str = "Proceed with structured clinical interview."
    immediate_steps: list[str] = Field(default_factory=list)
    do_not_do: list[str] = Field(default_factory=list)
    rationale: str = ""
    bypass_interview: bool = False

    @field_validator("level", mode="before")
    @classmethod
    def _coerce_level(cls, value: object) -> TriageLevel:
        return _normalize_triage(value)

    @field_validator("red_flags_detected", "immediate_steps", "do_not_do", mode="before")
    @classmethod
    def _coerce_str_lists(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        return []


class VerificationResult(BaseModel):
    is_valid: bool = True
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    reason: str = "Medically relevant response."
    clarification_prompt: str | None = None


class TextbookCitation(BaseModel):
    book_title: str
    raw_source: str = ""
    page: int | str = "?"
    snippet: str
    score: float = 0.0
    retrieval_method: Literal["hybrid", "dense", "bm25"] = "hybrid"


class PubMedArticle(BaseModel):
    pmid: str
    title: str
    journal: str = ""
    pub_date: str = ""
    abstract: str = ""
    url: str = ""


class DrugInteractionAlert(BaseModel):
    drug_name: str
    interacting_with: str | None = None
    severity: Literal["HIGH", "MODERATE", "INFO"] = "INFO"
    warning: str
    source: str = "OpenFDA"


class ICD10Code(BaseModel):
    code: str
    description: str


class DifferentialItem(BaseModel):
    condition: str
    icd10_code: str = ""
    likelihood: Literal["High", "Medium", "Low"] = "Medium"
    supporting_features: list[str] = Field(default_factory=list)
    ruling_out_features: list[str] = Field(default_factory=list)

    @field_validator("likelihood", mode="before")
    @classmethod
    def _coerce_likelihood(cls, value: object) -> str:
        return _normalize_level(value)


class QueryExpansion(BaseModel):
    """Lay-to-clinical medical terminology expansion for RAG."""

    clinical_terms: list[str] = Field(default_factory=list)
    expanded_query: str = ""
    lay_to_clinical_map: dict[str, str] = Field(default_factory=dict)


class DifferentialHypothesis(BaseModel):
    """Live Bayesian hypothesis tracked on the differential probability board."""

    condition: str
    probability: float = Field(default=50.0, ge=0.0, le=100.0)
    delta: float = 0.0
    key_evidence: str = ""


class DifferentialBoardDecision(BaseModel):
    """Turn-by-turn differential tracker + highest information-gain follow-up question."""

    hypotheses: list[DifferentialHypothesis] = Field(default_factory=list)
    need_more_info: bool = True
    next_question: str = ""
    information_gain_rationale: str = ""

    @field_validator("hypotheses", mode="before")
    @classmethod
    def _coerce_hypotheses(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        coerced = []
        for item in value:
            if isinstance(item, str):
                coerced.append({"condition": item, "probability": 50.0})
            elif isinstance(item, dict):
                coerced.append(item)
        return coerced


class ProfileUpdateProposal(BaseModel):
    """Proposed durable updates to PATIENT.md extracted from a consultation."""

    region: str | None = None
    age: int | None = None
    sex: str | None = None
    new_allergies: list[str] = Field(default_factory=list)
    new_chronic_conditions: list[str] = Field(default_factory=list)
    new_medications: list[str] = Field(default_factory=list)
    rationale: str = ""

    @property
    def has_updates(self) -> bool:
        return bool(
            self.region
            or self.age is not None
            or self.sex
            or self.new_allergies
            or self.new_chronic_conditions
            or self.new_medications
        )


class MedicationGuidance(BaseModel):
    """Educational medication & treatment reference regimen (verify with a licensed clinician)."""

    name: str
    category: Literal[
        "OTC / First-Line",
        "Clinician-Prescribed Reference",
        "Supportive / Lifestyle",
    ] = "OTC / First-Line"
    typical_adult_dosage: str = "Standard label dose"
    frequency: str = "As directed on label / by clinician"
    duration: str = "Short-term until clinician review"
    purpose: str = ""
    cautions: str = "Verify allergies, renal/hepatic status, and drug interactions."

    @field_validator("category", mode="before")
    @classmethod
    def _coerce_category(cls, value: object) -> str:
        raw = str(value or "").strip().lower()
        if any(k in raw for k in ("clinician", "prescri", "rx", "antibiotic")):
            return "Clinician-Prescribed Reference"
        if any(k in raw for k in ("support", "lifestyle", "non-pharm", "self-care", "home")):
            return "Supportive / Lifestyle"
        return "OTC / First-Line"


class ClinicalReportDraft(BaseModel):
    """Focused LLM synthesis schema (tool-sourced citations/alerts/ICD-10 are attached deterministically)."""

    primary_diagnosis: str
    confidence: Literal["High", "Medium", "Low"] = "Medium"
    triage_level: TriageLevel = TriageLevel.ROUTINE
    differentials: list[DifferentialItem] = Field(default_factory=list)
    key_supporting_features: list[str] = Field(default_factory=list)
    regional_considerations: str = "Not applicable — presentation is non-infectious / not regionally driven."
    recommended_workup: list[str] = Field(default_factory=list)
    medication_regimen: list[MedicationGuidance] = Field(default_factory=list)
    supportive_care_and_otc_options: list[str] = Field(default_factory=list)
    clinician_discussion_medications: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_root_keys(cls, value: object) -> object:
        if not isinstance(value, dict):
            return value
        data = dict(value)
        if not data.get("primary_diagnosis"):
            for alias in ("condition", "diagnosis", "assessment", "primary_assessment"):
                if data.get(alias):
                    data["primary_diagnosis"] = data[alias]
                    break
        return data

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: object) -> str:
        return _normalize_level(value)

    @field_validator("triage_level", mode="before")
    @classmethod
    def _coerce_triage_level(cls, value: object) -> TriageLevel:
        return _normalize_triage(value)

    @field_validator(
        "key_supporting_features",
        "recommended_workup",
        "supportive_care_and_otc_options",
        "clinician_discussion_medications",
        "red_flags",
        mode="before",
    )
    @classmethod
    def _coerce_str_list(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        return []

    @field_validator("differentials", mode="before")
    @classmethod
    def _coerce_differentials(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        coerced = []
        for item in value:
            if isinstance(item, str):
                coerced.append({"condition": item})
            elif isinstance(item, dict):
                coerced.append(item)
        return coerced

    @field_validator("medication_regimen", mode="before")
    @classmethod
    def _coerce_med_regimen(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        coerced = []
        for item in value:
            if isinstance(item, str):
                coerced.append({"name": item})
            elif isinstance(item, dict):
                coerced.append(item)
        return coerced


class ClinicalCalculationResult(BaseModel):
    """Result from a deterministic clinical risk score or dosing calculator."""

    calculator: str
    score: str
    risk_category: str
    interpretation: str
    recommended_action: str
    inputs_used: dict[str, Any] = Field(default_factory=dict)


class ClinicalReport(BaseModel):
    primary_diagnosis: str
    icd10_code: str = ""
    confidence: Literal["High", "Medium", "Low"] = "Medium"
    triage_level: TriageLevel = TriageLevel.ROUTINE
    differentials: list[DifferentialItem] = Field(default_factory=list)
    key_supporting_features: list[str] = Field(default_factory=list)
    regional_considerations: str = "Not applicable — presentation is non-infectious / not regionally driven."
    recommended_workup: list[str] = Field(default_factory=list)
    medication_regimen: list[MedicationGuidance] = Field(default_factory=list)
    supportive_care_and_otc_options: list[str] = Field(default_factory=list)
    clinician_discussion_medications: list[str] = Field(default_factory=list)
    drug_safety_alerts: list[DrugInteractionAlert] = Field(default_factory=list)
    clinical_calculations: list[ClinicalCalculationResult] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)
    do_not_do: list[str] = Field(default_factory=list)
    citations: list[TextbookCitation] = Field(default_factory=list)
    pubmed_references: list[PubMedArticle] = Field(default_factory=list)
    longitudinal_alert: str | None = None
    disclaimer: str = (
        "Educational clinical decision support only. Not a medical diagnosis or prescription. "
        "Consult a licensed healthcare professional; seek emergency care for severe or worsening symptoms."
    )


class CriticReview(BaseModel):
    is_grounded: bool = True
    groundedness_score: float = Field(default=0.85, ge=0.0, le=1.0)
    safety_issues: list[str] = Field(default_factory=list)
    missing_considerations: list[str] = Field(default_factory=list)
    revision_instructions: str = ""

    @field_validator("safety_issues", "missing_considerations", mode="before")
    @classmethod
    def _coerce_review_lists(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        return []


class ToolRoutingPlan(BaseModel):
    use_textbook_rag: bool = True
    rag_query: str = ""
    use_condition_search: bool = True
    condition_search_query: str = ""
    use_epidemiology: bool = False
    epidemiology_focus: str = ""
    use_pubmed: bool = False
    pubmed_query: str = ""
    use_openfda: bool = False
    medications_to_check: list[str] = Field(default_factory=list)
    reasoning: str = ""


class FollowUpDecision(BaseModel):
    need_more_info: bool = True
    next_question: str = ""
    reason: str = ""


class LabValue(BaseModel):
    test_name: str
    value: str
    unit: str = ""
    reference_range: str = ""
    status: Literal["NORMAL", "HIGH", "LOW", "CRITICAL", "UNKNOWN"] = "UNKNOWN"


class LabAnalysisResult(BaseModel):
    source_file: str = ""
    extracted_values: list[LabValue] = Field(default_factory=list)
    abnormal_flags: list[str] = Field(default_factory=list)
    critical_alerts: list[str] = Field(default_factory=list)
    medications_detected: list[str] = Field(default_factory=list)
    drug_alerts: list[DrugInteractionAlert] = Field(default_factory=list)
    clinical_summary: str = ""
    raw_text_preview: str = ""

    @field_validator("abnormal_flags", "critical_alerts", "medications_detected", mode="before")
    @classmethod
    def _coerce_lab_str_lists(cls, value: object) -> list[str]:
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        return []

    @field_validator("extracted_values", mode="before")
    @classmethod
    def _coerce_lab_values(cls, value: object) -> list:
        if not isinstance(value, list):
            return []
        coerced = []
        for item in value:
            if isinstance(item, dict) and item.get("test_name"):
                coerced.append(
                    {
                        "test_name": str(item.get("test_name", "")),
                        "value": str(item.get("value", "")),
                        "unit": str(item.get("unit", "")),
                        "reference_range": str(item.get("reference_range", "")),
                        "status": str(item.get("status", "UNKNOWN")).upper()
                        if str(item.get("status", "UNKNOWN")).upper()
                        in {"NORMAL", "HIGH", "LOW", "CRITICAL", "UNKNOWN"}
                        else "UNKNOWN",
                    }
                )
        return coerced


class PatientProfile(BaseModel):
    patient_id: str = "default_patient"
    age: int | None = None
    sex: str = "unspecified"
    region: str = ""
    allergies: list[str] = Field(default_factory=list)
    chronic_conditions: list[str] = Field(default_factory=list)
    active_medications: list[str] = Field(default_factory=list)
    notes: str = ""


class CaseRecord(BaseModel):
    case_id: int | None = None
    patient_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    initial_symptoms: str
    region: str = ""
    primary_diagnosis: str
    icd10_code: str = ""
    confidence: str = "Medium"
    triage_level: TriageLevel = TriageLevel.ROUTINE
    report: ClinicalReport
    verified: bool = True


class HeartbeatTask(BaseModel):
    heartbeat_id: int | None = None
    patient_id: str
    case_id: int | None = None
    condition_context: str
    watch_red_flags: list[str] = Field(default_factory=list)
    due_at: datetime
    completed: bool = False
    outcome_notes: str | None = None

