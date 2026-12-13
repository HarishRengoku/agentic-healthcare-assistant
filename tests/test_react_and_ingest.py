"""Tests for multi-hop ReAct tool-calling loop, graceful fallback, and selective PDF ingestion."""

import json
import sqlite3
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from baymax.agents.graph import ClinicalAgentGraph
from baymax.config import Settings
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever, normalize_book_title
from baymax.rag.ingest import get_indexed_sources, ingest_pdf_files
from baymax.tools.icd10 import ICD10Client
from baymax.tools.registry import ClinicalToolRegistry


class _FakeReActChatModel(BaseChatModel):
    """Test chat model supporting both `.bind_tools()` ReAct calls and JSON responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        super().__init__()
        self._responses = list(responses)
        self._idx = 0

    @property
    def _llm_type(self) -> str:
        return "fake-react"

    def bind_tools(self, tools, **kwargs):  # type: ignore[override]
        return self

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self._idx < len(self._responses):
            msg = self._responses[self._idx]
            self._idx += 1
        else:
            msg = AIMessage(content="{}")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_multihop_react_tool_loop_captures_calculators_and_telemetry(tmp_path):
    qexp = AIMessage(
        content=json.dumps(
            {
                "clinical_terms": ["community-acquired pneumonia", "curb-65"],
                "expanded_query": "productive cough fever pneumonia elderly",
            }
        )
    )
    hop1_calc = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "calculate_clinical_score",
                "args": {"calculator": "curb65", "params": {"age": 72, "respiratory_rate": 32, "confusion": True}},
                "id": "call_hop1",
            }
        ],
    )
    hop2_rag = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_medical_textbooks",
                "args": {"query": "community acquired pneumonia inpatient CURB-65", "k": 3},
                "id": "call_hop2",
            }
        ],
    )
    hop3_done = AIMessage(content="CURB-65=3/5 indicates severe pneumonia requiring inpatient admission.")
    q1 = AIMessage(
        content=json.dumps(
            {
                "hypotheses": [
                    {"condition": "Community-Acquired Pneumonia", "probability": 82.0},
                    {"condition": "Acute Bronchitis", "probability": 18.0},
                ],
                "need_more_info": False,
                "next_question": "",
                "information_gain_rationale": "High risk CAP confirmed by CURB-65.",
            }
        )
    )
    dx = AIMessage(
        content=json.dumps(
            {
                "primary_diagnosis": "Community-Acquired Pneumonia",
                "confidence": "High",
                "triage_level": "URGENT",
                "medication_regimen": [
                    {
                        "name": "Amoxicillin-Clavulanate + Azithromycin",
                        "category": "Clinician-Prescribed Reference",
                        "typical_adult_dosage": "Per inpatient CAP protocol",
                        "frequency": "IV/PO per physician",
                        "duration": "5-7 days",
                        "purpose": "Empiric CAP antimicrobial reference",
                        "cautions": "Verify renal function and macrolide QT risk",
                    }
                ],
            }
        )
    )
    critic = AIMessage(content=json.dumps({"is_grounded": True, "groundedness_score": 0.94}))

    cfg = Settings(workspace_dir=tmp_path, min_follow_up_questions=0)
    llm = LLMClient(settings=cfg, chat_model=_FakeReActChatModel([qexp, hop1_calc, hop2_rag, hop3_done, q1, dx, critic]))
    retriever = HybridMedicalRetriever(settings=cfg, enable_dense=False)
    icd = ICD10Client(settings=cfg)
    icd.resolve_best_code = lambda cond: "J18.9"
    icd.lookup = lambda cond, max_results=3: []
    tools = ClinicalToolRegistry(retriever=retriever, icd10=icd)
    tools.pubmed.search = lambda q, max_results=4: []
    tools.research.search_clinical_evidence = lambda q, max_results=4, fetch_top_page=True: ""
    tools.openfda.fetch_drug_label = lambda d: {}

    graph = ClinicalAgentGraph(
        settings=cfg,
        llm_client=llm,
        tools=tools,
        workspace_memory=PatientWorkspaceMemory(cfg),
        case_store=CaseStore(cfg, use_ollama_embeddings=False),
        heartbeat_scheduler=HeartbeatScheduler(cfg),
    )

    state = graph.start_consultation(
        session_id="react-pna-1",
        initial_symptoms="72yo with fever, productive cough, confusion and fast breathing",
        patient_id="p_react",
    )
    report = state["report"]
    assert report.primary_diagnosis == "Community-Acquired Pneumonia"
    assert len(report.clinical_calculations) == 1
    assert report.clinical_calculations[0].calculator == "CURB-65"
    assert report.clinical_calculations[0].score == "3/5"

    trace_lines = (tmp_path / "live_trace.jsonl").read_text(encoding="utf-8")
    assert '"stage":"REACT"' in trace_lines or '"stage": "REACT"' in trace_lines
    assert '"stage":"CALC"' in trace_lines or '"stage": "CALC"' in trace_lines


def test_medgemma_casing_coercion():
    from baymax.schemas import ClinicalReportDraft

    draft = ClinicalReportDraft.model_validate(
        {
            "condition": "Streptococcal Pharyngitis",
            "confidence": "high",
            "triage_level": "Routine",
            "differentials": [{"condition": "Viral Pharyngitis", "likelihood": "medium"}],
            "medication_regimen": [
                {"name": "Amoxicillin", "category": "Prescription"},
                {"name": "Ibuprofen", "category": "First-Line"},
                {"name": "Warm salt water gargle", "category": "Lifestyle"},
            ],
        }
    )
    assert draft.confidence == "High"
    assert draft.triage_level.value == "ROUTINE"
    assert draft.differentials[0].likelihood == "Medium"
    assert draft.medication_regimen[0].category == "Clinician-Prescribed Reference"
    assert draft.medication_regimen[1].category == "OTC / First-Line"
    assert draft.medication_regimen[2].category == "Supportive / Lifestyle"


def test_textbook_title_normalization_and_ingest_duplicate_skip(tmp_path):
    assert normalize_book_title("2776.pdf") == "Tintinalli's Emergency Medicine Manual"
    assert normalize_book_title("Oxford.pdf") == "Oxford Handbook of Clinical Medicine (10th Ed.)"
    assert normalize_book_title("Minor-Emergencies.pdf") == "Minor Emergencies (3rd Ed.)"

    # Build minimal SQLite chroma metadata table to test duplicate skip without Ollama calls
    db_dir = tmp_path / "db"
    db_dir.mkdir()
    sqlite_path = db_dir / "chroma.sqlite3"
    conn = sqlite3.connect(str(sqlite_path))
    conn.execute("CREATE TABLE embedding_metadata (id INTEGER, key TEXT, string_value TEXT)")
    conn.execute("INSERT INTO embedding_metadata VALUES (1, 'source', '2776.pdf')")
    conn.commit()
    conn.close()

    cfg = Settings(workspace_dir=tmp_path, chroma_db_dir=db_dir)
    indexed = get_indexed_sources(cfg)
    assert "2776.pdf" in indexed

    fake_pdf = Path(tmp_path / "2776.pdf")
    fake_pdf.write_bytes(b"%PDF-1.4\n")
    counts = ingest_pdf_files([fake_pdf], settings=cfg, skip_existing=True)
    assert counts["2776.pdf"] == 0
