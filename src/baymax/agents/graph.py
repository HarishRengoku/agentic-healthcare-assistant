"""LangGraph Stateful Multi-Agent Clinical Reasoning & Reflection Workflow."""

from __future__ import annotations

import json
import logging
import operator
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from baymax.agents.emergency_coach import EmergencyCoachEngine
from baymax.agents.triage import TriageInterceptor
from baymax.agents.verifier import ContextAwareVerifier
from baymax.config import Settings, get_settings
from baymax.llm import LLMClient
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.query_expansion import expand_clinical_query
from baymax.schemas import (
    ClinicalCalculationResult,
    ClinicalReport,
    ClinicalReportDraft,
    CriticReview,
    DifferentialBoardDecision,
    DifferentialHypothesis,
    DifferentialItem,
    DrugInteractionAlert,
    PatientProfile,
    ProfileUpdateProposal,
    PubMedArticle,
    TextbookCitation,
    ToolRoutingPlan,
    TriageLevel,
    TriageResult,
    VerificationResult,
)
from baymax.telemetry import TelemetryEmitter, make_telemetry_emitter
from baymax.tools.calculators import list_calculators, run_clinical_calculator
from baymax.tools.registry import ClinicalToolRegistry

logger = logging.getLogger(__name__)


class ClinicalState(TypedDict, total=False):
    session_id: str
    patient_id: str
    initial_symptoms: str
    region: str
    conversation_history: list[tuple[str, str]]
    # Mode control: "interactive_step" pauses after generating 1 question; "autonomous" loops via responder
    mode: str
    pending_question: str
    awaiting_user_reply: bool
    need_more_info: bool
    force_diagnose: bool

    # Memory & Profile
    soul_prompt: str
    patient_profile: PatientProfile
    memory_context: str
    similar_cases_summary: str
    longitudinal_alert: str | None

    # Safety & Triage
    triage: TriageResult

    # Autonomous Tool Execution Trace & Evidence
    tool_trace: Annotated[list[str], operator.add]
    citations: list[TextbookCitation]
    pubmed_articles: list[PubMedArticle]
    epidemiology_context: str
    condition_guidelines: str
    drug_alerts: list[DrugInteractionAlert]
    calculator_results: list[ClinicalCalculationResult]
    react_notes: str
    evidence_turns_snapshot: int
    differential_board: list[DifferentialHypothesis]

    # Output & Reflection
    report: ClinicalReport
    critic_review: CriticReview
    revision_count: int
    committed_case_id: int | None
    scheduled_heartbeat_id: int | None
    profile_proposal: ProfileUpdateProposal | None


class ClinicalAgentGraph:
    """
    Production LangGraph clinical workflow with:
      - Emergency Red-Flag Triage Interceptor
      - OpenClaw Tiered Patient Memory + Semantic CaseStore
      - Autonomous Clinical Tool Router (Hybrid RAG, PubMed, OpenFDA, Epidemiology)
      - Interactive or Autonomous Multi-Turn Questioning
      - Structured Pydantic Diagnosis + ICD-10 Lookup + Drug Safety Screening
      - Clinical Critic Reflection Loop (Groundedness & Safety Audit)
      - Proactive Follow-Up Heartbeat Scheduling
    """

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        tools: ClinicalToolRegistry | None = None,
        workspace_memory: PatientWorkspaceMemory | None = None,
        case_store: CaseStore | None = None,
        heartbeat_scheduler: HeartbeatScheduler | None = None,
        triage: TriageInterceptor | None = None,
        verifier: ContextAwareVerifier | None = None,
        responder_callback: Callable[[str, list[tuple[str, str]]], str] | None = None,
        telemetry: TelemetryEmitter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm_client or LLMClient(self.settings)
        self.tools = tools or ClinicalToolRegistry()
        self.memory = workspace_memory or PatientWorkspaceMemory(self.settings)
        self.case_store = case_store or CaseStore(self.settings)
        self.heartbeats = heartbeat_scheduler or HeartbeatScheduler(self.settings)
        self.triage = triage or TriageInterceptor(self.llm, use_llm_nuance=(self.llm._chat_model is None))
        self.verifier = verifier or ContextAwareVerifier(self.llm)
        self.responder_callback = responder_callback
        self.telemetry = telemetry or make_telemetry_emitter(self.settings)
        self.emergency_coach = EmergencyCoachEngine(self.llm, retriever=self.tools.retriever)
        self._emergency_coach_history: dict[str, list[tuple[str, str]]] = {}

        self._checkpointer = MemorySaver(
            serde=JsonPlusSerializer(
                allowed_msgpack_modules=[
                    ("baymax.schemas", "TriageLevel"),
                    ("baymax.schemas", "TriageResult"),
                    ("baymax.schemas", "PatientProfile"),
                    ("baymax.schemas", "TextbookCitation"),
                    ("baymax.schemas", "PubMedArticle"),
                    ("baymax.schemas", "DrugInteractionAlert"),
                    ("baymax.schemas", "DifferentialItem"),
                    ("baymax.schemas", "DifferentialHypothesis"),
                    ("baymax.schemas", "MedicationGuidance"),
                    ("baymax.schemas", "QueryExpansion"),
                    ("baymax.schemas", "ProfileUpdateProposal"),
                    ("baymax.schemas", "ClinicalCalculationResult"),
                    ("baymax.schemas", "ClinicalReport"),
                    ("baymax.schemas", "CriticReview"),
                ]
            )
        )
        self.graph = self._compile_graph()

    def _compile_graph(self):
        builder = StateGraph(ClinicalState)

        builder.add_node("triage", self._triage_node)
        builder.add_node("emergency_response", self._emergency_response_node)
        builder.add_node("load_context", self._load_context_node)
        builder.add_node("evidence_gather", self._evidence_gather_node)
        builder.add_node("follow_up", self._follow_up_node)
        builder.add_node("synthesize_diagnosis", self._synthesize_diagnosis_node)
        builder.add_node("critic_reflection", self._critic_reflection_node)
        builder.add_node("commit_memory", self._commit_memory_node)

        builder.add_edge(START, "triage")
        builder.add_conditional_edges(
            "triage",
            self._route_after_triage,
            {
                "emergency": "emergency_response",
                "continue": "load_context",
            },
        )
        builder.add_edge("emergency_response", "commit_memory")
        builder.add_edge("load_context", "evidence_gather")
        builder.add_edge("evidence_gather", "follow_up")
        builder.add_conditional_edges(
            "follow_up",
            self._route_after_follow_up,
            {
                "ask_again": "follow_up",
                "pause_for_user": END,
                "diagnose": "synthesize_diagnosis",
            },
        )
        builder.add_edge("synthesize_diagnosis", "critic_reflection")
        builder.add_conditional_edges(
            "critic_reflection",
            self._route_after_critic,
            {
                "revise": "synthesize_diagnosis",
                "commit": "commit_memory",
            },
        )
        builder.add_edge("commit_memory", END)

        return builder.compile(checkpointer=self._checkpointer)

    def get_graph_mermaid(self) -> str:
        """Return live Mermaid diagram of the compiled LangGraph workflow."""
        return self.graph.get_graph().draw_mermaid()

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------

    def _triage_node(self, state: ClinicalState) -> dict[str, Any]:
        symptoms = state.get("initial_symptoms", "")
        history = state.get("conversation_history", [])
        sid = state.get("session_id", "")
        # Assess ONLY patient utterances (never doctor questions) so asked questions don't false-trigger
        patient_answers = "\n".join(a for _q, a in history)
        result = self.triage.assess(symptoms, patient_answers)
        trace_msg = f"[Triage] Level={result.level.value} (bypass={result.bypass_interview})"
        self.telemetry.emit(
            "TRIAGE",
            f"Level={result.level.value}",
            detail=result.rationale,
            session_id=sid,
            data={"red_flags": result.red_flags_detected, "bypass": result.bypass_interview},
        )
        return {"triage": result, "tool_trace": [trace_msg]}

    @staticmethod
    def _route_after_triage(state: ClinicalState) -> str:
        triage = state.get("triage")
        if triage and triage.bypass_interview:
            return "emergency"
        return "continue"

    def _emergency_response_node(self, state: ClinicalState) -> dict[str, Any]:
        triage: TriageResult = state["triage"]
        symptoms = state.get("initial_symptoms", "")
        steps = triage.immediate_steps or [triage.immediate_action]
        report = ClinicalReport(
            primary_diagnosis=(
                triage.red_flags_detected[0]
                if triage.red_flags_detected
                else "Acute Medical Emergency"
            ),
            confidence="High",
            triage_level=TriageLevel.EMERGENCY,
            key_supporting_features=[symptoms, *triage.red_flags_detected],
            recommended_workup=["Immediate Emergency Department trauma/medical evaluation"],
            supportive_care_and_otc_options=steps,
            red_flags=triage.red_flags_detected,
            do_not_do=triage.do_not_do,
        )
        return {
            "report": report,
            "awaiting_user_reply": False,
            "need_more_info": False,
            "tool_trace": ["[Emergency] Bypassed interview and escalated with actionable first-aid steps."],
        }

    def _load_context_node(self, state: ClinicalState) -> dict[str, Any]:
        # Skip re-loading static workspace on mid-turn interactive replies
        if state.get("memory_context") and state.get("conversation_history"):
            return {}

        sid = state.get("session_id", "")
        patient_id = state.get("patient_id") or self.settings.default_patient_id
        soul = self.memory.load_soul()
        profile = self.memory.load_profile(patient_id)
        # Load ONLY durable demographics/allergies/meds — isolate new session from unrelated prior emergencies
        mem_ctx = self.memory.build_durable_profile_context(patient_id)
        region = state.get("region") or profile.region

        longitudinal_alert = self.memory.detect_longitudinal_escalation(
            patient_id, state.get("initial_symptoms", "")
        )
        similar = self.case_store.find_similar_cases(state.get("initial_symptoms", ""), top_k=3)
        if similar:
            sim_lines = [
                f"- Case #{rec.case_id} (sim={sim:.2f}): {rec.initial_symptoms} -> {rec.primary_diagnosis} ({rec.icd10_code})"
                for rec, sim in similar
            ]
            sim_summary = "\n".join(sim_lines)
        else:
            sim_summary = "No similar verified past cases found."

        trace = f"[Memory] Loaded PATIENT.md ({patient_id}); matched {len(similar)} prior case(s)."
        if longitudinal_alert:
            trace += f" [Longitudinal] {longitudinal_alert}"
        self.telemetry.emit(
            "MEMORY",
            f"Loaded {patient_id} ({len(similar)} similar prior cases)",
            detail=longitudinal_alert or sim_summary,
            session_id=sid,
            data={"allergies": profile.allergies, "active_meds": profile.active_medications, "region": region or "unset"},
        )
        return {
            "soul_prompt": soul,
            "patient_profile": profile,
            "region": region,
            "memory_context": mem_ctx,
            "similar_cases_summary": sim_summary,
            "longitudinal_alert": longitudinal_alert,
            "tool_trace": [trace],
        }

    def _run_parallel_evidence_bundle(
        self,
        state: ClinicalState,
        pre_expansion: Any | None = None,
        pre_citations: list[TextbookCitation] | None = None,
    ) -> dict[str, Any]:
        """Parallel tool execution bundle (used as safe fallback when ReAct tool calling is unavailable)."""
        sid = state.get("session_id", "")
        symptoms = state.get("initial_symptoms", "")
        history = state.get("conversation_history", [])
        region = state.get("region", "")
        patient_id = state.get("patient_id") or self.settings.default_patient_id
        profile: PatientProfile = state.get("patient_profile") or PatientProfile(patient_id=patient_id)

        convo_text = " ".join(a for _, a in history)
        top_hyps = [h.condition for h in state.get("differential_board", [])[:2]]
        hyp_hint = " ".join(top_hyps)
        combined_query = f"{symptoms} {convo_text} {hyp_hint}".strip()

        expansion = pre_expansion or expand_clinical_query(combined_query, llm_client=self.llm, use_llm=True)
        plan = self._plan_tools(expansion.expanded_query or combined_query, region, profile)
        if top_hyps and not plan.use_pubmed:
            plan.use_pubmed = True
            plan.pubmed_query = f"{top_hyps[0]} diagnosis treatment"

        traces: list[str] = [f"[Router] {plan.reasoning or 'Planned clinical evidence gathering'}"]
        if expansion.clinical_terms and pre_expansion is None:
            traces.append(f"[QueryExp] Terms: {', '.join(expansion.clinical_terms[:6])}")

        self.telemetry.emit(
            "ROUTER",
            "Query Expansion & Parallel Tool Plan",
            detail=plan.reasoning,
            session_id=sid,
            data={
                "clinical_terms": expansion.clinical_terms[:6],
                "rag_query": plan.rag_query,
                "use_condition_search": plan.use_condition_search,
                "use_epidemiology": plan.use_epidemiology,
                "use_pubmed": plan.use_pubmed,
                "use_openfda": plan.use_openfda,
            },
        )

        rag_query = f"{plan.rag_query or combined_query} {' '.join(expansion.clinical_terms[:4])}".strip()
        meds_to_check = list(dict.fromkeys([*profile.active_medications, *plan.medications_to_check]))
        t0 = time.perf_counter()

        citations: list[TextbookCitation] = list(pre_citations or [])
        guideline_ctx = ""
        epi_ctx = ""
        pubmed_articles: list[PubMedArticle] = []
        drug_alerts: list[DrugInteractionAlert] = []

        with ThreadPoolExecutor(max_workers=5) as pool:
            f_rag = None if citations else pool.submit(self.tools.retriever.retrieve, rag_query, self.settings.rag_top_k)

            f_guide = None
            if plan.use_condition_search:
                safe_cond_q = self.memory.sanitize_for_external_search(
                    plan.condition_search_query or rag_query, patient_id
                )
                f_guide = pool.submit(self.tools.epidemiology.search_clinical_guidelines, safe_cond_q)

            f_epi = None
            if region and plan.use_epidemiology:
                safe_region = self.memory.sanitize_for_external_search(region, patient_id)
                safe_symptoms = self.memory.sanitize_for_external_search(
                    plan.epidemiology_focus or symptoms, patient_id
                )
                f_epi = pool.submit(self.tools.epidemiology.search_regional_context, safe_region, safe_symptoms)

            f_pub = None
            if plan.use_pubmed:
                safe_pub_q = self.memory.sanitize_for_external_search(plan.pubmed_query or rag_query, patient_id)
                f_pub = pool.submit(self.tools.pubmed.search, safe_pub_q, 3)

            f_fda = None
            if meds_to_check and (plan.use_openfda or profile.active_medications):
                f_fda = pool.submit(self.tools.openfda.check_drug_safety, meds_to_check, profile.allergies)

            if f_rag is not None:
                citations = f_rag.result()
            if f_guide is not None:
                guideline_ctx = f_guide.result()
            if f_epi is not None:
                epi_ctx = f_epi.result()
            if f_pub is not None:
                pubmed_articles = f_pub.result()
            if f_fda is not None:
                drug_alerts = f_fda.result()

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        if pre_citations is None:
            traces.append(f"[HybridRAG] Retrieved {len(citations)} textbook passages in {elapsed_ms} ms (parallel)")
            self.telemetry.emit(
                "RAG",
                f"Retrieved {len(citations)} textbook chunks ({elapsed_ms} ms)",
                session_id=sid,
                data={
                    "query": rag_query[:120],
                    "top_hits": [f"{c.book_title} p.{c.page} ({c.retrieval_method}, {c.score})" for c in citations[:5]],
                },
            )
        if guideline_ctx:
            traces.append("[Research] Clinical guidelines & medical research retrieved")
            self.telemetry.emit("TOOL", "Clinical Research Search", detail=guideline_ctx[:500], session_id=sid)
        if epi_ctx:
            traces.append(f"[Epidemiology] Queried regional pathogens for '{region}'")
            self.telemetry.emit("TOOL", f"Epidemiology ({region})", detail=epi_ctx[:500], session_id=sid)
        if pubmed_articles:
            traces.append(f"[PubMed] Found {len(pubmed_articles)} peer-reviewed article(s)")
            self.telemetry.emit(
                "TOOL",
                f"PubMed ({len(pubmed_articles)} studies)",
                session_id=sid,
                data={"articles": [f"PMID {a.pmid}: {a.title}" for a in pubmed_articles]},
            )
        if meds_to_check and (plan.use_openfda or profile.active_medications):
            traces.append(f"[OpenFDA] Screened {len(meds_to_check)} med(s) -> {len(drug_alerts)} alert(s)")
            self.telemetry.emit(
                "TOOL",
                f"OpenFDA Safety ({len(drug_alerts)} alerts)",
                session_id=sid,
                data={
                    "meds": meds_to_check,
                    "alerts": [f"[{a.severity}] {a.drug_name}: {a.warning[:120]}" for a in drug_alerts],
                },
            )

        return {
            "citations": citations,
            "pubmed_articles": pubmed_articles,
            "epidemiology_context": epi_ctx,
            "condition_guidelines": guideline_ctx,
            "drug_alerts": drug_alerts,
            "calculator_results": list(state.get("calculator_results", [])),
            "react_notes": state.get("react_notes", ""),
            "evidence_turns_snapshot": len(history),
            "tool_trace": traces,
        }

    def _execute_react_tool(
        self,
        tool_name: str,
        tool_args: dict[str, Any],
        patient_id: str,
        profile: PatientProfile,
        bags: dict[str, Any],
    ) -> str:
        """Execute a single ReAct tool call ONCE, capturing typed clinical artifacts into `bags`."""
        sid = bags["session_id"]

        if tool_name == "search_medical_textbooks":
            q = str(tool_args.get("query", "")).strip()
            k = int(tool_args.get("k", 6) or 6)
            if not q:
                return "Missing required parameter 'query'."
            hits = self.tools.retriever.retrieve(q, k=max(1, min(k, 10)))
            existing = {(c.raw_source or c.book_title, str(c.page), c.snippet[:60]) for c in bags["citations"]}
            for h in hits:
                sig = (h.raw_source or h.book_title, str(h.page), h.snippet[:60])
                if sig not in existing:
                    bags["citations"].append(h)
                    existing.add(sig)
            return self.tools.retriever.format_citations_for_prompt(hits)

        if tool_name == "search_clinical_research":
            q = self.memory.sanitize_for_external_search(str(tool_args.get("query", "")).strip(), patient_id)
            max_res = int(tool_args.get("max_results", 4) or 4)
            if not q:
                return "Missing required parameter 'query'."
            out = self.tools.research.search_clinical_evidence(q, max_results=max(1, min(max_res, 6)))
            if out:
                bags["guideline_parts"].append(out)
            return out or "No clinical research results found."

        if tool_name == "fetch_medical_page":
            url = str(tool_args.get("url", "")).strip()
            if not url:
                return "Missing required parameter 'url'."
            page_txt = self.tools.research.fetch_authoritative_page(url)
            if page_txt and not page_txt.startswith(("Refused", "Unable")):
                bags["guideline_parts"].append(f"Full Clinical Page ({url}):\n{page_txt}")
            return page_txt

        if tool_name == "search_pubmed":
            q = self.memory.sanitize_for_external_search(str(tool_args.get("query", "")).strip(), patient_id)
            max_res = int(tool_args.get("max_results", 4) or 4)
            if not q:
                return "Missing required parameter 'query'."
            articles = self.tools.pubmed.search(q, max_results=max(1, min(max_res, 6)))
            seen_pmids = {a.pmid for a in bags["pubmed_articles"]}
            for a in articles:
                if a.pmid not in seen_pmids:
                    bags["pubmed_articles"].append(a)
                    seen_pmids.add(a.pmid)
            if not articles:
                return "No PubMed articles found."
            return "\n\n".join(
                f"PMID {a.pmid} ({a.pub_date}) — {a.title} [{a.journal}]\n{a.abstract}"
                for a in articles
            )

        if tool_name == "check_drug_safety":
            raw_meds = tool_args.get("medications") or []
            if isinstance(raw_meds, str):
                meds = [m.strip() for m in raw_meds.split(",") if m.strip()]
            else:
                meds = [str(m).strip() for m in raw_meds if str(m).strip()]
            raw_allergies = tool_args.get("allergies")
            allergies = (
                [str(a).strip() for a in raw_allergies if str(a).strip()]
                if isinstance(raw_allergies, list)
                else list(profile.allergies)
            )
            alerts = self.tools.openfda.check_drug_safety(meds, allergies=allergies)
            seen = {(a.drug_name, a.warning) for a in bags["drug_alerts"]}
            for a in alerts:
                if (a.drug_name, a.warning) not in seen:
                    bags["drug_alerts"].append(a)
                    seen.add((a.drug_name, a.warning))
            if not alerts:
                return "No drug interactions or allergy conflicts detected."
            return "\n".join(
                f"[{a.severity}] {a.drug_name}"
                + (f" + {a.interacting_with}" if a.interacting_with else "")
                + f": {a.warning} ({a.source})"
                for a in alerts
            )

        if tool_name == "lookup_icd10":
            cond = str(tool_args.get("condition", "")).strip()
            if not cond:
                return "Missing required parameter 'condition'."
            codes = self.tools.icd10.lookup(cond)
            return "\n".join(f"{c.code}: {c.description}" for c in codes) if codes else "No ICD-10-CM codes found."

        if tool_name == "search_regional_epidemiology":
            reg = self.memory.sanitize_for_external_search(
                str(tool_args.get("region") or bags["region"]).strip(), patient_id
            )
            symp = self.memory.sanitize_for_external_search(str(tool_args.get("symptoms", "")).strip(), patient_id)
            out = self.tools.epidemiology.search_regional_context(reg, symptoms=symp)
            if out and not out.startswith("No geographic"):
                bags["epi_parts"].append(out)
            return out

        if tool_name == "calculate_clinical_score":
            calc_name = str(tool_args.get("calculator", "")).strip()
            params = tool_args.get("params") or {}
            if not isinstance(params, dict):
                params = {}
            try:
                res = run_clinical_calculator(calc_name, params)
                seen_calcs = {(c.calculator, c.score) for c in bags["calculator_results"]}
                if (res.calculator, res.score) not in seen_calcs:
                    bags["calculator_results"].append(res)
                self.telemetry.emit(
                    "CALC",
                    f"{res.calculator} = {res.score}",
                    detail=f"{res.risk_category} — {res.recommended_action}",
                    session_id=sid,
                    data=res.inputs_used,
                )
                return json.dumps(res.model_dump(), indent=2)
            except ValueError as exc:
                return f"Calculator error: {exc}. Valid calculators: {', '.join(list_calculators())}"

        return f"Unknown tool: {tool_name}"

    def _run_evidence_bundle(self, state: ClinicalState) -> dict[str, Any]:
        """True bounded multi-hop ReAct Clinical Investigation loop with Hop-0 RAG + safe parallel fallback."""
        sid = state.get("session_id", "")
        symptoms = state.get("initial_symptoms", "")
        history = state.get("conversation_history", [])
        region = state.get("region", "")
        patient_id = state.get("patient_id") or self.settings.default_patient_id
        profile: PatientProfile = state.get("patient_profile") or PatientProfile(patient_id=patient_id)

        convo_text = " ".join(a for _, a in history)
        top_hyps = [h.condition for h in state.get("differential_board", [])[:2]]
        hyp_hint = " ".join(top_hyps)
        combined_query = f"{symptoms} {convo_text} {hyp_hint}".strip()

        # Hop 0: Fast clinical query expansion + Hybrid Textbook RAG grounding
        expansion = expand_clinical_query(combined_query, llm_client=self.llm, use_llm=True)
        rag_query = f"{expansion.expanded_query or combined_query} {' '.join(expansion.clinical_terms[:4])}".strip()
        t0 = time.perf_counter()
        baseline_citations = self.tools.retriever.retrieve(rag_query, k=self.settings.rag_top_k)
        rag_ms = round((time.perf_counter() - t0) * 1000, 1)

        traces: list[str] = []
        if expansion.clinical_terms:
            traces.append(f"[QueryExp] Terms: {', '.join(expansion.clinical_terms[:6])}")
        traces.append(f"[HybridRAG] Retrieved {len(baseline_citations)} baseline textbook passages in {rag_ms} ms")

        self.telemetry.emit(
            "RAG",
            f"Baseline {len(baseline_citations)} textbook chunks ({rag_ms} ms)",
            session_id=sid,
            data={
                "query": rag_query[:120],
                "top_hits": [f"{c.book_title} p.{c.page} ({c.retrieval_method}, {c.score})" for c in baseline_citations[:5]],
            },
        )

        # Accumulator bags seeded with any prior turn artifacts
        bags: dict[str, Any] = {
            "session_id": sid,
            "region": region,
            "citations": list(baseline_citations),
            "pubmed_articles": list(state.get("pubmed_articles", [])),
            "drug_alerts": list(state.get("drug_alerts", [])),
            "calculator_results": list(state.get("calculator_results", [])),
            "guideline_parts": [state["condition_guidelines"]] if state.get("condition_guidelines") else [],
            "epi_parts": [state["epidemiology_context"]] if state.get("epidemiology_context") else [],
        }
        # Merge previously stored citations without duplicates
        seen_cits = {(c.raw_source or c.book_title, str(c.page), c.snippet[:60]) for c in bags["citations"]}
        for prev_c in state.get("citations", []):
            sig = (prev_c.raw_source or prev_c.book_title, str(prev_c.page), prev_c.snippet[:60])
            if sig not in seen_cits:
                bags["citations"].append(prev_c)
                seen_cits.add(sig)

        # Multi-hop ReAct tool-calling investigation
        lc_tools = self.tools.build_langchain_tools()
        max_hops = max(1, self.settings.max_react_hops)
        react_succeeded = False
        react_tool_hops = 0
        react_notes = ""

        try:
            tool_model = self.llm.get_tool_chat_model(lc_tools, temperature=0.0)
            history_str = "\n".join(f"Q: {q}\nA: {a}" for q, a in history) or "None yet."
            board_str = (
                "\n".join(f"- {h.condition}: {h.probability:.1f}%" for h in state.get("differential_board", []))
                or "Not established yet."
            )
            clues_str = self.tools.retriever.format_citations_for_prompt(baseline_citations[:4])

            messages: list[Any] = [
                SystemMessage(
                    content=(
                        "You are BAYMAX Clinical Investigator. Reason step-by-step and call clinical tools ONLY when genuinely useful.\n"
                        "STRICT TOOL RULES:\n"
                        "- search_clinical_research / search_medical_textbooks / search_pubmed: check evidence for the current symptoms/differentials.\n"
                        "- search_regional_epidemiology: ONLY call for fever, rash, infectious diarrhea, respiratory infection, or suspected outbreak/endemic illness. NEVER call for trauma, gunshot/stab wounds, mechanical injuries, or isolated Bell's palsy.\n"
                        "- calculate_clinical_score: ONLY call when the patient's presentation matches that score (e.g., curb65 ONLY for pneumonia, qsofa ONLY for suspected sepsis, heart ONLY for chest pain) AND you have real numeric values. NEVER pass 'unknown' or placeholder strings.\n"
                        "- NEVER repeat an identical tool call with the same arguments. Once you have solid evidence, stop calling tools and summarize concisely."
                    )
                ),
                HumanMessage(
                    content=(
                        f"PATIENT PROFILE: age={profile.age or 'unknown'}, sex={profile.sex}, region={region or 'unspecified'}, "
                        f"allergies={profile.allergies or 'None'}, active_meds={profile.active_medications or 'None'}, "
                        f"chronic={profile.chronic_conditions or 'None'}\n"
                        f"INITIAL SYMPTOMS: {symptoms}\n"
                        f"Q&A HISTORY:\n{history_str}\n"
                        f"CURRENT DIFFERENTIAL BOARD:\n{board_str}\n\n"
                        f"HOP-0 TEXTBOOK CLUES:\n{clues_str[:1600]}"
                    )
                ),
            ]

            called_tools: set[str] = set()
            seen_calls: set[tuple[str, str]] = set()
            for hop in range(1, max_hops + 1):
                ai_msg = tool_model.invoke(messages)
                tool_calls = getattr(ai_msg, "tool_calls", None) or []
                if not tool_calls:
                    react_notes = str(getattr(ai_msg, "content", "")).strip()[:800]
                    react_succeeded = True
                    self.telemetry.emit(
                        "REACT",
                        f"Investigation Complete ({react_tool_hops} tool hop(s))",
                        detail=react_notes or "Clinical evidence sufficiency reached.",
                        session_id=sid,
                    )
                    break

                messages.append(ai_msg)
                hop_executed = 0
                for idx, tc in enumerate(tool_calls[:3], 1):
                    t_name = str(tc.get("name", ""))
                    t_args = dict(tc.get("args") or {})
                    t_id = str(tc.get("id") or f"hop{hop}_call{idx}")
                    call_sig = (t_name, json.dumps(t_args, sort_keys=True, default=str))
                    if call_sig in seen_calls:
                        messages.append(
                            ToolMessage(
                                content="Duplicate tool call skipped — you already ran this exact query above. Proceed with new evidence or summarize.",
                                tool_call_id=t_id,
                            )
                        )
                        continue
                    seen_calls.add(call_sig)
                    hop_executed += 1
                    called_tools.add(t_name)

                    obs = self._execute_react_tool(t_name, t_args, patient_id, profile, bags)
                    traces.append(f"[ReAct Hop {hop}] {t_name}({json.dumps(t_args)[:90]})")
                    self.telemetry.emit(
                        "REACT",
                        f"Hop {hop}/{max_hops} -> {t_name}",
                        detail=obs[:450],
                        session_id=sid,
                        data={"args": t_args},
                    )
                    messages.append(ToolMessage(content=obs[:1800], tool_call_id=t_id))
                if hop_executed > 0:
                    react_tool_hops += 1
                else:
                    react_succeeded = True
                    react_notes = f"Stopped after duplicate call check ({react_tool_hops} hop(s) completed)."
                    break
            else:
                react_succeeded = True
                react_notes = f"Completed {react_tool_hops} ReAct investigation hops using: {', '.join(sorted(called_tools))}."
                self.telemetry.emit(
                    "REACT",
                    f"Completed {react_tool_hops} ReAct hops",
                    detail=react_notes,
                    session_id=sid,
                )
        except Exception as exc:
            logger.warning("ReAct tool-calling loop unavailable/failed (%s); falling back to parallel router.", exc)
            traces.append(f"[ReAct-Fallback] {exc}")

        if not react_succeeded or (react_tool_hops == 0 and len(history) == 0):
            # If the model refused/skipped all tools or threw an error, run the structured parallel router
            fallback_res = self._run_parallel_evidence_bundle(
                state, pre_expansion=expansion, pre_citations=bags["citations"]
            )
            fallback_res["calculator_results"] = bags["calculator_results"]
            fallback_res["react_notes"] = react_notes or fallback_res.get("react_notes", "")
            fallback_res["tool_trace"] = [*traces, *fallback_res.get("tool_trace", [])]
            return fallback_res

        # Mandatory safety & top-differential evidence guard before final synthesis
        if top_hyps and not bags["pubmed_articles"]:
            safe_q = self.memory.sanitize_for_external_search(f"{top_hyps[0]} diagnosis treatment", patient_id)
            pub_hits = self.tools.pubmed.search(safe_q, max_results=3)
            if pub_hits:
                bags["pubmed_articles"].extend(pub_hits)
                traces.append(f"[PubMed-Guard] Retrieved {len(pub_hits)} peer-reviewed article(s) for {top_hyps[0]}")
        if top_hyps and not bags["guideline_parts"]:
            safe_q = self.memory.sanitize_for_external_search(f"{top_hyps[0]} clinical guidelines", patient_id)
            res_txt = self.tools.research.search_clinical_evidence(safe_q, max_results=3, fetch_top_page=True)
            if res_txt:
                bags["guideline_parts"].append(res_txt)
                traces.append(f"[Research-Guard] Retrieved MedlinePlus/EuropePMC evidence for {top_hyps[0]}")
        if profile.active_medications and not bags["drug_alerts"]:
            fda_hits = self.tools.openfda.check_drug_safety(profile.active_medications, allergies=profile.allergies)
            if fda_hits:
                bags["drug_alerts"].extend(fda_hits)

        return {
            "citations": bags["citations"],
            "pubmed_articles": bags["pubmed_articles"],
            "epidemiology_context": "\n\n".join(dict.fromkeys(bags["epi_parts"])),
            "condition_guidelines": "\n\n".join(dict.fromkeys(bags["guideline_parts"])),
            "drug_alerts": bags["drug_alerts"],
            "calculator_results": bags["calculator_results"],
            "react_notes": react_notes,
            "evidence_turns_snapshot": len(history),
            "tool_trace": traces,
        }

    def _evidence_gather_node(self, state: ClinicalState) -> dict[str, Any]:
        history = state.get("conversation_history", [])
        # Run initial evidence bundle on Turn 0; skip redundant mid-turn re-runs until synthesis
        if state.get("evidence_turns_snapshot") is not None and (
            state.get("force_diagnose")
            or (0 < len(history) < self.settings.max_follow_up_questions and state.get("mode") != "autonomous")
        ):
            return {}
        return self._run_evidence_bundle(state)

    def _plan_tools(
        self,
        combined_query: str,
        region: str,
        profile: PatientProfile,
    ) -> ToolRoutingPlan:
        """Let the LLM autonomously choose which clinical tools are warranted."""
        prompt = (
            "You are a clinical tool router. Decide which tools to invoke for this patient case.\n"
            f"SYMPTOMS & ANSWERS: {combined_query}\n"
            f"REGION: {region or 'unspecified'}\n"
            f"ACTIVE MEDICATIONS: {', '.join(profile.active_medications) or 'None'}\n"
            f"ALLERGIES: {', '.join(profile.allergies) or 'None'}\n\n"
            "Available tools:\n"
            "- use_textbook_rag: always true, craft focused medical terms in rag_query.\n"
            "- use_condition_search: true when searching clinical diagnosis/treatment guidelines for the suspected condition will improve management.\n"
            "- condition_search_query: concise clinical query for guidelines (e.g., 'painless bright red rectal bleeding hemorrhoids treatment').\n"
            "- use_epidemiology: true ONLY if fever, rash, infectious diarrhea, respiratory infection, or endemic/vector-borne exposure makes regional pathogens relevant. Set FALSE for mechanical, surgical, or non-infectious issues.\n"
            "- use_pubmed: true if complex, atypical, or treatment-specific literature would help.\n"
            "- use_openfda: true if active medications exist or symptoms suggest a drug reaction.\n"
            "- medications_to_check: any drug names mentioned."
        )
        return self.llm.invoke_structured(
            prompt,
            schema=ToolRoutingPlan,
            fallback_factory=lambda: ToolRoutingPlan(
                use_textbook_rag=True,
                rag_query=combined_query[:180],
                use_condition_search=True,
                condition_search_query=combined_query[:120],
                use_epidemiology=False,
                use_pubmed=False,
                use_openfda=bool(profile.active_medications),
                medications_to_check=list(profile.active_medications),
                reasoning="Heuristic tool routing fallback.",
            ),
            temperature=0.0,
            tier="fast",
        )

    def _follow_up_node(self, state: ClinicalState) -> dict[str, Any]:
        history = list(state.get("conversation_history", []))
        symptoms = state.get("initial_symptoms", "")
        mode = state.get("mode", "interactive_step")
        prev_board: list[DifferentialHypothesis] = list(state.get("differential_board", []))

        # If caller explicitly requested final synthesis or max questions reached, go to diagnosis
        if state.get("force_diagnose") or len(history) >= self.settings.max_follow_up_questions:
            return {
                "need_more_info": False,
                "awaiting_user_reply": False,
                "pending_question": "",
            }

        citations_text = self.tools.retriever.format_citations_for_prompt(state.get("citations", [])[:3])
        history_str = "\n".join(f"Q{i}: {q}\nA{i}: {a}" for i, (q, a) in enumerate(history, 1))
        prev_board_str = (
            "\n".join(f"- {h.condition}: {h.probability:.1f}%" for h in prev_board)
            if prev_board
            else "Initial intake — establish baseline differential probabilities."
        )

        must_ask = len(history) < self.settings.min_follow_up_questions
        prompt = (
            "You are a clinical diagnostician maintaining a live Bayesian Differential Board.\n"
            f"INITIAL SYMPTOMS: {symptoms}\n"
            f"REGION: {state.get('region', 'unspecified')}\n"
            f"PATIENT CONTEXT:\n{state.get('memory_context', '')[:500]}\n\n"
            f"PREVIOUS DIFFERENTIAL BOARD:\n{prev_board_str}\n\n"
            f"CONVERSATION SO FAR ({len(history)} questions asked):\n{history_str or 'None yet.'}\n\n"
            f"TEXTBOOK CLUES:\n{citations_text[:900]}\n\n"
            "TASKS:\n"
            "1. Update `hypotheses` with the top 3-4 candidate conditions and probabilities (0-100) based on ALL answers so far.\n"
            "2. NEVER repeat, rephrase, or re-ask any topic already answered above.\n"
            "3. Formulate ONE highest information-gain question (`next_question`) that best separates the top 2 hypotheses or checks uncovered red flags.\n"
            + ("4. You MUST ask 1 focused question (`need_more_info=true`).\n" if must_ask else "4. If top hypothesis probability is clear and red flags are checked, set `need_more_info=false`.\n")
            + "5. Explain the clinical discrimination logic in `information_gain_rationale`."
        )
        decision = self.llm.invoke_structured(
            prompt,
            schema=DifferentialBoardDecision,
            system_prompt=state.get("soul_prompt"),
            fallback_factory=lambda: DifferentialBoardDecision(
                hypotheses=prev_board,
                need_more_info=must_ask,
                next_question="When did these symptoms start, and have they gotten better or worse?",
                information_gain_rationale="Fallback clinical timing question.",
            ),
            temperature=0.2,
            tier="deep",
        )

        board = _normalize_and_diff_hypotheses(decision.hypotheses, prev_board)

        if must_ask and not decision.next_question:
            decision.need_more_info = True
            decision.next_question = "When did these symptoms start, and have you noticed any fever or other symptoms?"

        sid = state.get("session_id", "")
        self.telemetry.emit(
            "DIFFERENTIAL",
            "Live Bayesian Differential Update" if board else "Follow-Up Reasoning",
            detail=decision.information_gain_rationale,
            session_id=sid,
            data={
                "hypotheses": [h.model_dump() for h in board],
                "need_more_info": decision.need_more_info,
                "next_question": decision.next_question,
            },
        )

        if not decision.need_more_info:
            return {
                "differential_board": board,
                "need_more_info": False,
                "awaiting_user_reply": False,
                "pending_question": "",
            }

        # In autonomous mode (e.g., benchmark evaluation), invoke responder callback immediately
        if mode == "autonomous" and self.responder_callback is not None:
            answer = self.responder_callback(decision.next_question, history)
            # Run triage on new patient answer immediately!
            triage_update = self.triage.assess(answer, f"{symptoms}\n{history_str}")
            updated_history = [*history, (decision.next_question, answer)]
            if triage_update.bypass_interview:
                return {
                    "differential_board": board,
                    "conversation_history": updated_history,
                    "triage": triage_update,
                    "need_more_info": False,
                    "awaiting_user_reply": False,
                    "tool_trace": [f"[FollowUp-Auto] Triage escalated on answer: {triage_update.level.value}"],
                }
            return {
                "differential_board": board,
                "conversation_history": updated_history,
                "need_more_info": True,
                "awaiting_user_reply": False,
                "pending_question": decision.next_question,
            }

        # In interactive mode, pause and return question to CLI / FastAPI caller
        return {
            "differential_board": board,
            "need_more_info": True,
            "awaiting_user_reply": True,
            "pending_question": decision.next_question,
        }

    @staticmethod
    def _route_after_follow_up(state: ClinicalState) -> str:
        if state.get("triage") and state["triage"].bypass_interview:
            return "diagnose"
        if not state.get("need_more_info", False):
            return "diagnose"
        if state.get("awaiting_user_reply", False):
            return "pause_for_user"
        return "ask_again"

    def _synthesize_diagnosis_node(self, state: ClinicalState) -> dict[str, Any]:
        sid = state.get("session_id", "")
        symptoms = state.get("initial_symptoms", "")
        history = state.get("conversation_history", [])
        extra_traces: list[str] = []

        # Refresh evidence once with the full Q&A history if new answers arrived since last tool pass
        if len(history) > state.get("evidence_turns_snapshot", 0) and not state.get("critic_review"):
            refreshed = self._run_evidence_bundle(state)
            citations = refreshed["citations"]
            pubmed_articles = refreshed["pubmed_articles"]
            epi_ctx = refreshed["epidemiology_context"]
            guideline_ctx = refreshed["condition_guidelines"]
            drug_alerts = list(refreshed["drug_alerts"])
            calculator_results = list(refreshed.get("calculator_results", []))
            react_notes = refreshed.get("react_notes", "")
            extra_traces.extend(refreshed["tool_trace"])
        else:
            citations = state.get("citations", [])
            pubmed_articles = state.get("pubmed_articles", [])
            epi_ctx = state.get("epidemiology_context", "")
            guideline_ctx = state.get("condition_guidelines", "")
            drug_alerts = list(state.get("drug_alerts", []))
            calculator_results = list(state.get("calculator_results", []))
            react_notes = state.get("react_notes", "")

        profile: PatientProfile = state.get("patient_profile") or PatientProfile()
        critic_notes = ""
        if state.get("critic_review") and state["critic_review"].revision_instructions:
            critic_notes = f"\nPREVIOUS CRITIC REVISION NOTES:\n{state['critic_review'].revision_instructions}\n"

        convo_text = f"Initial Symptoms: {symptoms}\n" + "\n".join(
            f"Doctor: {q}\nPatient: {a}" for q, a in history
        )
        board_text = "\n".join(
            f"- {h.condition}: {h.probability:.1f}% ({h.key_evidence})"
            for h in state.get("differential_board", [])
        ) or "None yet."
        citations_text = self.tools.retriever.format_citations_for_prompt(citations[:4])
        pubmed_text = "\n".join(
            f"- PMID {a.pmid}: {a.title} ({a.pub_date})" for a in pubmed_articles
        ) or "None queried."
        calc_text = "\n".join(
            f"- {c.calculator}: {c.score} ({c.risk_category}) -> {c.recommended_action}"
            for c in calculator_results
        ) or "None computed."

        prompt = (
            "Synthesize an evidence-based structured ClinicalReport.\n"
            "CLINICAL & MEDICATION SAFETY RULES:\n"
            "- Name a clinical DISEASE or SYNDROME as `primary_diagnosis` (e.g., 'Migraine with Visual Aura'), NOT an isolated raw symptom (e.g., 'Unilateral Central Scotoma').\n"
            "- Base ALL symptoms, findings, and medications STRICTLY on the CURRENT PATIENT CONVERSATION below. NEVER copy symptoms (like diarrhea, fever, or vomiting) from historical logs unless explicitly reported in this conversation.\n"
            "- Every medication in `medication_regimen` MUST directly treat `primary_diagnosis` or currently reported symptoms. Populate 2-4 entries covering `OTC / First-Line`, `Supportive / Lifestyle`, and `Clinician-Prescribed Reference` (with exact adult dose, frequency, duration, purpose, and cautions).\n"
            "- Respect patient allergies strictly.\n"
            "- If REGIONAL EPIDEMIOLOGY is 'Not queried (non-infectious presentation)', set `regional_considerations` to 'Not applicable — non-infectious presentation.'\n\n"
            f"PATIENT CONTEXT:\n{state.get('memory_context', '')[:600]}\n\n"
            f"BAYESIAN DIFFERENTIAL BOARD:\n{board_text}\n\n"
            f"REACT CLINICAL INVESTIGATION NOTES:\n{react_notes or 'Standard evidence retrieval completed.'}\n\n"
            f"DETERMINISTIC CLINICAL CALCULATORS:\n{calc_text}\n\n"
            f"CURRENT PATIENT CONVERSATION:\n{convo_text}\n\n"
            f"PAST SIMILAR CASES:\n{state.get('similar_cases_summary', '')[:300]}\n\n"
            f"MEDICAL TEXTBOOK EVIDENCE:\n{citations_text[:1800]}\n\n"
            f"CLINICAL RESEARCH & GUIDELINES (NIH MedlinePlus / Europe PMC):\n{(guideline_ctx or 'None')[:1200]}\n\n"
            f"REGIONAL EPIDEMIOLOGY ({state.get('region', 'unspecified')}):\n{(epi_ctx or 'Not queried (non-infectious presentation)')[:700]}\n\n"
            f"PUBMED LITERATURE:\n{pubmed_text}\n"
            f"{critic_notes}"
        )

        draft = self.llm.invoke_structured(
            prompt,
            schema=ClinicalReportDraft,
            system_prompt=state.get("soul_prompt"),
            fallback_factory=lambda: ClinicalReportDraft(
                primary_diagnosis="Undifferentiated Clinical Presentation (Requires In-Person Evaluation)",
                confidence="Low",
                triage_level=state.get("triage", TriageResult()).level,
                key_supporting_features=[symptoms],
                recommended_workup=["In-person physical examination and baseline labs"],
                supportive_care_and_otc_options=["Rest and oral hydration while seeking evaluation"],
                red_flags=["Worsening fever, shortness of breath, confusion, or severe pain"],
            ),
            temperature=0.15,
        )
        report = ClinicalReport(**draft.model_dump())

        # Attach real tool outputs and resolve ICD-10 codes
        report.citations = citations[:6]
        report.pubmed_references = pubmed_articles
        report.clinical_calculations = calculator_results
        if not report.icd10_code and report.primary_diagnosis:
            report.icd10_code = self.tools.icd10.resolve_best_code(report.primary_diagnosis)

        enriched_diffs: list[DifferentialItem] = []
        for diff in report.differentials[:4]:
            if not diff.icd10_code and diff.condition:
                diff = diff.model_copy(update={"icd10_code": self.tools.icd10.resolve_best_code(diff.condition)})
            enriched_diffs.append(diff)
        report.differentials = enriched_diffs

        # Cross-check ALL recommended regimen & discussion meds via OpenFDA + therapeutic relevance audit
        regimen_names = [m.name.split("(")[0].strip() for m in report.medication_regimen]
        suggested_meds = [*regimen_names, *report.clinician_discussion_medications]
        combined_meds = list(dict.fromkeys([*profile.active_medications, *suggested_meds]))
        if combined_meds:
            extra_alerts = self.tools.openfda.check_drug_safety(
                combined_meds[:6],
                allergies=profile.allergies,
            )
            relevance_alerts = self.tools.openfda.audit_regimen_relevance(
                suggested_meds,
                report.primary_diagnosis,
                convo_text,
                patient_age=profile.age,
            )
            drug_alerts = list(
                {(a.drug_name, a.warning): a for a in [*drug_alerts, *extra_alerts, *relevance_alerts]}.values()
            )
            if extra_alerts or relevance_alerts:
                extra_traces.append(
                    f"[OpenFDA-Audit] Screened {len(combined_meds[:6])} recommended med(s) -> {len(drug_alerts)} alert(s)"
                )

        report.drug_safety_alerts = drug_alerts
        triage_lvl = state.get("triage", TriageResult()).level
        if triage_lvl in {TriageLevel.EMERGENCY, TriageLevel.URGENT}:
            report.triage_level = triage_lvl

        longitudinal_alert = state.get("longitudinal_alert")
        if longitudinal_alert:
            report.longitudinal_alert = longitudinal_alert
            if report.triage_level in {TriageLevel.ROUTINE, TriageLevel.SELF_CARE}:
                report.triage_level = TriageLevel.URGENT

        self.telemetry.emit(
            "SYNTHESIS",
            f"Primary: {report.primary_diagnosis} ({report.icd10_code or 'N/A'})",
            session_id=sid,
            data={
                "confidence": report.confidence,
                "med_regimen_count": len(report.medication_regimen),
                "differentials": [f"{d.condition} ({d.icd10_code})" for d in report.differentials],
            },
        )
        return {
            "citations": citations,
            "pubmed_articles": pubmed_articles,
            "epidemiology_context": epi_ctx,
            "condition_guidelines": guideline_ctx,
            "calculator_results": calculator_results,
            "react_notes": react_notes,
            "report": report,
            "tool_trace": [*extra_traces, f"[Diagnosis] Primary='{report.primary_diagnosis}' ICD-10='{report.icd10_code or 'N/A'}'"],
        }

    def _critic_reflection_node(self, state: ClinicalState) -> dict[str, Any]:
        report = state["report"]
        citations = state.get("citations", [])
        revision_count = state.get("revision_count", 0)
        profile: PatientProfile = state.get("patient_profile") or PatientProfile()

        evidence_snippets = "\n".join(
            f"- [{c.book_title}, p.{c.page}]: {c.snippet[:350]}" for c in citations[:3]
        ) or "No textbook excerpts retrieved."
        regimen_summary = [
            f"{m.name} ({m.typical_adult_dosage}, {m.frequency})" for m in report.medication_regimen
        ]

        prompt = (
            "You are a Clinical Safety & Claim-Level Groundedness Critic auditing a draft ClinicalReport.\n"
            f"DRAFT DIAGNOSIS: {report.primary_diagnosis} (Confidence: {report.confidence})\n"
            f"SUPPORTING FEATURES: {report.key_supporting_features}\n"
            f"MEDICATION REGIMEN: {regimen_summary}\n"
            f"OTC OPTIONS: {report.supportive_care_and_otc_options}\n"
            f"PATIENT ALLERGIES: {profile.allergies}\n\n"
            f"TEXTBOOK EVIDENCE SNIPPETS:\n{evidence_snippets}\n\n"
            "Audit each claim:\n"
            "1. Does any medication or regimen option violate patient allergies or openFDA warnings?\n"
            "2. Are the primary diagnosis and proposed dosages clinically consistent with the textbook evidence?\n"
            "3. Are red flags clearly specified?\n"
            "Return `is_grounded=true` unless there is a clear safety violation, contraindicated dose, or severe hallucination."
        )
        review = self.llm.invoke_structured(
            prompt,
            schema=CriticReview,
            fallback_factory=lambda: CriticReview(
                is_grounded=True,
                groundedness_score=0.85,
            ),
            temperature=0.0,
            tier="deep",
        )

        # Deterministic safety guard: accumulate ALL allergy conflicts and mismatched regimens
        deterministic_instructions: list[str] = []
        offending_drugs: set[str] = set()
        for alert in report.drug_safety_alerts:
            if alert.severity == "HIGH" and alert.source == "Clinical Regimen Auditor":
                review.is_grounded = False
                review.safety_issues.append(alert.warning)
                offending_drugs.add(alert.drug_name.lower())
                deterministic_instructions.append(
                    f"Remove '{alert.drug_name}' from medication_regimen and clinician_discussion_medications: {alert.warning}"
                )
            elif (
                alert.severity == "HIGH"
                and "Allergy" in (alert.interacting_with or "")
                and any(
                    alert.drug_name.lower() in opt.lower()
                    for opt in [
                        *report.supportive_care_and_otc_options,
                        *report.clinician_discussion_medications,
                        *(m.name for m in report.medication_regimen),
                    ]
                )
            ):
                review.is_grounded = False
                review.safety_issues.append(alert.warning)
                offending_drugs.add(alert.drug_name.lower())
                deterministic_instructions.append(
                    f"Remove '{alert.drug_name}' due to allergy: {alert.warning}"
                )

        if deterministic_instructions:
            review.revision_instructions = "; ".join(deterministic_instructions)

        next_rev = revision_count + (0 if review.is_grounded else 1)

        # Defense-in-depth: if max critic revisions exceeded and unsafe drugs still remain, strip them deterministically
        updated_report = report
        if not review.is_grounded and next_rev > self.settings.max_critic_revisions and offending_drugs:
            cleaned_regimen = [
                m for m in report.medication_regimen
                if not any(bad in m.name.lower() for bad in offending_drugs)
            ]
            cleaned_disc = [
                d for d in report.clinician_discussion_medications
                if not any(bad in d.lower() for bad in offending_drugs)
            ]
            cleaned_otc = [
                o for o in report.supportive_care_and_otc_options
                if not any(bad in o.lower() for bad in offending_drugs)
            ]
            updated_report = report.model_copy(
                update={
                    "medication_regimen": cleaned_regimen,
                    "clinician_discussion_medications": cleaned_disc,
                    "supportive_care_and_otc_options": cleaned_otc,
                }
            )

        self.telemetry.emit(
            "CRITIC",
            f"Grounded={review.is_grounded} (score={review.groundedness_score:.2f})",
            detail=review.revision_instructions or "Clinical safety & citation check passed.",
            session_id=state.get("session_id", ""),
            data={"safety_issues": review.safety_issues},
        )
        return {
            "report": updated_report,
            "critic_review": review,
            "revision_count": next_rev,
            "tool_trace": [
                f"[Critic] Grounded={review.is_grounded} Score={review.groundedness_score:.2f} Issues={len(review.safety_issues)}"
            ],
        }

    def _route_after_critic(self, state: ClinicalState) -> str:
        review = state.get("critic_review")
        rev_count = state.get("revision_count", 0)
        if review and not review.is_grounded and rev_count <= self.settings.max_critic_revisions:
            return "revise"
        return "commit"

    def _commit_memory_node(self, state: ClinicalState) -> dict[str, Any]:
        patient_id = state.get("patient_id") or self.settings.default_patient_id
        symptoms = state.get("initial_symptoms", "")
        region = state.get("region", "")
        report = state["report"]
        history = state.get("conversation_history", [])
        convo_summary = f"Follow-up turns: {len(history)}"
        is_emergency_bypass = report.triage_level == TriageLevel.EMERGENCY and not history

        self.memory.append_daily_log(
            patient_id=patient_id,
            symptoms=symptoms,
            report=report,
            conversation_summary=convo_summary,
        )
        saved_case = self.case_store.store_case(
            patient_id=patient_id,
            initial_symptoms=symptoms,
            report=report,
            region=region,
            # Emergency bypasses are logged for audit, not stored as verified general diagnostic templates
            verified=not is_emergency_bypass,
        )
        hb = (
            None
            if is_emergency_bypass
            else self.heartbeats.schedule_for_report(
                patient_id=patient_id,
                report=report,
                case_id=saved_case.case_id,
            )
        )
        hb_id = hb.heartbeat_id if hb else None
        proposal = None if is_emergency_bypass else self._propose_profile_updates(state)
        self.telemetry.emit(
            "COMMIT",
            f"Stored Case #{saved_case.case_id}",
            session_id=state.get("session_id", ""),
            data={
                "heartbeat_id": hb_id,
                "patient_id": patient_id,
                "profile_updates_proposed": bool(proposal and proposal.has_updates),
            },
        )
        return {
            "committed_case_id": saved_case.case_id,
            "scheduled_heartbeat_id": hb_id,
            "profile_proposal": proposal,
            "tool_trace": [
                f"[MemoryCommit] Saved Case #{saved_case.case_id} to SQLite + daily log"
                + (f"; scheduled Heartbeat #{hb_id}" if hb_id else "")
            ],
        }

    def _propose_profile_updates(self, state: ClinicalState) -> ProfileUpdateProposal | None:
        """
        Deterministically extract ONLY explicitly stated durable profile facts (region, allergies,
        diagnosed chronic conditions, regular medications) — never hallucinating acute symptoms.
        """
        profile: PatientProfile = state.get("patient_profile") or PatientProfile()
        symptoms = state.get("initial_symptoms", "")
        history = state.get("conversation_history", [])
        region = (state.get("region") or "").strip()
        patient_utterances = " ".join([symptoms, *(a for _, a in history)])

        proposed_region: str | None = None
        if region and region.lower() not in {"unset", "none", "unspecified", "n/a"} and not profile.region:
            proposed_region = region

        existing_allergies = {a.lower() for a in profile.allergies}
        new_allergies: list[str] = []
        for match in re.finditer(
            r"\b(?:allergic to|allergy to)\s+([a-zA-Z0-9\-]{2,25})(?:\s+(?:and|or)\s+([a-zA-Z0-9\-]{2,25}))?",
            patient_utterances,
            flags=re.IGNORECASE,
        ):
            for grp in match.groups():
                if grp:
                    item = grp.strip()
                    if item and item.lower() not in existing_allergies and item.lower() not in {"none", "nothing", "no", "the"}:
                        new_allergies.append(item)
                        existing_allergies.add(item.lower())

        existing_chronic = {c.lower() for c in profile.chronic_conditions}
        new_chronic: list[str] = []
        chronic_keywords = (
            "diabetes", "asthma", "hypertension", "high blood pressure",
            "hypothyroidism", "migraine", "epilepsy", "kidney disease", "heart disease",
        )
        for ck in chronic_keywords:
            if ck not in existing_chronic and re.search(
                rf"\b(?:have|history of|diagnosed with)\s+(?:a\s+)?{re.escape(ck)}\b",
                patient_utterances,
                re.IGNORECASE,
            ):
                new_chronic.append(ck.title())
                existing_chronic.add(ck)

        existing_meds = {m.lower() for m in profile.active_medications}
        new_meds: list[str] = []
        for match in re.finditer(
            r"\b(?:i take|taking|on daily|prescribed)\s+([a-zA-Z0-9\-]{3,25})\b",
            patient_utterances,
            flags=re.IGNORECASE,
        ):
            med = match.group(1).strip()
            if med.lower() not in existing_meds and med.lower() not in {"none", "nothing", "any", "the", "this", "that"}:
                new_meds.append(med)
                existing_meds.add(med.lower())

        proposal = ProfileUpdateProposal(
            region=proposed_region,
            new_allergies=new_allergies,
            new_chronic_conditions=new_chronic,
            new_medications=new_meds,
            rationale="Extracted explicitly stated durable facts.",
        )
        return proposal if proposal.has_updates else None

    # ------------------------------------------------------------------
    # Clean Public Consultation API (used by Rich CLI & FastAPI Gateway)
    # ------------------------------------------------------------------

    def start_consultation(
        self,
        session_id: str,
        initial_symptoms: str,
        patient_id: str | None = None,
        region: str = "",
    ) -> ClinicalState:
        pid = patient_id or self.settings.default_patient_id
        self.telemetry.reset_for_new_case(session_id=session_id, chief_complaint=initial_symptoms)
        config = {"configurable": {"thread_id": session_id}}
        initial_state: ClinicalState = {
            "session_id": session_id,
            "patient_id": pid,
            "initial_symptoms": initial_symptoms,
            "region": region,
            "conversation_history": [],
            "mode": "interactive_step",
            "force_diagnose": False,
            "revision_count": 0,
            "tool_trace": [],
        }
        return self.graph.invoke(initial_state, config=config)

    def submit_answer(
        self,
        session_id: str,
        patient_answer: str,
    ) -> tuple[VerificationResult, ClinicalState]:
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        current: ClinicalState = snapshot.values
        if not current:
            raise KeyError(f"Unknown consultation session: {session_id}")
        pending_q = current.get("pending_question", "Please describe your symptoms.")

        verification = self.verifier.verify(pending_q, patient_answer)
        if not verification.is_valid:
            return verification, current

        # Immediate triage re-check on patient's answer ONLY (never doctor question text)
        updated_history = [*current.get("conversation_history", []), (pending_q, patient_answer)]
        patient_answers = "\n".join(a for _q, a in updated_history)
        triage_res = self.triage.assess(current.get("initial_symptoms", ""), patient_answers)

        if triage_res.bypass_interview:
            updated_state = self.graph.invoke(
                {
                    "conversation_history": updated_history,
                    "triage": triage_res,
                    "awaiting_user_reply": False,
                    "need_more_info": False,
                    "force_diagnose": True,
                },
                config=config,
            )
            return verification, updated_state

        updated_state = self.graph.invoke(
            {
                "conversation_history": updated_history,
                "awaiting_user_reply": False,
                "need_more_info": True,
                "force_diagnose": False,
            },
            config=config,
        )
        return verification, updated_state

    def finalize_consultation(self, session_id: str) -> ClinicalState:
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            raise KeyError(f"Unknown consultation session: {session_id}")
        return self.graph.invoke(
            {"need_more_info": False, "awaiting_user_reply": False, "force_diagnose": True},
            config=config,
        )

    def emergency_coach_reply(self, session_id: str, user_message: str) -> str:
        """Provide continuous, calm step-by-step bystander coaching during an active emergency."""
        config = {"configurable": {"thread_id": session_id}}
        snapshot = self.graph.get_state(config)
        current: ClinicalState = snapshot.values
        if not current:
            raise KeyError(f"Unknown consultation session: {session_id}")

        report = current.get("report")
        emergency_title = (
            report.primary_diagnosis
            if report is not None
            else (current.get("triage", TriageResult()).red_flags_detected or ["Active Medical Emergency"])[0]
        )
        initial_symptoms = current.get("initial_symptoms", "")
        history = self._emergency_coach_history.setdefault(session_id, [])

        reply = self.emergency_coach.reply(
            emergency_title=emergency_title,
            initial_symptoms=initial_symptoms,
            user_message=user_message,
            coach_history=history,
        )
        history.append((user_message, reply))
        self.telemetry.emit(
            "COACH",
            f"Live Emergency Coach (Turn {len(history)})",
            detail=reply[:500],
            session_id=session_id,
            data={"bystander_message": user_message, "turn": len(history)},
        )
        return reply

    def run_autonomous(
        self,
        session_id: str,
        initial_symptoms: str,
        patient_id: str | None = None,
        region: str = "",
    ) -> ClinicalState:
        pid = patient_id or self.settings.default_patient_id
        self.telemetry.reset_for_new_case(session_id=session_id, chief_complaint=initial_symptoms)
        config = {"configurable": {"thread_id": session_id}}
        initial_state: ClinicalState = {
            "session_id": session_id,
            "patient_id": pid,
            "initial_symptoms": initial_symptoms,
            "region": region,
            "conversation_history": [],
            "mode": "autonomous",
            "revision_count": 0,
            "tool_trace": [],
        }
        return self.graph.invoke(initial_state, config=config)


def _normalize_and_diff_hypotheses(
    hypotheses: list[DifferentialHypothesis],
    previous: list[DifferentialHypothesis],
) -> list[DifferentialHypothesis]:
    """Normalize differential probabilities to sum to 100% and compute delta vs prior turn."""
    if not hypotheses:
        return previous
    prev_map = {h.condition.strip().lower(): h.probability for h in previous}
    total = sum(max(0.0, h.probability) for h in hypotheses)
    if total <= 0.0:
        equal_prob = round(100.0 / len(hypotheses), 1)
        normalized = [
            h.model_copy(
                update={
                    "probability": equal_prob,
                    "delta": round(equal_prob - prev_map.get(h.condition.strip().lower(), 0.0), 1),
                }
            )
            for h in hypotheses
        ]
    else:
        normalized = []
        for h in hypotheses:
            norm_p = round(max(0.0, h.probability) / total * 100.0, 1)
            prev_p = prev_map.get(h.condition.strip().lower(), 0.0)
            normalized.append(
                h.model_copy(
                    update={
                        "probability": norm_p,
                        "delta": round(norm_p - prev_p, 1),
                    }
                )
            )
    normalized.sort(key=lambda item: item.probability, reverse=True)
    return normalized[:4]
