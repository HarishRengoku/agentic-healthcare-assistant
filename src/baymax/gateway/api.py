"""OpenClaw-style Headless FastAPI Clinical Gateway for BAYMAX v2.0."""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import typer
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from baymax import __version__
from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.multimodal import LabAndPrescriptionAnalyzer
from baymax.agents.triage import TriageInterceptor
from baymax.config import get_settings
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.schemas import (
    ClinicalCalculationResult,
    ClinicalReport,
    DifferentialHypothesis,
    HeartbeatTask,
    LabAnalysisResult,
    PatientProfile,
    ProfileUpdateProposal,
    TriageResult,
    VerificationResult,
)
from baymax.tools.calculators import run_clinical_calculator
from baymax.tools.registry import ClinicalToolRegistry

_MAX_LAB_UPLOAD_BYTES = 15 * 1024 * 1024


class TriageRequest(BaseModel):
    symptoms: str
    context: str = ""


class ConsultStartRequest(BaseModel):
    symptoms: str
    patient_id: str = "default_patient"
    region: str = ""
    session_id: str | None = None


class ConsultReplyRequest(BaseModel):
    session_id: str
    answer: str


class ConsultFinalizeRequest(BaseModel):
    session_id: str


class CalculateRequest(BaseModel):
    calculator: str
    params: dict = {}


class EmergencyCoachRequest(BaseModel):
    session_id: str
    message: str


class EmergencyCoachResponse(BaseModel):
    session_id: str
    emergency: str
    reply: str
    turn_number: int


class ConsultStepResponse(BaseModel):
    session_id: str
    status: str  # "emergency" | "question" | "completed" | "invalid_input"
    triage: TriageResult
    verification: VerificationResult | None = None
    next_question: str | None = None
    differential_board: list[DifferentialHypothesis] = []
    report: ClinicalReport | None = None
    profile_proposal: ProfileUpdateProposal | None = None
    tool_trace: list[str] = []


def create_app(
    graph_service: ClinicalAgentGraph | None = None,
    lab_analyzer: LabAndPrescriptionAnalyzer | None = None,
) -> FastAPI:
    """FastAPI application factory (dependency-injectable for testing)."""
    app = FastAPI(
        title=f"BAYMAX v{__version__} Clinical Gateway",
        version=__version__,
        description="OpenClaw-style headless clinical decision support & MCP-ready API gateway.",
    )

    settings = get_settings()
    tools = graph_service.tools if graph_service else ClinicalToolRegistry()
    memory = graph_service.memory if graph_service else PatientWorkspaceMemory(settings)
    heartbeats = graph_service.heartbeats if graph_service else HeartbeatScheduler(settings)
    triage_engine = graph_service.triage if graph_service else TriageInterceptor()
    analyzer = lab_analyzer or LabAndPrescriptionAnalyzer(openfda=tools.openfda, settings=settings)

    def _get_graph() -> ClinicalAgentGraph:
        nonlocal graph_service
        if graph_service is None:
            graph_service = ClinicalAgentGraph(
                settings=settings,
                tools=tools,
                workspace_memory=memory,
                heartbeat_scheduler=heartbeats,
                triage=triage_engine,
            )
        return graph_service

    @app.get("/health")
    def health() -> dict:
        stats = tools.retriever.get_collection_stats()
        graph = _get_graph()
        return {
            "status": "ok",
            "version": __version__,
            "textbook_db_exists": stats.get("exists", False),
            "textbook_chunks": stats.get("chunk_count", 0),
            "textbooks": stats.get("sources", []),
            "llm_provider": settings.llm_provider,
            "llm_model": graph.llm.model_name,
            "tool_llm_model": graph.llm.tool_model_name,
            "fast_llm_model": graph.llm.fast_model_name,
            "vision_model": graph.llm.vision_model_name,
            "ollama_online": graph.llm.is_ollama_available(),
            "mcp_tools_count": 11,
        }

    @app.post("/v1/triage", response_model=TriageResult)
    def run_triage(req: TriageRequest) -> TriageResult:
        return triage_engine.assess(req.symptoms, req.context)

    @app.post("/v1/calculate", response_model=ClinicalCalculationResult)
    def calculate_score(req: CalculateRequest) -> ClinicalCalculationResult:
        try:
            return run_clinical_calculator(req.calculator, req.params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/consult/start", response_model=ConsultStepResponse)
    def start_consult(req: ConsultStartRequest) -> ConsultStepResponse:
        sid = req.session_id or str(uuid.uuid4())
        state = _get_graph().start_consultation(
            session_id=sid,
            initial_symptoms=req.symptoms,
            patient_id=req.patient_id,
            region=req.region,
        )
        return _state_to_response(sid, state)

    @app.post("/v1/consult/reply", response_model=ConsultStepResponse)
    def reply_consult(req: ConsultReplyRequest) -> ConsultStepResponse:
        graph = _get_graph()
        snap = graph.graph.get_state({"configurable": {"thread_id": req.session_id}})
        if not snap.values:
            raise HTTPException(status_code=404, detail=f"Unknown consultation session: {req.session_id}")
        existing_rep = snap.values.get("report")
        if existing_rep is not None and existing_rep.triage_level.value == "EMERGENCY":
            coach_msg = graph.emergency_coach_reply(req.session_id, req.answer)
            return ConsultStepResponse(
                session_id=req.session_id,
                status="emergency_coaching",
                triage=snap.values.get("triage") or TriageResult(),
                next_question=coach_msg,
                report=existing_rep,
                tool_trace=snap.values.get("tool_trace", []),
            )
        try:
            verification, state = graph.submit_answer(req.session_id, req.answer)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        if not verification.is_valid:
            return ConsultStepResponse(
                session_id=req.session_id,
                status="invalid_input",
                triage=state.get("triage") or TriageResult(),
                verification=verification,
                next_question=state.get("pending_question"),
                differential_board=state.get("differential_board", []),
                tool_trace=state.get("tool_trace", []),
            )
        return _state_to_response(req.session_id, state, verification=verification)

    @app.post("/v1/emergency/coach", response_model=EmergencyCoachResponse)
    def emergency_coach(req: EmergencyCoachRequest) -> EmergencyCoachResponse:
        graph = _get_graph()
        try:
            reply = graph.emergency_coach_reply(req.session_id, req.message)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        snap = graph.graph.get_state({"configurable": {"thread_id": req.session_id}})
        rep = snap.values.get("report") if snap.values else None
        turns = len(graph._emergency_coach_history.get(req.session_id, []))
        return EmergencyCoachResponse(
            session_id=req.session_id,
            emergency=rep.primary_diagnosis if rep else "Active Medical Emergency",
            reply=reply,
            turn_number=turns,
        )

    @app.post("/v1/consult/diagnose", response_model=ConsultStepResponse)
    def finalize_consult(req: ConsultFinalizeRequest) -> ConsultStepResponse:
        try:
            state = _get_graph().finalize_consultation(req.session_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return _state_to_response(req.session_id, state)

    @app.post("/v1/analyze-lab", response_model=LabAnalysisResult)
    async def analyze_lab(
        file: UploadFile = File(...),
        patient_id: str = Form("default_patient"),
    ) -> LabAnalysisResult:
        raw_bytes = await file.read()
        if len(raw_bytes) > _MAX_LAB_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded file exceeds 15 MB limit.")
        profile = memory.load_profile(patient_id)
        suffix = Path(file.filename or "upload.pdf").suffix or ".pdf"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw_bytes)
        try:
            return analyzer.analyze_file(
                tmp_path,
                patient_allergies=profile.allergies,
                existing_medications=profile.active_medications,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        finally:
            tmp_path.unlink(missing_ok=True)

    @app.get("/v1/patients/{patient_id}/memory")
    def get_patient_memory(patient_id: str) -> dict:
        profile = memory.load_profile(patient_id)
        recent_logs = memory.load_recent_logs(patient_id, days=3)
        return {
            "profile": profile.model_dump(),
            "recent_logs": recent_logs,
        }

    @app.put("/v1/patients/{patient_id}/profile", response_model=PatientProfile)
    def update_patient_profile(patient_id: str, profile: PatientProfile) -> PatientProfile:
        updated = profile.model_copy(update={"patient_id": patient_id})
        memory.save_profile(updated)
        return updated

    @app.get("/v1/heartbeats/due", response_model=list[HeartbeatTask])
    def due_heartbeats(patient_id: str | None = None) -> list[HeartbeatTask]:
        return heartbeats.get_due_heartbeats(patient_id=patient_id)

    @app.get("/v1/graph/mermaid")
    def graph_mermaid() -> dict:
        return {"mermaid": _get_graph().get_graph_mermaid()}

    return app


def _state_to_response(
    session_id: str,
    state: dict,
    verification: VerificationResult | None = None,
) -> ConsultStepResponse:
    triage = state.get("triage") or TriageResult()
    report = state.get("report")
    board = state.get("differential_board", [])
    if report is not None:
        status = "emergency" if triage.level.value == "EMERGENCY" else "completed"
        return ConsultStepResponse(
            session_id=session_id,
            status=status,
            triage=triage,
            verification=verification,
            differential_board=board,
            report=report,
            profile_proposal=state.get("profile_proposal"),
            tool_trace=state.get("tool_trace", []),
        )
    return ConsultStepResponse(
        session_id=session_id,
        status="question",
        triage=triage,
        verification=verification,
        next_question=state.get("pending_question"),
        differential_board=board,
        tool_trace=state.get("tool_trace", []),
    )


app = create_app()
cli = typer.Typer(help="BAYMAX v2.0 FastAPI Gateway")


@cli.command()
def serve(
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
) -> None:
    """Start the BAYMAX FastAPI clinical gateway."""
    uvicorn.run("baymax.gateway.api:app", host=host, port=port, reload=False)


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

