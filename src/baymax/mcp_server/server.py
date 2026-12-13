"""Model Context Protocol (MCP) Server exposing BAYMAX clinical tools to OpenClaw / Claude / Antigravity."""

from __future__ import annotations

import json
from pathlib import Path

import typer
from mcp.server.mcpserver import MCPServer

from baymax.agents.multimodal import LabAndPrescriptionAnalyzer
from baymax.agents.triage import TriageInterceptor
from baymax.config import get_settings
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.tools.calculators import run_clinical_calculator
from baymax.tools.registry import ClinicalToolRegistry

mcp = MCPServer("baymax-clinical")
cli = typer.Typer(help="BAYMAX v3.0 Model Context Protocol (MCP) Server")
_triage = TriageInterceptor()
_registry: ClinicalToolRegistry | None = None
_memory: PatientWorkspaceMemory | None = None
_heartbeats: HeartbeatScheduler | None = None


def _get_registry() -> ClinicalToolRegistry:
    global _registry
    if _registry is None:
        _registry = ClinicalToolRegistry()
    return _registry


def _get_memory() -> PatientWorkspaceMemory:
    global _memory
    if _memory is None:
        _memory = PatientWorkspaceMemory()
    return _memory


def _get_heartbeats() -> HeartbeatScheduler:
    global _heartbeats
    if _heartbeats is None:
        _heartbeats = HeartbeatScheduler()
    return _heartbeats


@mcp.tool()
def search_medical_textbooks(query: str, k: int = 6) -> str:
    """Hybrid RAG search (ChromaDB dense + SQLite FTS5 BM25 + RRF) over 109,030 textbook chunks."""
    hits = _get_registry().retriever.retrieve(query, k=k)
    return json.dumps([h.model_dump() for h in hits], indent=2)


@mcp.tool()
def search_pubmed(query: str, max_results: int = 4) -> str:
    """Search peer-reviewed PubMed clinical studies via NCBI E-utilities."""
    articles = _get_registry().pubmed.search(query, max_results=max_results)
    return json.dumps([a.model_dump() for a in articles], indent=2)


@mcp.tool()
def check_drug_safety(medications: list[str], allergies: list[str] | None = None) -> str:
    """Check OpenFDA drug labels for boxed warnings, drug-drug interactions, and allergy cross-reactivity."""
    alerts = _get_registry().openfda.check_drug_safety(medications, allergies=allergies)
    return json.dumps([a.model_dump() for a in alerts], indent=2)


@mcp.tool()
def lookup_icd10(condition: str, max_results: int = 3) -> str:
    """Resolve a clinical condition into standardized ICD-10-CM codes via NIH ClinicalTables."""
    codes = _get_registry().icd10.lookup(condition, max_results=max_results)
    return json.dumps([c.model_dump() for c in codes], indent=2)


@mcp.tool()
def search_regional_epidemiology(region: str, symptoms: str = "") -> str:
    """Search regional endemic pathogens and active outbreak intelligence."""
    return _get_registry().epidemiology.search_regional_context(region, symptoms=symptoms)


@mcp.tool()
def get_patient_context(patient_id: str = "default_patient") -> str:
    """Load OpenClaw-style tiered patient memory (PATIENT.md + recent daily symptom logs)."""
    return _get_memory().build_session_context(patient_id)


@mcp.tool()
def check_due_heartbeats(patient_id: str | None = None) -> str:
    """List due proactive clinical follow-up check-ins."""
    due = _get_heartbeats().get_due_heartbeats(patient_id=patient_id)
    return json.dumps([t.model_dump(mode="json") for t in due], indent=2)


@mcp.tool()
def run_emergency_triage(symptoms: str, context: str = "") -> str:
    """Assess clinical urgency with BAYMAX's negation-aware emergency red-flag interceptor."""
    return _triage.assess(symptoms, context).model_dump_json(indent=2)


@mcp.tool()
def analyze_lab_report(file_path: str, patient_id: str = "default_patient") -> str:
    """Parse a PDF/image lab report or prescription, flag panic lab values, and check OpenFDA drug safety."""
    prof = _get_memory().load_profile(patient_id)
    analyzer = LabAndPrescriptionAnalyzer(openfda=_get_registry().openfda)
    result = analyzer.analyze_file(
        Path(file_path),
        patient_allergies=prof.allergies,
        existing_medications=prof.active_medications,
    )
    return result.model_dump_json(indent=2)


@mcp.tool()
def search_clinical_research(query: str, max_results: int = 4) -> str:
    """Search NIH MedlinePlus, Europe PMC literature, and extract authoritative medical pages."""
    return _get_registry().research.search_clinical_evidence(query, max_results=max_results)


@mcp.tool()
def calculate_clinical_score(calculator: str, params_json: str = "{}") -> str:
    """Compute validated deterministic clinical risk scores & dosing (curb65, heart, wells_dvt, wells_pe, centor, qsofa, cha2ds2_vasc, egfr, bmi, pediatric_dose)."""
    try:
        params = json.loads(params_json) if params_json else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid params_json: {exc}"})
    try:
        return run_clinical_calculator(calculator, params).model_dump_json(indent=2)
    except ValueError as exc:
        return json.dumps({"error": str(exc)})


@cli.command()
def serve(
    transport: str = typer.Option("stdio", help="MCP transport: stdio, sse, or streamable-http"),
) -> None:
    """Run BAYMAX MCP server over the configured transport."""
    get_settings()
    mcp.run(transport=transport)  # type: ignore[arg-type]


def main() -> None:
    """CLI entrypoint for baymax-mcp."""
    cli()


if __name__ == "__main__":
    main()

