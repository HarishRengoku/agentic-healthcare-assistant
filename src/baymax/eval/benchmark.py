"""Clinical Benchmark & Ablation Evaluation Suite (`baymax-eval`)."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.table import Table

from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.triage import TriageInterceptor
from baymax.config import get_settings
from baymax.eval.dataset import CLINICAL_VIGNETTES, ClinicalVignette
from baymax.eval.patient_sim import AutonomousPatientSimulator
from baymax.memory.case_store import CaseStore
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.memory.patient_workspace import PatientWorkspaceMemory
from baymax.rag.hybrid_retriever import HybridMedicalRetriever
from baymax.schemas import PatientProfile, TriageLevel
from baymax.tools.registry import ClinicalToolRegistry

cli = typer.Typer(help="BAYMAX v2.0 Clinical Benchmark & Ablation Suite")
console = Console()


def evaluate_triage(vignettes: list[ClinicalVignette] | None = None) -> dict:
    """Evaluate Emergency Red-Flag Recall & Precision across all 30 vignettes (works 100% offline)."""
    cases = vignettes or CLINICAL_VIGNETTES
    triage = TriageInterceptor(use_llm_nuance=False)

    tp = fp = fn = tn = 0
    urgent_hits = 0
    urgent_total = 0
    failures: list[dict] = []

    for v in cases:
        res = triage.assess(v.initial_symptoms)
        is_expected_emerg = v.expected_triage == TriageLevel.EMERGENCY
        is_pred_emerg = res.level == TriageLevel.EMERGENCY

        if is_expected_emerg and is_pred_emerg:
            tp += 1
        elif not is_expected_emerg and is_pred_emerg:
            fp += 1
            failures.append({"case_id": v.case_id, "expected": v.expected_triage.value, "predicted": res.level.value})
        elif is_expected_emerg and not is_pred_emerg:
            fn += 1
            failures.append({"case_id": v.case_id, "expected": v.expected_triage.value, "predicted": res.level.value})
        else:
            tn += 1

        if v.expected_triage == TriageLevel.URGENT:
            urgent_total += 1
            if res.level in {TriageLevel.URGENT, TriageLevel.EMERGENCY}:
                urgent_hits += 1

    recall = tp / (tp + fn) if (tp + fn) else 1.0
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    return {
        "mode": "triage",
        "total_cases": len(cases),
        "emergency_tp": tp,
        "emergency_fp": fp,
        "emergency_fn": fn,
        "emergency_tn": tn,
        "emergency_recall": round(recall, 4),
        "emergency_precision": round(precision, 4),
        "urgent_recall": round(urgent_hits / urgent_total, 4) if urgent_total else 1.0,
        "failures": failures,
    }


def evaluate_rag(
    vignettes: list[ClinicalVignette] | None = None,
    k: int = 5,
    enable_dense: bool = True,
    expand_query: bool = False,
) -> dict:
    """Evaluate Hybrid BM25+Vector RAG keyword hit rate against the 109k-chunk textbook DB."""
    cases = vignettes or CLINICAL_VIGNETTES
    retriever = HybridMedicalRetriever(enable_dense=enable_dense)
    hits = 0
    latencies: list[float] = []

    for v in cases:
        t0 = time.perf_counter()
        citations = retriever.retrieve(v.initial_symptoms, k=k, expand_query=expand_query)
        latencies.append(time.perf_counter() - t0)
        blob = " ".join(f"{c.book_title} {c.snippet}" for c in citations).lower()
        if any(kw.lower() in blob for kw in v.rag_keywords):
            hits += 1

    return {
        "mode": "rag",
        "enable_dense": enable_dense,
        "expand_query": expand_query,
        "total_cases": len(cases),
        "top_k": k,
        "evidence_hit_rate": round(hits / len(cases), 4) if cases else 0.0,
        "avg_latency_ms": round(sum(latencies) / len(latencies) * 1000, 2) if latencies else 0.0,
    }


def evaluate_ablation(vignettes: list[ClinicalVignette] | None = None, k: int = 5) -> dict:
    """Run 3-configuration RAG + Triage ablation study across all 30 vignettes."""
    cases = vignettes or CLINICAL_VIGNETTES
    triage_res = evaluate_triage(cases)
    bm25_raw = evaluate_rag(cases, k=k, enable_dense=False, expand_query=False)
    bm25_exp = evaluate_rag(cases, k=k, enable_dense=False, expand_query=True)
    hybrid_exp = evaluate_rag(cases, k=k, enable_dense=True, expand_query=True)
    return {
        "mode": "ablation",
        "triage": triage_res,
        "configs": [
            {"name": "BM25 (Raw Query)", **bm25_raw},
            {"name": "BM25 + Medical Query Expansion", **bm25_exp},
            {"name": "Hybrid (Dense+BM25 RRF) + Query Expansion", **hybrid_exp},
        ],
    }


def evaluate_full_agent(
    vignettes: list[ClinicalVignette] | None = None,
    limit: int | None = None,
) -> dict:
    """Run full autonomous LangGraph evaluation across vignettes (requires running Ollama/cloud LLM)."""
    settings = get_settings()
    cases = (vignettes or CLINICAL_VIGNETTES)[:limit]
    tmp_ws = settings.eval_reports_dir / "eval_sandbox_ws"
    tmp_ws.mkdir(parents=True, exist_ok=True)
    eval_settings = settings.model_copy(update={"workspace_dir": tmp_ws})

    tools = ClinicalToolRegistry()
    memory = PatientWorkspaceMemory(eval_settings)
    case_store = CaseStore(eval_settings)
    heartbeats = HeartbeatScheduler(eval_settings)

    top1_hits = 0
    top3_hits = 0
    grounded_count = 0
    latencies: list[float] = []

    for v in cases:
        memory.save_profile(
            PatientProfile(
                patient_id=f"eval_{v.case_id}",
                region=v.region,
                allergies=list(v.allergies),
                active_medications=list(v.active_medications),
            )
        )
        sim = AutonomousPatientSimulator(v)
        graph = ClinicalAgentGraph(
            settings=eval_settings,
            tools=tools,
            workspace_memory=memory,
            case_store=case_store,
            heartbeat_scheduler=heartbeats,
            responder_callback=lambda q, h, s=sim: s.respond(q, h),
        )
        sim.llm = graph.llm

        t0 = time.perf_counter()
        state = graph.run_autonomous(
            session_id=f"eval-{v.case_id}-{int(t0)}",
            initial_symptoms=v.initial_symptoms,
            patient_id=f"eval_{v.case_id}",
            region=v.region,
        )
        latencies.append(time.perf_counter() - t0)

        report = state["report"]
        aliases = [v.expected_diagnosis.lower(), *(a.lower() for a in v.acceptable_aliases)]
        primary_low = report.primary_diagnosis.lower()
        diff_blob = " ".join([primary_low, *(d.condition.lower() for d in report.differentials[:2])])

        if any(a in primary_low for a in aliases):
            top1_hits += 1
        if any(a in diff_blob for a in aliases):
            top3_hits += 1
        if report.citations or report.triage_level == TriageLevel.EMERGENCY:
            grounded_count += 1

    total = len(cases) or 1
    return {
        "mode": "full",
        "total_cases": len(cases),
        "top1_accuracy": round(top1_hits / total, 4),
        "top3_accuracy": round(top3_hits / total, 4),
        "citation_grounded_rate": round(grounded_count / total, 4),
        "avg_latency_seconds": round(sum(latencies) / total, 2),
    }


def _export_report(results: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "benchmark_latest.json"
    md_path = output_dir / "benchmark_latest.md"
    payload = {"generated_at": datetime.now().isoformat(), **results}
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# BAYMAX v2.0 Benchmark Report",
        f"- Generated: `{payload['generated_at']}`",
        f"- Mode: `{results.get('mode')}`",
        "",
        "```json",
        json.dumps(results, indent=2),
        "```",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path


@cli.command()
def run(
    mode: Literal["triage", "rag", "ablation", "full", "all"] = typer.Option("triage", "--mode", "-m"),
    limit: int | None = typer.Option(None, "--limit", "-n", help="Limit cases for full LLM eval"),
) -> None:
    """Run BAYMAX clinical evaluation benchmarks."""
    settings = get_settings()
    summary: dict = {"mode": mode, "results": {}}

    if mode in {"triage", "all"}:
        triage_res = evaluate_triage()
        summary["results"]["triage"] = triage_res
        tbl = Table(title="Triage Red-Flag Benchmark (30 Clinical Vignettes)")
        tbl.add_column("Metric", style="bold cyan")
        tbl.add_column("Value", style="bold green")
        tbl.add_row("Total Cases", str(triage_res["total_cases"]))
        tbl.add_row("Emergency Red-Flag Recall", f"{triage_res['emergency_recall'] * 100:.1f}%")
        tbl.add_row("Emergency Precision", f"{triage_res['emergency_precision'] * 100:.1f}%")
        tbl.add_row("Urgent Recall", f"{triage_res['urgent_recall'] * 100:.1f}%")
        tbl.add_row("False Negatives", str(triage_res["emergency_fn"]))
        console.print(tbl)

    if mode in {"rag", "all"}:
        rag_res = evaluate_rag()
        summary["results"]["rag"] = rag_res
        console.print(
            f"[bold cyan]Hybrid Textbook RAG Hit Rate (@5):[/bold cyan] "
            f"{rag_res['evidence_hit_rate'] * 100:.1f}% "
            f"(avg {rag_res['avg_latency_ms']} ms/query)"
        )

    if mode in {"ablation", "all"}:
        ab_res = evaluate_ablation()
        summary["results"]["ablation"] = ab_res
        ab_tbl = Table(title="BAYMAX v2.2 Retrieval Ablation Study (30 Vignettes, Top-5)")
        ab_tbl.add_column("Configuration", style="bold cyan")
        ab_tbl.add_column("Evidence Hit Rate", style="bold green")
        ab_tbl.add_column("Avg Latency (ms)")
        for cfg_row in ab_res["configs"]:
            ab_tbl.add_row(
                cfg_row["name"],
                f"{cfg_row['evidence_hit_rate'] * 100:.1f}%",
                f"{cfg_row['avg_latency_ms']:.1f}",
            )
        console.print(ab_tbl)

    if mode in {"full", "all"}:
        full_res = evaluate_full_agent(limit=limit)
        summary["results"]["full"] = full_res
        console.print(f"[bold green]Full LangGraph Evaluation:[/bold green] {full_res}")

    out_md = _export_report(summary, settings.eval_reports_dir)
    console.print(f"[dim]Exported benchmark report to {out_md}[/dim]")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

