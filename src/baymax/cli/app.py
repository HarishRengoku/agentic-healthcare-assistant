"""Flagship Rich Terminal Interface for BAYMAX v2.0."""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path

import typer
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from baymax.agents.graph import ClinicalAgentGraph
from baymax.agents.multimodal import LabAndPrescriptionAnalyzer
from baymax.config import get_settings
from baymax.memory.heartbeat import HeartbeatScheduler
from baymax.schemas import ClinicalReport, PatientProfile, TriageLevel
from baymax.tools.calculators import list_calculators, run_clinical_calculator
from baymax.voice.engine import VoiceEngine

console = Console()
cli = typer.Typer(
    name="baymax",
    help="BAYMAX v2.0 — Agentic Clinical Decision Support & Personal Health Intelligence CLI.",
    no_args_is_help=False,
)


def _short_model_label(name: str) -> str:
    """Shorten long HuggingFace GGUF repo identifiers for clean terminal dashboards."""
    if "/" in name:
        tail = name.rsplit("/", 1)[-1]
        return tail.replace("-GGUF", "")
    return name


def _render_startup_dashboard(graph: ClinicalAgentGraph, patient_id: str) -> None:
    stats = graph.tools.retriever.get_collection_stats()
    chunk_count = stats.get("chunk_count", 0)
    books_count = len(stats.get("sources", []))
    ollama_ok = graph.llm.is_ollama_available()
    model_name = _short_model_label(graph.llm.model_name)
    tool_name = _short_model_label(graph.llm.tool_model_name)
    fast_name = _short_model_label(graph.llm.fast_model_name)
    case_stats = graph.case_store.get_statistics()
    profile = graph.memory.load_profile(patient_id)
    due_hbs = graph.heartbeats.get_due_heartbeats(patient_id=patient_id)

    info_table = Table.grid(padding=(0, 2))
    info_table.add_column(style="bold cyan")
    info_table.add_column()
    info_table.add_row("Patient Workspace", f"{patient_id} (Region: {profile.region or 'unset'})")
    info_table.add_row(
        "Textbook RAG DB",
        f"[green]{chunk_count:,} chunks[/green] across {books_count} medical textbooks"
        if chunk_count > 0
        else "[red]Not found[/red]",
    )
    tier_info = f"Medical={model_name} | ReAct={tool_name} | Fast={fast_name}"
    info_table.add_row(
        "LLM Runtime",
        f"{graph.settings.llm_provider} ({tier_info}) "
        + ("[green](Ollama online)[/green]" if ollama_ok else "[yellow](Ollama offline — start `ollama serve`)[/yellow]"),
    )
    info_table.add_row("Verified Cases", f"{case_stats['total_cases']} stored in SQLite CaseStore")
    info_table.add_row(
        "Slash Commands",
        "/monitor  /profile  /lab <path>  /meds <a, b>  /rag <q>  /research <q>  /calc  /heartbeats  /history  /export-soap  /help",
    )

    console.print(
        Panel(
            info_table,
            title="[bold white on blue] BAYMAX v3.0 — Agentic Clinical Reference System [/bold white on blue]",
            border_style="bright_blue",
            padding=(1, 2),
        )
    )

    if due_hbs:
        hb_lines = "\n".join(f"- #{hb.heartbeat_id}: {HeartbeatScheduler.generate_checkin_prompt(hb)}" for hb in due_hbs)
        console.print(
            Panel(
                Markdown(hb_lines),
                title="[bold yellow]Proactive Follow-Up Heartbeats Due[/bold yellow]",
                border_style="yellow",
            )
        )


def _render_report(report: ClinicalReport, tool_trace: list[str] | None = None) -> None:
    if report.triage_level == TriageLevel.EMERGENCY:
        steps_block = "\n".join(
            f"[bold white]{i}.[/bold white] {step}"
            for i, step in enumerate(report.supportive_care_and_otc_options, 1)
        )
        do_not_block = (
            "\n\n[bold yellow]CRITICAL — DO NOT DO:[/bold yellow]\n"
            + "\n".join(f"• {w}" for w in report.do_not_do)
            if report.do_not_do
            else ""
        )
        console.print(
            Panel(
                f"[bold red]{report.primary_diagnosis}[/bold red]\n\n"
                "[bold]Red Flags Detected:[/bold] "
                + ", ".join(report.red_flags)
                + "\n\n[bold bright_green]DO THIS RIGHT NOW (While Emergency Services Are On The Way):[/bold bright_green]\n"
                + steps_block
                + do_not_block,
                title="[bold white on red] EMERGENCY TRIAGE ESCALATION — IMMEDIATE ACTION REQUIRED [/bold white on red]",
                border_style="red",
                padding=(1, 2),
            )
        )
        return

    triage_color = {
        TriageLevel.URGENT: "yellow",
        TriageLevel.ROUTINE: "green",
        TriageLevel.SELF_CARE: "cyan",
    }.get(report.triage_level, "white")

    header_md = (
        f"**Primary Assessment:** {report.primary_diagnosis}"
        + (f" (`{report.icd10_code}`)" if report.icd10_code else "")
        + f"  |  **Confidence:** {report.confidence}  |  **Triage:** `{report.triage_level.value}`\n\n"
        f"**Supporting Features:** {'; '.join(report.key_supporting_features) or 'N/A'}\n\n"
        f"**Regional Considerations:** {report.regional_considerations}\n\n"
        f"**Recommended Workup:** {'; '.join(report.recommended_workup) or 'Clinician evaluation'}\n\n"
        f"**Supportive / OTC Care:** {'; '.join(report.supportive_care_and_otc_options) or 'Rest & hydration'}\n\n"
        f"**Options to Discuss with Clinician:** {'; '.join(report.clinician_discussion_medications) or 'None'}\n\n"
        f"**Red Flags (Seek Immediate Care If):** {'; '.join(report.red_flags) or 'Worsening symptoms'}"
    )
    if report.longitudinal_alert:
        console.print(
            Panel(
                f"[bold yellow]{report.longitudinal_alert}[/bold yellow]",
                title="[bold yellow]Longitudinal Symptom Escalation Alert[/bold yellow]",
                border_style="yellow",
            )
        )

    console.print(
        Panel(
            Markdown(header_md),
            title=f"[bold {triage_color}]Clinical Reference Report[/bold {triage_color}]",
            border_style=triage_color,
            padding=(1, 2),
        )
    )

    if report.medication_regimen:
        card_lines: list[str] = []
        for idx, m in enumerate(report.medication_regimen, 1):
            card_lines.append(
                f"**{idx}. [{m.category}] {m.name}**\n"
                f"   - **Dose:** {m.typical_adult_dosage}  |  **Frequency:** {m.frequency}  |  **Duration:** {m.duration}\n"
                f"   - **Purpose & Cautions:** {m.purpose}. {m.cautions}".strip(" .")
            )
        console.print(
            Panel(
                Markdown("\n\n".join(card_lines)),
                title="[bold cyan]Medication & Treatment Reference Plan (Verify with Doctor/Pharmacist)[/bold cyan]",
                border_style="cyan",
                padding=(1, 2),
            )
        )

    if report.differentials:
        diff_tbl = Table(title="Differential Diagnosis", box=box.ROUNDED)
        diff_tbl.add_column("Condition", style="bold")
        diff_tbl.add_column("ICD-10", style="cyan")
        diff_tbl.add_column("Likelihood")
        diff_tbl.add_column("Supporting")
        for d in report.differentials:
            diff_tbl.add_row(d.condition, d.icd10_code or "-", d.likelihood, ", ".join(d.supporting_features[:3]))
        console.print(diff_tbl)

    if report.drug_safety_alerts:
        alert_lines = "\n".join(
            f"- **[{a.severity}] {a.drug_name}**"
            + (f" + {a.interacting_with}" if a.interacting_with else "")
            + f": {a.warning}"
            for a in report.drug_safety_alerts
        )
        console.print(Panel(Markdown(alert_lines), title="[bold red]OpenFDA / Allergy Alerts[/bold red]", border_style="red"))

    if report.clinical_calculations:
        calc_lines = "\n\n".join(
            f"**{c.calculator}:** `{c.score}` — *{c.risk_category}*\n"
            f"  - {c.interpretation} Recommended: {c.recommended_action}"
            for c in report.clinical_calculations
        )
        console.print(
            Panel(
                Markdown(calc_lines),
                title="[bold bright_green]Deterministic Clinical Calculations[/bold bright_green]",
                border_style="bright_green",
            )
        )

    if report.pubmed_references:
        pub_lines = "\n".join(
            f"{i}. **PMID {a.pmid}** ({a.pub_date or 'N/A'}): {a.title} — *{a.journal}*"
            for i, a in enumerate(report.pubmed_references[:4], 1)
        )
        console.print(Panel(Markdown(pub_lines), title="PubMed Peer-Reviewed References", border_style="green"))

    if report.citations:
        cit_lines = "\n".join(
            f"{i}. **{c.book_title}** (p. {c.page}, `{c.retrieval_method}`)"
            for i, c in enumerate(report.citations[:6], 1)
        )
        console.print(Panel(Markdown(cit_lines), title="Textbook Citations", border_style="blue"))

    if tool_trace:
        console.print(Panel("\n".join(tool_trace), title="Agent Execution Trace", border_style="dim"))

    console.print(f"[dim]{report.disclaimer}[/dim]\n")


def export_soap_note(
    report: ClinicalReport,
    initial_symptoms: str,
    conversation_history: list[tuple[str, str]],
    profile: PatientProfile,
    target_path: Path,
) -> Path:
    """Render and write a structured physician-handoff Clinical SOAP Note in Markdown."""
    from datetime import datetime

    qas = "\n".join(f"  - **Q:** {q}\n    - **A:** {a}" for q, a in conversation_history) or "  - None"
    meds_rows = "\n".join(
        f"| {m.category} | {m.name} | {m.typical_adult_dosage} | {m.frequency} | {m.duration} | {m.cautions} |"
        for m in report.medication_regimen
    )
    meds_section = (
        "| Category | Medication / Regimen | Typical Dose | Frequency | Duration | Cautions |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- |\n"
        + meds_rows
        if meds_rows
        else "- Supportive/OTC measures: " + ("; ".join(report.supportive_care_and_otc_options) or "Rest & hydration")
    )
    diffs = "\n".join(
        f"- {d.condition} (`{d.icd10_code or 'N/A'}`) — Likelihood: {d.likelihood}"
        for d in report.differentials
    ) or "- None listed"
    alerts = "\n".join(f"- **[{a.severity}] {a.drug_name}**: {a.warning}" for a in report.drug_safety_alerts) or "- None detected"
    cits = "\n".join(f"- {c.book_title} (p. {c.page})" for c in report.citations[:6]) or "- None"

    soap = f"""# Clinical SOAP Note (BAYMAX Handoff Summary)
- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}
- **Patient ID**: `{profile.patient_id}` | **Age**: {profile.age or 'unspecified'} | **Sex**: {profile.sex} | **Region**: {profile.region or 'unspecified'}
- **Allergies**: {', '.join(profile.allergies) if profile.allergies else 'None documented'}
- **Active Medications**: {', '.join(profile.active_medications) if profile.active_medications else 'None documented'}

## S — Subjective
- **Chief Complaint**: {initial_symptoms}
- **Clinical Interview**:
{qas}

## O — Objective & Clinical Context
- **Triage Urgency**: `{report.triage_level.value}`
- **Key Supporting Features**: {'; '.join(report.key_supporting_features) or 'N/A'}
- **Regional Considerations**: {report.regional_considerations}
{f'- **Longitudinal Trajectory Alert**: {report.longitudinal_alert}' if report.longitudinal_alert else ''}

## A — Assessment
- **Primary Assessment**: **{report.primary_diagnosis}** (`{report.icd10_code or 'N/A'}`) — Confidence: {report.confidence}
- **Differential Diagnosis**:
{diffs}

## P — Plan & Reference Regimen
- **Recommended Diagnostic Workup**: {'; '.join(report.recommended_workup) or 'In-person clinician evaluation'}

### Medication & Treatment Reference Table
{meds_section}

### OpenFDA / Allergy Safety Alerts
{alerts}

### Red Flags (Seek Immediate Emergency Care If)
{chr(10).join(f'- {r}' for r in report.red_flags) or '- Worsening symptoms'}

### Textbook Evidence Citations
{cits}

---
*{report.disclaimer}*
"""
    target_path.write_text(soap, encoding="utf-8")
    return target_path


def _handle_slash_command(
    raw: str,
    graph: ClinicalAgentGraph,
    patient_id: str,
    last_report: ClinicalReport | None,
    last_symptoms: str,
    last_history: list[tuple[str, str]],
    voice: VoiceEngine,
    voice_enabled: bool,
) -> tuple[bool, bool]:
    """Handle slash commands; returns (handled, updated_voice_enabled)."""
    parts = raw.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd == "/help":
        console.print(
            Panel(
                "/monitor — Open a second terminal streaming live agent reasoning & RAG hits\n"
                "/clear-monitor — Clear the Live Reasoning Monitor terminal & trace file\n"
                "/profile — View or update PATIENT.md\n"
                "/lab <path> — Analyze PDF/image lab report or prescription + OpenFDA check\n"
                "/meds <drug1, drug2> — Run OpenFDA drug interaction & allergy check\n"
                "/rag <query> — Direct Hybrid BM25+Vector textbook search\n"
                "/research <query> — Search NIH MedlinePlus + Europe PMC + full medical pages\n"
                "/calc <name|list> [k=v ...] — Deterministic clinical scores & dosing calculators\n"
                "/heartbeats — Show due/upcoming follow-up check-ins\n"
                "/history — View past case statistics & recent daily logs\n"
                "/voice — Toggle voice TTS/STT mode\n"
                "/export <file.md> — Export last clinical report to Markdown\n"
                "/export-soap <file.md> — Export physician-handoff Clinical SOAP Note\n"
                "/reset-memory — Clear stored past cases for this patient\n"
                "/quit — Exit BAYMAX\n"
                "[dim]Note: Live Emergency Coach activates automatically on any detected emergency.[/dim]",
                title="BAYMAX Commands",
                border_style="cyan",
            )
        )
        return True, voice_enabled

    if cmd == "/monitor":
        _launch_monitor_window()
        return True, voice_enabled

    if cmd in {"/clear-monitor", "/clear"}:
        graph.telemetry.clear()
        console.print("[green]Cleared Live Reasoning Monitor trace.[/green]")
        return True, voice_enabled

    if cmd == "/profile":
        prof = graph.memory.load_profile(patient_id)
        console.print(Panel(graph.memory.profile_path(patient_id).read_text(encoding="utf-8"), title="PATIENT.md"))
        if Prompt.ask("Update profile fields? (y/n)", default="n").lower() == "y":
            region = Prompt.ask("Region", default=prof.region)
            allergies_raw = Prompt.ask("Allergies (comma-separated)", default=", ".join(prof.allergies))
            meds_raw = Prompt.ask("Active medications (comma-separated)", default=", ".join(prof.active_medications))
            updated = PatientProfile(
                patient_id=prof.patient_id,
                age=prof.age,
                sex=prof.sex,
                region=region,
                allergies=[x.strip() for x in allergies_raw.split(",") if x.strip()],
                chronic_conditions=prof.chronic_conditions,
                active_medications=[x.strip() for x in meds_raw.split(",") if x.strip()],
                notes=prof.notes,
            )
            graph.memory.save_profile(updated)
            console.print("[green]Saved updated PATIENT.md[/green]")
        return True, voice_enabled

    if cmd == "/rag":
        if not arg:
            console.print("[yellow]Usage: /rag <medical query>[/yellow]")
            return True, voice_enabled
        hits = graph.tools.retriever.retrieve(arg, k=5)
        for i, h in enumerate(hits, 1):
            console.print(
                Panel(h.snippet[:500], title=f"[{i}] {h.book_title} (p. {h.page}) [{h.retrieval_method}]")
            )
        return True, voice_enabled

    if cmd == "/research":
        if not arg:
            console.print("[yellow]Usage: /research <clinical query>[/yellow]")
            return True, voice_enabled
        with console.status("[bold cyan]Searching NIH MedlinePlus & Europe PMC...[/bold cyan]"):
            out = graph.tools.research.search_clinical_evidence(arg, max_results=4)
        console.print(Panel(out or "No authoritative clinical results found.", title=f"Clinical Research: {arg}", border_style="green"))
        return True, voice_enabled

    if cmd == "/calc":
        if not arg or arg.strip().lower() == "list":
            console.print(
                Panel(
                    "Available calculators: " + ", ".join(list_calculators())
                    + "\nExample: /calc bmi weight_kg=72 height_cm=175"
                    + "\nExample: /calc egfr creatinine_mg_dl=1.3 age=58 sex=male",
                    title="Clinical Calculators",
                    border_style="bright_green",
                )
            )
            return True, voice_enabled
        tokens = arg.split()
        calc_name = tokens[0]
        params: dict[str, object] = {}
        for tok in tokens[1:]:
            if "=" in tok:
                k, v = tok.split("=", 1)
                if v.lower() in {"true", "false"}:
                    params[k] = v.lower() == "true"
                else:
                    try:
                        params[k] = float(v) if "." in v else int(v)
                    except ValueError:
                        params[k] = v
        try:
            res = run_clinical_calculator(calc_name, params)
            console.print(
                Panel(
                    f"[bold]{res.calculator}[/bold]: [cyan]{res.score}[/cyan]\n"
                    f"Risk: {res.risk_category}\n"
                    f"Interpretation: {res.interpretation}\n"
                    f"Action: {res.recommended_action}",
                    title="Deterministic Clinical Calculation",
                    border_style="bright_green",
                )
            )
        except ValueError as exc:
            console.print(f"[red]Calculator error:[/red] {exc}")
        return True, voice_enabled

    if cmd == "/meds":
        if not arg:
            console.print("[yellow]Usage: /meds aspirin, ibuprofen[/yellow]")
            return True, voice_enabled
        prof = graph.memory.load_profile(patient_id)
        meds = [m.strip() for m in arg.split(",") if m.strip()]
        alerts = graph.tools.openfda.check_drug_safety(meds, allergies=prof.allergies)
        if not alerts:
            console.print("[green]No FDA interactions or allergy conflicts detected.[/green]")
        else:
            for a in alerts:
                console.print(f"[bold red][{a.severity}][/bold red] {a.drug_name}: {a.warning}")
        return True, voice_enabled

    if cmd == "/lab":
        if not arg:
            console.print("[yellow]Usage: /lab path/to/report.pdf[/yellow]")
            return True, voice_enabled
        prof = graph.memory.load_profile(patient_id)
        analyzer = LabAndPrescriptionAnalyzer(llm_client=graph.llm, openfda=graph.tools.openfda)
        try:
            res = analyzer.analyze_file(Path(arg), prof.allergies, prof.active_medications)
            if res.critical_alerts:
                console.print(
                    Panel(
                        "\n".join(f"• {c}" for c in res.critical_alerts),
                        title="[bold white on red] CRITICAL LAB PANIC VALUES [/bold white on red]",
                        border_style="red",
                    )
                )
            console.print(Panel(res.clinical_summary or "Parsed lab report", title=f"Lab Analysis: {arg}"))
            if res.extracted_values:
                tbl = Table(box=box.SIMPLE)
                tbl.add_column("Test")
                tbl.add_column("Value")
                tbl.add_column("Reference")
                tbl.add_column("Status")
                for v in res.extracted_values:
                    tbl.add_row(v.test_name, f"{v.value} {v.unit}".strip(), v.reference_range, v.status)
                console.print(tbl)
            for a in res.drug_alerts:
                console.print(f"[bold red][{a.severity}][/bold red] {a.drug_name}: {a.warning}")
        except Exception as exc:
            console.print(f"[red]Lab analysis error: {exc}[/red]")
        return True, voice_enabled

    if cmd == "/heartbeats":
        upcoming = graph.heartbeats.list_upcoming(patient_id=patient_id)
        if not upcoming:
            console.print("[dim]No pending follow-up heartbeats.[/dim]")
        for hb in upcoming:
            console.print(f"• #{hb.heartbeat_id} [{hb.due_at.strftime('%Y-%m-%d %H:%M')}] {hb.condition_context}")
        return True, voice_enabled

    if cmd == "/history":
        stats = graph.case_store.get_statistics()
        console.print(f"Total verified cases: {stats['total_cases']}")
        logs = graph.memory.load_recent_logs(patient_id, days=3)
        if logs:
            console.print(Panel(Markdown(logs), title="Recent Daily Logs"))
        return True, voice_enabled

    if cmd == "/voice":
        new_state = not voice_enabled
        console.print(f"Voice mode: {'[green]ENABLED[/green]' if new_state else '[yellow]DISABLED[/yellow]'}")
        if new_state:
            voice.speak("Voice mode enabled.")
        return True, new_state

    if cmd == "/export":
        if not last_report:
            console.print("[yellow]No report generated yet in this session.[/yellow]")
            return True, voice_enabled
        target = Path(arg or "baymax_report.md")
        target.write_text(
            f"# BAYMAX Clinical Report\n\n"
            f"- **Primary Assessment**: {last_report.primary_diagnosis} (`{last_report.icd10_code}`)\n"
            f"- **Triage**: {last_report.triage_level.value}\n"
            f"- **Confidence**: {last_report.confidence}\n\n"
            f"## Supporting Features\n" + "\n".join(f"- {f}" for f in last_report.key_supporting_features) + "\n\n"
            "## Red Flags\n" + "\n".join(f"- {r}" for r in last_report.red_flags) + "\n\n"
            f"*{last_report.disclaimer}*\n",
            encoding="utf-8",
        )
        console.print(f"[green]Exported report to {target}[/green]")
        return True, voice_enabled

    if cmd == "/export-soap":
        if not last_report:
            console.print("[yellow]No report generated yet in this session.[/yellow]")
            return True, voice_enabled
        prof = graph.memory.load_profile(patient_id)
        target = Path(arg or f"soap_note_{patient_id}.md")
        export_soap_note(last_report, last_symptoms, last_history, prof, target)
        console.print(f"[green]Exported Clinical SOAP Note to {target}[/green]")
        return True, voice_enabled

    if cmd == "/reset-memory":
        deleted = graph.case_store.clear_patient_cases(patient_id)
        console.print(f"[green]Cleared {deleted} stored past case(s) for '{patient_id}'.[/green]")
        return True, voice_enabled

    return False, voice_enabled


def _launch_monitor_window() -> None:
    """Spawn a dedicated second terminal running `baymax-monitor`."""
    scripts_dir = Path(sys.executable).parent
    monitor_exe = scripts_dir / "baymax-monitor.exe"
    if sys.platform == "win32":
        cmd = [str(monitor_exe)] if monitor_exe.exists() else [sys.executable, "-m", "baymax.cli.monitor"]
        try:
            subprocess.Popen(
                cmd,
                creationflags=subprocess.CREATE_NEW_CONSOLE,  # type: ignore[attr-defined]
            )
            console.print("[green]Opened Live Reasoning Monitor in a new terminal window.[/green]")
            return
        except Exception as exc:
            console.print(f"[yellow]Could not auto-open window ({exc}).[/yellow]")
    console.print("[cyan]Open a second terminal and run:[/cyan] .venv\\Scripts\\baymax-monitor.exe")


@cli.command()
def consult(
    patient_id: str = typer.Option("default_patient", "--patient", "-p", help="Patient workspace ID"),
    voice_mode: bool = typer.Option(False, "--voice", help="Enable offline voice I/O"),
    monitor: bool = typer.Option(False, "--monitor", "-m", help="Launch live reasoning monitor in a second terminal"),
    fresh: bool = typer.Option(False, "--fresh", help="Start an isolated fresh session patient workspace"),
) -> None:
    """Launch interactive BAYMAX clinical consultation console."""
    settings = get_settings()
    if fresh:
        patient_id = f"session_{uuid.uuid4().hex[:8]}"
    graph = ClinicalAgentGraph(settings=settings)
    graph.telemetry.clear()
    voice = VoiceEngine()
    _render_startup_dashboard(graph, patient_id)
    if monitor:
        _launch_monitor_window()

    last_report: ClinicalReport | None = None
    last_symptoms = ""
    last_history: list[tuple[str, str]] = []
    voice_enabled = voice_mode

    while True:
        try:
            user_input = Prompt.ask("\n[bold green]Describe symptoms (or /help, /quit)[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            graph.telemetry.clear()
            console.print("\n[cyan]Goodbye from BAYMAX.[/cyan]")
            break

        if not user_input:
            continue
        if user_input.lower() in {"/quit", "/exit", "quit", "exit"}:
            graph.telemetry.clear()
            console.print("[cyan]Goodbye from BAYMAX.[/cyan]")
            break

        if user_input.startswith("/"):
            handled, voice_enabled = _handle_slash_command(
                user_input, graph, patient_id, last_report, last_symptoms, last_history, voice, voice_enabled
            )
            if handled:
                continue

        profile = graph.memory.load_profile(patient_id)
        fast_triage = graph.triage.assess_fast(user_input)
        region = profile.region or (
            ""
            if fast_triage.bypass_interview
            else Prompt.ask("Your city/region (for epidemiological context, optional)", default="").strip()
        )
        session_id = str(uuid.uuid4())

        with console.status("[bold cyan]BAYMAX is triaging and gathering clinical evidence...[/bold cyan]"):
            state = graph.start_consultation(
                session_id=session_id,
                initial_symptoms=user_input,
                patient_id=patient_id,
                region=region,
            )

        while state.get("report") is None and state.get("pending_question"):
            question = state["pending_question"]
            console.print(f"\n[bold blue]BAYMAX:[/bold blue] {question}")
            if voice_enabled:
                voice.speak(question)
                ans = voice.listen_microphone() or Prompt.ask("[bold green]You (type fallback)[/bold green]")
            else:
                ans = Prompt.ask("[bold green]You[/bold green]")

            if ans.strip().lower() in {"done", "diagnose", "skip"}:
                with console.status("[bold cyan]Synthesizing & auditing clinical report...[/bold cyan]"):
                    state = graph.finalize_consultation(session_id)
                break

            with console.status("[bold cyan]Verifying response & updating clinical reasoning...[/bold cyan]"):
                verification, state = graph.submit_answer(session_id, ans)

            if not verification.is_valid:
                console.print(f"[yellow]Verification note:[/yellow] {verification.reason}")
                if verification.clarification_prompt:
                    console.print(f"[dim]{verification.clarification_prompt}[/dim]")

        report = state.get("report")
        if report is not None:
            last_report = report
            last_symptoms = user_input
            last_history = list(state.get("conversation_history", []))
            _render_report(report, state.get("tool_trace"))
            if voice_enabled:
                if report.triage_level == TriageLevel.EMERGENCY:
                    voice.speak(
                        f"Emergency detected: {report.primary_diagnosis}. "
                        + " ".join(report.supportive_care_and_otc_options[:2])
                    )
                else:
                    voice.speak(f"Assessment complete. Most likely consideration is {report.primary_diagnosis}.")

            # Stay interactively with the user in Live Emergency Coach Mode instead of dropping to PATIENT.md!
            if report.triage_level == TriageLevel.EMERGENCY:
                console.print(
                    Panel(
                        "I'm staying right here with you while emergency services are on the way.\n"
                        "Ask how to perform any step or tell me what's changing (e.g., [bold]'how do I do CPR?'[/bold], "
                        "[bold]'he just coughed up water'[/bold], [bold]'where does the tourniquet go?'[/bold]).\n"
                        "Type [bold cyan]/done[/bold cyan] when paramedics take over.",
                        title="[bold red]Live Emergency Coach Active[/bold red]",
                        border_style="red",
                    )
                )
                while True:
                    try:
                        if voice_enabled:
                            coach_in = voice.listen_microphone() or Prompt.ask(
                                "[bold red]Emergency Coach (update/question, or /done)[/bold red]"
                            )
                        else:
                            coach_in = Prompt.ask("[bold red]Emergency Coach (update/question, or /done)[/bold red]")
                    except (KeyboardInterrupt, EOFError):
                        break
                    cleaned = coach_in.strip()
                    if not cleaned:
                        continue
                    if cleaned.lower() in {"/done", "done", "/exit", "/quit", "quit", "exit", "ems arrived", "ambulance arrived"}:
                        graph.telemetry.clear()
                        console.print("[cyan]Exiting Live Emergency Coach. Stay safe.[/cyan]")
                        break
                    with console.status("[bold red]BAYMAX Emergency Coach responding...[/bold red]"):
                        coach_reply = graph.emergency_coach_reply(session_id, cleaned)
                    console.print(
                        Panel(
                            Markdown(coach_reply),
                            title="[bold white on red] BAYMAX Emergency Coach [/bold white on red]",
                            border_style="red",
                            padding=(1, 2),
                        )
                    )
                    if voice_enabled:
                        voice.speak(coach_reply)
                continue

            proposal = state.get("profile_proposal")
            if proposal and proposal.has_updates:
                summary_bits = []
                if proposal.region:
                    summary_bits.append(f"Region={proposal.region}")
                if proposal.new_allergies:
                    summary_bits.append(f"Allergies={proposal.new_allergies}")
                if proposal.new_medications:
                    summary_bits.append(f"Meds={proposal.new_medications}")
                if proposal.new_chronic_conditions:
                    summary_bits.append(f"Conditions={proposal.new_chronic_conditions}")
                if summary_bits and Prompt.ask(
                    f"[cyan]Update PATIENT.md with detected info ({', '.join(summary_bits)})? (y/n)[/cyan]",
                    default="y",
                ).lower() == "y":
                    graph.memory.apply_profile_proposal(patient_id, proposal)
                    console.print("[green]Updated PATIENT.md[/green]")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

