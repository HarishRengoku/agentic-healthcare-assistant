"""Second-terminal Live Reasoning Monitor (`baymax-monitor`) tailing `workspace/live_trace.jsonl`."""

from __future__ import annotations

import time
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel

from baymax.config import get_settings
from baymax.telemetry import TelemetryEvent

console = Console()
cli = typer.Typer(help="BAYMAX v3.0 Second-Terminal Live Clinical Reasoning Monitor")

_STAGE_COLORS = {
    "RESET": "bright_blue",
    "TRIAGE": "red",
    "COACH": "bright_red",
    "MEMORY": "magenta",
    "ROUTER": "cyan",
    "REACT": "bright_yellow",
    "CALC": "bright_green",
    "RAG": "blue",
    "TOOL": "green",
    "DIFFERENTIAL": "bright_cyan",
    "FOLLOWUP": "yellow",
    "SYNTHESIS": "bright_green",
    "CRITIC": "bright_magenta",
    "COMMIT": "dim",
    "INFO": "white",
}


def _print_header(trace_path: Path, session_id: str = "", chief_complaint: str = "") -> None:
    lines = [
        f"Watching live reasoning stream: [cyan]{trace_path}[/cyan]",
        "Auto-clears automatically for each new case. Press Ctrl+C to stop.",
    ]
    if session_id or chief_complaint:
        sid_part = f"Case [bold cyan]{session_id[:8]}[/bold cyan]" if session_id else "Active Case"
        complaint_part = f": {chief_complaint}" if chief_complaint else ""
        lines.append(f"{sid_part}{complaint_part}")
    console.print(
        Panel(
            "\n".join(lines),
            title="[bold white on blue] BAYMAX LIVE REASONING MONITOR [/bold white on blue]",
            border_style="bright_blue",
        )
    )


def _render_event(ev: TelemetryEvent, trace_path: Path | None = None) -> None:
    if ev.stage == "RESET":
        console.clear()
        if trace_path is not None:
            _print_header(trace_path, session_id=ev.session_id, chief_complaint=ev.detail)
        return

    color = _STAGE_COLORS.get(ev.stage, "white")
    body_lines: list[str] = []
    if ev.detail:
        body_lines.append(ev.detail)

    if ev.stage == "DIFFERENTIAL" and isinstance(ev.data.get("hypotheses"), list):
        for hyp in ev.data["hypotheses"]:
            cond = hyp.get("condition", "Unknown")
            prob = float(hyp.get("probability", 0.0))
            delta = float(hyp.get("delta", 0.0))
            filled = max(1, min(20, round(prob / 5.0)))
            bar = "█" * filled + "░" * (20 - filled)
            if delta > 0.5:
                delta_str = f"[green](+{delta:.0f}%)[/green]"
            elif delta < -0.5:
                delta_str = f"[red]({delta:.0f}%)[/red]"
            else:
                delta_str = "[dim](0%)[/dim]"
            body_lines.append(f"[bold]{cond:<26}[/bold] [{color}]{bar}[/{color}] {prob:5.1f}% {delta_str}")
        if ev.data.get("next_question"):
            body_lines.append(f"\n[bold yellow]Info-Gain Q:[/bold yellow] {ev.data['next_question']}")
    else:
        for key, val in ev.data.items():
            if isinstance(val, list):
                preview = "\n  • " + "\n  • ".join(str(x) for x in val[:6]) if val else " (none)"
                body_lines.append(f"[bold]{key}:[/bold]{preview}")
            else:
                body_lines.append(f"[bold]{key}:[/bold] {val}")

    sid_tag = f" [dim]({ev.session_id[:8]})[/dim]" if ev.session_id else ""
    console.print(
        Panel(
            "\n".join(body_lines) if body_lines else ev.title,
            title=f"[bold {color}][{ev.timestamp}] {ev.stage} — {ev.title}[/bold {color}]{sid_tag}",
            border_style=color,
            padding=(0, 1),
        )
    )


def _read_first_line(trace_path: Path) -> str:
    try:
        with trace_path.open("r", encoding="utf-8") as fh:
            return fh.readline().strip()
    except OSError:
        return ""


def tail_trace(
    trace_path: Path,
    from_start: bool = False,
    poll_seconds: float = 0.2,
    max_polls: int | None = None,
) -> None:
    """Tail JSONL telemetry events with automatic truncation/reset detection (Windows-safe)."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    if not trace_path.exists():
        trace_path.write_text("", encoding="utf-8")

    _print_header(trace_path)

    pos = 0 if from_start else trace_path.stat().st_size
    first_line_sig = _read_first_line(trace_path) if pos > 0 else ""
    has_rendered_events = False
    polls = 0

    while max_polls is None or polls < max_polls:
        polls += 1
        try:
            stat = trace_path.stat()
        except FileNotFoundError:
            time.sleep(poll_seconds)
            continue

        size = stat.st_size

        # File explicitly cleared (e.g., startup, /clear-monitor, or /quit)
        if size == 0:
            if pos > 0 or has_rendered_events:
                pos = 0
                first_line_sig = ""
                has_rendered_events = False
                console.clear()
                _print_header(trace_path)
            time.sleep(poll_seconds)
            continue

        # Detect truncation/rewrite for a new case (even if new file grew past old pos within 1 poll)
        if size < pos:
            pos = 0
            first_line_sig = ""
        elif pos > 0 and first_line_sig:
            current_first = _read_first_line(trace_path)
            if current_first and current_first != first_line_sig:
                pos = 0
                first_line_sig = ""

        if size > pos:
            try:
                with trace_path.open("rb") as fh:
                    if not first_line_sig:
                        first_raw = fh.readline()
                        first_line_sig = first_raw.decode("utf-8", errors="replace").strip()
                    fh.seek(pos)
                    chunk = fh.read()
                    new_pos = fh.tell()
            except OSError:
                time.sleep(poll_seconds)
                continue

            # Only advance pos across complete newline-terminated lines so partial writes aren't split
            if b"\n" in chunk:
                last_nl = chunk.rfind(b"\n")
                complete_bytes = chunk[: last_nl + 1]
                pos += len(complete_bytes)
                text = complete_bytes.decode("utf-8", errors="replace")
                for line in text.splitlines():
                    raw = line.strip()
                    if not raw:
                        continue
                    try:
                        ev = TelemetryEvent.model_validate_json(raw)
                        _render_event(ev, trace_path=trace_path)
                        has_rendered_events = ev.stage != "RESET"
                    except Exception:
                        console.print(f"[dim]{raw}[/dim]")
                        has_rendered_events = True
            elif new_pos == pos:
                pass

        time.sleep(poll_seconds)


@cli.command()
def watch(
    from_start: bool = typer.Option(False, "--from-start", help="Replay existing trace events before tailing"),
) -> None:
    """Stream real-time BAYMAX agent reasoning, RAG hits, and tool calls."""
    trace_path = get_settings().workspace_dir / "live_trace.jsonl"
    try:
        tail_trace(trace_path, from_start=from_start)
    except KeyboardInterrupt:
        console.print("\n[cyan]Monitor stopped.[/cyan]")


def main() -> None:
    cli()


if __name__ == "__main__":
    main()

