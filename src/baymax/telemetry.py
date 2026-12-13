"""Real-time JSONL telemetry bus for the second-terminal BAYMAX Live Reasoning Monitor."""

from __future__ import annotations

import threading
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from baymax.config import Settings, get_settings

TelemetryStage = Literal[
    "RESET",
    "TRIAGE",
    "COACH",
    "MEMORY",
    "ROUTER",
    "REACT",
    "CALC",
    "RAG",
    "TOOL",
    "DIFFERENTIAL",
    "FOLLOWUP",
    "SYNTHESIS",
    "CRITIC",
    "COMMIT",
    "INFO",
]


class TelemetryEvent(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))
    session_id: str = ""
    stage: TelemetryStage = "INFO"
    title: str
    detail: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class TelemetryEmitter:
    """Appends flushed JSONL reasoning events to `workspace/live_trace.jsonl`."""

    def __init__(self, trace_path: Path | None = None) -> None:
        if trace_path is None:
            trace_path = get_settings().workspace_dir / "live_trace.jsonl"
        self.trace_path = trace_path
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def emit(
        self,
        stage: TelemetryStage,
        title: str,
        detail: str = "",
        session_id: str = "",
        data: dict[str, Any] | None = None,
    ) -> TelemetryEvent:
        event = TelemetryEvent(
            session_id=session_id,
            stage=stage,
            title=title,
            detail=detail,
            data=data or {},
        )
        with self._lock, self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
            fh.flush()
        return event

    def clear(self) -> None:
        with self._lock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(3):
                try:
                    with self.trace_path.open("w", encoding="utf-8") as fh:
                        fh.write("")
                        fh.flush()
                    return
                except OSError:
                    time.sleep(0.02)

    def reset_for_new_case(self, session_id: str = "", chief_complaint: str = "") -> TelemetryEvent:
        """Truncate previous case traces and emit a fresh RESET marker for the live monitor."""
        event = TelemetryEvent(
            session_id=session_id,
            stage="RESET",
            title="New Consultation Started",
            detail=chief_complaint.strip()[:160],
            data={},
        )
        payload = event.model_dump_json() + "\n"
        with self._lock:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(3):
                try:
                    with self.trace_path.open("w", encoding="utf-8") as fh:
                        fh.write(payload)
                        fh.flush()
                    return event
                except OSError:
                    time.sleep(0.02)
            # Fallback if an external process holds a non-truncatable handle: append RESET marker
            try:
                with self.trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
            except OSError:
                pass
        return event


@lru_cache(maxsize=1)
def get_telemetry_emitter() -> TelemetryEmitter:
    return TelemetryEmitter()


def make_telemetry_emitter(settings: Settings) -> TelemetryEmitter:
    return TelemetryEmitter(settings.workspace_dir / "live_trace.jsonl")
