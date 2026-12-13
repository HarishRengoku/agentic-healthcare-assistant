"""OpenClaw-inspired proactive follow-up heartbeat scheduler stored in SQLite."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from baymax.config import Settings, get_settings
from baymax.schemas import ClinicalReport, HeartbeatTask, TriageLevel


class HeartbeatScheduler:
    """Schedules and surfaces proactive patient follow-up check-ins."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self.settings.heartbeat_db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS heartbeats (
                    heartbeat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    case_id INTEGER,
                    condition_context TEXT NOT NULL,
                    watch_red_flags_json TEXT NOT NULL,
                    due_at TEXT NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0,
                    outcome_notes TEXT
                )
                """
            )
            conn.commit()

    def schedule_for_report(
        self,
        patient_id: str,
        report: ClinicalReport,
        case_id: int | None = None,
        delay_hours: int | None = None,
    ) -> HeartbeatTask | None:
        """Schedule a follow-up heartbeat based on triage urgency (skip emergency since ER directed)."""
        if report.triage_level == TriageLevel.EMERGENCY:
            return None

        if delay_hours is None:
            delay_hours = 12 if report.triage_level == TriageLevel.URGENT else 24

        due_at = datetime.now() + timedelta(hours=delay_hours)
        return self.schedule_custom(
            patient_id=patient_id,
            condition_context=report.primary_diagnosis,
            watch_red_flags=report.red_flags[:5],
            due_at=due_at,
            case_id=case_id,
        )

    def schedule_custom(
        self,
        patient_id: str,
        condition_context: str,
        watch_red_flags: list[str],
        due_at: datetime,
        case_id: int | None = None,
    ) -> HeartbeatTask:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO heartbeats (
                    patient_id, case_id, condition_context,
                    watch_red_flags_json, due_at, completed
                ) VALUES (?, ?, ?, ?, ?, 0)
                """,
                (
                    patient_id,
                    case_id,
                    condition_context,
                    json.dumps(watch_red_flags),
                    due_at.isoformat(),
                ),
            )
            hb_id = cur.lastrowid
            conn.commit()

        return HeartbeatTask(
            heartbeat_id=hb_id,
            patient_id=patient_id,
            case_id=case_id,
            condition_context=condition_context,
            watch_red_flags=watch_red_flags,
            due_at=due_at,
            completed=False,
        )

    def get_due_heartbeats(
        self,
        patient_id: str | None = None,
        as_of: datetime | None = None,
    ) -> list[HeartbeatTask]:
        now_iso = (as_of or datetime.now()).isoformat()
        query = """
            SELECT heartbeat_id, patient_id, case_id, condition_context,
                   watch_red_flags_json, due_at, completed, outcome_notes
            FROM heartbeats
            WHERE completed = 0 AND due_at <= ?
        """
        params: list = [now_iso]
        if patient_id:
            query += " AND patient_id = ?"
            params.append(patient_id)
        query += " ORDER BY due_at ASC"

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_task(r) for r in rows]

    def list_upcoming(self, patient_id: str | None = None) -> list[HeartbeatTask]:
        query = """
            SELECT heartbeat_id, patient_id, case_id, condition_context,
                   watch_red_flags_json, due_at, completed, outcome_notes
            FROM heartbeats
            WHERE completed = 0
        """
        params: list = []
        if patient_id:
            query += " AND patient_id = ?"
            params.append(patient_id)
        query += " ORDER BY due_at ASC"

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        return [_row_to_task(r) for r in rows]

    def complete_heartbeat(self, heartbeat_id: int, outcome_notes: str = "") -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE heartbeats SET completed = 1, outcome_notes = ? WHERE heartbeat_id = ?",
                (outcome_notes, heartbeat_id),
            )
            conn.commit()

    @staticmethod
    def generate_checkin_prompt(task: HeartbeatTask) -> str:
        flags = ", ".join(task.watch_red_flags[:3]) if task.watch_red_flags else "any worsening symptoms"
        return (
            f"Follow-up check-in for **{task.condition_context}** (scheduled {task.due_at.strftime('%Y-%m-%d %H:%M')}): "
            f"How are your symptoms trending today? Have you developed {flags}?"
        )


def _row_to_task(row: tuple) -> HeartbeatTask:
    return HeartbeatTask(
        heartbeat_id=row[0],
        patient_id=row[1],
        case_id=row[2],
        condition_context=row[3],
        watch_red_flags=json.loads(row[4]),
        due_at=datetime.fromisoformat(row[5]),
        completed=bool(row[6]),
        outcome_notes=row[7],
    )

