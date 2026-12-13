"""OpenClaw-inspired transparent, file-first tiered patient memory (SOUL.md, PATIENT.md, daily logs)."""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from pathlib import Path

from baymax.config import Settings, get_settings
from baymax.schemas import ClinicalReport, PatientProfile, ProfileUpdateProposal
from baymax.tools._common import sanitize_outbound_query


def _safe_patient_slug(patient_id: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", patient_id.strip())
    return slug or "default_patient"


class PatientWorkspaceMemory:
    """
    Manages transparent, human-inspectable Markdown memory per patient:
      - workspace/SOUL.md: Clinical identity & safety constitution
      - workspace/patients/<id>/PATIENT.md: Durable medical profile
      - workspace/patients/<id>/logs/YYYY-MM-DD.md: Append-only daily symptom journal
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def load_soul(self) -> str:
        if self.settings.soul_path.exists():
            return self.settings.soul_path.read_text(encoding="utf-8").strip()
        return (
            "You are BAYMAX, an evidence-based clinical decision support assistant. "
            "Prioritize emergency safety and ground reasoning in verified medical textbooks."
        )

    def patient_dir(self, patient_id: str) -> Path:
        pdir = self.settings.patients_dir / _safe_patient_slug(patient_id)
        pdir.mkdir(parents=True, exist_ok=True)
        (pdir / "logs").mkdir(parents=True, exist_ok=True)
        return pdir

    def profile_path(self, patient_id: str) -> Path:
        return self.patient_dir(patient_id) / "PATIENT.md"

    def log_path(self, patient_id: str, day: date | None = None) -> Path:
        target = day or date.today()
        return self.patient_dir(patient_id) / "logs" / f"{target.isoformat()}.md"

    def load_profile(self, patient_id: str) -> PatientProfile:
        path = self.profile_path(patient_id)
        if not path.exists():
            profile = PatientProfile(patient_id=_safe_patient_slug(patient_id))
            self.save_profile(profile)
            return profile

        text = path.read_text(encoding="utf-8")
        return _parse_patient_markdown(patient_id, text)

    def save_profile(self, profile: PatientProfile) -> Path:
        path = self.profile_path(profile.patient_id)
        content = _render_patient_markdown(profile)
        path.write_text(content, encoding="utf-8")
        return path

    def append_daily_log(
        self,
        patient_id: str,
        symptoms: str,
        report: ClinicalReport,
        conversation_summary: str = "",
        day: date | None = None,
    ) -> Path:
        path = self.log_path(patient_id, day=day)
        now_str = datetime.now().strftime("%H:%M")
        lines = [
            f"\n## Consultation [{now_str}]",
            f"- **Reported Symptoms**: {symptoms}",
            f"- **Triage Level**: `{report.triage_level.value}`",
            f"- **Primary Assessment**: {report.primary_diagnosis}"
            + (f" (`{report.icd10_code}`)" if report.icd10_code else ""),
            f"- **Confidence**: {report.confidence}",
        ]
        if report.red_flags:
            lines.append(f"- **Red Flags Watched**: {'; '.join(report.red_flags[:4])}")
        if conversation_summary:
            lines.append(f"- **Notes**: {conversation_summary}")

        if not path.exists():
            header = f"# Daily Symptom Log — {(day or date.today()).isoformat()}\n"
            path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
        else:
            with path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
        return path

    def load_recent_logs(self, patient_id: str, days: int = 2) -> str:
        """Load today's and recent daily symptom logs (OpenClaw session boot behavior)."""
        today = date.today()
        sections: list[str] = []
        for offset in range(days):
            target = today - timedelta(days=offset)
            lp = self.log_path(patient_id, day=target)
            if lp.exists():
                sections.append(lp.read_text(encoding="utf-8").strip())
        return "\n\n".join(sections)

    def build_durable_profile_context(self, patient_id: str) -> str:
        """Build ONLY durable PATIENT.md demographics/allergies/meds — never past acute diagnoses."""
        profile = self.load_profile(patient_id)
        return "\n".join(
            [
                "PATIENT DURABLE PROFILE (PATIENT.md):",
                f"- Age: {profile.age if profile.age is not None else 'unspecified'} | Sex: {profile.sex}",
                f"- Region: {profile.region or 'unspecified'}",
                f"- Allergies: {', '.join(profile.allergies) if profile.allergies else 'None documented'}",
                f"- Chronic Conditions: {', '.join(profile.chronic_conditions) if profile.chronic_conditions else 'None documented'}",
                f"- Active Medications: {', '.join(profile.active_medications) if profile.active_medications else 'None documented'}",
            ]
        )

    def build_session_context(self, patient_id: str) -> str:
        """Build durable PATIENT.md context + safe historical assessment summary (no old symptom bleed)."""
        profile = self.load_profile(patient_id)
        recent_logs = self.load_recent_logs(patient_id, days=2)

        parts = [
            "PATIENT DURABLE PROFILE (PATIENT.md):",
            f"- Age: {profile.age if profile.age is not None else 'unspecified'} | Sex: {profile.sex}",
            f"- Region: {profile.region or 'unspecified'}",
            f"- Allergies: {', '.join(profile.allergies) if profile.allergies else 'None documented'}",
            f"- Chronic Conditions: {', '.join(profile.chronic_conditions) if profile.chronic_conditions else 'None documented'}",
            f"- Active Medications: {', '.join(profile.active_medications) if profile.active_medications else 'None documented'}",
        ]
        if recent_logs:
            # Extract ONLY prior assessment titles (never inject old reported symptoms into a new session)
            past_assessments = [
                line.strip()
                for line in recent_logs.splitlines()
                if "**Primary Assessment**" in line
            ]
            if past_assessments:
                parts.append(
                    "\nHISTORICAL CONSULTATIONS (REFERENCE ONLY — DO NOT assume these past conditions or symptoms are active today unless reported by the patient now):"
                )
                parts.extend(past_assessments[-5:])
        return "\n".join(parts)

    def detect_longitudinal_escalation(
        self,
        patient_id: str,
        current_symptoms: str,
        lookback_days: int = 7,
    ) -> str | None:
        """
        Scan past `lookback_days` daily symptom logs (excluding today) for recurring/persistent
        symptoms across >= 2 distinct dates so prolonged courses trigger escalation.
        """
        cur_tokens = {
            tok
            for tok in re.findall(r"[a-zA-Z]{4,}", current_symptoms.lower())
            if tok not in {"have", "been", "with", "that", "this", "from", "since", "about", "feeling", "days", "some"}
        }
        if not cur_tokens:
            return None

        today = date.today()
        matching_dates: list[str] = []
        for offset in range(1, lookback_days + 1):
            target = today - timedelta(days=offset)
            lp = self.log_path(patient_id, day=target)
            if not lp.exists():
                continue
            text_low = lp.read_text(encoding="utf-8").lower()
            overlap = sum(1 for t in cur_tokens if t in text_low)
            if overlap >= 2 or (len(cur_tokens) == 1 and overlap == 1):
                matching_dates.append(target.isoformat())

        if len(matching_dates) >= 2:
            dates_str = ", ".join(sorted(matching_dates))
            return (
                f"Persistent/recurring symptom pattern logged across {len(matching_dates)} prior days "
                f"({dates_str}). Escalating urgency for prompt in-person clinician evaluation."
            )
        return None

    def apply_profile_proposal(
        self,
        patient_id: str,
        proposal: ProfileUpdateProposal,
    ) -> PatientProfile:
        """Merge accepted ProfileUpdateProposal facts into PATIENT.md cleanly without duplicates."""
        prof = self.load_profile(patient_id)
        if proposal.region and not prof.region:
            prof.region = proposal.region.strip()
        if proposal.age is not None and prof.age is None:
            prof.age = proposal.age
        if proposal.sex and prof.sex == "unspecified":
            prof.sex = proposal.sex.strip()

        def _merge(existing: list[str], additions: list[str]) -> list[str]:
            seen = {x.lower() for x in existing}
            merged = list(existing)
            for item in additions:
                clean = item.strip()
                if clean and clean.lower() not in seen:
                    seen.add(clean.lower())
                    merged.append(clean)
            return merged

        prof.allergies = _merge(prof.allergies, proposal.new_allergies)
        prof.chronic_conditions = _merge(prof.chronic_conditions, proposal.new_chronic_conditions)
        prof.active_medications = _merge(prof.active_medications, proposal.new_medications)
        self.save_profile(prof)
        return prof

    def sanitize_for_external_search(self, query: str, patient_id: str) -> str:
        """Enforce OpenClaw privacy boundary by stripping patient identifiers before external API calls."""
        profile = self.load_profile(patient_id)
        forbidden = [patient_id, profile.patient_id]
        if profile.notes:
            forbidden.extend(w for w in profile.notes.split() if len(w) > 3 and w[0].isupper())
        return sanitize_outbound_query(query, forbidden_terms=forbidden)


def _render_patient_markdown(profile: PatientProfile) -> str:
    allergies = ", ".join(profile.allergies) if profile.allergies else "None"
    conditions = ", ".join(profile.chronic_conditions) if profile.chronic_conditions else "None"
    meds = ", ".join(profile.active_medications) if profile.active_medications else "None"
    age_str = str(profile.age) if profile.age is not None else "unspecified"
    return (
        f"# PATIENT.md — {profile.patient_id}\n\n"
        f"- **Age**: {age_str}\n"
        f"- **Sex**: {profile.sex}\n"
        f"- **Region**: {profile.region or 'unspecified'}\n"
        f"- **Allergies**: {allergies}\n"
        f"- **Chronic Conditions**: {conditions}\n"
        f"- **Active Medications**: {meds}\n"
        f"- **Notes**: {profile.notes or 'None'}\n"
    )


def _parse_list_field(raw: str) -> list[str]:
    val = raw.strip()
    if not val or val.lower() in {"none", "none documented", "n/a", "unspecified"}:
        return []
    return [item.strip() for item in val.split(",") if item.strip()]


def _parse_patient_markdown(patient_id: str, text: str) -> PatientProfile:
    fields: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*-\s*\*\*(.+?)\*\*:\s*(.*)$", line)
        if m:
            fields[m.group(1).strip().lower()] = m.group(2).strip()

    age_raw = fields.get("age", "")
    age_val: int | None = int(age_raw) if age_raw.isdigit() else None
    region_raw = fields.get("region", "")
    notes_raw = fields.get("notes", "")

    return PatientProfile(
        patient_id=_safe_patient_slug(patient_id),
        age=age_val,
        sex=fields.get("sex", "unspecified"),
        region="" if region_raw.lower() == "unspecified" else region_raw,
        allergies=_parse_list_field(fields.get("allergies", "")),
        chronic_conditions=_parse_list_field(fields.get("chronic conditions", "")),
        active_medications=_parse_list_field(fields.get("active medications", "")),
        notes="" if notes_raw.lower() == "none" else notes_raw,
    )

