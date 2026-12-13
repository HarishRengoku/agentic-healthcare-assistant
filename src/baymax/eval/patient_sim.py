"""Autonomous LLM-driven simulated patient for multi-turn clinical evaluation."""

from __future__ import annotations

from baymax.eval.dataset import ClinicalVignette
from baymax.llm import LLMClient


class AutonomousPatientSimulator:
    """Simulates a patient with hidden clinical clues revealed naturally only when asked."""

    def __init__(self, vignette: ClinicalVignette, llm_client: LLMClient | None = None) -> None:
        self.vignette = vignette
        self.llm = llm_client

    def respond(self, doctor_question: str, history: list[tuple[str, str]]) -> str:
        if self.llm is None:
            return self._deterministic_fallback(doctor_question)

        clues_text = "\n".join(f"- {k}: {v}" for k, v in self.vignette.hidden_clues.items()) or "None extra."
        meds = ", ".join(self.vignette.active_medications) or "None"
        convo = "\n".join(f"Doctor: {q}\nPatient: {a}" for q, a in history)

        prompt = (
            "You are roleplaying a patient in a medical interview.\n"
            f"INITIAL COMPLAINT: {self.vignette.initial_symptoms}\n"
            f"REGION: {self.vignette.region or 'Not specified'}\n"
            f"ACTIVE MEDICATIONS: {meds}\n"
            f"HIDDEN CLUES (only mention if directly relevant to the doctor's question):\n{clues_text}\n\n"
            f"CONVERSATION SO FAR:\n{convo or 'None'}\n\n"
            f"DOCTOR QUESTION: {doctor_question}\n\n"
            "Reply naturally in 1-2 brief sentences WITHOUT naming the final diagnosis."
        )
        try:
            return self.llm.invoke_text(prompt, temperature=0.3)
        except Exception:
            return self._deterministic_fallback(doctor_question)

    def _deterministic_fallback(self, doctor_question: str) -> str:
        q = doctor_question.lower()
        for key, clue in self.vignette.hidden_clues.items():
            if key in q:
                return clue
        if any(w in q for w in ("med", "drug", "pill")) and self.vignette.active_medications:
            return f"I take {', '.join(self.vignette.active_medications)}."
        if self.vignette.hidden_clues:
            return next(iter(self.vignette.hidden_clues.values()))
        return "It started recently and has been bothering me."

