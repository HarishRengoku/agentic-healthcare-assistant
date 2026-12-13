"""Context-aware Input Verification Agent (works in both text & voice modes; supports food/animal exposures)."""

from __future__ import annotations

import re

from baymax.llm import LLMClient
from baymax.schemas import VerificationResult

_EXIT_WORDS = {"exit", "quit", "done", "q", "skip", "stop"}
_GIBBERISH_RE = re.compile(r"^[^a-zA-Z0-9]+$|(.)\1{5,}")


class ContextAwareVerifier:
    """
    Validates patient answers relative to the doctor's actual question.
    Unlike legacy v1, explicitly accepts food, animals, insects, travel, work, and medication
    details when clinically relevant to the question asked.
    """

    def __init__(self, llm_client: LLMClient | None = None, use_llm: bool = True) -> None:
        self.llm_client = llm_client
        self.use_llm = use_llm

    def verify(self, doctor_question: str, patient_answer: str) -> VerificationResult:
        cleaned = patient_answer.strip()
        if not cleaned or len(cleaned) < 2:
            return VerificationResult(
                is_valid=False,
                confidence=0.95,
                reason="Response is empty or too short.",
                clarification_prompt="Could you please share a few more words to answer the question?",
            )

        if cleaned.lower() in _EXIT_WORDS:
            return VerificationResult(
                is_valid=True,
                confidence=1.0,
                reason="Session control command.",
            )

        if _GIBBERISH_RE.search(cleaned):
            return VerificationResult(
                is_valid=False,
                confidence=0.95,
                reason="Unintelligible or repeated-character noise detected.",
                clarification_prompt="I couldn't parse that clearly. Could you rephrase your answer?",
            )

        # Deterministic fast-accept for concise factual medical replies (numbers, durations, yes/no, food/animal exposures)
        if _looks_clearly_clinical_or_responsive(doctor_question, cleaned):
            return VerificationResult(
                is_valid=True,
                confidence=0.92,
                reason="Contextually relevant clinical response.",
            )

        if not self.use_llm or self.llm_client is None:
            return VerificationResult(
                is_valid=True,
                confidence=0.8,
                reason="Accepted (offline heuristic mode).",
            )

        prompt = (
            "Determine whether the Patient's Answer is a relevant response to the Doctor's Question.\n\n"
            f"Doctor Question: \"{doctor_question}\"\n"
            f"Patient Answer: \"{cleaned}\"\n\n"
            "CLINICAL RULES:\n"
            "- Symptoms, duration, pain quality, severity, location, travel, medications, and allergies are VALID.\n"
            "- Food/meals (e.g. 'biryani', 'seafood', 'street food') ARE VALID if the question relates to diet, nausea, GI symptoms, or allergies.\n"
            "- Animals/insects (e.g. 'stray dog bite', 'mosquitoes', 'cat scratch') ARE VALID if relevant to bites, exposures, or rashes.\n"
            "- Short answers like 'yes', 'no', '3 days', 'none', 'Bangalore' ARE VALID.\n"
            "- Only mark is_valid=false for clear off-topic chatter, nursery rhymes, or accidental microphone noise."
        )
        return self.llm_client.invoke_structured(
            prompt,
            schema=VerificationResult,
            fallback_factory=lambda: VerificationResult(
                is_valid=True,
                confidence=0.7,
                reason="Fallback accept.",
            ),
            temperature=0.0,
            tier="fast",
        )


def _looks_clearly_clinical_or_responsive(question: str, answer: str) -> bool:
    ans_low = answer.lower()
    q_low = question.lower()

    # Standard short answers
    if ans_low in {"yes", "no", "nope", "yeah", "none", "nothing", "not sure", "maybe", "mild", "moderate", "severe"}:
        return True
    if re.search(r"\b\d+\s*(day|days|hour|hours|week|weeks|month|months|year|years|°|f|c|/10)\b", ans_low):
        return True

    # Question-aware allowance for food, animal, travel, medication context
    exposure_q = any(k in q_low for k in ("eat", "ate", "food", "diet", "drink", "meal", "allerg"))
    if exposure_q and len(ans_low.split()) <= 15:
        return True

    animal_q = any(k in q_low for k in ("animal", "pet", "bite", "bitten", "insect", "mosquito", "tick", "exposure"))
    if animal_q and len(ans_low.split()) <= 15:
        return True

    med_q = any(k in q_low for k in ("medication", "medicine", "drug", "pill", "taking", "prescribed", "supplement"))
    if med_q and len(ans_low.split()) <= 15:
        return True

    loc_q = any(k in q_low for k in ("where", "located", "location", "city", "region", "country", "travel"))
    return bool(loc_q and len(ans_low.split()) <= 10)

