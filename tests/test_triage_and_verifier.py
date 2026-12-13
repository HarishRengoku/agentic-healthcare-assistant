"""Tests for Emergency Triage Interceptor & Context-Aware Input Verifier."""

from baymax.agents.triage import TriageInterceptor
from baymax.agents.verifier import ContextAwareVerifier
from baymax.eval.benchmark import evaluate_triage
from baymax.schemas import TriageLevel


def test_emergency_red_flag_recall_is_100_percent():
    summary = evaluate_triage()
    assert summary["total_cases"] == 30
    assert summary["emergency_recall"] == 1.0
    assert summary["emergency_fn"] == 0


def test_triage_bypasses_on_chest_pain_and_stroke():
    triage = TriageInterceptor()
    mi = triage.assess("I have crushing chest pain radiating to my left arm and I can't breathe")
    assert mi.level == TriageLevel.EMERGENCY
    assert mi.bypass_interview is True

    stroke = triage.assess("My dad suddenly has facial droop and slurred speech")
    assert stroke.level == TriageLevel.EMERGENCY
    assert stroke.bypass_interview is True

    routine = triage.assess("Mild runny nose and sneezing for 2 days")
    assert routine.level == TriageLevel.ROUTINE
    assert routine.bypass_interview is False


def test_context_aware_verifier_accepts_food_animal_and_med_answers():
    verifier = ContextAwareVerifier(use_llm=False)

    # Fixes legacy bug where food ("Biryani") or animal answers were rejected!
    food_res = verifier.verify("What did you eat before the stomach cramps started?", "Biryani from a street stall")
    assert food_res.is_valid is True

    animal_res = verifier.verify("Have you had any animal bites or insect exposures recently?", "Stray dog scratched my leg")
    assert animal_res.is_valid is True

    med_res = verifier.verify("What medications are you currently taking?", "Ibuprofen 400mg twice daily")
    assert med_res.is_valid is True

    empty_res = verifier.verify("How long have you had fever?", " ")
    assert empty_res.is_valid is False

    noise_res = verifier.verify("How long have you had fever?", "aaaaaaaaa")
    assert noise_res.is_valid is False

