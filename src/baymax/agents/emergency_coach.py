"""Live Interactive Emergency Coach with verified AHA/Red Cross/Stop-The-Bleed physical playbooks."""

from __future__ import annotations

import logging
import re

from baymax.llm import LLMClient
from baymax.rag.hybrid_retriever import HybridMedicalRetriever

logger = logging.getLogger(__name__)

# Deterministic verified physical first-aid walkthroughs (never rely purely on LLM memory for life-saving mechanics)
_PROCEDURE_PLAYBOOKS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "Recovery Position & Post-Resuscitation Care",
        re.compile(
            r"(started breathing|breathing (again|now|normally|on (his|her|their) own)|woke up|regained consciousness|"
            r"coughing up water|threw up|throwing up|vomit|recovery position)",
            re.IGNORECASE,
        ),
        (
            "1. STOP chest compressions immediately if he/she is clearly breathing normally on their own.\n"
            "2. Turn them onto their side (Recovery Position) so water/vomit drains out of the mouth:\n"
            "   - Kneel beside them; place the arm closest to you out at a right angle.\n"
            "   - Bring the far hand across against the cheek closest to you.\n"
            "   - Bend the far knee up and gently roll them toward you onto their side.\n"
            "   - Tilt the head slightly back and chin down slightly so fluids drain freely.\n"
            "3. Cover with dry blankets/clothes to prevent hypothermia.\n"
            "4. Watch chest rise continuously — if normal breathing stops again, roll flat on their back and restart CPR immediately.\n"
            "5. Stay until paramedics take over; hospital observation is mandatory even if awake."
        ),
    ),
    (
        "Step-by-Step CPR & Rescue Breaths",
        re.compile(
            r"(how.{0,20}cpr|don'?t know.{0,25}cpr|never done cpr|where.{0,20}hands|how deep|how fast|"
            r"chest compression|rescue breath|mouth[- ]to[- ]mouth|start cpr|not breathing|no pulse)",
            re.IGNORECASE,
        ),
        (
            "1. Lay the person flat on their back on a firm, flat surface and kneel right next to their chest.\n"
            "2. Drowning priority (if pulled from water): gently tilt head back, lift chin, pinch the nose shut, seal your mouth over theirs, and give 5 steady rescue breaths (~1 second each, watching the chest rise).\n"
            "3. Hand placement: put the heel of one hand directly on the CENTER of the chest (lower half of the breastbone, between the nipples). Put your other hand on top and interlock your fingers.\n"
            "4. Body position: lock your elbows straight with your shoulders directly over your hands so you use your body weight.\n"
            "5. Push HARD and FAST: press straight down 5-6 cm (about 2 inches) at 100-120 pushes per minute (beat of 'Stayin' Alive'), letting the chest spring all the way back up after every push.\n"
            "6. Cycle: give 30 compressions followed by 2 rescue breaths (if untrained/unable to give breaths, do continuous uninterrupted chest compressions). Keep going without stopping until EMS takes over or normal breathing returns."
        ),
    ),
    (
        "Tourniquet & Severe Bleeding Control (Stop-The-Bleed)",
        re.compile(
            r"(tourniquet|soaked through|soaked in blood|won'?t stop bleeding|still bleeding|bleeding through|"
            r"pack.{0,15}wound|direct pressure|gushing|spurting)",
            re.IGNORECASE,
        ),
        (
            "1. Do NOT pull off the blood-soaked cloth — keep it pressed firmly on the wound and stack fresh clean cloth/towels directly on top.\n"
            "2. Push straight down with BOTH hands and your full body weight directly over the exact bleeding point without lifting to peek.\n"
            "3. If limb bleeding is still spurting/gushing through pressure: place a commercial tourniquet (or wide strap >=1.5-2 inches like a folded scarf/belt + sturdy stick/windlass; avoid thin wire/string) 2-3 inches ABOVE the wound (closer to the torso, NEVER over a knee or elbow joint).\n"
            "4. Tighten firmly until bright-red bleeding stops completely (it will hurt — keep tightening until bleeding stops), lock the windlass in place, and note the exact time.\n"
            "5. If the wound is too high in the groin/upper thigh for a tourniquet, pack clean cloth tightly deep into the wound cavity and maintain uninterrupted downward body-weight pressure.\n"
            "6. Lay the person flat on their back, cover with a jacket/blanket to prevent shock, and give nothing by mouth."
        ),
    ),
    (
        "AED / Defibrillator Instructions",
        re.compile(r"\b(aed|defibrillator|pads|shock)\b", re.IGNORECASE),
        (
            "1. Turn the AED ON immediately — it will speak step-by-step voice prompts.\n"
            "2. Bare the chest and DRY IT COMPLETELY with a towel/shirt if wet (especially after drowning).\n"
            "3. Peel and stick pads exactly as pictured: one on the upper-right chest below the collarbone, one on the lower-left side below the armpit.\n"
            "4. Shout 'EVERYBODY CLEAR!' and ensure nobody touches the person while the AED analyzes rhythm or delivers a shock.\n"
            "5. Immediately resume chest compressions right after a shock (or 'no shock advised') until the AED re-analyzes or EMS arrives."
        ),
    ),
    (
        "Choking / Heimlich Maneuver",
        re.compile(r"(chok|heimlich|abdominal thrust|back blow|stuck in throat|can'?t swallow)", re.IGNORECASE),
        (
            "1. If the person cannot cough, speak, or breathe: lean them slightly forward and deliver 5 firm back blows between the shoulder blades with the heel of your hand.\n"
            "2. Stand behind them, wrap arms around waist, make a fist with thumb-side inward just ABOVE the belly button (below the ribcage), grab your fist with your other hand, and pull sharply INWARD and UPWARD 5 times.\n"
            "3. Alternate 5 back blows and 5 abdominal thrusts until the object pops out (use chest thrusts instead if pregnant or very large).\n"
            "4. If they pass out, lower them safely to the floor, call 911/112, and start CPR immediately."
        ),
    ),
    (
        "EpiPen / Anaphylaxis Injection",
        re.compile(r"(epipen|auto[- ]?injector|epinephrine|throat closing|allergic reaction|swollen tongue)", re.IGNORECASE),
        (
            "1. Grasp the EpiPen firmly in your fist (orange tip pointing down) and pull off the blue safety cap.\n"
            "2. Press the orange tip firmly at a 90-degree angle into the OUTER MID-THIGH (works straight through jeans/pants) until it clicks.\n"
            "3. Hold firmly in place for 3-10 seconds per device label, then remove and massage the spot gently.\n"
            "4. Have the person lie flat with legs elevated (or sit upright if breathing is easier; do NOT stand them up).\n"
            "5. Call 911/112 immediately; if symptoms don't improve after 5-15 minutes, use a second auto-injector."
        ),
    ),
    (
        "Active Seizure Aid",
        re.compile(r"(seiz|convuls|shaking uncontrollably|fits|foaming)", re.IGNORECASE),
        (
            "1. Start a timer now — call emergency services immediately if the seizure lasts >5 minutes, repeats, or this is their first seizure.\n"
            "2. Move hard/sharp furniture away and slip something soft (folded jacket/pillow) under their head.\n"
            "3. Do NOT hold their limbs down and NEVER put fingers, spoons, or objects in their mouth.\n"
            "4. As soon as jerking stops, gently roll them onto their side (recovery position) to keep the airway clear and stay with them until fully alert."
        ),
    ),
    (
        "Heart Attack / Aspirin / Collapse",
        re.compile(r"(aspirin|nitro|nitroglycerin|chest pain|heart attack|collapsed)", re.IGNORECASE),
        (
            "1. Keep them sitting upright or semi-reclined with zero exertion; unlock the front door for EMS.\n"
            "2. If fully awake, NOT allergic to aspirin, and NOT actively bleeding, have them CHEW one 300-325 mg regular non-enteric-coated aspirin right away.\n"
            "3. Only use nitroglycerin if prescribed to THEM (and NEVER if they took sildenafil/tadalafil/ED meds in the past 24-48h).\n"
            "4. If they collapse and stop breathing normally, lay them flat on a firm surface and immediately start hard-and-fast hands-only CPR (100-120/min center of chest)."
        ),
    ),
    (
        "Severe Burns & Open Fractures",
        re.compile(r"(burn|blister|charred|bone sticking|protruding|open fracture|broken leg|broken arm)", re.IGNORECASE),
        (
            "1. For thermal burns: cool under cool (NOT ice-cold) running water for up to 20 minutes, remove rings/watches before swelling, and cover loosely with clean cling film or sterile non-fluffy dressing (never ice/butter/toothpaste).\n"
            "2. For an open fracture / protruding bone: keep the person and limb completely STILL in the position found — NEVER push exposed bone back in or try to straighten the limb.\n"
            "3. Control surrounding bleeding gently with sterile gauze around (not directly crushing) the protruding bone, keep the person warm, and give nothing by mouth."
        ),
    ),
]


def match_procedure_playbook(user_message: str, emergency_title: str = "") -> list[tuple[str, str]]:
    """Return matching verified bystander first-aid procedure playbooks for the user's live question."""
    text = f"{user_message}"
    matches: list[tuple[str, str]] = []
    for title, pattern, guide in _PROCEDURE_PLAYBOOKS:
        if pattern.search(text):
            matches.append((title, guide))
    # Fallback: if user asks generic "what do I do / I don't know what to do", match against emergency_title
    if not matches and emergency_title:
        for title, pattern, guide in _PROCEDURE_PLAYBOOKS:
            if pattern.search(emergency_title):
                matches.append((title, guide))
                break
    return matches[:2]


class EmergencyCoachEngine:
    """Calm, step-by-step live emergency coach backed by verified playbooks + qwen2.5:7b."""

    def __init__(
        self,
        llm_client: LLMClient,
        retriever: HybridMedicalRetriever | None = None,
    ) -> None:
        self.llm = llm_client
        self.retriever = retriever

    def reply(
        self,
        emergency_title: str,
        initial_symptoms: str,
        user_message: str,
        coach_history: list[tuple[str, str]],
    ) -> str:
        """Generate a direct, empathetic, physically actionable live coaching reply."""
        playbooks = match_procedure_playbook(user_message, emergency_title)
        playbook_block = "\n\n".join(f"[{title}]\n{guide}" for title, guide in playbooks)

        tb_ctx = ""
        if not playbooks and self.retriever is not None:
            try:
                hits = self.retriever.search_bm25(f"{emergency_title} {user_message}", k=2)
                tb_ctx = "\n".join(f"- [{h.book_title} p.{h.page}]: {h.snippet[:260]}" for h in hits)
            except Exception:
                tb_ctx = ""

        hist_block = "\n".join(
            f"Bystander: {u}\nCoach: {r}" for u, r in coach_history[-4:]
        ) or "None yet."

        system_prompt = (
            "You are BAYMAX Live Emergency Coach talking calmly and directly to a stressed bystander while EMS is on the way.\n"
            "CRITICAL RULES:\n"
            "- NEVER assume the bystander is already performing a step unless they explicitly said so (if they say 'I don't know how to do CPR', NEVER say 'You are already doing CPR' — teach them every physical motion from step 1!).\n"
            "- Follow the VERIFIED PHYSICAL GUIDE below faithfully — do not omit critical details (like hand position, 5-6 cm / 2 in depth, 100-120/min rhythm, 5 initial rescue breaths for drowning, stopping CPR if normal breathing returns, or NOT removing soaked bandages).\n"
            "- Write 4-6 short, clear, numbered instructions addressed directly to the bystander ('1. Kneel beside him...', '2. Place the heel of your hand...'). Keep under 150 words. No fluff."
        )
        prompt = (
            f"ACTIVE EMERGENCY: {emergency_title}\n"
            f"INITIAL SITUATION: {initial_symptoms}\n\n"
            + (f"VERIFIED PHYSICAL GUIDE (adapt directly to answer the bystander):\n{playbook_block}\n\n" if playbook_block else "")
            + (f"EMERGENCY TEXTBOOK REFERENCE:\n{tb_ctx}\n\n" if tb_ctx else "")
            + f"PRIOR CONVERSATION:\n{hist_block}\n\n"
            + f"BYSTANDER JUST SAID:\n{user_message}"
        )

        try:
            # Use 'tool' tier (qwen2.5:7b) for far stronger conversational instruction following & empathy than 4B models
            text = self.llm.invoke_text(
                prompt,
                system_prompt=system_prompt,
                temperature=0.1,
                tier="tool",
            )
            if text and len(text.strip()) >= 20:
                return text.strip()
        except Exception as exc:
            logger.warning("EmergencyCoach LLM failed (%s); returning verified deterministic playbook.", exc)

        if playbooks:
            return f"**{playbooks[0][0]}:**\n{playbooks[0][1]}"
        return (
            "1. Keep emergency services (911 / 112 / 999 / 000) on speakerphone and follow the dispatcher's instructions.\n"
            "2. Keep the person's airway open and monitor breathing closely.\n"
            "3. If they are unresponsive and not breathing normally, place the heel of your hand center of chest and push hard and fast (5-6 cm deep, 100-120/min)."
        )

