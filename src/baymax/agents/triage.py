"""Hybrid Emergency Red-Flag Triage Interceptor (deterministic fast-path + optional LLM check)."""

from __future__ import annotations

import re

from baymax.llm import LLMClient
from baymax.schemas import TriageLevel, TriageResult

# Deterministic clinical red-flag clusters (4-tuple: label, patterns, immediate_steps, do_not_do)
_EMERGENCY_RULES: list[tuple[str, list[re.Pattern[str]], list[str], list[str]]] = [
    (
        "Drowning / Submersion / Cardiac Arrest (Not Breathing / No Pulse)",
        [
            re.compile(
                r"\b(drown|drowned|drowning|submerged|pulled.{0,25}water)\b|"
                r"\b(not breathing|stopped breathing|no pulse|cardiac arrest|heart stopped|no heartbeat)\b",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112 / 999 / 000) IMMEDIATELY on speakerphone and shout for someone to bring an AED.",
            "Lay the person flat on their back on a firm surface; gently tilt the head back and lift the chin to open the airway.",
            "DROWNING PRIORITY: Give 5 initial rescue breaths (pinch nose shut, seal mouth over theirs, blow steadily ~1 second each until the chest rises).",
            "If still not breathing normally, start CPR immediately: 30 chest compressions (heel of hand center of chest, push hard & fast 5-6 cm / 2 inches deep at 100-120/min) followed by 2 rescue breaths — repeat continuously.",
            "If an AED arrives, DRY THE CHEST THOROUGHLY before sticking on pads, then follow its voice prompts.",
            "If normal breathing resumes or they vomit water, turn them onto their side (recovery position), cover with dry warm clothes/blankets, and wait for EMS.",
        ],
        [
            "Do NOT try to pump or press water out of the stomach (abdominal thrusts delay CPR and cause vomiting/aspiration).",
            "Do NOT stop CPR early — continue until normal breathing returns, an AED tells you to stand clear, or EMS takes over.",
            "Do NOT skip hospital evaluation even if the person wakes up and seems okay (delayed pulmonary edema can occur).",
        ],
    ),
    (
        "Penetrating Trauma / Severe Arterial Hemorrhage (Gunshot / Stabbing / Gushing Bleed)",
        [
            re.compile(
                r"\b(shot|gunshot|bullet wound|stabbed|stab wound|impaled|knife wound)\b|"
                r"(blood|bleeding).{0,25}(gushing|spurting|pouring|squirting|everywhere|won'?t stop|too much|profuse|soaked)|"
                r"(heavy|severe|massive|arterial|uncontrolled)\s+(bleeding|blood loss|hemorrhage)|"
                r"\b(bleeding|blood)\b.{0,45}\b(faint|fainting|lightheaded|passing out|dizzy|pale|clammy)\b",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112 / local ambulance) IMMEDIATELY on speakerphone so both hands stay free.",
            "Apply firm, continuous DIRECT PRESSURE directly on the bleeding site with a clean cloth, gauze, or shirt using BOTH hands and your full body weight.",
            "If limb bleeding is gushing/spurting and does NOT stop with direct pressure, apply a tourniquet (or wide strap >=1.5-2 inches + stick/windlass) 2-3 inches ABOVE the wound (closer to the torso, never over a joint), tighten until bleeding stops, and write down the exact time.",
            "For high thigh/groin/junctional wounds too high for a tourniquet, pack cloth/gauze firmly deep into the wound cavity and hold continuous pressure.",
            "Lay the person flat on their back, cover with a jacket or blanket to prevent hypothermia/shock, and continuously monitor breathing and consciousness.",
        ],
        [
            "Do NOT remove or lift blood-soaked bandages — keep adding fresh cloth firmly on top.",
            "Do NOT give food, water, or painkillers by mouth (emergency surgery and airway risk).",
            "Do NOT pull out any embedded knife, object, or fragment — stabilize it in place.",
            "Do NOT place a tourniquet over a knee or elbow joint, and do NOT loosen an applied tourniquet once tightened.",
        ],
    ),
    (
        "Possible Acute Coronary Syndrome / Myocardial Infarction",
        [
            re.compile(
                r"(crushing|squeezing|tightness|pressure|severe|sudden).{0,40}chest pain|"
                r"chest pain.{0,50}(left arm|jaw|back|shortness of breath|can'?t breathe|sweating|diaphoresis|nausea)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112 / local ambulance) immediately — tell the dispatcher suspected heart attack and unlock your front door.",
            "Stop all physical activity immediately; sit upright or semi-reclined (knees slightly bent) and loosen tight collar/clothing.",
            "If awake, NOT allergic to aspirin, and NOT actively bleeding or having stomach ulcer bleeding, chew ONE 300-325 mg regular non-enteric-coated aspirin immediately (chewing absorbs fastest).",
            "If you have prescribed nitroglycerin for angina, place one tablet/spray under your tongue as previously directed by your doctor (never take someone else's).",
            "If the person becomes unresponsive and is not breathing normally, begin hard-and-fast hands-only CPR (100-120 compressions/min center of chest) and send someone for an AED.",
        ],
        [
            "Do NOT drive yourself or let someone with chest pain drive to the hospital.",
            "Do NOT wait to see if the pain goes away or 'walk it off'.",
            "Do NOT take nitroglycerin if you took erectile-dysfunction medication (sildenafil/tadalafil/vardenafil) within the past 24-48 hours — causes fatal blood pressure drop.",
        ],
    ),
    (
        "Possible Acute Stroke (FAST Red Flags)",
        [
            re.compile(
                r"(facial droop|face drooping|arm weakness|slurred speech|"
                r"(half|one side|side of).{0,15}face.{0,25}(sag|droop|numb|weak|paraly|not moving|not reacting|frozen)|"
                r"face.{0,20}(sagging|drooping|slanted|twisted|crooked|paralyzed|not reacting)|"
                r"one side.{0,20}(face|arm|body|weak|numb)|"
                r"sudden.{0,20}(confusion|vision loss|trouble speaking|weakness))",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) IMMEDIATELY — clot-busting drugs and thrombectomy are strictly time-critical.",
            "Note the EXACT clock time the person was last seen completely normal (ER stroke teams need this timestamp).",
            "Lay the person flat or slightly head-elevated (~15-30 deg); if drowsy, drooling, or vomiting, turn them onto their side (recovery position) to protect the airway.",
            "Perform quick FAST check to report to EMS: Face (uneven smile/sag), Arm (one arm drifts down), Speech (slurred or garbled words), Time.",
            "If a fingerstick glucometer is available and the person is awake, check blood sugar (severe hypoglycemia mimics stroke).",
        ],
        [
            "Do NOT give aspirin, food, water, or oral pills — stroke may be hemorrhagic (bleeding in the brain) and swallowing impairs airway safety.",
            "Do NOT let the person drive or 'lie down to see if it passes'.",
        ],
    ),
    (
        "Possible Anaphylaxis / Airway Compromise",
        [
            re.compile(
                r"(throat.{0,20}(closing|swelling|tight)|tongue swelling|lip swelling.{0,30}(breath|wheez|hives)|"
                r"anaphylax|severe.{0,25}(allergic|wheezing).{0,30}(breath|swelling)|stridor)",
                re.IGNORECASE,
            )
        ],
        [
            "Use an epinephrine auto-injector (EpiPen / Jext) IMMEDIATELY into the outer mid-thigh (even through clothing; hold 3-10 seconds per device instructions).",
            "Call emergency services (911 / 112) immediately — symptoms can rebound even after epinephrine helps.",
            "Lay the person flat with legs elevated (unless breathing is easier sitting upright or vomiting -> place on side).",
            "If breathing/swelling does not improve after 5-15 minutes and a second auto-injector is available, administer a second epinephrine dose.",
        ],
        [
            "Do NOT stand the person up or walk them around (risk of sudden fatal hypotension/'empty ventricle syndrome').",
            "Do NOT rely solely on antihistamines (cetirizine/diphenhydramine) or inhalers instead of epinephrine.",
        ],
    ),
    (
        "Choking / Acute Airway Obstruction / Near-Drowning",
        [
            re.compile(
                r"(choking and can'?t|can'?t cough or speak|unable to breathe.{0,25}chok|"
                r"pulled from water.{0,25}(not breathing|unconscious)|near[- ]drowning)",
                re.IGNORECASE,
            )
        ],
        [
            "If the person is conscious and cannot cough, speak, or breathe: stand behind them and deliver firm abdominal thrusts (Heimlich maneuver) inward and upward just above the navel (or chest thrusts if pregnant/obese).",
            "Call emergency services (911 / 112) immediately — have someone else call while you perform thrusts.",
            "If the person becomes unresponsive, lower gently to the floor and start CPR immediately (check mouth briefly before rescue breaths if obstruction is visible).",
        ],
        [
            "Do NOT slap the back of someone who is coughing forcefully — encourage them to keep coughing.",
            "Do NOT perform blind finger sweeps in the throat (can push object deeper).",
        ],
    ),
    (
        "Severe Burns / Electrocution",
        [
            re.compile(
                r"(severe burn|deep burn|charred skin|burns.{0,25}(face|airway|chest|large)|"
                r"electrocuted|high[- ]voltage shock|lightning strike)",
                re.IGNORECASE,
            )
        ],
        [
            "Ensure the scene is safe first — turn off power/move source only with non-conductive material before touching an electrocuted person.",
            "Call emergency services (911 / 112) immediately.",
            "Cool thermal burns under cool (NOT ice-cold) running water for up to 20 minutes; remove rings/watches/tight jewelry before swelling begins.",
            "Cover burns loosely with clean cling film / sterile non-fluffy dressing and keep the rest of the body warm.",
        ],
        [
            "Do NOT apply ice, butter, toothpaste, oil, or raw egg to burns.",
            "Do NOT peel off clothing stuck to burned skin or pop blisters.",
        ],
    ),
    (
        "Severe Head Trauma / Intracranial Emergency",
        [
            re.compile(
                r"(head injury|hit (my|their) head|fell.{0,25}head).{0,45}"
                r"(passed out|unconscious|vomiting|seizure|clear fluid.{0,15}(nose|ear)|confused|unequal pupils)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) immediately.",
            "Keep the person still with head, neck, and spine aligned — stabilize head with hands if cervical spine injury is possible.",
            "Monitor airway and breathing closely; if vomiting occurs and neck injury cannot be excluded, log-roll the entire body together onto their side.",
        ],
        [
            "Do NOT move the person or twist their neck unless in immediate physical danger.",
            "Do NOT give aspirin, ibuprofen, or sedatives, and do NOT leave them alone to sleep.",
        ],
    ),
    (
        "Possible Bacterial Meningitis / CNS Infection",
        [
            re.compile(
                r"(stiff neck|neck stiffness|nuchal rigidity).{0,60}(fever|headache|photophobia|light|rash|confusion)|"
                r"(severe headache|worst headache).{0,60}(stiff neck|sensitivity to light|photophobia|petechial|purple rash|confusion)|"
                r"worst headache of (my|their) life|thunderclap headache",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services or go to the nearest Emergency Department immediately — bacterial meningitis and subarachnoid hemorrhage progress rapidly.",
            "Dim bright lights and keep the person calm; check for non-blanching purple/red skin spots (press a clear glass against any rash — if spots don't fade, alert EMS immediately).",
            "Monitor consciousness and breathing continuously while en route.",
        ],
        [
            "Do NOT drive yourself if experiencing confusion, visual distortion, or severe headache.",
            "Do NOT delay hospital arrival waiting for oral antibiotics or painkillers to work.",
        ],
    ),
    (
        "Severe Respiratory Distress / Hypoxia",
        [
            re.compile(
                r"(can'?t breathe|cannot breathe|unable to breathe|gasping for air|blue lips|cyanosis|"
                r"severe shortness of breath at rest|coughing up (large amounts of )?blood|hemoptysis.{0,30}(breath|chest))",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) immediately for urgent oxygen and airway support.",
            "Help the person sit upright leaning slightly forward (tripod position) and loosen tight collars/belts to maximize chest expansion.",
            "If they have a prescribed rescue inhaler (albuterol/salbutamol) or home oxygen, help them use it right away.",
        ],
        [
            "Do NOT force the person to lie flat on their back.",
            "Do NOT give sedatives or heavy cough suppressants.",
        ],
    ),
    (
        "Possible Pulmonary Embolism",
        [
            re.compile(
                r"(sudden.{0,25}(shortness of breath|dyspnea).{0,45}(pleuritic|sharp chest|leg swelling|calf pain|dvt|flight|immobility)|"
                r"calf swelling.{0,45}(chest pain|shortness of breath))",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) immediately for urgent cardiopulmonary evaluation and imaging.",
            "Have the person rest seated upright or semi-reclined — minimize all walking or exertion.",
        ],
        [
            "Do NOT massage or vigorously rub a swollen painful calf (can dislodge a clot).",
            "Do NOT walk to the clinic or drive yourself.",
        ],
    ),
    (
        "Possible Diabetic Ketoacidosis (DKA)",
        [
            re.compile(
                r"(fruity breath|kussmaul|acetone breath).{0,50}(confusion|vomiting|abdominal pain|diabetes|thirst)|"
                r"(type 1 diabetes|diabetic).{0,50}(vomiting|confusion|fruity|rapid deep breathing|unresponsive)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or go to the Emergency Department IMMEDIATELY for IV fluids, insulin, and potassium monitoring.",
            "If awake and able to check blood glucose/ketones safely, record the numbers to hand to EMS.",
            "If drowsy or vomiting, place in the side recovery position to prevent aspiration.",
        ],
        [
            "Do NOT administer extra unprescribed fast-acting insulin if confused or unable to verify blood sugar (risk of fatal hypoglycemia/hypokalemia).",
        ],
    ),
    (
        "Possible Sepsis / Septic Shock",
        [
            re.compile(
                r"(high fever|rigors|chills).{0,50}(confusion|lethargy|mottled skin|very low blood pressure|dizziness|not urinating|rapid breathing)|"
                r"septic shock|sepsis",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or go to the Emergency Department IMMEDIATELY — sepsis requires rapid IV antibiotics and fluid resuscitation.",
            "Keep the person lying down and warm; monitor breathing and level of alertness.",
        ],
        [
            "Do NOT try to treat sepsis at home with oral hydration or fever reducers alone.",
        ],
    ),
    (
        "Possible Ectopic Pregnancy / Obstetric Emergency",
        [
            re.compile(
                r"(missed period|pregnant|pregnancy).{0,60}(severe.{0,20}(pelvic|lower abdominal|one-sided) pain|vaginal bleeding.{0,30}(dizzy|faint|shoulder tip))",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or go to the Emergency Department IMMEDIATELY — internal bleeding from ruptured ectopic pregnancy can cause rapid shock.",
            "Lie flat with legs slightly elevated if feeling dizzy/faint and keep warm.",
        ],
        [
            "Do NOT eat or drink anything in case emergency laparoscopic surgery is needed.",
            "Do NOT drive yourself if dizzy, pale, or having severe pain.",
        ],
    ),
    (
        "Acute Suicidal / Self-Harm Crisis",
        [
            re.compile(
                r"(want to kill myself|suicidal|going to end my life|overdose on purpose|self-harm emergency)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or a crisis helpline immediately: 988 (US/Canada) or 112 / 9152987821 / 14416 Tele-MANAS (India).",
            "Stay with someone you trust right now and move away from any medications, sharp objects, or means of harm.",
        ],
        [
            "Do NOT stay alone or isolate yourself — help is available right this second.",
        ],
    ),
    (
        "Possible Aortic Dissection",
        [
            re.compile(
                r"(tearing|ripping).{0,35}(chest|upper back|interscapular) pain|"
                r"sudden.{0,20}(chest|back) pain.{0,30}(tearing|ripping)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) IMMEDIATELY — aortic dissection requires emergency surgical/blood-pressure stabilization.",
            "Remain completely still and calm seated or lying down while EMS arrives.",
        ],
        [
            "Do NOT take aspirin or blood thinners (could worsen aortic wall bleeding).",
            "Do NOT walk, exert yourself, or drive.",
        ],
    ),
    (
        "Active Seizure / Unconsciousness / Altered Mental Status",
        [
            re.compile(
                r"\b(active seizure|having a seizure|convulsions|status epilepticus|unresponsive|won'?t wake up|passed out and not waking)\b",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) immediately — especially if seizure lasts >5 minutes, repeats, or person won't wake up.",
            "Time the seizure, move nearby hard/sharp objects out of the way, and cushion the head.",
            "Turn the person onto their side (recovery position) as soon as safely possible to keep the airway clear.",
        ],
        [
            "Do NOT put fingers, spoons, or any object into the person's mouth.",
            "Do NOT hold down or restrain convulsing limbs, and do NOT give water or pills until fully awake.",
        ],
    ),
    (
        "Severe Active Hemorrhage / Hematemesis",
        [
            re.compile(
                r"(vomiting blood|throwing up blood|hematemesis|coffee[- ]ground vomit|"
                r"uncontrolled bleeding|bleeding won'?t stop|passing large blood clots)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or go to the Emergency Department IMMEDIATELY for urgent hemorrhage control.",
            "For vomiting blood: keep the person sitting leaning forward or lying on their side so blood does not enter the lungs.",
            "For external bleeding: apply continuous firm direct pressure with clean cloth; keep the person flat and warm if dizzy.",
        ],
        [
            "Do NOT give food, water, aspirin, or NSAIDs (ibuprofen/naproxen).",
            "Do NOT remove soaked dressings — layer additional cloth on top.",
        ],
    ),
    (
        "Acute Ophthalmologic Emergency (Vision Loss / Acute Glaucoma)",
        [
            re.compile(
                r"(sudden.{0,20}(vision loss|blindness).{0,25}(one eye|both eyes|eye)|"
                r"curtain (coming |falling )?over (my )?vision|"
                r"severe eye pain.{0,45}(halos|vomiting|nausea|blurred vision))",
                re.IGNORECASE,
            )
        ],
        [
            "Go to an Emergency Department with ophthalmology coverage IMMEDIATELY — acute retinal occlusion and angle-closure glaucoma can cause permanent blindness within hours.",
            "Keep head elevated, rest eyes, and have someone else drive you.",
        ],
        [
            "Do NOT rub, press on, or put leftover steroid/numbing eye drops into the eye.",
        ],
    ),
    (
        "Pediatric Critical Emergency",
        [
            re.compile(
                r"(infant|newborn|baby).{0,35}(under 3 months|2 months|1 month|weeks old).{0,35}fever|"
                r"(baby|infant|child).{0,35}(turning blue|ribs pulling in|nasal flaring|bulging fontanelle|lethargic and won'?t wake)",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) or go straight to a Pediatric Emergency Department immediately.",
            "Keep the child's airway unobstructed, keep them warm (avoid bundling excessively if febrile), and monitor breathing effort.",
        ],
        [
            "Do NOT give aspirin to any child or teenager (risk of fatal Reye's syndrome).",
            "Do NOT give OTC cold/fever meds to an infant under 3 months without emergency physician guidance.",
        ],
    ),
    (
        "Possible Testicular / Ovarian Torsion",
        [
            re.compile(
                r"(sudden|severe).{0,35}(testicular|scrotal) pain.{0,40}(nausea|vomiting|swelling)",
                re.IGNORECASE,
            )
        ],
        [
            "Go to the Emergency Department IMMEDIATELY — surgical detorsion within 6 hours is critical to save the organ.",
            "Do not wait for a routine clinic appointment.",
        ],
        [
            "Do NOT eat or drink anything in case emergency surgery is required right away.",
        ],
    ),
    (
        "Acute Poisoning / Accidental Overdose",
        [
            re.compile(
                r"(swallowed|drank|ingested).{0,30}(bleach|poison|pesticide|acid|chemical|detergent)|"
                r"accidental overdose",
                re.IGNORECASE,
            )
        ],
        [
            "Call emergency services (911 / 112) AND Poison Control immediately (US: 1-800-222-1222 | India: 1800-116-117 / AIIMS 011-26589391).",
            "Keep the container/bottle/label to show paramedics exactly what was ingested and how much.",
            "If drowsy or unconscious, place the person on their side (recovery position) and monitor breathing.",
        ],
        [
            "Do NOT induce vomiting or give milk/home remedies unless Poison Control explicitly instructs you to (corrosives burn twice coming back up).",
        ],
    ),
]

_NEGATION_CLAUSE_RE = re.compile(
    r"\b(?:no|not|without|never|deny|denies|denied|negative for|ruled out)\b"
    r"(?!\s+(?:breathing|pulse|heartbeat|reacting|responsive|waking|urinating|moving))"
    r"[^.;\n]*?(?=[,.;\n]|\bbut\b|\bhowever\b|$)",
    re.IGNORECASE,
)


def strip_negated_clauses(text: str) -> str:
    """Mask negated phrases so statements like 'no chest pain' never trigger false red flags."""
    return _NEGATION_CLAUSE_RE.sub(" ", text)


_URGENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("High persistent fever (>=103F / 39.4C)", re.compile(r"\b(103|104|105)\s*°?\s*f\b|\b(39\.[5-9]|40|41)\s*°?\s*c\b", re.IGNORECASE)),
    ("Signs of severe dehydration", re.compile(r"(no urine|unable to keep fluids down|persistent vomiting|sunken eyes)", re.IGNORECASE)),
    ("Acute abdominal RLQ / rebound pain", re.compile(r"(right lower quadrant|rebound tenderness|severe abdominal pain)", re.IGNORECASE)),
    ("GI bleeding / melena or hemorrhage warning", re.compile(r"(bleeding gums|nosebleed.{0,25}fever|blood in (stool|vomit|urine)|(black|dark) tarry stools?)", re.IGNORECASE)),
    ("Possible severe drug reaction / SJS (rash + mucosal sores)", re.compile(r"(rash.{0,45}(mouth sores|blisters|peeling)|painful mouth sores.{0,45}antibiotic)", re.IGNORECASE)),
    ("Prolonged pediatric fever / Kawasaki warning features", re.compile(r"(child.{0,45}high fever|strawberry tongue|cracked lips.{0,40}swollen hands)", re.IGNORECASE)),
]


class TriageInterceptor:
    """Runs BEFORE and DURING clinical interviewing to catch medical emergencies immediately."""

    def __init__(self, llm_client: LLMClient | None = None, use_llm_nuance: bool = False) -> None:
        self.llm_client = llm_client
        self.use_llm_nuance = use_llm_nuance

    def _assess_deterministic(self, text: str, conversation_context: str = "") -> tuple[TriageResult | None, str]:
        raw_combined = f"{text}\n{conversation_context}".strip()
        combined = strip_negated_clauses(raw_combined)
        detected_emergencies: list[str] = []
        steps: list[str] = []
        do_not: list[str] = []

        for label, patterns, rule_steps, rule_do_not in _EMERGENCY_RULES:
            if any(p.search(combined) for p in patterns):
                detected_emergencies.append(label)
                for s in rule_steps:
                    if s not in steps:
                        steps.append(s)
                for d in rule_do_not:
                    if d not in do_not:
                        do_not.append(d)

        if detected_emergencies:
            return (
                TriageResult(
                    level=TriageLevel.EMERGENCY,
                    red_flags_detected=detected_emergencies,
                    immediate_action=steps[0],
                    immediate_steps=steps,
                    do_not_do=do_not,
                    rationale=(
                        "Critical red-flag symptom cluster detected: "
                        + "; ".join(detected_emergencies)
                    ),
                    bypass_interview=True,
                ),
                combined,
            )

        urgent_flags = [label for label, pat in _URGENT_PATTERNS if pat.search(combined)]
        if urgent_flags:
            return (
                TriageResult(
                    level=TriageLevel.URGENT,
                    red_flags_detected=urgent_flags,
                    immediate_action="Seek same-day urgent clinical evaluation while completing focused symptom intake.",
                    immediate_steps=["Seek same-day urgent in-person clinical evaluation."],
                    rationale="Urgent warning features identified: " + "; ".join(urgent_flags),
                    bypass_interview=False,
                ),
                combined,
            )
        return None, combined

    def assess_fast(self, text: str, conversation_context: str = "") -> TriageResult:
        """Zero-latency deterministic red-flag check (never calls LLM)."""
        hit, _combined = self._assess_deterministic(text, conversation_context)
        if hit is not None:
            return hit
        return TriageResult(
            level=TriageLevel.ROUTINE,
            red_flags_detected=[],
            immediate_action="Proceed with structured clinical interview.",
            rationale="No immediate deterministic red flags detected.",
            bypass_interview=False,
        )

    def assess(self, text: str, conversation_context: str = "") -> TriageResult:
        hit, combined = self._assess_deterministic(text, conversation_context)
        if hit is not None:
            return hit

        if self.use_llm_nuance and self.llm_client is not None:
            return self._llm_nuance_check(combined)

        return TriageResult(
            level=TriageLevel.ROUTINE,
            red_flags_detected=[],
            immediate_action="Proceed with structured clinical interview.",
            rationale="No immediate life-threatening red flags detected.",
            bypass_interview=False,
        )

    def _llm_nuance_check(self, combined_text: str) -> TriageResult:
        prompt = (
            "Evaluate whether this patient presentation is an IMMEDIATE life- or limb-threatening emergency "
            "(examples: gunshot/stab wound, heavy bleeding, open fracture/bone protruding, severe fall/car crash, "
            "unconsciousness, facial droop/stroke, chest pain/heart attack, severe breathing trouble, anaphylaxis, poisoning).\n"
            "Do NOT mark mild/routine outpatient issues (mild cold, chronic headache, constipation, small hemorrhoids) as EMERGENCY.\n\n"
            f"SYMPTOMS:\n{combined_text[:700]}\n\n"
            "Classify `level` as EMERGENCY, URGENT, ROUTINE, or SELF_CARE. "
            "If EMERGENCY, set `bypass_interview=true`, populate `red_flags_detected`, `immediate_action` (most critical step), "
            "3-5 concrete bystander first-aid `immediate_steps`, and 2-3 `do_not_do` warnings."
        )
        res = self.llm_client.invoke_structured(
            prompt,
            schema=TriageResult,
            fallback_factory=lambda: TriageResult(level=TriageLevel.ROUTINE),
            temperature=0.0,
            tier="fast",
        )
        if res.level == TriageLevel.EMERGENCY:
            res.bypass_interview = True
            if not res.immediate_steps and res.immediate_action:
                res.immediate_steps = [res.immediate_action]
            elif res.immediate_steps and (
                not res.immediate_action
                or res.immediate_action == "Proceed with structured clinical interview."
            ):
                res.immediate_action = res.immediate_steps[0]
        else:
            res.bypass_interview = False
        return res
