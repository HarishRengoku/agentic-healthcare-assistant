"""Deterministic clinical risk scores, renal function, BMI, and pediatric dosing calculators."""

from __future__ import annotations

from typing import Any

from baymax.schemas import ClinicalCalculationResult

_CALCULATOR_ALIASES: dict[str, str] = {
    "curb65": "curb65",
    "curb-65": "curb65",
    "curb_65": "curb65",
    "heart": "heart",
    "heart_score": "heart",
    "wells_dvt": "wells_dvt",
    "wells-dvt": "wells_dvt",
    "wells_pe": "wells_pe",
    "wells-pe": "wells_pe",
    "centor": "centor",
    "mcisaac": "centor",
    "qsofa": "qsofa",
    "q_sofa": "qsofa",
    "cha2ds2_vasc": "cha2ds2_vasc",
    "cha2ds2vasc": "cha2ds2_vasc",
    "chads2vasc": "cha2ds2_vasc",
    "egfr": "egfr",
    "ckd_epi": "egfr",
    "ckd-epi": "egfr",
    "bmi": "bmi",
    "pediatric_dose": "pediatric_dose",
    "pediatric_dosing": "pediatric_dose",
    "peds_dose": "pediatric_dose",
}


def list_calculators() -> list[str]:
    """Return canonical names of all supported deterministic clinical calculators."""
    return [
        "curb65",
        "heart",
        "wells_dvt",
        "wells_pe",
        "centor",
        "qsofa",
        "cha2ds2_vasc",
        "egfr",
        "bmi",
        "pediatric_dose",
    ]


def _as_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in {"1", "true", "yes", "y", "present", "positive"}


def calc_curb65(
    confusion: bool = False,
    bun_mg_dl: float | None = None,
    urea_mmol_l: float | None = None,
    respiratory_rate: int = 16,
    systolic_bp: int = 120,
    diastolic_bp: int = 80,
    age: int = 40,
) -> ClinicalCalculationResult:
    """CURB-65 Pneumonia Severity Score (0-5)."""
    points = 0
    if confusion:
        points += 1
    if (bun_mg_dl is not None and float(bun_mg_dl) > 19.0) or (
        urea_mmol_l is not None and float(urea_mmol_l) > 7.0
    ):
        points += 1
    if int(respiratory_rate) >= 30:
        points += 1
    if int(systolic_bp) < 90 or int(diastolic_bp) <= 60:
        points += 1
    if int(age) >= 65:
        points += 1

    if points <= 1:
        risk = "Low Risk (30-day mortality ~1.5%)"
        action = "Outpatient oral therapy generally appropriate if no hypoxemia or comorbidities."
    elif points == 2:
        risk = "Moderate Risk (30-day mortality ~9.2%)"
        action = "Consider short inpatient stay or closely supervised hospital-at-home care."
    else:
        risk = f"High Risk / Severe Pneumonia (score {points}/5; 30-day mortality ~22%+)"
        action = "Urgent hospitalization indicated; assess for ICU admission if score 4-5."

    return ClinicalCalculationResult(
        calculator="CURB-65",
        score=f"{points}/5",
        risk_category=risk,
        interpretation="Validated community-acquired pneumonia severity stratification.",
        recommended_action=action,
        inputs_used={
            "confusion": confusion,
            "bun_mg_dl": bun_mg_dl,
            "urea_mmol_l": urea_mmol_l,
            "respiratory_rate": respiratory_rate,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "age": age,
        },
    )


def calc_heart_score(
    history_suspicion: str = "moderate",
    ecg: str = "normal",
    age: int = 50,
    risk_factor_count: int = 0,
    troponin_level: str = "normal",
) -> ClinicalCalculationResult:
    """HEART Score (0-10) for Emergency Department chest pain risk stratification."""
    hist_map = {"slight": 0, "low": 0, "moderate": 1, "high": 2, "highly_suspicious": 2}
    ecg_map = {"normal": 0, "non_specific": 1, "nonspecific": 1, "st_depression": 2, "ischemic": 2}
    trop_map = {"normal": 0, "1_to_3x": 1, "moderate": 1, "gt_3x": 2, "high": 2, "elevated": 2}

    h_pts = hist_map.get(str(history_suspicion).strip().lower(), 1)
    e_pts = ecg_map.get(str(ecg).strip().lower(), 0)
    a_val = int(age)
    a_pts = 0 if a_val < 45 else (1 if a_val < 65 else 2)
    rf = int(risk_factor_count)
    r_pts = 0 if rf <= 0 else (1 if rf <= 2 else 2)
    t_pts = trop_map.get(str(troponin_level).strip().lower(), 0)

    total = h_pts + e_pts + a_pts + r_pts + t_pts
    if total <= 3:
        risk = "Low Risk (MACE ~0.9-1.7%)"
        action = "Candidate for early discharge after serial troponin protocol and outpatient follow-up."
    elif total <= 6:
        risk = "Moderate Risk (MACE ~12-16.6%)"
        action = "Admit / observe in chest pain unit for serial troponins and non-invasive stress/CTA testing."
    else:
        risk = "High Risk (MACE ~50-65%)"
        action = "Urgent cardiology consultation and early invasive ACS management."

    return ClinicalCalculationResult(
        calculator="HEART Score",
        score=f"{total}/10",
        risk_category=risk,
        interpretation="Estimates 6-week Major Adverse Cardiac Event (MACE) risk in acute chest pain.",
        recommended_action=action,
        inputs_used={
            "history_suspicion": history_suspicion,
            "ecg": ecg,
            "age": a_val,
            "risk_factor_count": rf,
            "troponin_level": troponin_level,
        },
    )


def calc_wells_dvt(
    active_cancer: bool = False,
    paralysis_or_cast: bool = False,
    bedridden_or_surgery: bool = False,
    localized_tenderness: bool = False,
    entire_leg_swollen: bool = False,
    calf_swelling_gt_3cm: bool = False,
    pitting_edema: bool = False,
    collateral_superficial_veins: bool = False,
    previous_dvt: bool = False,
    alternative_dx_as_likely: bool = False,
) -> ClinicalCalculationResult:
    """Wells Criteria for Deep Vein Thrombosis (DVT)."""
    score = (
        int(_as_bool(active_cancer))
        + int(_as_bool(paralysis_or_cast))
        + int(_as_bool(bedridden_or_surgery))
        + int(_as_bool(localized_tenderness))
        + int(_as_bool(entire_leg_swollen))
        + int(_as_bool(calf_swelling_gt_3cm))
        + int(_as_bool(pitting_edema))
        + int(_as_bool(collateral_superficial_veins))
        + int(_as_bool(previous_dvt))
        - (2 if _as_bool(alternative_dx_as_likely) else 0)
    )
    if score >= 3:
        risk = "High Probability (~53% DVT prevalence)"
        action = "Venous compression ultrasound indicated promptly; do not rely solely on D-dimer to rule out."
    elif score >= 1:
        risk = "Moderate Probability (~17% DVT prevalence)"
        action = "Obtain high-sensitivity D-dimer or compression ultrasonography based on clinical context."
    else:
        risk = "Low Probability (~5% DVT prevalence)"
        action = "If negative high-sensitivity D-dimer, DVT is safely excluded."

    return ClinicalCalculationResult(
        calculator="Wells Score for DVT",
        score=f"{score}",
        risk_category=risk,
        interpretation="Pretest probability score for lower-extremity deep vein thrombosis.",
        recommended_action=action,
        inputs_used={"score_components_true": score},
    )


def calc_wells_pe(
    dvt_signs: bool = False,
    pe_most_likely: bool = False,
    heart_rate_gt_100: bool = False,
    immobilization_or_surgery: bool = False,
    previous_dvt_pe: bool = False,
    hemoptysis: bool = False,
    malignancy: bool = False,
) -> ClinicalCalculationResult:
    """Wells Criteria for Pulmonary Embolism (PE)."""
    score = 0.0
    if _as_bool(dvt_signs):
        score += 3.0
    if _as_bool(pe_most_likely):
        score += 3.0
    if _as_bool(heart_rate_gt_100):
        score += 1.5
    if _as_bool(immobilization_or_surgery):
        score += 1.5
    if _as_bool(previous_dvt_pe):
        score += 1.5
    if _as_bool(hemoptysis):
        score += 1.0
    if _as_bool(malignancy):
        score += 1.0

    if score > 4.0:
        risk = "PE Likely (Wells > 4)"
        action = "Proceed directly to CT pulmonary angiography (CTPA) or V/Q scan if CT contraindicated."
    else:
        risk = "PE Unlikely (Wells <= 4)"
        action = "Check PERC rule (if low clinical suspicion) or quantitative D-dimer; negative D-dimer rules out PE."

    return ClinicalCalculationResult(
        calculator="Wells Score for PE",
        score=f"{score:.1f}",
        risk_category=risk,
        interpretation="Two-tier pretest probability stratification for pulmonary embolism.",
        recommended_action=action,
        inputs_used={"score": score},
    )


def calc_centor(
    fever_gt_38: bool = False,
    tonsillar_exudates: bool = False,
    tender_anterior_cervical_nodes: bool = False,
    absence_of_cough: bool = False,
    age: int = 25,
) -> ClinicalCalculationResult:
    """Centor / McIsaac Score (-1 to 5) for Group A Strep (GAS) pharyngitis."""
    score = (
        int(_as_bool(fever_gt_38))
        + int(_as_bool(tonsillar_exudates))
        + int(_as_bool(tender_anterior_cervical_nodes))
        + int(_as_bool(absence_of_cough))
    )
    a_val = int(age)
    if 3 <= a_val <= 14:
        score += 1
    elif a_val >= 45:
        score -= 1

    if score <= 1:
        risk = "Low Risk (GAS probability 1-10%)"
        action = "Antibiotics NOT recommended; viral etiology likely. Supportive care & analgesia only."
    elif score <= 3:
        risk = "Intermediate Risk (GAS probability 15-35%)"
        action = "Obtain Rapid Antigen Detection Test (RADT) or throat culture before considering antibiotics."
    else:
        risk = "High Risk (GAS probability ~51-53%)"
        action = "Perform RADT / culture; clinician may consider empiric GAS antibiotic coverage if positive/high suspicion."

    return ClinicalCalculationResult(
        calculator="Centor / McIsaac Score",
        score=f"{score}/5",
        risk_category=risk,
        interpretation="Estimates Group A Streptococcal pharyngitis probability to prevent unnecessary antibiotics.",
        recommended_action=action,
        inputs_used={
            "fever_gt_38": fever_gt_38,
            "tonsillar_exudates": tonsillar_exudates,
            "tender_anterior_cervical_nodes": tender_anterior_cervical_nodes,
            "absence_of_cough": absence_of_cough,
            "age": a_val,
        },
    )


def calc_qsofa(
    respiratory_rate: int = 16,
    altered_mentation: bool = False,
    systolic_bp: int = 120,
) -> ClinicalCalculationResult:
    """Quick Sequential Organ Failure Assessment (qSOFA, 0-3) for sepsis mortality risk."""
    score = 0
    if int(respiratory_rate) >= 22:
        score += 1
    if _as_bool(altered_mentation):
        score += 1
    if int(systolic_bp) <= 100:
        score += 1

    if score >= 2:
        risk = "High Sepsis Mortality Risk (qSOFA >= 2)"
        action = "EMERGENCY: Immediate hospital evaluation for sepsis workup (lactate, cultures, IV fluids, antibiotics)."
    else:
        risk = f"Not High Risk by qSOFA alone (score {score}/3)"
        action = "Note: qSOFA has moderate sensitivity; evaluate full clinical picture & SIRS/NEWS2 if infection suspected."

    return ClinicalCalculationResult(
        calculator="qSOFA (Sepsis Screen)",
        score=f"{score}/3",
        risk_category=risk,
        interpretation="Bedside screening score identifying suspected infection patients at high risk of poor outcome.",
        recommended_action=action,
        inputs_used={
            "respiratory_rate": respiratory_rate,
            "altered_mentation": altered_mentation,
            "systolic_bp": systolic_bp,
        },
    )


def calc_cha2ds2_vasc(
    chf: bool = False,
    hypertension: bool = False,
    age: int = 50,
    diabetes: bool = False,
    stroke_or_tia: bool = False,
    vascular_disease: bool = False,
    female: bool = False,
) -> ClinicalCalculationResult:
    """CHA2DS2-VASc Score (0-9) for Atrial Fibrillation stroke risk."""
    a_val = int(age)
    age_pts = 2 if a_val >= 75 else (1 if a_val >= 65 else 0)
    score = (
        int(_as_bool(chf))
        + int(_as_bool(hypertension))
        + age_pts
        + int(_as_bool(diabetes))
        + (2 if _as_bool(stroke_or_tia) else 0)
        + int(_as_bool(vascular_disease))
        + int(_as_bool(female))
    )
    non_sex_score = score - int(_as_bool(female))
    if non_sex_score == 0:
        risk = "Low Annual Stroke Risk (<1%)"
        action = "Anticoagulation generally not required (discuss individual risk with cardiologist)."
    elif non_sex_score == 1:
        risk = "Low-Moderate Risk (~1.3%/yr)"
        action = "Consider oral anticoagulation after weighing bleeding risk (HAS-BLED) with clinician."
    else:
        risk = f"Elevated Stroke Risk (Score {score}/9)"
        action = "Oral anticoagulation (DOAC or warfarin) strongly recommended per ACC/AHA/ESC guidelines unless contraindicated."

    return ClinicalCalculationResult(
        calculator="CHA2DS2-VASc",
        score=f"{score}/9",
        risk_category=risk,
        interpretation="Annual ischemic stroke risk stratification in non-valvular atrial fibrillation.",
        recommended_action=action,
        inputs_used={"age": a_val, "non_sex_score": non_sex_score},
    )


def calc_egfr_ckd_epi(
    creatinine_mg_dl: float,
    age: int,
    sex: str = "male",
) -> ClinicalCalculationResult:
    """2021 Race-Free CKD-EPI Creatinine eGFR Equation (mL/min/1.73 m^2)."""
    scr = float(creatinine_mg_dl)
    a_val = int(age)
    if scr <= 0 or a_val <= 0:
        raise ValueError("creatinine_mg_dl and age must be positive numbers.")

    is_female = str(sex).strip().lower().startswith("f")
    kappa = 0.7 if is_female else 0.9
    alpha = -0.241 if is_female else -0.302
    sex_factor = 1.012 if is_female else 1.0

    ratio = scr / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** a_val) * sex_factor
    egfr_rounded = round(egfr, 1)

    if egfr_rounded >= 90:
        stage = "Stage G1 (Normal/High kidney function if no albuminuria)"
        action = "Standard adult renal medication dosing generally applies."
    elif egfr_rounded >= 60:
        stage = "Stage G2 (Mildly decreased)"
        action = "Monitor annually; standard dosing for most drugs unless nephrotoxic."
    elif egfr_rounded >= 45:
        stage = "Stage G3a (Mildly to moderately decreased)"
        action = "Renal dose adjustment may be required (e.g., metformin, DOACs, NSAIDs caution)."
    elif egfr_rounded >= 30:
        stage = "Stage G3b (Moderately to severely decreased)"
        action = "Avoid NSAIDs; mandatory renal dosing adjustment with physician/pharmacist."
    elif egfr_rounded >= 15:
        stage = "Stage G4 (Severely decreased)"
        action = "Nephrology referral recommended; strict contraindication to NSAIDs, metformin, full-dose renally cleared drugs."
    else:
        stage = "Stage G5 (Kidney failure)"
        action = "Urgent nephrology management; dialysis/transplant evaluation and strict renal-adjusted prescribing."

    return ClinicalCalculationResult(
        calculator="CKD-EPI 2021 eGFR",
        score=f"{egfr_rounded} mL/min/1.73m²",
        risk_category=stage,
        interpretation="2021 race-free CKD-EPI creatinine glomerular filtration estimate.",
        recommended_action=action,
        inputs_used={"creatinine_mg_dl": scr, "age": a_val, "sex": "female" if is_female else "male"},
    )


def calc_bmi(weight_kg: float, height_cm: float) -> ClinicalCalculationResult:
    """Body Mass Index with both WHO Global and South Asian metabolic cutoffs."""
    w = float(weight_kg)
    h_m = float(height_cm) / 100.0
    if w <= 0 or h_m <= 0:
        raise ValueError("weight_kg and height_cm must be positive.")
    bmi = round(w / (h_m * h_m), 1)

    if bmi < 18.5:
        who_cat = "Underweight"
        sa_cat = "Underweight"
    elif bmi < 23.0:
        who_cat = "Normal weight"
        sa_cat = "Normal weight (South Asian cutoff <23.0)"
    elif bmi < 25.0:
        who_cat = "Normal weight (WHO global)"
        sa_cat = "Overweight by South Asian/WHO Asia-Pacific cutoff (23.0-24.9)"
    elif bmi < 30.0:
        who_cat = "Overweight (WHO global)"
        sa_cat = "Obese by South Asian/WHO Asia-Pacific cutoff (>=25.0)"
    else:
        who_cat = "Obesity"
        sa_cat = "Obese"

    return ClinicalCalculationResult(
        calculator="BMI (WHO & South Asian Cutoffs)",
        score=f"{bmi} kg/m²",
        risk_category=f"{who_cat} | {sa_cat}",
        interpretation="Includes Asia-Pacific / South Asian thresholds where cardiometabolic risk rises at BMI >= 23.0.",
        recommended_action="Discuss nutrition, physical activity, and metabolic screening if overweight/obese.",
        inputs_used={"weight_kg": w, "height_cm": float(height_cm)},
    )


def calc_pediatric_dose(weight_kg: float, drug: str) -> ClinicalCalculationResult:
    """Deterministic pediatric weight-based reference dosing with adult maximum caps."""
    w = float(weight_kg)
    if w <= 0:
        raise ValueError("weight_kg must be positive.")
    norm = str(drug).strip().lower()

    if any(k in norm for k in ("acetaminophen", "paracetamol", "crocin", "calpol", "tylenol")):
        low_dose = min(round(10.0 * w), 1000)
        high_dose = min(round(15.0 * w), 1000)
        max_daily = min(round(75.0 * w), 4000)
        return ClinicalCalculationResult(
            calculator="Pediatric Dosing (Acetaminophen / Paracetamol)",
            score=f"{low_dose}-{high_dose} mg per dose",
            risk_category="OTC Reference (Verify suspension concentration mg/mL)",
            interpretation=f"10-15 mg/kg/dose every 4-6 hours PRN fever/pain for {w} kg patient.",
            recommended_action=f"Do NOT exceed {max_daily} mg/day (max 5 doses/24h or 4000 mg/day adult cap). Confirm concentration with pharmacist.",
            inputs_used={"weight_kg": w, "drug": drug},
        )
    if any(k in norm for k in ("ibuprofen", "brufen", "advil", "motrin")):
        low_dose = min(round(5.0 * w), 400)
        high_dose = min(round(10.0 * w), 400)
        max_daily = min(round(40.0 * w), 1200)
        return ClinicalCalculationResult(
            calculator="Pediatric Dosing (Ibuprofen)",
            score=f"{low_dose}-{high_dose} mg per dose",
            risk_category="OTC Reference (>=6 months old only; avoid if dehydrated/dengue)",
            interpretation=f"5-10 mg/kg/dose every 6-8 hours with food for {w} kg patient.",
            recommended_action=f"Max {max_daily} mg/day (OTC cap). Strictly avoid in infants <6 months, GI bleed, renal impairment, or suspected dengue.",
            inputs_used={"weight_kg": w, "drug": drug},
        )
    if any(k in norm for k in ("amoxicillin", "mox", "novamox")):
        std_dose = min(round((45.0 * w) / 2.0), 500)
        high_dose = min(round((90.0 * w) / 2.0), 1000)
        return ClinicalCalculationResult(
            calculator="Pediatric Dosing Reference (Amoxicillin)",
            score=f"Standard: {std_dose} mg BID | High-dose (AOM): {high_dose} mg BID",
            risk_category="Clinician-Prescribed Antibiotic Reference Only",
            interpretation=f"Standard 45 mg/kg/day or high-dose 80-90 mg/kg/day divided every 12h for {w} kg patient (capped at adult max).",
            recommended_action="Prescription antibiotic — verify penicillin allergy status and indication with pediatrician before dispensing.",
            inputs_used={"weight_kg": w, "drug": drug},
        )
    raise ValueError(
        f"Unsupported pediatric dosing drug {drug!r}. Supported: acetaminophen/paracetamol, ibuprofen, amoxicillin."
    )


def _clean_val(val: Any) -> Any:
    """Treat placeholder strings like 'unknown' or 'N/A' from LLMs as missing (None)."""
    if val is None:
        return None
    if isinstance(val, str) and val.strip().lower() in {"", "unknown", "unk", "n/a", "na", "none", "null", "?"}:
        return None
    return val


def _safe_int(val: Any, default: int) -> int:
    cleaned = _clean_val(val)
    if cleaned is None:
        return default
    try:
        return int(float(cleaned))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected numeric integer value, got {val!r}.") from exc


def _safe_float(val: Any) -> float | None:
    cleaned = _clean_val(val)
    if cleaned is None:
        return None
    try:
        return float(cleaned)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Expected numeric value, got {val!r}.") from exc


def _parse_bp_fields(p: dict[str, Any]) -> tuple[int, int]:
    """Extract systolic and diastolic BP cleanly from exact keys, '120/80' strings, or flags."""
    sbp = _clean_val(p.get("systolic_bp")) or _clean_val(p.get("sbp")) or _clean_val(p.get("systolic"))
    dbp = _clean_val(p.get("diastolic_bp")) or _clean_val(p.get("dbp")) or _clean_val(p.get("diastolic"))
    raw_bp = _clean_val(p.get("bp")) or _clean_val(p.get("blood_pressure"))
    if isinstance(raw_bp, str) and "/" in raw_bp:
        parts = raw_bp.split("/", 1)
        try:
            sbp = sbp or int(float(parts[0].strip()))
            dbp = dbp or int(float(parts[1].strip()))
        except ValueError:
            pass
    elif isinstance(raw_bp, (bool, int)) and raw_bp in (True, 1):
        # Some LLMs pass `"BP": 1` to indicate low blood pressure criterion in CURB-65
        sbp = sbp or 85
        dbp = dbp or 55
    if _as_bool(_clean_val(p.get("hypotension")) or _clean_val(p.get("low_bp")), False):
        sbp = sbp or 85
        dbp = dbp or 55
    return _safe_int(sbp, 120), _safe_int(dbp, 80)


def run_clinical_calculator(calculator: str, params: dict[str, Any]) -> ClinicalCalculationResult:
    """Dispatch a deterministic clinical calculator by canonical name or alias."""
    key = _CALCULATOR_ALIASES.get(str(calculator).strip().lower())
    if not key:
        raise ValueError(
            f"Unknown calculator {calculator!r}. Available calculators: {', '.join(list_calculators())}"
        )

    raw_params = {str(k).strip().lower(): _clean_val(v) for k, v in (params or {}).items()}
    p = {k: v for k, v in raw_params.items() if v is not None}
    if not p:
        raise ValueError(
            f"No known clinical parameters provided for {key} — do not invoke calculators when vital signs/labs are unknown."
        )

    if key == "curb65":
        sbp, dbp = _parse_bp_fields(p)
        rr = p.get("respiratory_rate") or p.get("rr") or p.get("resp_rate")
        return calc_curb65(
            confusion=_as_bool(p.get("confusion") or p.get("altered_mentation"), False),
            bun_mg_dl=_safe_float(p.get("bun_mg_dl") if "bun_mg_dl" in p else p.get("bun")),
            urea_mmol_l=_safe_float(p.get("urea_mmol_l") if "urea_mmol_l" in p else p.get("urea")),
            respiratory_rate=_safe_int(rr, 16),
            systolic_bp=sbp,
            diastolic_bp=dbp,
            age=_safe_int(p.get("age"), 40),
        )
    if key == "heart":
        return calc_heart_score(
            history_suspicion=str(p.get("history_suspicion", "moderate")),
            ecg=str(p.get("ecg", "normal")),
            age=_safe_int(p.get("age"), 50),
            risk_factor_count=_safe_int(p.get("risk_factor_count"), 0),
            troponin_level=str(p.get("troponin_level", "normal")),
        )
    if key == "wells_dvt":
        return calc_wells_dvt(
            active_cancer=_as_bool(p.get("active_cancer"), False),
            paralysis_or_cast=_as_bool(p.get("paralysis_or_cast"), False),
            bedridden_or_surgery=_as_bool(p.get("bedridden_or_surgery"), False),
            localized_tenderness=_as_bool(p.get("localized_tenderness"), False),
            entire_leg_swollen=_as_bool(p.get("entire_leg_swollen"), False),
            calf_swelling_gt_3cm=_as_bool(p.get("calf_swelling_gt_3cm"), False),
            pitting_edema=_as_bool(p.get("pitting_edema"), False),
            collateral_superficial_veins=_as_bool(p.get("collateral_superficial_veins"), False),
            previous_dvt=_as_bool(p.get("previous_dvt"), False),
            alternative_dx_as_likely=_as_bool(p.get("alternative_dx_as_likely"), False),
        )
    if key == "wells_pe":
        return calc_wells_pe(
            dvt_signs=_as_bool(p.get("dvt_signs"), False),
            pe_most_likely=_as_bool(p.get("pe_most_likely"), False),
            heart_rate_gt_100=_as_bool(p.get("heart_rate_gt_100"), False),
            immobilization_or_surgery=_as_bool(p.get("immobilization_or_surgery"), False),
            previous_dvt_pe=_as_bool(p.get("previous_dvt_pe"), False),
            hemoptysis=_as_bool(p.get("hemoptysis"), False),
            malignancy=_as_bool(p.get("malignancy"), False),
        )
    if key == "centor":
        return calc_centor(
            fever_gt_38=_as_bool(p.get("fever_gt_38") or p.get("fever"), False),
            tonsillar_exudates=_as_bool(p.get("tonsillar_exudates") or p.get("exudates"), False),
            tender_anterior_cervical_nodes=_as_bool(p.get("tender_anterior_cervical_nodes") or p.get("lymphadenopathy"), False),
            absence_of_cough=_as_bool(p.get("absence_of_cough") or p.get("no_cough"), False),
            age=_safe_int(p.get("age"), 25),
        )
    if key == "qsofa":
        sbp, _ = _parse_bp_fields(p)
        rr = p.get("respiratory_rate") or p.get("rr") or p.get("resp_rate")
        return calc_qsofa(
            respiratory_rate=_safe_int(rr, 16),
            altered_mentation=_as_bool(p.get("altered_mentation") or p.get("confusion"), False),
            systolic_bp=sbp,
        )
    if key == "cha2ds2_vasc":
        return calc_cha2ds2_vasc(
            chf=_as_bool(p.get("chf"), False),
            hypertension=_as_bool(p.get("hypertension"), False),
            age=_safe_int(p.get("age"), 50),
            diabetes=_as_bool(p.get("diabetes"), False),
            stroke_or_tia=_as_bool(p.get("stroke_or_tia"), False),
            vascular_disease=_as_bool(p.get("vascular_disease"), False),
            female=_as_bool(p.get("female"), False),
        )
    if key == "egfr":
        scr = _safe_float(p.get("creatinine_mg_dl") if "creatinine_mg_dl" in p else (p.get("creatinine") or p.get("scr")))
        if scr is None or "age" not in p:
            raise ValueError("egfr requires 'creatinine_mg_dl' and 'age' (plus optional 'sex').")
        return calc_egfr_ckd_epi(
            creatinine_mg_dl=scr,
            age=_safe_int(p["age"], 40),
            sex=str(p.get("sex", "male")),
        )
    if key == "bmi":
        wt = _safe_float(p.get("weight_kg") if "weight_kg" in p else (p.get("weight") or p.get("wt")))
        ht = _safe_float(p.get("height_cm") if "height_cm" in p else (p.get("height") or p.get("ht")))
        if wt is None or ht is None:
            raise ValueError("bmi requires 'weight_kg' and 'height_cm'.")
        return calc_bmi(weight_kg=wt, height_cm=ht)
    if key == "pediatric_dose":
        wt = _safe_float(p.get("weight_kg") if "weight_kg" in p else (p.get("weight") or p.get("wt")))
        if wt is None or "drug" not in p:
            raise ValueError("pediatric_dose requires 'weight_kg' and 'drug'.")
        return calc_pediatric_dose(weight_kg=wt, drug=str(p["drug"]))
    raise ValueError(f"Unhandled calculator: {key}")
