"""Unit tests for BAYMAX deterministic clinical risk scores & dosing calculators."""

import pytest

from baymax.tools.calculators import (
    calc_bmi,
    calc_centor,
    calc_cha2ds2_vasc,
    calc_curb65,
    calc_egfr_ckd_epi,
    calc_heart_score,
    calc_pediatric_dose,
    calc_qsofa,
    calc_wells_dvt,
    calc_wells_pe,
    list_calculators,
    run_clinical_calculator,
)


def test_list_calculators_contains_all_ten():
    calcs = list_calculators()
    assert len(calcs) == 10
    assert {"curb65", "heart", "wells_dvt", "wells_pe", "centor", "qsofa", "cha2ds2_vasc", "egfr", "bmi", "pediatric_dose"} == set(calcs)


def test_curb65_stratification():
    low = calc_curb65(confusion=False, bun_mg_dl=12, respiratory_rate=18, systolic_bp=120, diastolic_bp=80, age=35)
    assert low.score == "0/5"
    assert "Low Risk" in low.risk_category

    severe = calc_curb65(confusion=True, bun_mg_dl=28, respiratory_rate=32, systolic_bp=85, diastolic_bp=55, age=72)
    assert severe.score == "5/5"
    assert "High Risk" in severe.risk_category


def test_heart_wells_centor_qsofa_cha2ds2():
    heart = calc_heart_score(history_suspicion="high", ecg="st_depression", age=68, risk_factor_count=3, troponin_level="elevated")
    assert heart.score == "10/10"
    assert "High Risk" in heart.risk_category

    dvt = calc_wells_dvt(active_cancer=True, entire_leg_swollen=True, calf_swelling_gt_3cm=True)
    assert dvt.score == "3"
    assert "High Probability" in dvt.risk_category

    pe = calc_wells_pe(dvt_signs=True, heart_rate_gt_100=True, hemoptysis=True)
    assert pe.score == "5.5"
    assert "PE Likely" in pe.risk_category

    centor_child = calc_centor(fever_gt_38=True, tonsillar_exudates=True, tender_anterior_cervical_nodes=True, absence_of_cough=True, age=9)
    assert centor_child.score == "5/5"

    centor_older = calc_centor(fever_gt_38=False, tonsillar_exudates=False, tender_anterior_cervical_nodes=False, absence_of_cough=False, age=60)
    assert centor_older.score == "-1/5"

    qsofa = calc_qsofa(respiratory_rate=24, altered_mentation=True, systolic_bp=95)
    assert qsofa.score == "3/3"
    assert "EMERGENCY" in qsofa.recommended_action

    chad = calc_cha2ds2_vasc(hypertension=True, age=76, diabetes=True, stroke_or_tia=True, female=True)
    assert chad.score == "7/9"


def test_ckd_epi_2021_egfr_and_bmi_south_asian_thresholds():
    egfr = calc_egfr_ckd_epi(creatinine_mg_dl=1.8, age=65, sex="male")
    assert "mL/min/1.73m²" in egfr.score
    val = float(egfr.score.split()[0])
    assert 35.0 <= val <= 45.0
    assert "G3b" in egfr.risk_category

    bmi = calc_bmi(weight_kg=68.0, height_cm=168.0)
    assert bmi.score == "24.1 kg/m²"
    assert "Overweight by South Asian" in bmi.risk_category


def test_pediatric_dose_respects_adult_ceilings():
    small = calc_pediatric_dose(weight_kg=12.0, drug="Paracetamol")
    assert small.score == "120-180 mg per dose"

    large_teen = calc_pediatric_dose(weight_kg=90.0, drug="Ibuprofen")
    assert large_teen.score == "400-400 mg per dose"


def test_run_clinical_calculator_aliases_and_errors():
    res = run_clinical_calculator("curb-65", {"age": 70, "respiratory_rate": 32})
    assert res.calculator == "CURB-65"
    assert res.score == "2/5"

    # LLM shorthand param aliases (BP string, hypotension flag, rr, scr)
    shorthand = run_clinical_calculator("curb65", {"age": 70, "confusion": 1, "rr": 32, "bp": "88/58"})
    assert shorthand.score == "4/5"
    flag_bp = run_clinical_calculator("curb65", {"age": 70, "confusion": 1, "rr": 32, "BP": 1})
    assert flag_bp.score == "4/5"
    egfr_short = run_clinical_calculator("egfr", {"scr": 1.8, "age": 65, "sex": "male"})
    assert "G3b" in egfr_short.risk_category

    with pytest.raises(ValueError, match="Unknown calculator"):
        run_clinical_calculator("made_up_calc", {})

    with pytest.raises(ValueError, match="creatinine_mg_dl"):
        run_clinical_calculator("egfr", {"age": 40})

