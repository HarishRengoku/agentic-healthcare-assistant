"""Tests for the FastMCP clinical tool server."""

import json

from baymax.mcp_server.server import (
    check_drug_safety,
    mcp,
    search_medical_textbooks,
)


def test_mcp_server_registers_all_clinical_tools():
    tool_names = set(mcp._tool_manager._tools.keys())
    expected = {
        "search_medical_textbooks",
        "search_pubmed",
        "check_drug_safety",
        "lookup_icd10",
        "search_regional_epidemiology",
        "get_patient_context",
        "check_due_heartbeats",
        "run_emergency_triage",
        "analyze_lab_report",
        "search_clinical_research",
        "calculate_clinical_score",
    }
    assert expected.issubset(tool_names)


def test_mcp_textbook_tool_returns_valid_json_citations():
    raw = search_medical_textbooks("pneumonia consolidation sputum", k=3)
    parsed = json.loads(raw)
    assert isinstance(parsed, list)
    assert len(parsed) == 3
    assert "book_title" in parsed[0]


def test_mcp_drug_safety_screens_allergy_offline():
    raw = check_drug_safety(["amoxicillin"], allergies=["penicillin"])
    parsed = json.loads(raw)
    assert len(parsed) >= 1
    assert parsed[0]["severity"] == "HIGH"

