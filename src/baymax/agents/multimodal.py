"""Multimodal Lab Report (PDF) and Prescription/Lab Image Analyzer with OpenFDA Safety Check."""

from __future__ import annotations

import base64
import logging
import re
from pathlib import Path

import httpx
from pypdf import PdfReader

from baymax.config import Settings, get_settings
from baymax.llm import LLMClient, _compact_schema_hint, _extract_json_object
from baymax.schemas import LabAnalysisResult, LabValue
from baymax.tools.openfda import OpenFDAClient

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


class LabAndPrescriptionAnalyzer:
    """Extracts structured lab values / medications from PDFs or images and screens via OpenFDA."""

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        openfda: OpenFDAClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client or LLMClient(self.settings)
        self.openfda = openfda or OpenFDAClient(self.settings)

    def analyze_file(
        self,
        file_path: Path,
        patient_allergies: list[str] | None = None,
        existing_medications: list[str] | None = None,
    ) -> LabAnalysisResult:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return self._analyze_pdf(path, patient_allergies, existing_medications)
        if suffix in _IMAGE_EXTENSIONS:
            return self._analyze_image(path, patient_allergies, existing_medications)
        if suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            return self._analyze_extracted_text(str(path), text, patient_allergies, existing_medications)

        raise ValueError(f"Unsupported lab/prescription file type: {suffix}")

    def _analyze_pdf(
        self,
        path: Path,
        patient_allergies: list[str] | None,
        existing_medications: list[str] | None,
    ) -> LabAnalysisResult:
        reader = PdfReader(str(path))
        pages_text = [page.extract_text() or "" for page in reader.pages[:8]]
        combined_text = "\n".join(pages_text).strip()
        if not combined_text:
            return LabAnalysisResult(
                source_file=str(path),
                clinical_summary="No extractable text found in PDF (it may be a scanned image PDF).",
            )
        return self._analyze_extracted_text(str(path), combined_text, patient_allergies, existing_medications)

    def _analyze_extracted_text(
        self,
        source_label: str,
        raw_text: str,
        patient_allergies: list[str] | None,
        existing_medications: list[str] | None,
    ) -> LabAnalysisResult:
        prompt = (
            "Analyze this medical lab report or prescription text.\n"
            "Extract all lab test results (test_name, value, unit, reference_range, status in NORMAL/HIGH/LOW/CRITICAL/UNKNOWN), "
            "highlight abnormal_flags, list any medications_detected, and write a concise clinical_summary.\n\n"
            f"DOCUMENT TEXT:\n{raw_text[:4500]}"
        )
        result = self.llm_client.invoke_structured(
            prompt,
            schema=LabAnalysisResult,
            fallback_factory=lambda: LabAnalysisResult(
                source_file=source_label,
                clinical_summary="Extracted text available; LLM structuring unavailable.",
                raw_text_preview=raw_text[:600],
            ),
            temperature=0.0,
        )
        result.source_file = source_label
        result.raw_text_preview = raw_text[:600]
        return self._attach_drug_safety(result, patient_allergies, existing_medications)

    def _analyze_image(
        self,
        path: Path,
        patient_allergies: list[str] | None,
        existing_medications: list[str] | None,
    ) -> LabAnalysisResult:
        vision_model = self.llm_client.vision_model_name
        if not vision_model:
            return LabAnalysisResult(
                source_file=str(path),
                clinical_summary=(
                    "No local Ollama vision model detected. Pull one suited for 6GB VRAM "
                    "(e.g. `ollama pull qwen2.5vl:7b` or `ollama pull llama3.2-vision`) to analyze lab/prescription images."
                ),
            )

        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        compact_hint = _compact_schema_hint(LabAnalysisResult)
        payload = {
            "model": vision_model,
            "stream": False,
            "format": "json",
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Read this medical lab report or prescription image carefully. "
                        "Return ONLY valid JSON with keys:\n"
                        f"{compact_hint}"
                    ),
                    "images": [encoded],
                }
            ],
        }
        try:
            resp = httpx.post(
                f"{self.settings.ollama_base_url.rstrip('/')}/api/chat",
                json=payload,
                timeout=45.0,
            )
            resp.raise_for_status()
            raw_content = resp.json().get("message", {}).get("content", "")
            parsed = _extract_json_object(raw_content)
            result = LabAnalysisResult.model_validate(parsed)
        except Exception as exc:
            logger.warning("Vision lab analysis failed: %s", exc)
            result = LabAnalysisResult(
                source_file=str(path),
                clinical_summary=f"Vision analysis failed ({exc}). Ensure Ollama is running with {vision_model}.",
            )

        result.source_file = str(path)
        return self._attach_drug_safety(result, patient_allergies, existing_medications)

    def _attach_drug_safety(
        self,
        result: LabAnalysisResult,
        patient_allergies: list[str] | None,
        existing_medications: list[str] | None,
    ) -> LabAnalysisResult:
        result.critical_alerts = screen_critical_lab_values(result.extracted_values)
        all_meds = list(dict.fromkeys([*result.medications_detected, *(existing_medications or [])]))
        if all_meds:
            result.drug_alerts = self.openfda.check_drug_safety(all_meds, allergies=patient_allergies)
        return result


def _parse_numeric_value(raw: str) -> float | None:
    m = re.search(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?", raw)
    if not m:
        return None
    try:
        return float(m.group(0).replace(",", ""))
    except ValueError:
        return None


def screen_critical_lab_values(values: list[LabValue]) -> list[str]:
    """Deterministic critical panic-value screener for extracted lab results."""
    alerts: list[str] = []
    for lv in values:
        name_low = lv.test_name.lower()
        val_low = lv.value.lower()
        unit_low = lv.unit.lower()
        num = _parse_numeric_value(lv.value)

        if "troponin" in name_low and (
            any(k in val_low for k in ("pos", "elevated", "high", "reactive"))
            or (num is not None and num > 0.04)
        ):
            alerts.append(f"CRITICAL: Elevated Troponin ({lv.value} {lv.unit}) — urgent cardiac ischemia evaluation required.")
            continue

        if num is None:
            continue

        if ("potassium" in name_low or re.search(r"\bk\+?\b", name_low)) and (num >= 6.0 or num <= 2.5):
            alerts.append(f"CRITICAL: Potassium panic value ({lv.value} {lv.unit}) — fatal arrhythmia risk; immediate emergency evaluation.")
        elif ("sodium" in name_low or re.search(r"\bna\+?\b", name_low)) and (num <= 120 or num >= 160):
            alerts.append(f"CRITICAL: Sodium panic value ({lv.value} {lv.unit}) — severe dysnatremia risk.")
        elif ("glucose" in name_low or "blood sugar" in name_low) and (num <= 50 or num >= 450):
            alerts.append(f"CRITICAL: Blood Glucose panic value ({lv.value} {lv.unit}) — severe hypoglycemia/DKA risk.")
        elif ("hemoglobin" in name_low or re.search(r"\bhgb\b|\bhb\b", name_low)) and "a1c" not in name_low and num < 7.0:
            alerts.append(f"CRITICAL: Severe anemia — Hemoglobin {lv.value} {lv.unit} (<7.0 g/dL).")
        elif "platelet" in name_low or re.search(r"\bplt\b", name_low):
            # Handle both 28000 /uL and 28 x10^9/L
            is_low_panic = (num < 50) if ("10^" in unit_low or "k/" in unit_low or num < 1000) else (num < 50000)
            if is_low_panic:
                alerts.append(f"CRITICAL: Severe thrombocytopenia — Platelets {lv.value} {lv.unit} (high spontaneous bleeding risk).")
        elif "creatinine" in name_low and num >= 5.0:
            alerts.append(f"CRITICAL: Severe renal impairment — Creatinine {lv.value} {lv.unit}.")
    return alerts

