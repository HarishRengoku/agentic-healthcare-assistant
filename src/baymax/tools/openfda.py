"""OpenFDA drug label, adverse-event, and multi-drug/allergy safety checker."""

from __future__ import annotations

import logging
import re

import httpx

from baymax.config import Settings, get_settings
from baymax.schemas import DrugInteractionAlert
from baymax.tools._common import TTLCache, sanitize_outbound_query

logger = logging.getLogger(__name__)

OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"
OPENFDA_EVENT_URL = "https://api.fda.gov/drug/event.json"

# Common cross-reactivity classes for allergy screening even if offline
_ALLERGY_CLASSES: dict[str, list[str]] = {
    "penicillin": ["amoxicillin", "ampicillin", "penicillin", "piperacillin", "augmentin", "amoxicillin-clavulanate"],
    "sulfa": ["sulfamethoxazole", "trimethoprim", "bactrim", "sulfasalazine", "sulfadiazine"],
    "nsaid": ["ibuprofen", "naproxen", "aspirin", "diclofenac", "ketorolac", "celecoxib", "indomethacin", "advil", "motrin", "brufen"],
    "aspirin": ["aspirin", "salicylate", "bismuth subsalicylate"],
    "cephalosporin": ["ceftriaxone", "cephalexin", "cefixime", "cefazolin", "cefuroxime"],
    "acetaminophen": ["acetaminophen", "paracetamol", "tylenol", "dolo", "crocin", "calpol"],
    "opioid": ["morphine", "oxycodone", "hydrocodone", "codeine", "tramadol", "fentanyl"],
    "macrolide": ["azithromycin", "erythromycin", "clarithromycin"],
    "fluoroquinolone": ["ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin"],
    "triptan": ["sumatriptan", "rizatriptan", "zolmitriptan", "eletriptan"],
}

_NON_DRUG_TERMS = {
    "hydration", "oral rehydration", "ors", "rest", "water", "sleep", "diet",
    "fiber", "sitz bath", "warm compress", "cold compress", "ice", "ice pack",
    "exercise", "artificial tears", "saline", "saline drops", "steam", "avoid",
    "supportive", "lifestyle", "electrolytes", "fluids", "dark room", "compression",
}

_BRAND_TO_GENERIC: dict[str, str] = {
    "paracetamol": "acetaminophen",
    "tylenol": "acetaminophen",
    "dolo": "acetaminophen",
    "crocin": "acetaminophen",
    "calpol": "acetaminophen",
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "brufen": "ibuprofen",
    "aleve": "naproxen",
    "imodium": "loperamide",
    "augmentin": "amoxicillin",
    "bactrim": "sulfamethoxazole",
    "lasix": "furosemide",
    "lipitor": "atorvastatin",
    "zoloft": "sertraline",
    "prilosec": "omeprazole",
    "nexium": "esomeprazole",
    "imitrex": "sumatriptan",
    "zyrtec": "cetirizine",
    "claritin": "loratadine",
    "benadryl": "diphenhydramine",
}

_PLACEHOLDER_ALLERGIES = {"none", "no", "nil", "n/a", "nkda", "none documented", "nothing"}


def normalize_drug_name(raw_name: str) -> str:
    """Normalize regional brand/generic names and strip dosage suffixes for FDA lookup."""
    base = raw_name.split("(")[0].strip().lower()
    # Strip trailing dosage tokens like '400 mg', '500mg', '1%'
    base = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|%)\b", "", base).strip()
    first_tok = base.split()[0] if base.split() else base
    if base in _BRAND_TO_GENERIC:
        return _BRAND_TO_GENERIC[base]
    if first_tok in _BRAND_TO_GENERIC:
        return _BRAND_TO_GENERIC[first_tok]
    return base


def is_likely_medication(raw_name: str) -> bool:
    """Filter out non-pharmacologic lifestyle entries (hydration, sitz baths, rest, etc.)."""
    low = raw_name.lower().strip()
    if not low or len(low) < 3:
        return False
    if low in _NON_DRUG_TERMS:
        return False
    return not any(re.search(rf"\b{re.escape(term)}\b", low) for term in _NON_DRUG_TERMS)


class OpenFDAClient:
    """Queries OpenFDA Drug Labels and FAERS adverse event reports."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._http_client = http_client
        self._cache = TTLCache(ttl_seconds=3600.0)

    def fetch_drug_label(self, drug_name: str) -> dict | None:
        """Fetch official FDA label metadata (boxed warnings, contraindications, interactions)."""
        clean_drug = normalize_drug_name(sanitize_outbound_query(drug_name))
        if not clean_drug or not is_likely_medication(clean_drug):
            return None

        cache_key = f"fda_label:{clean_drug}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        search_expr = f'(openfda.generic_name:"{clean_drug}" OR openfda.brand_name:"{clean_drug}")'
        try:
            client = self._http_client or httpx.Client(timeout=self.settings.http_timeout_seconds)
            close_after = self._http_client is None
            try:
                resp = client.get(OPENFDA_LABEL_URL, params={"search": search_expr, "limit": 1})
                if resp.status_code == 404:
                    self._cache.set(cache_key, {})
                    return {}
                resp.raise_for_status()
                results = resp.json().get("results", [])
                record = results[0] if results else {}
                self._cache.set(cache_key, record)
                return record
            finally:
                if close_after:
                    client.close()
        except Exception as exc:
            logger.warning("OpenFDA label query failed for %r: %s", clean_drug, exc)
            return None

    def fetch_top_adverse_events(self, drug_name: str, limit: int = 5) -> list[str]:
        """Fetch top FAERS reported adverse reactions for a medication."""
        clean_drug = sanitize_outbound_query(drug_name).lower()
        if not clean_drug:
            return []

        cache_key = f"fda_events:{clean_drug}:{limit}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            return cached

        params = {
            "search": f'patient.drug.medicinalproduct:"{clean_drug}"',
            "count": "patient.reaction.reactionmeddrapt.exact",
            "limit": limit,
        }
        try:
            client = self._http_client or httpx.Client(timeout=self.settings.http_timeout_seconds)
            close_after = self._http_client is None
            try:
                resp = client.get(OPENFDA_EVENT_URL, params=params)
                if resp.status_code == 404:
                    return []
                resp.raise_for_status()
                terms = [r.get("term", "") for r in resp.json().get("results", []) if r.get("term")]
                self._cache.set(cache_key, terms)
                return terms
            finally:
                if close_after:
                    client.close()
        except Exception as exc:
            logger.warning("OpenFDA adverse event query failed for %r: %s", clean_drug, exc)
            return []

    def check_drug_safety(
        self,
        medications: list[str],
        allergies: list[str] | None = None,
    ) -> list[DrugInteractionAlert]:
        """
        Cross-check medications against:
          1. Patient allergies (including cross-reactivity classes)
          2. Pairwise OpenFDA label `drug_interactions` & `contraindications`
          3. FDA boxed warnings
        """
        meds = [m.strip() for m in medications if m and m.strip() and is_likely_medication(m)]
        if not meds:
            return []

        alerts: list[DrugInteractionAlert] = []
        allergy_list = [
            a.strip().lower()
            for a in (allergies or [])
            if a and a.strip() and a.strip().lower() not in _PLACEHOLDER_ALLERGIES
        ]

        # 1. Deterministic allergy & cross-reactivity check (word-boundary safe)
        for med in meds:
            med_norm = normalize_drug_name(med)
            med_low = f"{med.lower()} {med_norm}"
            for allergy in allergy_list:
                allergy_norm = normalize_drug_name(allergy)
                allergy_pat = re.compile(rf"\b{re.escape(allergy_norm)}\b")
                if allergy_pat.search(med_low) or re.search(rf"\b{re.escape(med_norm)}\b", allergy):
                    alerts.append(
                        DrugInteractionAlert(
                            drug_name=med,
                            interacting_with=f"Allergy: {allergy}",
                            severity="HIGH",
                            warning=f"Direct allergy conflict: patient has documented allergy to '{allergy}'.",
                            source="Allergy Screener",
                        )
                    )
                for class_name, members in _ALLERGY_CLASSES.items():
                    allergy_in_class = (
                        class_name in allergy
                        or allergy_norm in class_name
                        or any(re.search(rf"\b{re.escape(m)}\b", allergy) for m in members)
                    )
                    med_in_class = any(re.search(rf"\b{re.escape(m)}\b", med_low) for m in members)
                    if allergy_in_class and med_in_class:
                        alerts.append(
                            DrugInteractionAlert(
                                drug_name=med,
                                interacting_with=f"Allergy ({class_name}): {allergy}",
                                severity="HIGH",
                                warning=f"Cross-reactivity risk: '{med}' belongs to {class_name} class matching documented '{allergy}' allergy.",
                                source="Allergy Screener",
                            )
                        )

        # 2. OpenFDA Label Lookup & Pairwise Interaction Screening
        labels: dict[str, dict] = {}
        for med in meds:
            label = self.fetch_drug_label(med)
            if label:
                labels[med] = label

        for med, label in labels.items():
            boxed = " ".join(label.get("boxed_warning", [])).strip()
            if boxed:
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        severity="MODERATE",
                        warning=f"FDA Boxed Warning: {boxed[:320]}...",
                        source="OpenFDA Label",
                    )
                )

            interactions_text = " ".join(label.get("drug_interactions", [])).lower()
            contraind_text = " ".join(label.get("contraindications", [])).lower()
            combined_text = f"{interactions_text} {contraind_text}"

            for other in meds:
                if normalize_drug_name(other) == normalize_drug_name(med):
                    continue
                other_norm = normalize_drug_name(other)
                other_token = re.escape(other_norm.split()[0])
                if len(other_token) >= 4 and re.search(rf"\b{other_token}\b", combined_text):
                    snippet = _extract_matching_sentence(combined_text, other_norm.split()[0])
                    alerts.append(
                        DrugInteractionAlert(
                            drug_name=med,
                            interacting_with=other,
                            severity="HIGH",
                            warning=f"Potential interaction with {other}: {snippet}",
                            source="OpenFDA Label",
                        )
                    )

        # Deduplicate alerts cleanly
        deduped: list[DrugInteractionAlert] = []
        seen: set[tuple[str, str | None, str]] = set()
        for alert in alerts:
            key = (alert.drug_name.lower(), (alert.interacting_with or "").lower(), alert.severity)
            if key not in seen:
                seen.add(key)
                deduped.append(alert)
        return deduped

    def verify_medication_indication(self, drug_name: str) -> dict[str, str]:
        """Fetch concise official FDA indication, dosage summary, and boxed warning for a medication."""
        label = self.fetch_drug_label(drug_name)
        if not label:
            return {}
        return {
            "indications": " ".join(label.get("indications_and_usage", []))[:240].strip(),
            "dosage": " ".join(label.get("dosage_and_administration", []))[:240].strip(),
            "boxed_warning": " ".join(label.get("boxed_warning", []))[:240].strip(),
        }

    @staticmethod
    def audit_regimen_relevance(
        medications: list[str],
        primary_diagnosis: str,
        active_symptoms: str,
        patient_age: int | None = None,
    ) -> list[DrugInteractionAlert]:
        """Catch therapeutic mismatches and population contraindications (pediatric, pregnancy, CAD, GI bleed)."""
        context = f"{primary_diagnosis} {active_symptoms}".lower()
        alerts: list[DrugInteractionAlert] = []

        # (drug_tokens, required_context_tokens, mismatch_reason)
        therapeutic_rules: list[tuple[tuple[str, ...], tuple[str, ...], str]] = [
            (
                ("loperamide", "imodium", "bismuth", "racecadotril"),
                ("diarrhea", "loose stool", "gastroenteritis", "watery stool"),
                "Anti-diarrheal medication is clinically inappropriate when neither diagnosis nor symptoms involve diarrhea.",
            ),
            (
                ("pilocarpine",),
                ("glaucoma", "dry mouth", "sjogren", "xerostomia"),
                "Pilocarpine is indicated for glaucoma or dry mouth/Sjogren syndrome, not migraine or central scotoma.",
            ),
        ]

        for med in medications:
            if not is_likely_medication(med):
                continue
            med_norm = normalize_drug_name(med)
            med_low = f"{med.lower()} {med_norm}"

            for drug_tokens, req_ctx, reason in therapeutic_rules:
                if req_ctx and any(dt in med_low for dt in drug_tokens) and not any(
                    rc in context for rc in req_ctx
                ):
                    alerts.append(
                        DrugInteractionAlert(
                            drug_name=med,
                            interacting_with=primary_diagnosis,
                            severity="HIGH",
                            warning=reason,
                            source="Clinical Regimen Auditor",
                        )
                    )

            # Contraindicated context rules (NSAIDs in dengue or GI bleeding)
            if any(ns in med_low for ns in ("ibuprofen", "naproxen", "aspirin", "diclofenac", "ketorolac")) and any(
                bad in context for bad in ("dengue", "hemorrhag", "melena", "tarry stool", "ulcer", "gi bleed")
            ):
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        interacting_with=primary_diagnosis,
                        severity="HIGH",
                        warning=f"NSAID '{med}' increases bleeding risk in suspected dengue or GI bleeding; prefer acetaminophen/paracetamol.",
                        source="Clinical Regimen Auditor",
                    )
                )

            # Pediatric aspirin contraindication (Reye's syndrome)
            is_pediatric = (patient_age is not None and patient_age < 16) or bool(
                re.search(r"\b(child|infant|toddler|pediatric|year[- ]old child)\b", context)
            )
            if is_pediatric and any(a in med_low for a in ("aspirin", "salicylate")):
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        interacting_with="Pediatric Age (<16)",
                        severity="HIGH",
                        warning="Aspirin/salicylates are contraindicated in children/adolescents due to Reye's syndrome risk.",
                        source="Clinical Regimen Auditor",
                    )
                )

            # Pregnancy contraindications
            if re.search(r"\b(pregnant|pregnancy|missed period|trimester)\b", context) and any(
                p in med_low for p in ("warfarin", "ibuprofen", "naproxen", "lisinopril", "enalapril", "doxycycline", "isotretinoin")
            ):
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        interacting_with="Pregnancy",
                        severity="HIGH",
                        warning=f"'{med}' is contraindicated or high-risk in pregnancy; verify safer obstetric alternatives.",
                        source="Clinical Regimen Auditor",
                    )
                )

            # Triptan cardiovascular contraindication
            if any(t in med_low for t in ("sumatriptan", "rizatriptan", "zolmitriptan", "eletriptan")) and any(
                cv in context for cv in ("coronary", "chest pain", "angina", "stroke", "tia", "uncontrolled hypertension")
            ):
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        interacting_with="Cardiovascular Risk",
                        severity="HIGH",
                        warning=f"Triptan '{med}' is contraindicated with suspected coronary artery disease, stroke/TIA, or uncontrolled hypertension.",
                        source="Clinical Regimen Auditor",
                    )
                )

            # Antibiotic misuse guard for non-bacterial migraine/tension/viral URI
            if any(ab in med_low for ab in ("amoxicillin", "azithromycin", "ciprofloxacin", "levofloxacin", "cephalexin")) and any(
                nb in primary_diagnosis.lower() for nb in ("migraine", "tension headache", "viral", "common cold")
            ):
                alerts.append(
                    DrugInteractionAlert(
                        drug_name=med,
                        interacting_with=primary_diagnosis,
                        severity="HIGH",
                        warning=f"Antibiotic '{med}' is inappropriate for non-bacterial diagnosis '{primary_diagnosis}'.",
                        source="Clinical Regimen Auditor",
                    )
                )
        return alerts


def _extract_matching_sentence(text: str, keyword: str) -> str:
    idx = text.find(keyword)
    if idx == -1:
        return text[:260]
    start = max(0, idx - 80)
    end = min(len(text), idx + 200)
    return text[start:end].strip()

