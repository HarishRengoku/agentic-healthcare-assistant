"""Medical lay-to-clinical terminology query expansion for Hybrid Textbook RAG."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from baymax.schemas import QueryExpansion

if TYPE_CHECKING:
    from baymax.llm import LLMClient

_LAY_TO_CLINICAL_MAP: list[tuple[re.Pattern[str], str, list[str]]] = [
    (
        re.compile(r"(blood.{0,20}(poop|stool|anus|rectum|toilet)|dripping blood)", re.IGNORECASE),
        "rectal bleeding",
        ["hematochezia", "internal hemorrhoids", "anal fissure"],
    ),
    (
        re.compile(r"(hard stool|constipat|straining)", re.IGNORECASE),
        "hard stool / straining",
        ["constipation", "dyschezia"],
    ),
    (
        re.compile(r"(black tarry stool|dark tarry stool)", re.IGNORECASE),
        "black tarry stool",
        ["melena", "upper gastrointestinal bleeding", "peptic ulcer"],
    ),
    (
        re.compile(r"(pain behind eyes|retro-orbital|eye pain.{0,20}fever)", re.IGNORECASE),
        "pain behind eyes",
        ["retro-orbital headache", "dengue fever", "flavivirus"],
    ),
    (
        re.compile(r"(shortness of breath|can'?t breathe|hard to breathe)", re.IGNORECASE),
        "breathing difficulty",
        ["dyspnea", "hypoxia"],
    ),
    (
        re.compile(r"(burning urination|painful peeing|pain when peeing)", re.IGNORECASE),
        "painful urination",
        ["dysuria", "urinary tract infection", "pyelonephritis"],
    ),
    (
        re.compile(r"(stiff neck|neck stiffness)", re.IGNORECASE),
        "stiff neck",
        ["nuchal rigidity", "meningitis"],
    ),
    (
        re.compile(r"(sensitivity to light|light hurts eyes)", re.IGNORECASE),
        "light sensitivity",
        ["photophobia"],
    ),
    (
        re.compile(r"(yellow skin|yellow eyes)", re.IGNORECASE),
        "yellowing",
        ["jaundice", "hyperbilirubinemia", "hepatitis"],
    ),
    (
        re.compile(r"(chest pain|chest tightness|crushing chest)", re.IGNORECASE),
        "chest discomfort",
        ["angina pectoris", "acute coronary syndrome", "myocardial infarction"],
    ),
    (
        re.compile(r"(sweating|drenched in sweat)", re.IGNORECASE),
        "sweating",
        ["diaphoresis"],
    ),
    (
        re.compile(r"(joint pain|joint ache|aching joints)", re.IGNORECASE),
        "joint pain",
        ["arthralgia", "polyarthritis"],
    ),
    (
        re.compile(r"(muscle ache|body ache)", re.IGNORECASE),
        "muscle pain",
        ["myalgia"],
    ),
    (
        re.compile(r"(throw up|throwing up|vomiting)", re.IGNORECASE),
        "vomiting",
        ["emesis", "nausea"],
    ),
    (
        re.compile(r"(watery poop|loose stool|diarrhea)", re.IGNORECASE),
        "loose stools",
        ["acute gastroenteritis", "diarrhea", "dehydration"],
    ),
    (
        re.compile(r"(heartburn|burning behind breastbone|acid reflux)", re.IGNORECASE),
        "heartburn",
        ["pyrosis", "gastroesophageal reflux disease"],
    ),
    (
        re.compile(r"(increased thirst|very thirsty|peeing a lot|frequent urination)", re.IGNORECASE),
        "thirst and urination",
        ["polydipsia", "polyuria", "diabetes mellitus"],
    ),
    (
        re.compile(r"(pale|low blood|tired|spoon)", re.IGNORECASE),
        "fatigue/pallor",
        ["pallor", "anemia", "koilonychia"],
    ),
]


def expand_clinical_query(
    query: str,
    llm_client: LLMClient | None = None,
    use_llm: bool = True,
) -> QueryExpansion:
    """
    Translate lay patient descriptions into standardized clinical MeSH/textbook terminology.
    Always applies deterministic medical synonym rules first, optionally augmented via fast-tier LLM.
    """
    mapping: dict[str, str] = {}
    clinical_terms: list[str] = []

    for pattern, lay_label, terms in _LAY_TO_CLINICAL_MAP:
        if pattern.search(query):
            mapping[lay_label] = ", ".join(terms)
            for term in terms:
                if term not in clinical_terms:
                    clinical_terms.append(term)

    if use_llm and llm_client is not None:
        prompt = (
            "Convert this lay patient complaint into concise clinical/medical textbook search terms.\n"
            f"COMPLAINT: {query[:350]}\n\n"
            "List 3-6 precise medical terms (e.g., hematochezia, internal hemorrhoids, dyschezia) in `clinical_terms`, "
            "a clean combined `expanded_query`, and lay->clinical pairs in `lay_to_clinical_map`."
        )
        llm_exp = llm_client.invoke_structured(
            prompt,
            schema=QueryExpansion,
            fallback_factory=lambda: QueryExpansion(),
            temperature=0.0,
            tier="fast",
        )
        for term in llm_exp.clinical_terms:
            clean = term.strip()
            if clean and clean.lower() not in {t.lower() for t in clinical_terms}:
                clinical_terms.append(clean)
        mapping.update(llm_exp.lay_to_clinical_map)

    extra = " ".join(clinical_terms)
    expanded = f"{query.strip()} {extra}".strip() if extra else query.strip()
    return QueryExpansion(
        clinical_terms=clinical_terms,
        expanded_query=expanded,
        lay_to_clinical_map=mapping,
    )

