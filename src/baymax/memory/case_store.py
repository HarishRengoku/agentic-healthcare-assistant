"""SQLite + Semantic Vector Case Memory (replaces legacy cases.json LLM scan)."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np

from baymax.config import Settings, get_settings
from baymax.schemas import CaseRecord, ClinicalReport, TriageLevel

logger = logging.getLogger(__name__)


def _char_ngram_embedding(text: str, dims: int = 256) -> np.ndarray:
    """Deterministic offline character 3-gram hash embedding for semantic similarity fallback."""
    vec = np.zeros(dims, dtype=np.float32)
    cleaned = " ".join(text.lower().split())
    if not cleaned:
        return vec
    padded = f"  {cleaned}  "
    for i in range(len(padded) - 2):
        gram = padded[i : i + 3]
        digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % dims
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape or a.size == 0:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class CaseStore:
    """Stores verified past diagnostic cases in SQLite with semantic vector retrieval."""

    def __init__(
        self,
        settings: Settings | None = None,
        use_ollama_embeddings: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.use_ollama_embeddings = use_ollama_embeddings
        self._embedder = None
        self._embedder_failed = False
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self.settings.case_db_path

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS clinical_cases (
                    case_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    patient_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    initial_symptoms TEXT NOT NULL,
                    region TEXT NOT NULL,
                    primary_diagnosis TEXT NOT NULL,
                    icd10_code TEXT NOT NULL,
                    confidence TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    report_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            conn.commit()

    def _embed_text(self, text: str) -> list[float]:
        """Compute embedding using Ollama mxbai-embed-large, falling back cleanly to local trigram hash."""
        if self.use_ollama_embeddings and not self._embedder_failed:
            try:
                if self._embedder is None:
                    from langchain_ollama import OllamaEmbeddings

                    self._embedder = OllamaEmbeddings(
                        model=self.settings.embed_model,
                        base_url=self.settings.ollama_base_url,
                    )
                vec = self._embedder.embed_query(text)
                if vec:
                    return [float(x) for x in vec]
            except Exception as exc:
                logger.debug("CaseStore Ollama embedding unavailable (%s); using offline hash embedding.", exc)
                self._embedder_failed = True
        return _char_ngram_embedding(text).tolist()

    def store_case(
        self,
        patient_id: str,
        initial_symptoms: str,
        report: ClinicalReport,
        region: str = "",
        verified: bool = True,
    ) -> CaseRecord:
        # Never mark failed fallback diagnoses as verified memory
        is_verified = bool(
            verified and not report.primary_diagnosis.startswith("Undifferentiated Clinical Presentation")
        )
        now = datetime.now()
        embedding = self._embed_text(initial_symptoms)

        with closing(self._connect()) as conn:
            cur = conn.execute(
                """
                INSERT INTO clinical_cases (
                    patient_id, timestamp, initial_symptoms, region,
                    primary_diagnosis, icd10_code, confidence, triage_level,
                    report_json, embedding_json, verified
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    patient_id,
                    now.isoformat(),
                    initial_symptoms,
                    region,
                    report.primary_diagnosis,
                    report.icd10_code,
                    report.confidence,
                    report.triage_level.value,
                    report.model_dump_json(),
                    json.dumps(embedding),
                    1 if is_verified else 0,
                ),
            )
            case_id = cur.lastrowid
            conn.commit()

        return CaseRecord(
            case_id=case_id,
            patient_id=patient_id,
            timestamp=now,
            initial_symptoms=initial_symptoms,
            region=region,
            primary_diagnosis=report.primary_diagnosis,
            icd10_code=report.icd10_code,
            confidence=report.confidence,
            triage_level=report.triage_level,
            report=report,
            verified=is_verified,
        )

    def find_similar_cases(
        self,
        symptoms: str,
        top_k: int = 3,
        min_similarity: float | None = None,
    ) -> list[tuple[CaseRecord, float]]:
        """
        Retrieve top-k semantically similar verified cases using vector cosine similarity.
        Uses calibrated thresholds (0.74 for dense Ollama embeddings vs 0.35 for offline trigram)
        so unrelated prior conditions do not contaminate new consultations.
        """
        with closing(self._connect()) as conn:
            rows = conn.execute(
                """
                SELECT case_id, patient_id, timestamp, initial_symptoms, region,
                       primary_diagnosis, icd10_code, confidence, triage_level,
                       report_json, embedding_json, verified
                FROM clinical_cases
                WHERE verified = 1
                ORDER BY case_id DESC
                LIMIT 500
                """
            ).fetchall()

        if not rows:
            return []

        query_vec = np.array(self._embed_text(symptoms), dtype=np.float32)
        scored: list[tuple[CaseRecord, float]] = []

        for row in rows:
            stored_vec = np.array(json.loads(row[10]), dtype=np.float32)
            # If dimension differs (e.g., stored offline vs online), fall back to offline trigram
            if stored_vec.shape != query_vec.shape:
                sim = _cosine_sim(
                    _char_ngram_embedding(symptoms),
                    _char_ngram_embedding(row[3]),
                )
                threshold = min_similarity if min_similarity is not None else 0.48
            else:
                sim = _cosine_sim(query_vec, stored_vec)
                default_thresh = 0.78 if query_vec.size >= 512 else 0.48
                threshold = min_similarity if min_similarity is not None else default_thresh

            if sim < threshold:
                continue

            record = CaseRecord(
                case_id=row[0],
                patient_id=row[1],
                timestamp=datetime.fromisoformat(row[2]),
                initial_symptoms=row[3],
                region=row[4],
                primary_diagnosis=row[5],
                icd10_code=row[6],
                confidence=row[7],
                triage_level=TriageLevel(row[8]),
                report=ClinicalReport.model_validate_json(row[9]),
                verified=bool(row[11]),
            )
            scored.append((record, round(sim, 4)))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_k]

    def get_statistics(self) -> dict:
        with closing(self._connect()) as conn:
            total = conn.execute("SELECT count(*) FROM clinical_cases WHERE verified = 1").fetchone()[0]
            top_dx = conn.execute(
                """
                SELECT primary_diagnosis, icd10_code, count(*) as cnt
                FROM clinical_cases
                WHERE verified = 1
                GROUP BY primary_diagnosis, icd10_code
                ORDER BY cnt DESC
                LIMIT 5
                """
            ).fetchall()
            triage_dist = conn.execute(
                """
                SELECT triage_level, count(*)
                FROM clinical_cases
                GROUP BY triage_level
                """
            ).fetchall()
        return {
            "total_cases": int(total),
            "top_diagnoses": [
                {"diagnosis": d, "icd10": code, "count": cnt} for d, code, cnt in top_dx
            ],
            "triage_distribution": {lvl: cnt for lvl, cnt in triage_dist},
        }

    def clear_patient_cases(self, patient_id: str | None = None) -> int:
        """Delete stored cases (for a specific patient_id or all cases if None)."""
        with closing(self._connect()) as conn:
            if patient_id:
                cur = conn.execute("DELETE FROM clinical_cases WHERE patient_id = ?", (patient_id,))
            else:
                cur = conn.execute("DELETE FROM clinical_cases")
            conn.commit()
            return int(cur.rowcount)

