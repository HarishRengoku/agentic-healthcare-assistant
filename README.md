# BAYMAX v3.0 — Agentic Clinical Decision Support & Personal Health Intelligence

**BAYMAX v3.0** is a local-first, autonomous multi-agent clinical decision support platform built with **LangGraph**, **Hybrid Medical Textbook RAG** (`134,708` indexed passages across 15 gold-standard medical textbooks), **3-Tier Medical-Specialized Local LLM Routing** (`MedGemma-4B` Medical + `Qwen 2.5 7B` ReAct/Coach + `Llama 3.2 3B` Fast), **True Multi-Hop ReAct Clinical Investigation**, **10 Deterministic Clinical Risk & Dosing Calculators**, **Authoritative Medical Research APIs** (NIH MedlinePlus, Europe PMC, PubMed, WHO DON, NLM DailyMed, OpenFDA, NIH ICD-10-CM), **Live Interactive Emergency Coaching**, **OpenClaw-inspired Tiered Patient Memory & Proactive Heartbeats**, a **Model Context Protocol (MCP) Server (11 tools)**, **Clinical SOAP Note Export**, and a **30-Vignette Clinical Benchmark Suite**.

> **Clinical Safety Disclaimer:** BAYMAX is an educational & research clinical decision support prototype. It is **not** a medical device and never replaces licensed medical advice, in-person diagnosis, prescriptions, or emergency care.

---

## Architecture

```mermaid
flowchart TD
    User([Rich CLI / Live Reasoning Monitor / FastAPI Gateway / MCP]) --> Triage[Hybrid Emergency Red-Flag Triage Interceptor]
    Triage -->|Red Flag Detected| Emergency[Immediate Life-Saving Protocol]
    Emergency --> Coach[Live Interactive Emergency Coach<br/>9 Verified AHA / Red Cross / Stop-The-Bleed Playbooks]
    Triage -->|Safe to Interview| Memory[OpenClaw Tiered Memory<br/>SOUL.md + Durable PATIENT.md + Daily Logs + SQLite CaseStore]
    Memory --> BaselineRAG[Hop-0 Hybrid Textbook RAG<br/>ChromaDB Dense + SQLite FTS5 BM25 + RRF]
    BaselineRAG --> ReAct[Multi-Hop ReAct Investigator<br/>Qwen 2.5 7B bind_tools, up to 3 hops]
    ReAct --> Calcs[10 Deterministic Clinical Calculators]
    ReAct --> Research[NIH MedlinePlus / Europe PMC / PubMed / WHO DON / DailyMed]
    ReAct --> OpenFDA[OpenFDA Labels & Allergy Cross-Reactivity]
    Calcs & Research & OpenFDA --> Bayes[Bayesian Live Differential Tracker & Info-Gain Follow-Up]
    Bayes -->|More History Needed| Bayes
    Bayes -->|Ready| Synthesis[MedGemma-4B Structured Synthesis + NIH ICD-10-CM]
    Synthesis --> Critic[Clinical Safety & Groundedness Critic]
    Critic -->|Revision Needed| Synthesis
    Critic -->|Approved| Commit[Commit Daily Log + CaseStore + Schedule Heartbeat]
```

---

## Key Capabilities

1. **Hybrid Medical Textbook RAG (`134,708` chunks across 15 textbooks)**
   - Combines **Dense Semantic Retrieval** (`ChromaDB` + `mxbai-embed-large`) with **Sparse Lexical BM25** (read-only SQLite FTS5 trigram index in `medical_langchain_db/chroma.sqlite3`) fused via **Reciprocal Rank Fusion (RRF)**.
   - Automatically degrades cleanly to BM25-only if Ollama is offline.
   - Indexes 15 clinical references: *Harrison's Principles of Internal Medicine (21st Ed.)*, *Goldman-Cecil Medicine (26th Ed.)*, *Kumar & Clark's Clinical Medicine (10th Ed.)*, *Mandell Infectious Diseases*, *Robbins Basic Pathology*, *Nelson Essentials of Pediatrics*, *Macleod's Clinical Examination*, *The Washington Manual*, *Tintinalli's Emergency Medicine Manual*, *Minor Emergencies (3rd Ed.)*, *Katzung's Basic & Clinical Pharmacology (14th Ed.)*, *Rang & Dale's Pharmacology (9th Ed.)*, *Brazis's Localization in Clinical Neurology (7th Ed.)*, *Oxford Handbook of Clinical Medicine (10th Ed.)*, and *Marino's The ICU Book*.

2. **3-Tier Local LLM Runtime (Optimized for 16 GB RAM + RTX 4050 6 GB VRAM)**
   - **Medical Tier (`hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M`, 100% GPU):** Medical-domain clinical synthesis, differential reasoning, and safety critic auditing.
   - **Tool & Coaching Tier (`qwen2.5:7b`):** Native Ollama `bind_tools` multi-hop ReAct investigation and calm, step-by-step Live Emergency Coaching.
   - **Fast Tier (`llama3.2:3b`, 100% GPU):** Medical query expansion, context-aware answer verification, and hybrid nuance triage.

3. **Emergency-First Hybrid Triage & Live Emergency Coach Mode**
   - Negation-aware deterministic rules + fast LLM nuance catch Cardiac Arrest / Drowning (`not breathing` / `no pulse`), Penetrating Trauma / Arterial Hemorrhage, ACS / MI, Stroke (FAST), Anaphylaxis, Bacterial Meningitis, Ectopic Pregnancy, Pulmonary Embolism, DKA, Sepsis, Choking, Severe Burns, and Head Trauma on **turn 0** and **every follow-up reply**.
   - Instead of terminating after an emergency alert, BAYMAX automatically enters **Live Emergency Coach Mode**, staying with the bystander turn-by-turn backed by **9 verified physical playbooks** (CPR & drowning rescue breaths, Tourniquet & arterial pressure, Recovery position, AED, Choking/Heimlich, EpiPen, Seizure, Heart attack/aspirin, Severe burns/open fractures) with an offline deterministic fallback.

4. **True Multi-Hop ReAct Investigator & 10 Deterministic Clinical Calculators**
   - Iteratively invokes up to 3 tool hops with duplicate-call deduplication and typed artifact capture (`citations`, `pubmed_articles`, `drug_alerts`, `calculator_results`).
   - **10 Pure-Python Deterministic Calculators** (zero LLM math hallucination): `curb65`, `heart`, `wells_dvt`, `wells_pe`, `centor` (McIsaac age-adjusted), `qsofa`, `cha2ds2_vasc`, `egfr` (2021 race-free CKD-EPI), `bmi` (WHO Global + South Asian cutoffs), and `pediatric_dose` (with adult ceiling caps).

5. **Authoritative Medical Research APIs (Zero Bare Web Scraping)**
   - **NIH MedlinePlus**, **Europe PMC** (with circuit breaker), **PubMed (NCBI E-utilities)**, **WHO Disease Outbreak News** (strict title word-boundary geographic matching), **NLM DailyMed**, **OpenFDA** drug labels & allergy cross-reactivity, **NIH ClinicalTables ICD-10-CM**, and an **SSRF-safe allowlisted domain page reader** (CDC, WHO, NIH, NHS, Mayo Clinic, Merck Manuals, etc.).

6. **OpenClaw-Inspired Memory, Live Reasoning Monitor, Gateway & MCP Server**
   - **Transparent File-First Memory:** `workspace/SOUL.md`, `workspace/patients/<id>/PATIENT.md` (durable facts only — zero cross-case symptom bleed), and `logs/YYYY-MM-DD.md`.
   - **SQLite Semantic CaseStore & Proactive Heartbeats:** Verified clinical reports and 12–24h follow-up check-ins with clean Windows SQLite connection management.
   - **Second-Terminal Live Reasoning Monitor (`baymax --monitor` / `baymax-monitor`):** Streams real-time `TRIAGE`, `MEMORY`, `RAG`, `REACT`, `CALC`, `DIFFERENTIAL`, `SYNTHESIS`, `CRITIC`, `COACH`, and `COMMIT` panels and auto-clears cleanly for every new case.
   - **FastMCP Server (`baymax-mcp`):** Exposes **11 clinical tools** over stdio for OpenClaw, Claude Desktop, or Antigravity.
   - **Headless FastAPI Gateway (`baymax-api`):** REST endpoints for triage, stateful consultations, `/v1/emergency/coach`, `/v1/calculate`, lab/prescription uploads, patient memory, and Mermaid graph inspection.

---

## Project Structure

```text
agentic-healthcare-assistant/
├── src/baymax/
│   ├── config.py                  # Pydantic-settings & 3-tier RTX 4050 6GB model selection
│   ├── schemas.py                 # Strict Pydantic v2 clinical, triage & calculator schemas
│   ├── llm.py                     # Unified Ollama / OpenAI / Gemini factory + JSON/thought parser
│   ├── telemetry.py               # Real-time JSONL telemetry bus with per-case RESET support
│   ├── rag/
│   │   ├── hybrid_retriever.py    # ChromaDB Dense + SQLite FTS5 BM25 + RRF (15 textbooks)
│   │   └── ingest.py              # Streaming PDF ingestion with duplicate-source skipping
│   ├── tools/
│   │   ├── calculators.py         # 10 deterministic clinical risk & pediatric dosing calculators
│   │   ├── medical_research.py    # NIH MedlinePlus, Europe PMC, WHO DON, DailyMed, page reader
│   │   ├── pubmed.py              # NCBI E-utilities client
│   │   ├── openfda.py             # OpenFDA drug label & allergy cross-reactivity screener
│   │   ├── icd10.py               # NIH ClinicalTables ICD-10-CM lookup
│   │   ├── epidemiology.py        # Authoritative regional outbreak & pathogen lookup
│   │   └── registry.py            # Unified LangChain tool registry (8 agent tools)
│   ├── memory/
│   │   ├── patient_workspace.py   # SOUL.md, durable PATIENT.md, daily logs, PII sanitizer
│   │   ├── case_store.py          # SQLite + semantic vector case memory
│   │   └── heartbeat.py           # Proactive follow-up scheduler
│   ├── agents/
│   │   ├── triage.py              # Hybrid negation-aware emergency red-flag interceptor
│   │   ├── emergency_coach.py     # Live Emergency Coach + 9 verified physical playbooks
│   │   ├── verifier.py            # Context-aware input verifier
│   │   ├── multimodal.py          # PDF & vision lab/prescription analyzer
│   │   └── graph.py               # Compiled LangGraph StateGraph + ReAct + Critic reflection
│   ├── mcp_server/server.py       # FastMCP stdio server ("baymax-clinical", 11 MCP tools)
│   ├── gateway/api.py             # FastAPI clinical gateway
│   ├── voice/engine.py            # Offline faster-whisper STT + pyttsx3 TTS
│   ├── cli/
│   │   ├── app.py                 # Rich terminal UI, Emergency Coach loop & slash commands
│   │   └── monitor.py             # Auto-clearing second-terminal Live Reasoning Monitor
│   └── eval/                      # 30-vignette clinical benchmark & ablation suite
├── tests/                         # 64 automated pytest unit & integration tests
├── workspace/SOUL.md              # Clinical identity & safety constitution
├── medical_langchain_db/          # Local ChromaDB textbook vector index (134,708 chunks)
└── pyproject.toml
```

---

## Quickstart (Optimized for 16 GB RAM + RTX 4050 6 GB VRAM)

### 1. Clone Repository
```powershell
git clone https://github.com/HarishRengoku/agentic-healthcare-assistant.git
cd agentic-healthcare-assistant
```
> **Note on Medical Textbooks:** The local `medical_langchain_db/` index is excluded from Git to keep the repository lightweight. Place your licensed medical textbook PDFs in `Medical textbooks/` and build the hybrid ChromaDB + FTS5 index locally with `python -m baymax.rag.ingest`.

### 2. Create Python 3.13 Environment & Install
```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
# Optional extras:
# pip install -e ".[voice]"   # faster-whisper + pyttsx3 + sounddevice
# pip install -e ".[cloud]"   # OpenAI / Gemini adapters
```

### 3. Pull Local Models in Ollama (Recommended for 6 GB VRAM)
```powershell
ollama pull hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_M   # Medical-specialized clinical synthesis & critic (100% GPU)
ollama pull qwen2.5:7b                                 # ReAct tool calling & Live Emergency Coach
ollama pull llama3.2:3b                                # Fast GPU-resident tier (expansion, verifier, nuance triage)
ollama pull mxbai-embed-large                          # Dense textbook embeddings
ollama pull qwen2.5vl:7b                               # Optional: image lab/prescription analysis
```

### 4. Run BAYMAX
- **Interactive Rich CLI + Auto-Clearing Live Reasoning Monitor:**
  ```powershell
  baymax --monitor --fresh
  ```
- **Second-Terminal Live Reasoning Monitor (standalone):**
  ```powershell
  baymax-monitor
  ```
- **FastAPI Clinical Gateway:**
  ```powershell
  baymax-api --host 127.0.0.1 --port 8000
  ```
- **MCP Server (11 tools for OpenClaw / Claude Desktop / Antigravity):**
  ```powershell
  baymax-mcp
  ```
  Example MCP client config:
  ```json
  {
    "mcpServers": {
      "baymax-clinical": {
        "command": "C:/path/to/.venv/Scripts/baymax-mcp.exe"
      }
    }
  }
  ```

---

### 5. Docker Deployment (FastAPI Gateway)
```powershell
docker build -t baymax-clinical .
docker run -p 8000:8000 -v ${PWD}/medical_langchain_db:/app/medical_langchain_db baymax-clinical
```

---

## Clinical Evaluation & Verification

### Triage Red-Flag Benchmark (30 Vignettes, Offline)
| Metric | Score |
| :--- | :---: |
| **Emergency Red-Flag Recall** | **100.0%** (8 / 8, 0 FN) |
| **Emergency Precision** | **100.0%** |
| **Urgent Recall** | **100.0%** |

### Retrieval Ablation Study (Top-5 Hybrid RRF)
| Configuration | Evidence Hit Rate (@5) | Avg Latency (ms) |
| :--- | :---: | :---: |
| BM25 (Raw Query) | 90.0% | 132.7 ms |
| BM25 + Medical Query Expansion | 90.0% | 129.4 ms |
| **Hybrid (Dense + BM25 RRF) + Query Expansion** | **96.7%** | 1123.0 ms |

Run checks locally:

```powershell
# Linter
ruff check src tests

# Automated unit & integration tests (64 tests)
pytest -v

# 30-case emergency red-flag benchmark
baymax-eval --mode triage

# 3-config retrieval & triage ablation study
baymax-eval --mode ablation

# Full LangGraph autonomous patient evaluation (requires Ollama running)
baymax-eval --mode full --limit 5
```
