# DocMind — Editorial Research Workspace & RAG Evaluation Suite

DocMind is a full-stack Retrieval-Augmented Generation (RAG) document research workspace and benchmarking suite. It combines a **Next.js + TypeScript** web application (styled with **shadcn/ui**, **Tailwind CSS**, **Recharts**, and **Motion** from our Stitch design system) with a **FastAPI** backend, **LangChain**, **ChromaDB**, **Mistral AI Embeddings**, **FlashRank**, and **Groq**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Frontend["Next.js 16 + React 19 (Port 3000)"]
        UI["Research Workspace (/)"]
        Dash["Evaluation Dashboard (/evaluation)"]
    end

    subgraph Backend["FastAPI Backend (Port 8000)"]
        API["api.py (/api/chat, /api/ingest, /api/sessions, /api/evaluations)"]
        Mem["SQLite ChatMemoryStore (chat_history.db)"]
    end

    subgraph Retrieval["Hybrid Retrieval & Re-ranking (rag_pipeline.py)"]
        BM25["BM25Retriever (In-Memory)"]
        Chroma["ChromaDB + MistralAIEmbeddings"]
        Ens["EnsembleRetriever (0.5 / 0.5, fetch_k=10)"]
        Rerank["FlashrankRerank (ms-marco-TinyBERT-L-2-v2, top_n=4)"]
        LLM["ChatGroq (openai/gpt-oss-120b)"]
    end

    subgraph Eval["Offline Evaluation & Ablations"]
        EvalCLI["evaluate_rag.py + judge.py (RAGAS)"]
        ExpCLI["run_experiments.py (chunk_size, k, search)"]
        CSV["results/runs.csv & *_per_question.csv"]
    end

    UI <-->|REST / JSON| API
    Dash <-->|REST / JSON| API
    API <--> Mem
    API --> BM25
    API --> Chroma
    BM25 --> Ens
    Chroma --> Ens
    Ens --> Rerank --> LLM --> API
    EvalCLI --> Retrieval
    ExpCLI --> EvalCLI --> CSV --> API
```

---

## Visual Preview

> **Note:** Add screenshots or a recorded walkthrough GIF under `docs/` (for example `docs/workspace.png`, `docs/evaluation.png`, or `docs/demo.gif`) and embed them here so reviewers can preview the **Research Workspace** (`/`) and **Evaluation & Analytics Dashboard** (`/evaluation`) at a glance.

---

## Features

- **Hybrid Retrieval & Local Re-ranking (`rag_pipeline.py`)**:
  - Fuses in-memory `BM25Retriever` (1:1 parity with ChromaDB chunks) and dense vector retrieval via `EnsembleRetriever` (`weights=[0.5, 0.5]`, `fetch_k=10`).
  - Re-ranks candidates locally on CPU using `FlashrankRerank` (`ms-marco-TinyBERT-L-2-v2`, `top_n=4`) with `FallbackCompressionRetriever` for graceful degradation.
  - Real-time **Retrieval Engine** toggle (`Hybrid + FlashRank` vs `Standard MMR`).
- **Multi-Document Knowledge Management (`ingest_docs.py`, `api.py`)**:
  - Drag-and-drop multi-PDF batch uploads with an **Append to library** mode.
  - Deterministic `doc_id` and `doc_name` metadata tagging (`tag_document_metadata`) with **Knowledge Scope** filtering (`All Documents` or a single PDF).
- **Persistent Multi-Turn Memory (`chat_memory.py`)**:
  - Local SQLite store (`chat_history.db`) persisting conversation threads, auto-generated titles, timestamps, and cited source chunks.
  - Bounded sliding-window history (`max_turns=4`) and follow-up query enrichment for contextual questions.
- **Strict Grounding & Citations**:
  - Grounded answers cite exact document names and 1-based page numbers inside a collapsible **Verified Sources** accordion.
  - Out-of-domain queries trigger a strict boundary refusal (`"I could not find the answer in the given documents"`) surfaced with an amber refusal badge.
- **RAG Evaluation & Analytics Dashboard (`/evaluation`, `evaluate_rag.py`)**:
  - Interactive **Recharts** dashboard backed by `results/runs.csv` and `results/*_per_question.csv`: KPI sparklines, Benchmark Comparison bar chart, Refusal & Grounding donut, Metric Trends, Operational Telemetry, and a Per-Question Audit table.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | Next.js 16 (App Router), React 19, TypeScript, Tailwind CSS v4, shadcn/ui (`@base-ui/react`), Recharts, Motion (`motion/react`), Lucide Icons |
| **Backend API** | FastAPI, Uvicorn, Pydantic |
| **RAG & Embeddings** | LangChain, `langchain-chroma`, ChromaDB, `rank-bm25`, `flashrank`, `langchain-groq` (`openai/gpt-oss-120b`), `langchain-mistralai` |
| **Memory & Storage** | SQLite (`chat_history.db`), ChromaDB (`chroma_db/`) |
| **Evaluation & Testing** | RAGAS (`faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`), Gemini / Mistral external judges, Pytest (`28` unit tests) |

---

## Project Structure

```text
├── api.py                      # FastAPI REST backend (/api/chat, /api/ingest, /api/sessions, /api/evaluations)
├── rag_pipeline.py             # Hybrid BM25 + Dense + FlashRank pipeline, multi-turn history, doc filtering
├── chat_memory.py              # SQLite ChatMemoryStore (sessions & messages)
├── ingest_docs.py              # Batch PDF/MD/TXT ingestion & doc_id metadata tagging
├── create_database.py          # Single-PDF ChromaDB builder
├── evaluate_rag.py             # CLI evaluation runner (deterministic + RAGAS metrics)
├── metrics_deterministic.py    # Pure-function Hit Rate @ k, MRR, and refusal rate metrics
├── judge.py                    # External LLM judge config (Gemini / Mistral)
├── run_experiments.py          # Hyperparameter ablation runner (chunking, k, search)
├── main.py                     # CLI chat entrypoint
├── app.py                      # Legacy Streamlit UI (fallback)
├── DESIGN.md                   # Stitch design system specification
├── frontend/                   # Next.js + TypeScript + shadcn/ui + Recharts + Motion app
│   ├── app/page.tsx            # Research Workspace (/)
│   ├── app/evaluation/page.tsx # RAG Evaluation & Analytics Dashboard (/evaluation)
│   └── components/             # Sidebar, Workspace, EvaluationDashboard, SourceAccordion, ui/*
├── results/                    # Evaluation summaries (runs.csv) & per-question CSVs
└── tests/                      # Pytest suite (test_api, test_memory, test_metrics, test_multidoc, test_retrieval)
```

---

## Getting Started

### 1. Environment Variables
Create a `.env` file in the repository root:
```env
GROQ_API_KEY=your_groq_api_key
MISTRAL_API_KEY=your_mistral_api_key
GOOGLE_API_KEY=your_google_api_key   # Optional: for Gemini RAGAS judge
```

### 2. Quick Start (Backend + Frontend Together)
```powershell
.\start_dev.ps1
```

Or start them in separate terminals:

### 2a. Start the FastAPI Backend (Port `8000`)
```bash
.venv\Scripts\python.exe -m uvicorn api:app --reload --port 8000
```

### 3. Start the Next.js Frontend (Port `3000`)
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000` for the **Research Workspace** and `http://localhost:3000/evaluation` for **Evaluation & Analytics** (`/api/*` requests proxy automatically to `http://127.0.0.1:8000`).

---

## Evaluation & Experiments

DocMind includes an end-to-end evaluation harness (`evaluate_rag.py`) and a single-variable ablation runner (`run_experiments.py`) to measure retrieval quality, answer grounding, and refusal behavior before and after tuning.

### Dataset & Splits (`eval_dataset.json`)
- **30 reviewed questions** (plus 2 `draft` items automatically skipped at runtime), partitioned into:
  - **`dev` split (24 questions, 80%)** — used for tuning and ablation runs.
  - **`heldout` split (6 questions, 20%)** — reserved for unbiased generalization checks.
- **Question categories:** `15 simple` (single-fact), `8 multi_chunk` (cross-page synthesis), and `7 unanswerable` (out-of-domain prompts expecting strict refusal).

### Metrics Tracked
- **Deterministic Retrieval & Refusal (`metrics_deterministic.py`, zero API cost):**
  - `Hit Rate @ k` (whether any gold source page appears in the top-`k` retrieved chunks)
  - `MRR` (Mean Reciprocal Rank of the first gold source page)
  - `Correct Refusal Rate` (refusal accuracy on unanswerable questions) & `False Refusal Rate` (over-refusal on answerable questions)
  - `Mean Latency` (end-to-end retrieval + generation time)
- **LLM-as-Judge (`judge.py` + RAGAS, Gemini / Mistral):**
  - `Faithfulness`, `Answer Relevancy`, `Context Precision`, and `Context Recall`

### Controlled Experiments (`run_experiments.py`)
Each preset varies **one parameter at a time** against isolated databases (`eval_dbs/cs<size>/`, leaving production `chroma_db/` untouched) on the `dev` split:
- **`chunking`**: `chunk_size` in `[500, 1000, 1500]` (with `10%` overlap, `k=4`, `mmr`)
- **`k`**: `top_k` in `[3, 4, 6]` (`chunk_size=1000`, `mmr`)
- **`search`**: `search_type` in `["mmr", "similarity"]` (`chunk_size=1000`, `k=4`)
- **Hybrid Retrieval + Re-ranking (`evaluate_rag.py --search-type hybrid`)**: `BM25` + `ChromaDB` (`EnsembleRetriever`, weights `[0.5, 0.5]`, `fetch_k=10`) + local `FlashrankRerank` (`top_n=4`) vs. baseline `mmr`

### Key Results (`results/runs.csv`)

#### 1. Retrieval Tuning: Baseline MMR vs. Hybrid + FlashRank (`dev`, `n=24`)
| Run Label | Split | Search Type | Hit Rate @ 4 | MRR | Correct Refusal | False Refusal | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `baseline_dev` | `dev` (`n=24`) | `mmr` | 73.7% | 0.5614 | 100.0% | **0.0%** | 4.65s |
| `hybrid_dev` | `dev` (`n=24`) | `hybrid` | **79.0%** (+5.3 pp) | **0.6360** (+0.0746) | 100.0% | 5.3% | **4.46s** |
| `heldout_mmr` | `heldout` (`n=6`) | `mmr` | **75.0%** | **0.5000** | 100.0% | 0.0% | **1.33s** |
| `heldout_hybrid` | `heldout` (`n=6`) | `hybrid` | 50.0% | 0.3333 | 100.0% | 0.0% | 1.42s |

#### 2. RAGAS Judge Smoke Benchmark (`dev`, `n=5`, `mmr`, `k=4`, `chunk_size=1000`)
| Run Label | Hit Rate @ 4 | MRR | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Judge Model |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 100.0% | 0.6667 | **0.8500** | **0.9359** | **0.7667** | **1.0000** | `mistral:open-mistral-7b` |

### Running Evaluations & Ablations
```bash
# Deterministic benchmark on dev split (Hybrid + FlashRank)
.venv\Scripts\python.exe evaluate_rag.py --label hybrid_dev --split dev --search-type hybrid --skip-ragas

# Full RAGAS evaluation with external judge
.venv\Scripts\python.exe evaluate_rag.py --label eval_run --split dev --search-type hybrid --judge-provider mistral

# Single-variable ablation preset (chunking | k | search)
.venv\Scripts\python.exe run_experiments.py --preset chunking --pdf document_loaders/deeplearning.pdf --yes
```

---

## Testing & Build Verification

```bash
# Python unit & API tests (28 tests)
.venv\Scripts\python.exe -m pytest tests/ -v

# Next.js TypeScript & production build
cd frontend && npm run build
```
