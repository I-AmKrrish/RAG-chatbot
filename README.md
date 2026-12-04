# DocMind — Editorial Research Workspace

DocMind is a Retrieval-Augmented Generation (RAG) research workspace built with **Next.js + React + Tailwind CSS** (`frontend/`), a **FastAPI** backend (`api.py`), **LangChain**, **ChromaDB**, **Mistral AI Embeddings**, **FlashRank**, and **Groq**.

## Architecture
- **Frontend (`frontend/`)**: Next.js App Router + React + Tailwind CSS implementing the `DESIGN.md` Editorial Research Workspace (`300px` Left Workspace Rail, sticky Top Context Bar, `820px` centered Conversational Canvas, multi-PDF drag-and-drop upload, Knowledge Scope filter, Hybrid/MMR engine switcher, and SQLite Thread History).
- **Backend (`api.py`)**: FastAPI REST API wrapping `rag_pipeline.py`, `chat_memory.py`, `ingest_docs.py`, and `metrics_deterministic.py`.
- **Retrieval & Grounding (`rag_pipeline.py`)**: Hybrid search combining in-memory `BM25Retriever` (1:1 ChromaDB parity) + dense Chroma vector search (`EnsembleRetriever`) + local `FlashrankRerank` (`ms-marco-TinyBERT-L-2-v2`) with graceful fallback, bounded multi-turn history, and strict out-of-domain refusals.
- **Persistent Memory (`chat_memory.py`)**: Local SQLite store (`chat_history.db`) for conversation threads and source chunk citations.

## Running the App

### 1. Start the FastAPI Backend (port `8000`)
```bash
.venv\Scripts\python.exe -m uvicorn api:app --reload --port 8000
```

### 2. Start the Next.js Frontend (port `3000`)
```bash
cd frontend
npm run dev
```
Open `http://localhost:3000` in your browser (`/api/*` requests proxy automatically to `http://127.0.0.1:8000`).

### Other Entrypoints
- **Ingest local documents** (`document_loaders/` & `claude_docs/`):
  ```bash
  .venv\Scripts\python.exe ingest_docs.py
  ```
- **Run unit tests**:
  ```bash
  .venv\Scripts\python.exe -m pytest tests/ -v
  ```
- **Run RAG evaluation** (against `eval_dataset.json`):
  ```bash
  .venv\Scripts\python.exe evaluate_rag.py --label hybrid_dev --split dev --search-type hybrid --skip-ragas
  ```
- **Legacy Streamlit UI** (optional fallback):
  ```bash
  .venv\Scripts\python.exe -m streamlit run app.py
  ```

## Environment Variables (`.env`)
- `GROQ_API_KEY` — required for Groq chat inference (`openai/gpt-oss-120b`)
- `MISTRAL_API_KEY` — required for Mistral embeddings (and optional Mistral judge)
- `GOOGLE_API_KEY` — optional, for Gemini judge (`JUDGE_PROVIDER=gemini`)
