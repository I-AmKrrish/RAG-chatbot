# DocMind — AI Document Chat

DocMind is a Retrieval-Augmented Generation (RAG) chatbot and evaluation suite that lets you upload PDF documents, index them into a local ChromaDB vector store, and ask questions grounded strictly in retrieved context.

## How It Works
1. **Ingest**: PDFs (and Markdown/text docs) are loaded, cleaned (`UTF-8` surrogate sanitization), and split into chunks (`chunk_size=1000`, `chunk_overlap=100`).
2. **Embed & Store**: Chunks are embedded using **Mistral AI Embeddings** and stored in **ChromaDB** (`chroma_db/`).
3. **Retrieve**: Relevant chunks are retrieved using **MMR** search (`k=4`, `fetch_k=10`, `lambda_mult=0.5`) or similarity search.
4. **Generate**: **Groq** (`openai/gpt-oss-120b` by default) generates an answer strictly from the retrieved context, with automatic refusal when the answer is not present.

## Tech Stack
- **LangChain** — document loading, text splitting, prompt templates, and RAG pipeline
- **Groq** (`langchain-groq`) — fast LLM inference (`openai/gpt-oss-120b`)
- **Mistral AI** (`langchain-mistralai`) — embeddings (and optional fallback judge)
- **ChromaDB** — local persistent vector store
- **Streamlit** — web UI with PDF upload, DB loader, chat interface, and source chunk viewer
- **RAGAS & Pytest** — deterministic retrieval/refusal metrics + LLM-as-judge evaluation

## Running the App
> **Note (Windows):** Because the project folder name contains a space, invoke tools via `python -m`:

```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

### Other Entrypoints
- **Ingest local documents** (`document_loaders/` & `claude_docs/`):
  ```bash
  .venv\Scripts\python.exe ingest_docs.py
  ```
- **Run unit tests**:
  ```bash
  .venv\Scripts\python.exe -m pytest -v
  ```
- **Run RAG evaluation** (against `eval_dataset.json`):
  ```bash
  .venv\Scripts\python.exe evaluate_rag.py --label baseline_dev --split dev --judge-provider mistral
  ```
- **Run ablation experiments** (`chunking`, `k`, `search`):
  ```bash
  .venv\Scripts\python.exe run_experiments.py --preset chunking --judge-provider mistral
  ```

## Environment Variables (`.env`)
- `GROQ_API_KEY` — required for Groq chat inference
- `MISTRAL_API_KEY` — required for Mistral embeddings (and Mistral judge)
- `GOOGLE_API_KEY` — optional, for Gemini judge (`JUDGE_PROVIDER=gemini`)
