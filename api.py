"""FastAPI backend for the DocMind Next.js + React web application."""
import csv
import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

from chat_memory import ChatMemoryStore
from ingest_docs import tag_document_metadata
from metrics_deterministic import refusal_detected
from rag_pipeline import (
    Pipeline,
    build_bm25_retriever_from_chroma,
    build_retriever,
    list_indexed_documents,
)

load_dotenv(Path(__file__).parent / ".env")

app = FastAPI(title="DocMind API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Cached singletons & in-memory index caches ---
_IS_VERCEL = bool(os.getenv("VERCEL"))
_DEFAULT_DB_DIR = "/tmp/chroma_db" if _IS_VERCEL else "chroma_db"
_DEFAULT_MEMORY_DB = "/tmp/chat_history.db" if _IS_VERCEL else "chat_history.db"
_DEFAULT_TEMP_DIR = "/tmp/temp_uploads" if _IS_VERCEL else "temp_uploads"

_memory_store = ChatMemoryStore(db_path=os.getenv("CHAT_MEMORY_DB", _DEFAULT_MEMORY_DB))
_embedding_model: Optional[MistralAIEmbeddings] = None
_llm: Optional[ChatGroq] = None
_vectorstore_cache: Dict[str, Chroma] = {}
_bm25_cache: Dict[tuple, Any] = {}

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful AI assistant. Use ONLY the provided context to answer the question. "
        "If the answer is not in the context, say: 'I could not find the answer in the given documents'",
    ),
    (
        "human",
        "Recent Conversation:\n{chat_history}\n\nContext:\n{context}\n\nQuestion: {question}",
    ),
])


def _get_models():
    global _embedding_model, _llm
    if _embedding_model is None:
        _embedding_model = MistralAIEmbeddings()
    if _llm is None:
        _llm = ChatGroq(
            model=os.getenv("CHAT_MODEL", "openai/gpt-oss-120b"),
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
        )
    return _embedding_model, _llm


def _resolve_db_dir(db_dir: Optional[str]) -> str:
    if not db_dir or (_IS_VERCEL and db_dir == "chroma_db"):
        return _DEFAULT_DB_DIR
    return db_dir


def _db_exists(db_dir: str) -> bool:
    return os.path.isdir(db_dir) and os.path.exists(os.path.join(db_dir, "chroma.sqlite3"))


def _get_vectorstore(db_dir: str) -> Chroma:
    if not _db_exists(db_dir):
        raise HTTPException(status_code=404, detail=f"Chroma database not found at '{db_dir}'.")
    if db_dir not in _vectorstore_cache:
        emb, _ = _get_models()
        _vectorstore_cache[db_dir] = Chroma(persist_directory=db_dir, embedding_function=emb)
    return _vectorstore_cache[db_dir]


def _invalidate_cache(db_dir: str) -> None:
    _vectorstore_cache.pop(db_dir, None)
    stale_keys = [k for k in _bm25_cache if k[0] == db_dir]
    for k in stale_keys:
        _bm25_cache.pop(k, None)


# --- Request / Response Schemas ---
class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    document_name: str = ""


class ChatRequest(BaseModel):
    session_id: str
    question: str = Field(..., min_length=1)
    db_dir: str = _DEFAULT_DB_DIR
    search_type: str = "hybrid"
    filter_key: Optional[str] = None
    filter_value: Optional[str] = None


# --- Endpoints ---
@app.get("/api/health")
def health(db_dir: str = _DEFAULT_DB_DIR):
    resolved = _resolve_db_dir(db_dir)
    ready = _db_exists(resolved)
    doc_count = len(list_indexed_documents(_get_vectorstore(resolved))) if ready else 0
    return {"status": "ok", "db_ready": ready, "db_dir": resolved, "doc_count": doc_count}


@app.get("/api/documents")
def get_documents(db_dir: str = _DEFAULT_DB_DIR):
    resolved = _resolve_db_dir(db_dir)
    if not _db_exists(resolved):
        return {"db_ready": False, "documents": []}
    vs = _get_vectorstore(resolved)
    docs = list_indexed_documents(vs)
    return {"db_ready": True, "documents": docs}


@app.post("/api/ingest")
async def ingest_pdfs(
    files: List[UploadFile] = File(...),
    db_dir: str = Form(_DEFAULT_DB_DIR),
    append: bool = Form(False),
):
    if not files:
        raise HTTPException(status_code=400, detail="No PDF files provided.")

    resolved_dir = _resolve_db_dir(db_dir)
    temp_dir = Path(_DEFAULT_TEMP_DIR)
    temp_dir.mkdir(parents=True, exist_ok=True)
    all_docs = []
    uploaded_names: List[str] = []

    try:
        for up_file in files:
            safe_name = Path(up_file.filename or "document.pdf").name
            if not safe_name.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {safe_name}")

            temp_path = temp_dir / safe_name
            content = await up_file.read()
            temp_path.write_bytes(content)

            try:
                loader = PyPDFLoader(str(temp_path))
                docs = loader.load()
                tag_document_metadata(docs, safe_name)
                docs = [d for d in docs if d.page_content.strip()]
                all_docs.extend(docs)
                uploaded_names.append(safe_name)
            finally:
                if temp_path.exists():
                    temp_path.unlink()

        if not all_docs:
            raise HTTPException(status_code=400, detail="No extractable text found in uploaded PDF(s).")

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_documents(all_docs)

        emb, _ = _get_models()
        _invalidate_cache(resolved_dir)

        if not append and os.path.exists(resolved_dir):
            try:
                existing_vs = Chroma(persist_directory=resolved_dir, embedding_function=emb)
                existing_vs.delete_collection()
            except Exception:
                try:
                    shutil.rmtree(resolved_dir)
                except Exception:
                    pass

        Chroma.from_documents(
            documents=chunks,
            embedding=emb,
            persist_directory=resolved_dir,
        )
        _invalidate_cache(resolved_dir)
        catalog = list_indexed_documents(_get_vectorstore(resolved_dir))
        return {
            "status": "indexed",
            "uploaded_files": uploaded_names,
            "chunks_added": len(chunks),
            "documents": catalog,
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {exc}") from exc


@app.get("/api/sessions")
def list_sessions(limit: int = 30):
    return {"sessions": _memory_store.list_sessions(limit=limit)}


@app.post("/api/sessions")
def create_session(payload: CreateSessionRequest):
    sid = _memory_store.create_session(title=payload.title, document_name=payload.document_name)
    return {"session": _memory_store.get_session(sid)}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    sess = _memory_store.get_session(session_id)
    if not sess:
        raise HTTPException(status_code=404, detail="Session not found.")
    return {"session": sess, "messages": _memory_store.get_messages(session_id)}


@app.post("/api/sessions/{session_id}/clear")
def clear_session(session_id: str):
    if not _memory_store.get_session(session_id):
        raise HTTPException(status_code=404, detail="Session not found.")
    _memory_store.clear_session(session_id)
    return {"status": "cleared", "session": _memory_store.get_session(session_id)}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    _memory_store.delete_session(session_id)
    return {"status": "deleted"}


def _to_float(val: Any, default: float = 0.0) -> float:
    try:
        if val in (None, "", "N/A", "nan"):
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _to_int(val: Any, default: int = 0) -> int:
    try:
        if val in (None, "", "N/A"):
            return default
        return int(float(val))
    except (TypeError, ValueError):
        return default


@app.get("/api/evaluations")
def list_evaluations():
    runs_path = Path("results/runs.csv")
    if not runs_path.exists():
        return {"runs": []}

    with runs_path.open("r", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))

    runs = []
    for r in raw_rows:
        runs.append({
            "label": r.get("label", ""),
            "timestamp": r.get("timestamp", ""),
            "split": r.get("split", "dev"),
            "search_type": r.get("search_type", "mmr"),
            "n_questions": _to_int(r.get("n_questions")),
            "n_errors": _to_int(r.get("n_errors")),
            "mean_latency": _to_float(r.get("mean_latency")),
            "mean_hit_rate": _to_float(r.get("mean_hit_rate")),
            "mean_mrr": _to_float(r.get("mean_mrr")),
            "correct_refusal_rate": _to_float(r.get("correct_refusal_rate")),
            "false_refusal_rate": _to_float(r.get("false_refusal_rate")),
            "mean_faithfulness": _to_float(r.get("mean_faithfulness")),
            "mean_answer_relevancy": _to_float(r.get("mean_answer_relevancy")),
            "mean_context_precision": _to_float(r.get("mean_context_precision")),
            "mean_context_recall": _to_float(r.get("mean_context_recall")),
            "k": _to_int(r.get("k"), 4),
            "chunk_size": _to_int(r.get("chunk_size"), 1000),
            "chat_model": r.get("chat_model", ""),
            "judge_model": r.get("judge_model", ""),
        })
    return {"runs": runs}


@app.get("/api/evaluations/{label}")
def get_evaluation_detail(label: str):
    safe_label = Path(label).name
    detail_path = Path("results") / f"{safe_label}_per_question.csv"
    if not detail_path.exists():
        raise HTTPException(status_code=404, detail=f"Per-question results not found for '{safe_label}'.")

    with detail_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    questions = []
    for r in rows:
        questions.append({
            "id": r.get("id", ""),
            "question": r.get("question", ""),
            "type": r.get("type", ""),
            "split": r.get("split", ""),
            "latency_seconds": _to_float(r.get("latency_seconds")),
            "hit_rate": None if r.get("hit_rate") in ("N/A", "", None) else _to_float(r.get("hit_rate")),
            "mrr": None if r.get("mrr") in ("N/A", "", None) else _to_float(r.get("mrr")),
            "refusal_detected": str(r.get("refusal_detected", "")).lower() == "true",
            "source_pages": json.loads(r.get("source_pages") or "[]"),
            "retrieved_pages": json.loads(r.get("retrieved_pages") or "[]"),
            "error": r.get("error", ""),
        })
    return {"label": safe_label, "questions": questions}


@app.post("/api/chat")
def chat(payload: ChatRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    resolved_dir = _resolve_db_dir(payload.db_dir)
    vs = _get_vectorstore(resolved_dir)
    _, llm = _get_models()

    doc_filter = (
        {payload.filter_key: payload.filter_value}
        if payload.filter_key and payload.filter_value
        else None
    )
    mode = payload.search_type if payload.search_type in ("hybrid", "mmr", "similarity") else "hybrid"

    cached_bm25 = None
    if mode == "hybrid":
        cache_key = (resolved_dir, payload.filter_key or "", payload.filter_value or "")
        if cache_key not in _bm25_cache:
            _bm25_cache[cache_key] = build_bm25_retriever_from_chroma(
                vs, k=10, doc_filter=doc_filter
            )
        cached_bm25 = _bm25_cache[cache_key]

    retriever = build_retriever(
        vectorstore=vs,
        retrieval_mode=mode,
        k=4,
        fetch_k=10,
        doc_filter=doc_filter,
        bm25_retriever=cached_bm25,
    )
    history = _memory_store.get_messages(payload.session_id)
    pipeline = Pipeline(retriever=retriever, llm=llm, prompt_template=PROMPT_TEMPLATE)
    result = pipeline.answer(question, chat_history=history)

    if result.get("error"):
        raise HTTPException(status_code=500, detail=result["error"])

    answer = result["answer"]
    stored_sources = result.get("source_docs") or result["contexts"]

    _memory_store.add_message(payload.session_id, "user", question)
    _memory_store.add_message(
        payload.session_id,
        "assistant",
        answer,
        sources=stored_sources,
    )
    updated_session = _memory_store.get_session(payload.session_id)

    return {
        "answer": answer,
        "is_refusal": refusal_detected(answer),
        "source_docs": stored_sources,
        "latency_seconds": result.get("latency_seconds", 0.0),
        "session": updated_session,
    }
