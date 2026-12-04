import html
import os
import shutil
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_groq import ChatGroq
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from rag_pipeline import (
    Pipeline,
    build_bm25_retriever_from_chroma,
    build_retriever,
    list_indexed_documents,
)
from chat_memory import ChatMemoryStore
from ingest_docs import tag_document_metadata
from metrics_deterministic import refusal_detected

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="DocMind — Editorial Research Workspace",
    page_icon="📖",
    layout="wide",
)

# --- DESIGN.md Editorial Research Workspace Styling ---
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Primary Workspace Canvas & Typography */
    .stApp {
        background-color: #0B1120;
        color: #F1F5F9;
        font-family: 'Inter', sans-serif;
    }

    .main .block-container {
        max-width: 860px;
        padding-top: 1.5rem;
        padding-bottom: 5rem;
    }

    /* Left Workspace Rail (Sidebar) */
    section[data-testid="stSidebar"] {
        background-color: #111827 !important;
        border-right: 1px solid #293548;
    }

    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #F1F5F9;
        font-family: 'Inter', sans-serif;
    }

    /* Form Inputs & Selectboxes */
    div[data-baseweb="input"],
    div[data-baseweb="select"] > div {
        background-color: #1E293B !important;
        border: 1px solid #293548 !important;
        border-radius: 6px !important;
        color: #F1F5F9 !important;
    }

    /* Top Context Bar */
    .top-context-bar {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        background-color: #111827;
        border: 1px solid #293548;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 20px;
    }

    .top-context-title {
        font-size: 15px;
        font-weight: 600;
        color: #F1F5F9;
        margin: 0;
    }

    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        align-items: center;
    }

    .context-pill {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 500;
        color: #F1F5F9;
        background-color: #1E293B;
        border: 1px solid #293548;
        border-radius: 9999px;
        padding: 4px 10px;
    }

    .context-pill-cobalt {
        color: #3B82F6;
    }

    .context-pill-emerald {
        color: #10B981;
    }

    /* Message Stream */
    .user-bubble {
        background-color: #1D4ED8;
        color: #FFFFFF;
        font-family: 'Inter', sans-serif;
        font-size: 15px;
        line-height: 1.6;
        padding: 12px 16px;
        border-radius: 16px 16px 4px 16px;
        margin: 12px 0;
        max-width: 72%;
        margin-left: auto;
    }

    .ai-bubble {
        background-color: #131C2E;
        color: #F1F5F9;
        font-family: 'Inter', sans-serif;
        font-size: 15px;
        line-height: 1.6;
        padding: 16px 20px;
        border-radius: 8px;
        margin: 12px 0 8px 0;
        border: 1px solid #293548;
        border-left: 3px solid #3B82F6;
    }

    .ai-bubble.refusal {
        border-left: 3px solid #F59E0B;
    }

    .ai-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 8px;
        font-size: 12px;
        font-weight: 500;
    }

    .ai-label {
        color: #3B82F6;
        letter-spacing: 0.2px;
        text-transform: uppercase;
    }

    .refusal-badge {
        font-family: 'Inter', sans-serif;
        font-size: 12px;
        font-weight: 500;
        color: #FFDDB8;
        background-color: #472A00;
        border: 1px solid #F59E0B;
        border-radius: 6px;
        padding: 2px 8px;
    }

    /* Source Chips */
    .source-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 12px;
    }

    .source-chip {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 500;
        color: #F1F5F9;
        background-color: #1E293B;
        border: 1px solid #293548;
        border-radius: 6px;
        padding: 4px 8px;
    }

    /* Hero Onboarding Card */
    .hero-card {
        background-color: #111827;
        border: 1px solid #293548;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 16px;
    }

    .hero-title {
        font-size: 18px;
        font-weight: 600;
        color: #F1F5F9;
        margin: 0 0 8px 0;
    }

    .hero-body {
        font-size: 15px;
        line-height: 1.6;
        color: #94A3B8;
        margin: 0;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px !important;
        font-family: 'Inter', sans-serif !important;
        font-weight: 500 !important;
        transition: all 120ms ease-out;
    }

    /* Status Badges */
    .status-badge-ready {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 500;
        background-color: #003824;
        color: #6FFBBE;
        border: 1px solid #10B981;
        padding: 4px 10px;
        border-radius: 9999px;
        display: inline-block;
    }

    .status-badge-empty {
        font-family: 'JetBrains Mono', monospace;
        font-size: 12px;
        font-weight: 500;
        background-color: #68000A;
        color: #FFDAD7;
        border: 1px solid #EF4444;
        padding: 4px 10px;
        border-radius: 9999px;
        display: inline-block;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }
    </style>
""", unsafe_allow_html=True)


def clean_text(text):
    return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")


# --- Resource Caching ---
@st.cache_resource
def get_models():
    embedding_model = MistralAIEmbeddings()
    llm = ChatGroq(model="openai/gpt-oss-120b", groq_api_key=os.getenv("GROQ_API_KEY"), temperature=0)
    return embedding_model, llm


@st.cache_resource
def get_memory_store():
    return ChatMemoryStore(db_path="chat_history.db")


@st.cache_resource
def get_vectorstore(persist_dir: str, refresh_token: int):
    _emb, _ = get_models()
    return Chroma(persist_directory=persist_dir, embedding_function=_emb)


@st.cache_data
def get_doc_catalog(persist_dir: str, refresh_token: int):
    vs = get_vectorstore(persist_dir, refresh_token)
    return list_indexed_documents(vs)


@st.cache_resource
def get_bm25_retriever(
    persist_dir: str,
    filter_key: str,
    filter_value: str,
    fetch_k: int,
    refresh_token: int,
):
    vs = get_vectorstore(persist_dir, refresh_token)
    doc_filter = {filter_key: filter_value} if filter_key and filter_value else None
    return build_bm25_retriever_from_chroma(vs, k=fetch_k, doc_filter=doc_filter)


embedding_model, llm = get_models()
memory_store = get_memory_store()

# Initialize session states
if "db_version" not in st.session_state:
    st.session_state.db_version = 0
if "session_id" not in st.session_state:
    existing_sessions = memory_store.list_sessions(limit=1)
    if existing_sessions:
        st.session_state.session_id = existing_sessions[0]["id"]
    else:
        st.session_state.session_id = memory_store.create_session(title="New Chat")
if "messages" not in st.session_state:
    st.session_state.messages = memory_store.get_messages(st.session_state.session_id)
if "db_ready" not in st.session_state:
    st.session_state.db_ready = False
if "document_name" not in st.session_state:
    st.session_state.document_name = "None"
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# --- LEFT WORKSPACE RAIL (Sidebar) ---
with st.sidebar:
    st.markdown("### 📖 DocMind")
    st.caption("Editorial Research Workspace")

    if st.button("+ New Chat", type="primary", use_container_width=True):
        new_id = memory_store.create_session(
            title="New Chat", document_name=st.session_state.document_name
        )
        st.session_state.session_id = new_id
        st.session_state.messages = []
        st.rerun()

    # Persistent Chat History Thread Selector
    sessions = memory_store.list_sessions(limit=30)
    active_thread_title = "New Chat"
    if sessions:
        session_ids = [s["id"] for s in sessions]
        session_labels = {
            s["id"]: f"{s['title']} ({s['updated_at'][:10]})" for s in sessions
        }
        current_idx = (
            session_ids.index(st.session_state.session_id)
            if st.session_state.session_id in session_ids
            else 0
        )
        active_thread_title = sessions[current_idx]["title"]
        selected_id = st.selectbox(
            "Thread History",
            options=session_ids,
            index=current_idx,
            format_func=lambda sid: session_labels.get(sid, sid),
        )
        if selected_id != st.session_state.session_id:
            st.session_state.session_id = selected_id
            st.session_state.messages = memory_store.get_messages(selected_id)
            st.rerun()

    st.markdown("---")
    st.markdown("#### Knowledge Library")

    db_directory = st.text_input("Database Directory", value="chroma_db")

    retrieval_mode = st.radio(
        "Retrieval Engine",
        options=["Hybrid + Re-ranking", "Standard MMR"],
        index=0,
        help="Hybrid combines BM25 keyword search, Chroma vector search, and local FlashRank cross-encoder re-ranking.",
    )

    uploaded_files = st.file_uploader(
        "Upload Knowledge Source",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    append_mode = st.checkbox(
        "Append to library",
        value=False,
        help="Add uploaded PDFs to the current database instead of replacing it.",
    )

    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("⚡ Process", type="primary", use_container_width=True)
    with col2:
        load_btn = st.button("📂 Load DB", type="secondary", use_container_width=True)

    # Document-level Knowledge Scope Filter
    selected_doc_filter = None
    selected_scope_label = "All Documents"
    active_vectorstore = None
    indexed_docs = []
    if st.session_state.db_ready and os.path.exists(os.path.join(db_directory, "chroma.sqlite3")):
        active_vectorstore = get_vectorstore(db_directory, st.session_state.db_version)
        indexed_docs = get_doc_catalog(db_directory, st.session_state.db_version)
        if indexed_docs:
            scope_options = ["All Documents"] + [d["doc_name"] for d in indexed_docs]
            selected_scope = st.selectbox(
                "Knowledge Scope",
                options=scope_options,
                index=0,
                help="Search across the entire library or filter to a single document.",
            )
            selected_scope_label = selected_scope
            if selected_scope != "All Documents":
                match = next(d for d in indexed_docs if d["doc_name"] == selected_scope)
                selected_doc_filter = {match["filter_key"]: match["filter_value"]}

    st.markdown("---")
    st.markdown("#### System Status")
    if st.session_state.db_ready:
        doc_count_txt = f"{len(indexed_docs)} docs indexed" if indexed_docs else st.session_state.document_name
        st.markdown(
            f'<div class="status-badge-ready">● READY · {html.escape(doc_count_txt)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-badge-empty">● NO INDEX LOADED</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    c_clear, c_del = st.columns(2)
    with c_clear:
        if st.button("Clear chat", use_container_width=True):
            memory_store.clear_session(st.session_state.session_id)
            st.session_state.messages = []
            st.rerun()
    with c_del:
        if st.button("Delete thread", use_container_width=True):
            memory_store.delete_session(st.session_state.session_id)
            remaining = memory_store.list_sessions(limit=1)
            if remaining:
                st.session_state.session_id = remaining[0]["id"]
                st.session_state.messages = memory_store.get_messages(st.session_state.session_id)
            else:
                st.session_state.session_id = memory_store.create_session(title="New Chat")
                st.session_state.messages = []
            st.rerun()

    st.caption("ChromaDB · FlashRank · Groq · SQLite")

# --- TOP CONTEXT BAR ---
engine_short = "Hybrid + Re-rank" if retrieval_mode == "Hybrid + Re-ranking" else "Standard MMR"
st.markdown(
    f"""
    <div class="top-context-bar">
        <div class="top-context-title">{html.escape(active_thread_title)}</div>
        <div class="pill-row">
            <span class="context-pill"><span class="context-pill-cobalt">Scope:</span> {html.escape(selected_scope_label)}</span>
            <span class="context-pill"><span class="context-pill-emerald">Engine:</span> {html.escape(engine_short)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Handle DB Processing Trigger
if uploaded_files and process_btn:
    with st.spinner(f"Parsing, chunking, and indexing {len(uploaded_files)} PDF(s)..."):
        try:
            temp_dir = "temp_uploads"
            os.makedirs(temp_dir, exist_ok=True)
            all_docs = []
            uploaded_names = []

            for up_file in uploaded_files:
                temp_pdf_path = os.path.join(temp_dir, up_file.name)
                with open(temp_pdf_path, "wb") as f:
                    f.write(up_file.getbuffer())

                loader = PyPDFLoader(temp_pdf_path)
                docs = loader.load()
                tag_document_metadata(docs, up_file.name)
                docs = [doc for doc in docs if doc.page_content.strip()]
                all_docs.extend(docs)
                uploaded_names.append(up_file.name)
                os.remove(temp_pdf_path)

            if not all_docs:
                st.error("No extractable text found in the uploaded PDF(s).")
            else:
                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
                chunks = splitter.split_documents(all_docs)

                if not append_mode and os.path.exists(db_directory):
                    try:
                        existing_vs = Chroma(persist_directory=db_directory, embedding_function=embedding_model)
                        existing_vs.delete_collection()
                    except Exception:
                        try:
                            shutil.rmtree(db_directory)
                        except Exception:
                            pass

                Chroma.from_documents(
                    documents=chunks,
                    embedding=embedding_model,
                    persist_directory=db_directory,
                )

                st.session_state.db_ready = True
                st.session_state.db_version += 1
                if len(uploaded_names) == 1 and not append_mode:
                    st.session_state.document_name = uploaded_names[0]
                else:
                    st.session_state.document_name = f"Library ({len(uploaded_names)} added)"
                st.rerun()

        except Exception as e:
            st.error(f"Error indexing: {e}")

# Handle Existing DB Loading Trigger
if load_btn:
    sqlite_path = os.path.join(db_directory, "chroma.sqlite3")
    if os.path.isdir(db_directory) and os.path.exists(sqlite_path):
        st.session_state.db_ready = True
        st.session_state.db_version += 1
        st.session_state.document_name = "Loaded from Local Path"
        st.rerun()
    else:
        st.sidebar.error("Valid Chroma database not found at that directory!")

# --- MAIN WORKSPACE ---
if st.session_state.db_ready:
    vectorstore = active_vectorstore or get_vectorstore(db_directory, st.session_state.db_version)
    mode_key = "hybrid" if retrieval_mode == "Hybrid + Re-ranking" else "mmr"
    cached_bm25 = None
    if mode_key == "hybrid":
        fkey, fval = next(iter(selected_doc_filter.items())) if selected_doc_filter else ("", "")
        cached_bm25 = get_bm25_retriever(
            db_directory, fkey, fval, 10, st.session_state.db_version
        )
    retriever = build_retriever(
        vectorstore=vectorstore,
        retrieval_mode=mode_key,
        k=4,
        fetch_k=10,
        doc_filter=selected_doc_filter,
        bm25_retriever=cached_bm25,
    )

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful AI assistant. Use ONLY the provided context to answer the question. If the answer is not in the context, say: 'I could not find the answer in the given documents'"),
        ("human", "Recent Conversation:\n{chat_history}\n\nContext:\n{context}\n\nQuestion: {question}")
    ])

    # Onboarding Hero & Starter Chips when thread is empty
    if not st.session_state.messages:
        st.markdown(
            """
            <div class="hero-card">
                <h2 class="hero-title">Strictly Grounded Document Research</h2>
                <p class="hero-body">
                    Every DocMind answer is synthesized exclusively from your indexed PDF chunks with verifiable
                    page citations. Out-of-domain queries trigger a strict boundary refusal instead of guessing.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            if st.button("Summarize main architecture", use_container_width=True):
                st.session_state.pending_prompt = "Summarize the main architecture described in the documents."
        with s_col2:
            if st.button("Key equations & definitions", use_container_width=True):
                st.session_state.pending_prompt = "List the key equations or formal definitions in the documents."
        with s_col3:
            if st.button("Compare core concepts", use_container_width=True):
                st.session_state.pending_prompt = "Compare the core concepts discussed across the indexed documents."

    # Message Stream
    for msg in st.session_state.messages:
        safe_content = html.escape(msg["content"]).replace("\n", "<br>")
        if msg["role"] == "user":
            st.markdown(f'<div class="user-bubble">{safe_content}</div>', unsafe_allow_html=True)
        else:
            is_refusal = refusal_detected(msg["content"])
            bubble_cls = "ai-bubble refusal" if is_refusal else "ai-bubble"
            header_html = (
                '<div class="ai-header">'
                '<span class="refusal-badge">Strict Refusal · Out of Domain</span>'
                "</div>"
                if is_refusal
                else '<div class="ai-header"><span class="ai-label">DocMind · Grounded Answer</span></div>'
            )
            st.markdown(
                f'<div class="{bubble_cls}">{header_html}{safe_content}</div>',
                unsafe_allow_html=True,
            )

            if "sources" in msg and msg["sources"]:
                n_chunks = len(msg["sources"])
                with st.expander(f"Verified Sources ({n_chunks} chunks)", expanded=False):
                    chips = []
                    for source in msg["sources"]:
                        if isinstance(source, dict):
                            d_lbl = html.escape(str(source.get("doc_name", "Document")))
                            p_lbl = html.escape(str(source.get("page", "?")))
                            chips.append(f'<span class="source-chip">{d_lbl} · p. {p_lbl}</span>')
                    if chips:
                        st.markdown(
                            f'<div class="source-chip-row">{"".join(chips)}</div>',
                            unsafe_allow_html=True,
                        )
                    for s_idx, source in enumerate(msg["sources"]):
                        if isinstance(source, dict):
                            doc_lbl = source.get("doc_name", "Document")
                            page_lbl = source.get("page", "?")
                            text_lbl = source.get("text", "")
                            st.markdown(f"**Chunk {s_idx + 1} · `{doc_lbl}` · Page {page_lbl}**\n```\n{text_lbl}\n```")
                        else:
                            st.markdown(f"**Chunk {s_idx + 1}:**\n```\n{source}\n```")

    # Handle chat input or starter-chip prompt
    typed_query = st.chat_input("Ask a grounded question across your PDFs (Enter to send)...")
    query = typed_query or st.session_state.pending_prompt
    if query:
        st.session_state.pending_prompt = None
        pipeline = Pipeline(retriever=retriever, llm=llm, prompt_template=prompt_template)
        with st.spinner(f"Retrieving via {engine_short} and generating grounded answer..."):
            result = pipeline.answer(query, chat_history=st.session_state.messages)

        if result.get("error"):
            st.error(f"Error generating response: {result['error']}")
        else:
            stored_sources = result.get("source_docs") or result["contexts"]
            memory_store.add_message(st.session_state.session_id, "user", query)
            memory_store.add_message(
                st.session_state.session_id,
                "assistant",
                result["answer"],
                sources=stored_sources,
            )
            st.session_state.messages.append({"role": "user", "content": query})
            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": stored_sources,
            })
            st.rerun()
else:
    st.markdown(
        """
        <div class="hero-card">
            <h2 class="hero-title">Workspace Idle — Load or Index a Knowledge Source</h2>
            <p class="hero-body">
                Upload one or more PDFs in the left workspace rail and click <b>⚡ Process</b>, or click
                <b>📂 Load DB</b> to connect to an existing ChromaDB index (e.g., <code>chroma_db</code>).
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
