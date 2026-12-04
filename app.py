import html
import os
import shutil
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate

from rag_pipeline import (
    Pipeline,
    build_bm25_retriever_from_chroma,
    build_retriever,
    list_indexed_documents,
)
from chat_memory import ChatMemoryStore
from ingest_docs import tag_document_metadata

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(page_title="RAG Chatbot", page_icon="🤖", layout="wide")

# --- Custom Premium CSS Styling ---
st.markdown("""
    <style>
    /* Main background and font styling */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
    }
    
    /* Sidebar styling override */
    section[data-testid="stSidebar"] {
        background-color: #1E293B !important;
        border-right: 1px solid #334155;
    }
    
    /* Input elements style */
    div[data-baseweb="input"] {
        background-color: #0F172A !important;
        border: 1px solid #475569 !important;
        border-radius: 8px !important;
    }
    
    /* Modern chat bubbles */
    .user-bubble {
        background: linear-gradient(135deg, #2563EB, #1D4ED8);
        color: white;
        padding: 14px 18px;
        border-radius: 16px 16px 2px 16px;
        margin: 10px 0;
        max-width: 80%;
        margin-left: auto;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    .ai-bubble {
        background-color: #1E293B;
        color: #E2E8F0;
        padding: 14px 18px;
        border-radius: 16px 16px 16px 2px;
        margin: 10px 0;
        max-width: 80%;
        border: 1px solid #334155;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
    }
    
    /* Buttons */
    .stButton>button {
        width: 100%;
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease;
    }
    
    /* Custom status badge */
    .status-badge {
        background-color: #059669;
        color: white;
        padding: 4px 12px;
        border-radius: 50px;
        font-size: 0.75rem;
        font-weight: bold;
        display: inline-block;
        margin-top: 5px;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to clean text data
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

# --- SIDEBAR INTERFACE ---
with st.sidebar:
    st.title("🤖 Rag chatbot")
    if st.button("+ New Chat", type="secondary"):
        new_id = memory_store.create_session(
            title="New Chat", document_name=st.session_state.document_name
        )
        st.session_state.session_id = new_id
        st.session_state.messages = []
        st.rerun()

    # Persistent Chat History Thread Selector
    sessions = memory_store.list_sessions(limit=30)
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
        selected_id = st.selectbox(
            "Chat History",
            options=session_ids,
            index=current_idx,
            format_func=lambda sid: session_labels.get(sid, sid),
        )
        if selected_id != st.session_state.session_id:
            st.session_state.session_id = selected_id
            st.session_state.messages = memory_store.get_messages(selected_id)
            st.rerun()
        
    st.markdown("---")
    
    # DB Directory text input
    db_directory = st.text_input("Database Directory", value="chroma_db")

    # Retrieval Engine switcher
    retrieval_mode = st.radio(
        "Retrieval Engine",
        options=["Hybrid + Re-ranking", "Standard MMR"],
        index=0,
        help="Hybrid combines BM25 keyword search, Chroma vector search, and local FlashRank cross-encoder re-ranking.",
    )
    
    # File Uploader (supports multi-PDF batch uploads)
    uploaded_files = st.file_uploader(
        "Upload Knowledge Source",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    append_mode = st.checkbox(
        "Append to existing library",
        value=False,
        help="Add uploaded PDFs to the current database instead of replacing it.",
    )
    
    # Side-by-side action buttons
    col1, col2 = st.columns(2)
    with col1:
        process_btn = st.button("⚡ Process", type="primary", use_container_width=True)
    with col2:
        load_btn = st.button("📂 Load DB", type="secondary", use_container_width=True)
        
    st.markdown("---")

    # Document-level Knowledge Scope Filter
    selected_doc_filter = None
    active_vectorstore = None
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
            if selected_scope != "All Documents":
                match = next(d for d in indexed_docs if d["doc_name"] == selected_scope)
                selected_doc_filter = {match["filter_key"]: match["filter_value"]}
        
    # Status Indicators
    st.markdown("### System Status")
    if st.session_state.db_ready:
        st.markdown(f'<div class="status-badge">● READY</div>', unsafe_allow_html=True)
        st.caption(f"Active file: `{st.session_state.document_name}`")
    else:
        st.markdown(f'<div class="status-badge" style="background-color: #DC2626;">● NO DATABASE</div>', unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    c_clear, c_del = st.columns(2)
    with c_clear:
        if st.button("🗑️ Clear chat", use_container_width=True):
            memory_store.clear_session(st.session_state.session_id)
            st.session_state.messages = []
            st.rerun()
    with c_del:
        if st.button("✖ Delete thread", use_container_width=True):
            memory_store.delete_session(st.session_state.session_id)
            remaining = memory_store.list_sessions(limit=1)
            if remaining:
                st.session_state.session_id = remaining[0]["id"]
                st.session_state.messages = memory_store.get_messages(st.session_state.session_id)
            else:
                st.session_state.session_id = memory_store.create_session(title="New Chat")
                st.session_state.messages = []
            st.rerun()

    st.caption("Powered by Groq + Mistral AI Embeddings + ChromaDB")

# --- MAIN CHAT INTERFACE ---
# Title Banner
st.markdown("<h2 style='color: #F8FAFC; margin-bottom: 0;'>RAG Knowledge Agent</h2>", unsafe_allow_html=True)
st.caption("Ask questions directly against your uploaded vector database contexts.")

# Handle DB Processing Trigger
if uploaded_files and process_btn:
    with st.spinner(f"Indexing {len(uploaded_files)} PDF(s) to database..."):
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
                    # Safely clear previous vectors without deleting locked sqlite files on Windows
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

# Render Chat History or Empty State Dashboard
if st.session_state.db_ready:
    # Set up retriever (reusing cached vectorstore and BM25 index)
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

    # Dynamic Chat Container
    chat_container = st.container()
    with chat_container:
        for idx, msg in enumerate(st.session_state.messages):
            safe_content = html.escape(msg["content"]).replace("\n", "<br>")
            if msg["role"] == "user":
                st.markdown(f'<div class="user-bubble">{safe_content}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="ai-bubble"><b>RAG Response:</b><br>{safe_content}</div>', unsafe_allow_html=True)
                # Expandable sources directly attached underneath the specific response block
                if "sources" in msg:
                    with st.expander("📄 View verified context references", expanded=False):
                        for s_idx, source in enumerate(msg["sources"]):
                            if isinstance(source, dict):
                                doc_lbl = source.get("doc_name", "Document")
                                page_lbl = source.get("page", "?")
                                text_lbl = source.get("text", "")
                                st.markdown(f"**Chunk {s_idx + 1} — `{doc_lbl}` (p. {page_lbl}):**\n```\n{text_lbl}\n```")
                            else:
                                st.markdown(f"**Chunk {s_idx + 1}:**\n```\n{source}\n```")

    # Fixed bottom chat input form interface
    if query := st.chat_input("Type a message to Rag..."):
        pipeline = Pipeline(retriever=retriever, llm=llm, prompt_template=prompt_template)
        with st.spinner("Searching documents and generating response..."):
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
    # Beautiful empty placeholder landing layout
    st.markdown("<br>" * 3, unsafe_allow_html=True)
    st.info("👋 Workspace Idle. To start, please upload a knowledge book PDF or load an existing path vector index via the sidebar panels.")