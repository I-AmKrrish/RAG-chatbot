import hashlib
import os
import re
import shutil
from pathlib import Path
from dotenv import load_dotenv

# LangChain components
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

PERSIST_DIR = "chroma_db"
DOCS_FOLDERS = ["claude_docs", "document_loaders"]

def clean_text(text):
    if not text:
        return ""
    return text.encode("utf-8", errors="surrogatepass").decode("utf-8", errors="ignore")


def make_doc_id(source_name: str) -> str:
    """Create a deterministic, readable doc_id from a filename or path."""
    stem = Path(source_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "-", stem).strip("-") or "doc"
    digest = hashlib.sha1(source_name.encode("utf-8")).hexdigest()[:6]
    return f"{slug[:32]}-{digest}"


def tag_document_metadata(docs, source_path: str):
    """Attach standardized source, doc_id, and doc_name metadata to loaded documents."""
    normalized = Path(source_path).as_posix()
    doc_name = Path(source_path).name
    doc_id = make_doc_id(doc_name)
    for doc in docs:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["source"] = normalized
        doc.metadata["doc_id"] = doc_id
        doc.metadata["doc_name"] = doc_name
    return docs

def load_documents():
    documents = []
    
    for folder in DOCS_FOLDERS:
        folder_path = Path(folder)
        if not folder_path.exists():
            print(f"Folder '{folder}' does not exist, skipping.")
            continue
            
        print(f"Scanning folder '{folder}'...")
        
        # Recurse and find files
        for file_path in folder_path.rglob("*"):
            if not file_path.is_file():
                continue
                
            suffix = file_path.suffix.lower()
            
            # Load PDFs
            if suffix == ".pdf":
                print(f"Loading PDF: {file_path}")
                try:
                    loader = PyPDFLoader(str(file_path))
                    pdf_docs = loader.load()
                    tag_document_metadata(pdf_docs, str(file_path))
                    documents.extend(pdf_docs)
                except Exception as e:
                    print(f"Error loading PDF {file_path}: {e}")
                    
            # Load Markdown / Text files
            elif suffix in [".md", ".txt"]:
                # Skip helper notes or script files if any
                if file_path.name in ["notes.txt", "requirements.txt"]:
                    continue
                print(f"Loading Text/Markdown: {file_path}")
                try:
                    loader = TextLoader(str(file_path), encoding="utf-8")
                    text_docs = loader.load()
                    tag_document_metadata(text_docs, str(file_path))
                    documents.extend(text_docs)
                except Exception as e:
                    print(f"Error loading text/markdown {file_path}: {e}")
                    
    return documents

def main():
    print("Starting document ingestion process...")
    
    # 1. Load all documents
    docs = load_documents()
    # Filter out empty page contents
    docs = [d for d in docs if d.page_content.strip()]
    print(f"\nLoaded total of {len(docs)} documents/pages.")
    
    if not docs:
        print("No documents loaded. Ingestion cancelled.")
        return
        
    # 2. Split documents into chunks
    print("Splitting documents into chunks...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100
    )
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    
    # 3. Create or rebuild Chroma DB safely (avoid Windows SQLite file lock errors)
    embedding_model = MistralAIEmbeddings()
    if os.path.exists(PERSIST_DIR):
        print(f"Clearing old vector collection at '{PERSIST_DIR}'...")
        try:
            existing_vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embedding_model)
            existing_vs.delete_collection()
        except Exception:
            try:
                shutil.rmtree(PERSIST_DIR)
            except Exception as e:
                print(f"Warning: Failed to clear old DB directory: {e}. Attempting to overwrite.")

    print("Creating new Chroma vector store...")
    
    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=PERSIST_DIR
        )
        print(f"Successfully created and persisted Chroma DB at '{PERSIST_DIR}'.")
    except Exception as e:
        print(f"Error creating vector store: {e}")

if __name__ == "__main__":
    main()
