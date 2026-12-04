"""Build a ChromaDB vector store from a single PDF with standardized doc metadata."""
import os
import shutil
from dotenv import load_dotenv

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_mistralai import MistralAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest_docs import tag_document_metadata

load_dotenv()

PDF_PATH = "document_loaders/deeplearning.pdf"
PERSIST_DIR = "chroma_db"


def main():
    loader = PyPDFLoader(PDF_PATH)
    docs = loader.load()
    tag_document_metadata(docs, PDF_PATH)
    docs = [doc for doc in docs if doc.page_content.strip()]
    print(f"Loaded {len(docs)} valid pages after cleaning")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks")

    embedding_model = MistralAIEmbeddings()
    if os.path.exists(PERSIST_DIR):
        try:
            existing_vs = Chroma(persist_directory=PERSIST_DIR, embedding_function=embedding_model)
            existing_vs.delete_collection()
        except Exception:
            try:
                shutil.rmtree(PERSIST_DIR)
            except Exception as exc:
                print(f"Warning: failed to clear old DB directory: {exc}")

    Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=PERSIST_DIR,
    )
    print(f"Successfully persisted Chroma DB at '{PERSIST_DIR}'")


if __name__ == "__main__":
    main()
