"""Unit tests for Phase 3 multi-document metadata tagging and scoped retrieval."""
from unittest.mock import MagicMock, patch

from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever

from ingest_docs import make_doc_id, tag_document_metadata
from rag_pipeline import build_bm25_retriever_from_chroma, build_retriever, list_indexed_documents


class _NoopRetriever(BaseRetriever):
    def _get_relevant_documents(self, query: str, *, run_manager):
        return []


class _NoopCompressor(BaseDocumentCompressor):
    def compress_documents(self, documents, query, callbacks=None):
        return list(documents)


def test_tag_document_metadata_sets_doc_id_and_name():
    docs = [Document(page_content="Hello world \ud835", metadata={"page": 0})]
    tagged = tag_document_metadata(docs, "document_loaders/GRU.pdf")

    assert len(tagged) == 1
    assert tagged[0].metadata["doc_name"] == "GRU.pdf"
    assert tagged[0].metadata["doc_id"] == make_doc_id("GRU.pdf")
    assert tagged[0].metadata["source"] == "document_loaders/GRU.pdf"
    # Surrogate cleaned
    tagged[0].page_content.encode("utf-8")


def test_list_indexed_documents_handles_new_and_legacy():
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"doc_id": "gru-123", "doc_name": "GRU.pdf", "source": "GRU.pdf"},
            {"doc_id": "gru-123", "doc_name": "GRU.pdf", "source": "GRU.pdf"},
            {"source": "document_loaders/deeplearning.pdf", "page": 1},
        ]
    }
    catalog = list_indexed_documents(mock_vs)
    assert len(catalog) == 2
    assert catalog[0]["doc_name"] == "deeplearning.pdf"
    assert catalog[0]["filter_key"] == "source"
    assert catalog[1]["doc_name"] == "GRU.pdf"
    assert catalog[1]["filter_key"] == "doc_id"
    assert catalog[1]["filter_value"] == "gru-123"


def test_bm25_and_dense_respect_doc_filter():
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "documents": [
            "GRU gated recurrent unit reset gate",
            "Transformer self-attention multi-head",
        ],
        "metadatas": [
            {"doc_id": "gru-1", "doc_name": "GRU.pdf", "page": 0},
            {"doc_id": "attn-2", "doc_name": "Attention.pdf", "page": 0},
        ],
    }

    bm25 = build_bm25_retriever_from_chroma(mock_vs, k=4, doc_filter={"doc_id": "gru-1"})
    assert len(bm25.docs) == 1
    assert bm25.docs[0].metadata["doc_name"] == "GRU.pdf"

    # Verify filter is forwarded to dense vectorstore.as_retriever
    mock_vs.as_retriever.return_value = _NoopRetriever()
    build_retriever(
        vectorstore=mock_vs,
        retrieval_mode="mmr",
        k=4,
        fetch_k=10,
        doc_filter={"doc_id": "gru-1"},
    )
    _, kwargs = mock_vs.as_retriever.call_args
    assert kwargs["search_kwargs"]["filter"] == {"doc_id": "gru-1"}

    with patch("rag_pipeline.FlashrankRerank", return_value=_NoopCompressor()):
        mock_vs.as_retriever.reset_mock()
        build_retriever(
            vectorstore=mock_vs,
            retrieval_mode="hybrid",
            k=4,
            fetch_k=10,
            doc_filter={"doc_id": "attn-2"},
        )
        _, h_kwargs = mock_vs.as_retriever.call_args
        assert h_kwargs["search_kwargs"]["filter"] == {"doc_id": "attn-2"}
