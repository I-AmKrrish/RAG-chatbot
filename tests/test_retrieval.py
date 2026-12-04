"""Unit tests for Phase 1 hybrid retrieval (BM25 + Dense + FlashRank reranking)."""
from typing import Callable, List, Optional
from unittest.mock import MagicMock, patch

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.retrievers import BaseRetriever
from langchain_classic.retrievers import EnsembleRetriever

from rag_pipeline import (
    FallbackCompressionRetriever,
    Pipeline,
    build_bm25_retriever_from_chroma,
    build_pipeline,
    build_retriever,
)


class _StubDenseRetriever(BaseRetriever):
    """Deterministic in-memory dense retriever stub for unit testing."""

    docs: List[Document]
    k: int = 10

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> List[Document]:
        return self.docs[: self.k]


class _StubCompressor(BaseDocumentCompressor):
    """Pydantic-valid BaseDocumentCompressor stub for testing ContextualCompressionRetriever."""

    fn: Callable

    def compress_documents(
        self,
        documents: List[Document],
        query: str,
        callbacks=None,
    ) -> List[Document]:
        return self.fn(documents, query)


def _make_mock_vectorstore(n_docs: int = 12) -> MagicMock:
    texts = [
        f"Chunk {i}: deep learning neural network architectures and training."
        for i in range(n_docs)
    ]
    texts[3] = "Chunk 3: Adam optimizer learning rate decay schedule for gradient descent."
    metadatas = [{"page": i} for i in range(n_docs)]

    mock_vs = MagicMock()
    mock_vs.get.return_value = {"documents": texts, "metadatas": metadatas}

    stub_docs = [Document(page_content=texts[i], metadata=metadatas[i]) for i in range(n_docs)]
    mock_vs.as_retriever.side_effect = lambda **kwargs: _StubDenseRetriever(
        docs=stub_docs,
        k=kwargs.get("search_kwargs", {}).get("k", 4),
    )
    return mock_vs


def test_bm25_chunk_parity_and_metadata():
    mock_vs = _make_mock_vectorstore(n_docs=12)
    bm25 = build_bm25_retriever_from_chroma(mock_vs, k=10)

    assert len(bm25.docs) == 12
    for idx, doc in enumerate(bm25.docs):
        assert doc.metadata["page"] == idx
        assert f"Chunk {idx}:" in doc.page_content


def test_bm25_exact_keyword_retrieval():
    mock_vs = _make_mock_vectorstore(n_docs=12)
    bm25 = build_bm25_retriever_from_chroma(mock_vs, k=4)

    results = bm25.invoke("Adam optimizer learning rate decay")
    assert len(results) > 0
    assert results[0].metadata["page"] == 3
    assert "Adam optimizer" in results[0].page_content


def test_ensemble_retriever_fusion():
    mock_vs = _make_mock_vectorstore(n_docs=12)
    bm25 = build_bm25_retriever_from_chroma(mock_vs, k=10)
    dense = mock_vs.as_retriever(search_type="similarity", search_kwargs={"k": 10})

    ensemble = EnsembleRetriever(retrievers=[bm25, dense], weights=[0.5, 0.5])
    assert ensemble.weights == [0.5, 0.5]

    fused = ensemble.invoke("Adam optimizer learning rate decay")
    assert len(fused) > 0
    pages = [int(d.metadata.get("page", 0)) + 1 for d in fused]
    assert all(isinstance(p, int) and p >= 1 for p in pages)
    assert 4 in pages  # 0-indexed page 3 -> 1-indexed page 4


def test_hybrid_retriever_tracer_path():
    mock_vs = _make_mock_vectorstore(n_docs=12)

    with patch("rag_pipeline.FlashrankRerank") as mock_rerank_cls:
        mock_rerank_cls.return_value = _StubCompressor(
            fn=lambda docs, q: list(reversed(docs))[:4]
        )

        retriever = build_retriever(
            vectorstore=mock_vs,
            retrieval_mode="hybrid",
            k=4,
            fetch_k=10,
        )
        assert isinstance(retriever, FallbackCompressionRetriever)
        results = retriever.invoke("Adam optimizer learning rate decay")
        assert len(results) == 4
        assert all("page" in d.metadata for d in results)


def test_flashrank_reranking_depth():
    mock_vs = _make_mock_vectorstore(n_docs=15)

    with patch("rag_pipeline.FlashrankRerank") as mock_rerank_cls:
        captured = {}

        def _fake_compress(docs, query):
            captured["input_count"] = len(docs)
            ordered = sorted(docs, key=lambda d: 0 if d.metadata.get("page") == 3 else 1)
            return ordered[:4]

        mock_rerank_cls.return_value = _StubCompressor(fn=_fake_compress)

        retriever = build_retriever(
            vectorstore=mock_vs,
            retrieval_mode="hybrid",
            k=4,
            fetch_k=10,
        )
        results = retriever.invoke("Adam optimizer")

        mock_rerank_cls.assert_called_once_with(model="ms-marco-TinyBERT-L-2-v2", top_n=4)
        assert captured["input_count"] >= 10
        assert len(results) == 4
        assert results[0].metadata["page"] == 3


def test_reranker_fallback_on_empty_or_failure():
    mock_vs = _make_mock_vectorstore(n_docs=12)

    with patch("rag_pipeline.FlashrankRerank") as mock_rerank_cls:
        def _raise_err(docs, query):
            raise RuntimeError("ONNX runtime failure")

        mock_rerank_cls.return_value = _StubCompressor(fn=_raise_err)

        retriever = build_retriever(
            vectorstore=mock_vs,
            retrieval_mode="hybrid",
            k=4,
            fetch_k=10,
        )
        # Empty query returns [] without crashing
        assert retriever.invoke("") == []
        assert retriever.invoke("   ") == []

        # Failure in FlashRank falls back to raw ensemble top-k
        results = retriever.invoke("neural network architectures")
        assert len(results) == 4
        assert all(isinstance(d, Document) for d in results)


def test_pipeline_hybrid_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-groq-key")
    monkeypatch.setenv("MISTRAL_API_KEY", "test-mistral-key")

    mock_vs = _make_mock_vectorstore(n_docs=12)

    with (
        patch("rag_pipeline.MistralAIEmbeddings"),
        patch("rag_pipeline.Chroma", return_value=mock_vs),
        patch("rag_pipeline.ChatGroq") as mock_groq_cls,
        patch("rag_pipeline.FlashrankRerank") as mock_rerank_cls,
    ):
        mock_rerank_cls.return_value = _StubCompressor(fn=lambda docs, q: docs[:4])

        mock_llm = MagicMock()
        mock_llm.invoke.return_value = MagicMock(content="Adam optimizer uses decay.")
        mock_groq_cls.return_value = mock_llm

        pipeline = build_pipeline(persist_dir=str(tmp_path), search_type="hybrid")
        assert isinstance(pipeline, Pipeline)

        res = pipeline.answer("What is Adam optimizer?")
        assert res["answer"] == "Adam optimizer uses decay."
        assert len(res["contexts"]) == 4
        assert all(p >= 1 for p in res["source_pages"])
