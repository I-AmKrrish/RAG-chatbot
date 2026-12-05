"""Unit tests for the DocMind FastAPI backend (api.py)."""
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

import api
from chat_memory import ChatMemoryStore


def test_session_endpoints(tmp_path, monkeypatch):
    test_store = ChatMemoryStore(db_path=str(tmp_path / "api_chat.db"))
    monkeypatch.setattr(api, "_memory_store", test_store)

    client = TestClient(api.app)

    # Create session
    res = client.post("/api/sessions", json={"title": "Test Thread", "document_name": "GRU.pdf"})
    assert res.status_code == 200
    sid = res.json()["session"]["id"]

    # List sessions
    list_res = client.get("/api/sessions")
    assert list_res.status_code == 200
    assert len(list_res.json()["sessions"]) == 1

    # Get session
    get_res = client.get(f"/api/sessions/{sid}")
    assert get_res.status_code == 200
    assert get_res.json()["messages"] == []

    # Clear & delete session
    assert client.post(f"/api/sessions/{sid}/clear").status_code == 200
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_documents_and_chat_endpoints(tmp_path, monkeypatch):
    test_store = ChatMemoryStore(db_path=str(tmp_path / "api_chat2.db"))
    monkeypatch.setattr(api, "_memory_store", test_store)
    api._bm25_cache.clear()
    api._vectorstore_cache.clear()

    db_dir = tmp_path / "chroma_test"
    db_dir.mkdir()
    (db_dir / "chroma.sqlite3").write_text("", encoding="utf-8")

    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "documents": ["GRU uses reset and update gates."],
        "metadatas": [{"doc_id": "gru-1", "doc_name": "GRU.pdf", "page": 3}],
    }
    mock_vs.as_retriever.return_value = MagicMock()

    client = TestClient(api.app)

    with (
        patch.object(api, "_get_vectorstore", return_value=mock_vs),
        patch.object(api, "_get_models", return_value=(MagicMock(), MagicMock())),
        patch.object(api, "build_bm25_retriever_from_chroma", return_value=MagicMock()),
        patch.object(api, "build_retriever", return_value=MagicMock()),
        patch.object(api, "Pipeline") as mock_pipeline_cls,
    ):
        mock_pipeline = MagicMock()
        mock_pipeline.answer.return_value = {
            "answer": "GRU uses reset and update gates.",
            "contexts": ["GRU uses reset and update gates."],
            "source_pages": [4],
            "source_docs": [{"text": "GRU uses reset and update gates.", "doc_name": "GRU.pdf", "page": 4}],
            "latency_seconds": 0.42,
        }
        mock_pipeline_cls.return_value = mock_pipeline

        docs_res = client.get(f"/api/documents?db_dir={db_dir}")
        assert docs_res.status_code == 200
        assert docs_res.json()["db_ready"] is True
        assert docs_res.json()["documents"][0]["doc_name"] == "GRU.pdf"

        sid = test_store.create_session("New Chat")
        chat_res = client.post(
            "/api/chat",
            json={
                "session_id": sid,
                "question": "How do GRUs work?",
                "db_dir": str(db_dir),
                "search_type": "hybrid",
            },
        )
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert body["answer"] == "GRU uses reset and update gates."
        assert body["is_refusal"] is False
        assert body["source_docs"][0]["page"] == 4
        assert body["session"]["title"] == "How do GRUs work?"


def test_evaluation_endpoints():
    client = TestClient(api.app)
    res = client.get("/api/evaluations")
    assert res.status_code == 200
    runs = res.json()["runs"]
    assert len(runs) >= 1
    first_label = runs[0]["label"]

    detail_res = client.get(f"/api/evaluations/{first_label}")
    assert detail_res.status_code == 200
    assert detail_res.json()["label"] == first_label
    assert len(detail_res.json()["questions"]) >= 1
