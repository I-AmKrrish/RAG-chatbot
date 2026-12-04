"""Unit tests for Phase 2 SQLite conversation memory and multi-turn RAG context."""
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from chat_memory import ChatMemoryStore
from rag_pipeline import Pipeline, _build_retrieval_query, format_chat_history


def test_memory_store_session_lifecycle(tmp_path):
    db_file = tmp_path / "test_chat.db"
    store = ChatMemoryStore(db_path=str(db_file))

    sid = store.create_session(title="New Chat", document_name="deeplearning.pdf")
    sessions = store.list_sessions()
    assert len(sessions) == 1
    assert sessions[0]["id"] == sid
    assert sessions[0]["title"] == "New Chat"

    # First user message auto-titles the session
    store.add_message(sid, "user", "What is backpropagation in neural networks?")
    store.add_message(
        sid,
        "assistant",
        "Backpropagation computes gradients via the chain rule.",
        sources=["Chunk A", "Chunk B"],
    )

    updated = store.get_session(sid)
    assert updated["title"] == "What is backpropagation in neural networks?"

    msgs = store.get_messages(sid)
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["sources"] == ["Chunk A", "Chunk B"]

    # Clearing removes messages and resets title
    store.clear_session(sid)
    assert store.get_messages(sid) == []
    assert store.get_session(sid)["title"] == "New Chat"

    # Deleting removes session
    store.delete_session(sid)
    assert store.list_sessions() == []


def test_format_chat_history_bounds_prompt_size():
    assert format_chat_history([]) == "None"

    history = [
        {"role": "user", "content": f"Question {i}"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"Answer {i} " + ("x" * 600)}
        for i in range(12)
    ]
    formatted = format_chat_history(history, max_turns=2, max_chars_per_msg=100)
    lines = formatted.splitlines()
    # max_turns=2 -> 4 messages
    assert len(lines) == 4
    assert "Question 8" in lines[0]
    assert lines[1].endswith("...")
    assert len(lines[1]) <= 120


def test_build_retrieval_query_followup_enrichment():
    history = [
        {"role": "user", "content": "Explain the Adam optimizer."},
        {"role": "assistant", "content": "Adam combines momentum and RMSProp."},
    ]
    enriched = _build_retrieval_query("Tell me more about that", history)
    assert "Explain the Adam optimizer." in enriched
    assert "Tell me more about that" in enriched

    standalone = "What is the architecture of a convolutional neural network in Chapter 5?"
    assert _build_retrieval_query(standalone, history) == standalone


def test_pipeline_answer_with_chat_history():
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Adam uses adaptive learning rates.", metadata={"page": 4})
    ]
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="It adapts per-parameter learning rates.")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Use ONLY the provided context."),
        ("human", "Recent Conversation:\n{chat_history}\n\nContext:\n{context}\n\nQuestion: {question}"),
    ])

    pipeline = Pipeline(retriever=mock_retriever, llm=mock_llm, prompt_template=prompt)
    history = [
        {"role": "user", "content": "Explain the Adam optimizer."},
        {"role": "assistant", "content": "Adam is an optimization algorithm."},
    ]

    res = pipeline.answer("How does it work?", chat_history=history)
    assert res["answer"] == "It adapts per-parameter learning rates."
    assert res["source_pages"] == [5]

    # Retrieval received enriched query
    called_query = mock_retriever.invoke.call_args[0][0]
    assert "Explain the Adam optimizer." in called_query

    # LLM prompt received recent conversation
    prompt_val = mock_llm.invoke.call_args[0][0]
    prompt_text = prompt_val.to_string()
    assert "Explain the Adam optimizer." in prompt_text
