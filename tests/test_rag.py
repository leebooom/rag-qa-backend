"""RAG 主流程测试（本地兜底 LLM 模式）。"""
import pytest

from app import db
from app.rag import get_rag_service
from app.vectorstore import get_vector_store


def _seed():
    store = get_vector_store()
    with db.get_conn() as conn:
        doc_id = conn.execute(
            "INSERT INTO documents (source, title) VALUES (?, ?)", ("rag.md", "rag")
        ).lastrowid
    store.add_chunks(
        [
            {
                "doc_id": doc_id,
                "source": "rag.md",
                "chunk_index": 0,
                "content": "RAG 先检索知识库，再把检索结果交给大模型生成回答，降低编造事实的概率。",
            }
        ]
    )


def test_answer_returns_structure():
    _seed()
    service = get_rag_service()
    result = service.answer("什么是 RAG")

    assert isinstance(result["session_id"], int)
    assert isinstance(result["answer"], str)
    assert result["answer"]
    assert isinstance(result["sources"], list)
    if result["sources"]:
        top = result["sources"][0]
        assert {"chunk_id", "source", "score", "content"} <= set(top.keys())


def test_history_is_persisted():
    _seed()
    service = get_rag_service()
    first = service.answer("第一个问题")
    second = service.answer("第二个问题", session_id=first["session_id"])

    history = service._load_history(second["session_id"])
    assert len(history) == 4  # 两轮问答
    assert history[0]["role"] == "user"


def test_empty_question_raises():
    service = get_rag_service()
    with pytest.raises(ValueError):
        service.answer("   ")
