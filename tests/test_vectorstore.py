"""向量存储与检索测试（本地兜底 embedding 模式）。"""
from app import db
from app.vectorstore import get_vector_store


def _seed_chunks(store):
    with db.get_conn() as conn:
        venv_id = conn.execute(
            "INSERT INTO documents (source, title) VALUES (?, ?)", ("venv.md", "venv")
        ).lastrowid
        fastapi_id = conn.execute(
            "INSERT INTO documents (source, title) VALUES (?, ?)", ("fastapi.md", "fastapi")
        ).lastrowid

    store.add_chunks(
        [
            {
                "doc_id": venv_id,
                "source": "venv.md",
                "chunk_index": 0,
                "content": "使用 python -m venv .venv 创建虚拟环境，激活后再安装项目依赖。",
            },
            {
                "doc_id": fastapi_id,
                "source": "fastapi.md",
                "chunk_index": 0,
                "content": "FastAPI 使用 uvicorn 启动服务，--reload 参数仅用于开发环境。",
            },
        ]
    )


def test_search_hits_relevant_chunk():
    store = get_vector_store()
    _seed_chunks(store)

    results = store.search("如何创建虚拟环境 venv", top_k=2, score_threshold=0.0)
    assert results, "应至少检索到一条结果"
    top = results[0]
    assert top["source"] == "venv.md"
    assert "venv" in top["content"]
    assert 0.0 <= top["score"] <= 1.0


def test_threshold_filters_results():
    store = get_vector_store()
    _seed_chunks(store)

    results = store.search("虚拟环境", top_k=2, score_threshold=0.999)
    assert results == []


def test_empty_store_returns_empty():
    store = get_vector_store()
    assert store.search("任意问题") == []
