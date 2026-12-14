"""FastAPI 应用入口。

启动流程：初始化数据库 → 从 SQLite 加载知识库并重建向量 → 挂载路由。
运行：uvicorn app.main:app --reload
"""
from fastapi import FastAPI

from . import db
from .vectorstore import get_vector_store
from .routers import chat, documents, sessions

app = FastAPI(title="RAG 问答后端", version="1.0.0")


@app.on_event("startup")
def startup() -> None:
    db.init_db()
    get_vector_store().load_from_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "stats": get_vector_store().stats()}


app.include_router(sessions.router, prefix="/sessions", tags=["sessions"])
app.include_router(documents.router, prefix="/documents", tags=["documents"])
app.include_router(chat.router, prefix="/chat", tags=["chat"])
