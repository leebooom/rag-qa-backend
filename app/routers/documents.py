"""知识库文档接口：批量灌入目录、上传单文件、查看文档列表。"""
from pathlib import Path
from typing import Dict, List

from fastapi import APIRouter, HTTPException, UploadFile

from .. import db
from ..chunker import split_text
from ..config import settings
from ..loader import SUPPORTED_SUFFIX, load_directory, load_file
from ..vectorstore import get_vector_store

router = APIRouter()

KNOWLEDGE_DIR = settings.db_file.parent / "knowledge"


@router.post("/ingest-directory", response_model=dict)
def ingest_directory() -> dict:
    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    documents = load_directory(KNOWLEDGE_DIR)
    ingested = 0
    for doc in documents:
        _ingest_document(doc)
        ingested += 1
    return {"ingested": ingested, "stats": get_vector_store().stats()}


@router.post("/upload", response_model=dict)
def upload_document(file: UploadFile) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIX:
        raise HTTPException(status_code=400, detail=f"仅支持 {SUPPORTED_SUFFIX}")

    KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)
    target = KNOWLEDGE_DIR / (file.filename or "upload.txt")
    target.write_bytes(file.file.read())

    doc = load_file(target)
    _ingest_document(doc)
    return {"source": doc["source"], "stats": get_vector_store().stats()}


@router.get("", response_model=List[dict])
def list_documents() -> List[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT id, source, title, created_at FROM documents ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def _ingest_document(doc: Dict) -> None:
    """解析文档 → 切块 → 写入 documents / chunks → 补充向量。"""
    chunks = split_text(doc["text"], settings.chunk_size, settings.chunk_overlap)
    if not chunks:
        return

    with db.get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO documents (source, title) VALUES (?, ?)",
            (doc["source"], doc["title"]),
        )
        doc_id = int(cur.lastrowid)

    chunk_rows = [
        {
            "doc_id": doc_id,
            "source": doc["source"],
            "chunk_index": idx,
            "content": piece,
        }
        for idx, piece in enumerate(chunks)
    ]
    get_vector_store().add_chunks(chunk_rows)
