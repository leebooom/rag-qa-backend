"""轻量向量库：基于 NumPy 的余弦相似度检索。

数据结构：
- chunks：文本块列表，每项含 id / source / chunk_index / content
- matrix：与 chunks 对齐的向量矩阵（已 L2 归一化）

检索流程：query 转向量 → 与矩阵做点积（归一化后点积 = 余弦相似度）
→ 按分数降序 → 过滤低于阈值的结果 → 返回 topK。

为什么这里可以手写：知识库规模小，暴力检索足够快；
面试时说明数据量增大后可替换为 FAISS / Milvus / Pgvector 等专业向量库。
"""
from typing import Dict, List, Optional

import numpy as np

from . import db
from .config import settings
from .embeddings import get_embedding_service


class VectorStore:
    def __init__(self) -> None:
        self._chunks: List[Dict] = []
        self._matrix: Optional[np.ndarray] = None
        self._embedding = get_embedding_service()

    def load_from_db(self) -> None:
        """启动时从 SQLite 读取全部文本块并重建向量矩阵。"""
        with db.get_conn() as conn:
            rows = conn.execute(
                "SELECT id, doc_id, source, chunk_index, content FROM chunks ORDER BY id"
            ).fetchall()

        self._chunks = [dict(row) for row in rows]
        if self._chunks:
            texts = [c["content"] for c in self._chunks]
            self._matrix = self._embedding.embed_texts(texts)
        else:
            self._matrix = np.zeros((0, settings.embedding_dim), dtype=np.float32)

    def add_chunks(self, chunk_rows: List[Dict]) -> None:
        """把新切块写入内存与 SQLite，并补充对应向量。"""
        if not chunk_rows:
            return
        texts = [row["content"] for row in chunk_rows]
        new_vectors = self._embedding.embed_texts(texts)

        with db.get_conn() as conn:
            for row in chunk_rows:
                conn.execute(
                    """INSERT INTO chunks (doc_id, source, chunk_index, content)
                       VALUES (:doc_id, :source, :chunk_index, :content)""",
                    row,
                )
            # 回填自增 id
            saved = conn.execute(
                "SELECT id, source, chunk_index, content FROM chunks ORDER BY id DESC LIMIT ?",
                (len(chunk_rows),),
            ).fetchall()

        saved = [dict(r) for r in reversed(saved)]
        self._chunks.extend(saved)
        self._matrix = (
            new_vectors
            if self._matrix is None or len(self._matrix) == 0
            else np.vstack([self._matrix, new_vectors])
        )

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[Dict]:
        top_k = top_k or settings.top_k
        score_threshold = (
            settings.score_threshold if score_threshold is None else score_threshold
        )

        if not self._chunks or self._matrix is None or len(self._matrix) == 0:
            return []

        query_vec = self._embedding.embed_texts([query])[0]
        # 归一化向量的点积即余弦相似度，范围 [-1, 1]
        scores = self._matrix @ query_vec

        order = np.argsort(-scores)[:top_k]
        results: List[Dict] = []
        for idx in order:
            score = float(scores[idx])
            if score < score_threshold:
                continue
            chunk = self._chunks[int(idx)]
            results.append(
                {
                    "chunk_id": chunk["id"],
                    "source": chunk["source"],
                    "chunk_index": chunk["chunk_index"],
                    "score": round(score, 4),
                    "content": chunk["content"],
                }
            )
        return results

    def stats(self) -> Dict:
        return {"documents": self._document_count(), "chunks": len(self._chunks)}

    def _document_count(self) -> int:
        with db.get_conn() as conn:
            return conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]


_store: Optional[VectorStore] = None


def get_vector_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store
