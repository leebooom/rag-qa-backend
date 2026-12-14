"""Embedding 服务：把文本映射为向量。

两种模式：
1. 配置了 API Key：调用兼容 OpenAI 协议的 Embedding 接口（语义向量）。
2. 未配置 Key：退化为本地哈希词袋向量，只用于跑通流程和单元测试，
   不具备真实语义检索能力（README 与面试中都要说明这一点）。

面试要点：embedding 模型把文本压缩成固定维度的稠密向量，
语义相近的文本向量距离更近；检索时用向量相似度代替关键词匹配。
"""
import hashlib
from typing import List

import numpy as np

from .config import settings


class EmbeddingService:
    def __init__(self) -> None:
        self.use_api = bool(settings.embedding_api_key)
        self._client = None
        if self.use_api:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.embedding_api_key,
                base_url=settings.embedding_base_url,
            )

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, settings.embedding_dim), dtype=np.float32)

        if self.use_api:
            vectors = self._embed_via_api(texts)
        else:
            vectors = self._embed_local(texts)

        return self._normalize(vectors)

    # ---- API 模式 ----
    def _embed_via_api(self, texts: List[str]) -> np.ndarray:
        batch_size = 32
        rows: List[List[float]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self._client.embeddings.create(
                model=settings.embedding_model, input=batch
            )
            rows.extend(item.embedding for item in resp.data)
        return np.asarray(rows, dtype=np.float32)

    # ---- 本地兜底模式 ----
    def _embed_local(self, texts: List[str]) -> np.ndarray:
        dim = settings.embedding_dim
        matrix = np.zeros((len(texts), dim), dtype=np.float32)

        for row, text in enumerate(texts):
            tokens = _tokenize(text)
            for tok in tokens:
                # 稳定哈希：同一字符串永远落到同一索引
                digest = hashlib.md5(tok.encode("utf-8")).hexdigest()
                idx = int(digest[:8], 16) % dim
                matrix[row, idx] += 1.0
        return matrix

    @staticmethod
    def _normalize(matrix: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (matrix / norms).astype(np.float32)


def _tokenize(text: str) -> List[str]:
    """简单分词：单字 + 相邻双字，兼容中英文。"""
    chars = [ch for ch in text if not ch.isspace()]
    tokens = list(chars)
    tokens.extend("".join(pair) for pair in zip(chars, chars[1:]))
    return tokens


_service: EmbeddingService | None = None


def get_embedding_service() -> EmbeddingService:
    global _service
    if _service is None:
        _service = EmbeddingService()
    return _service
