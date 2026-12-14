"""请求 / 响应数据结构（Pydantic 模型）。"""
from typing import List, Optional

from pydantic import BaseModel


class SessionCreate(BaseModel):
    title: Optional[str] = None


class Source(BaseModel):
    chunk_id: int
    source: str
    score: float
    content: str


class MessageOut(BaseModel):
    role: str
    content: str
    sources: List[Source] = []


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[int] = None


class ChatResponse(BaseModel):
    session_id: int
    answer: str
    sources: List[Source] = []
