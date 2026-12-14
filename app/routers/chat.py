"""问答接口：普通一次性回答 + SSE 流式回答。"""
import json
from typing import List, Optional

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from .. import db
from ..config import settings
from ..llm import Message, get_llm_service
from ..rag import RAGService
from ..schemas import ChatRequest, ChatResponse, Source
from ..vectorstore import get_vector_store

router = APIRouter()


@router.post("", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    result = RAGService().answer(req.question, req.session_id)
    return ChatResponse(**result)


@router.post("/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    store = get_vector_store()
    llm = get_llm_service()

    session_id = RAGService._ensure_session(req.session_id)
    history = _load_history(session_id)
    contexts = store.search(req.question)
    messages = RAGService._build_messages(req.question, history, contexts)

    _save_user_message(session_id, req.question)

    def event_stream():
        full_answer: List[str] = []
        for delta in llm.chat_stream(messages):
            full_answer.append(delta)
            payload = json.dumps({"delta": delta}, ensure_ascii=False)
            yield f"data: {payload}\n\n"

        answer_text = "".join(full_answer)
        _save_assistant_message(session_id, answer_text, contexts)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# ---- 历史与落库（与 RAGService 保持一致）----
def _load_history(session_id: int) -> List[Message]:
    limit = settings.history_turns * 2
    with db.get_conn() as conn:
        rows = conn.execute(
            """SELECT role, content FROM messages
               WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
            (session_id, limit),
        ).fetchall()
    rows = list(reversed(rows))
    return [{"role": r["role"], "content": r["content"]} for r in rows]


def _save_user_message(session_id: int, question: str) -> None:
    with db.get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (session_id, "user", question, None),
        )


def _save_assistant_message(
    session_id: int, answer_text: str, contexts: list[dict]
) -> None:
    sources_json = json.dumps(contexts, ensure_ascii=False)
    with db.get_conn() as conn:
        conn.execute(
            "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
            (session_id, "assistant", answer_text, sources_json),
        )
