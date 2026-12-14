"""会话管理接口：创建会话、会话列表、历史消息。"""
import json
from typing import List, Optional

from fastapi import APIRouter, HTTPException

from .. import db
from ..schemas import MessageOut, SessionCreate, Source

router = APIRouter()


@router.post("", response_model=dict)
def create_session(payload: SessionCreate) -> dict:
    with db.get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO sessions (title) VALUES (?)", (payload.title,)
        )
        return {"id": int(cur.lastrowid), "title": payload.title}


@router.get("", response_model=List[dict])
def list_sessions() -> List[dict]:
    with db.get_conn() as conn:
        rows = conn.execute(
            "SELECT id, title, created_at FROM sessions ORDER BY id DESC"
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/{session_id}/messages", response_model=List[MessageOut])
def list_messages(session_id: int) -> List[MessageOut]:
    with db.get_conn() as conn:
        exists = conn.execute(
            "SELECT id FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if exists is None:
            raise HTTPException(status_code=404, detail="会话不存在")

        rows = conn.execute(
            "SELECT role, content, sources FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()

    result: List[MessageOut] = []
    for row in rows:
        sources: List[Source] = []
        if row["sources"]:
            raw = json.loads(row["sources"])
            sources = [Source(**item) for item in raw]
        result.append(MessageOut(role=row["role"], content=row["content"], sources=sources))
    return result
