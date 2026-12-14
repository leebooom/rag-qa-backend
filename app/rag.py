"""RAG 主流程：检索 → 拼接上下文 → 调用大模型 → 落库返回。

完整链路（面试主线）：
1. 读取该会话最近几轮历史，维持多轮上下文；
2. 用问题在向量库中检索 topK 相关文本块；
3. 把检索结果编号拼进系统 Prompt，约束模型只依据资料回答并标注来源；
4. 调用大模型生成回答；
5. 把用户问题与回答（含引用来源）写入 SQLite，返回给接口层。
"""
import json
from typing import Dict, List, Optional

from . import db
from .config import settings
from .llm import Message, get_llm_service
from .vectorstore import get_vector_store


class RAGService:
    def __init__(self) -> None:
        self._store = get_vector_store()
        self._llm = get_llm_service()

    def answer(self, question: str, session_id: Optional[int] = None) -> Dict:
        question = question.strip()
        if not question:
            raise ValueError("问题不能为空")

        session_id = self._ensure_session(session_id)
        history = self._load_history(session_id)
        contexts = self._store.search(question)

        messages = self._build_messages(question, history, contexts)
        answer_text = self._llm.chat(messages)

        self._save_messages(session_id, question, answer_text, contexts)

        return {
            "session_id": session_id,
            "answer": answer_text,
            "sources": contexts,
        }

    # ---- 会话与历史 ----
    @staticmethod
    def _ensure_session(session_id: Optional[int]) -> int:
        with db.get_conn() as conn:
            if session_id is None:
                cur = conn.execute("INSERT INTO sessions (title) VALUES (?)", (None,))
                return int(cur.lastrowid)
            row = conn.execute(
                "SELECT id FROM sessions WHERE id = ?", (session_id,)
            ).fetchone()
            if row is None:
                cur = conn.execute("INSERT INTO sessions (title) VALUES (?)", (None,))
                return int(cur.lastrowid)
            return int(row["id"])

    def _load_history(self, session_id: int) -> List[Message]:
        limit = settings.history_turns * 2
        with db.get_conn() as conn:
            rows = conn.execute(
                """SELECT role, content FROM messages
                   WHERE session_id = ? ORDER BY id DESC LIMIT ?""",
                (session_id, limit),
            ).fetchall()
        rows = list(reversed(rows))
        return [{"role": r["role"], "content": r["content"]} for r in rows]

    # ---- Prompt 组装 ----
    @staticmethod
    def _build_messages(
        question: str, history: List[Message], contexts: List[Dict]
    ) -> List[Message]:
        context_block = RAGService._format_contexts(contexts)
        system_prompt = (
            "你是一个严谨的知识库问答助手。请只根据下面提供的【参考资料】回答用户问题，"
            "不要编造资料中没有的事实。\n"
            "- 引用资料时用 [编号] 标注来源，例如 [1]；\n"
            "- 如果参考资料不足以回答问题，明确说明“资料中暂无相关信息”，不要臆测；\n"
            "- 回答简洁，必要时分点说明。\n\n"
            f"【参考资料】\n{context_block}"
        )

        messages: List[Message] = [{"role": "system", "content": system_prompt}]
        messages.extend(history)
        messages.append({"role": "user", "content": question})
        return messages

    @staticmethod
    def _format_contexts(contexts: List[Dict]) -> str:
        if not contexts:
            return "（未检索到相关资料）"
        lines = [f"[{c['chunk_id']}]（来源：{c['source']}）{c['content']}" for c in contexts]
        return "\n".join(lines)

    # ---- 落库 ----
    @staticmethod
    def _save_messages(
        session_id: int, question: str, answer_text: str, contexts: List[Dict]
    ) -> None:
        sources_json = json.dumps(contexts, ensure_ascii=False)
        with db.get_conn() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
                (session_id, "user", question, None),
            )
            conn.execute(
                "INSERT INTO messages (session_id, role, content, sources) VALUES (?, ?, ?, ?)",
                (session_id, "assistant", answer_text, sources_json),
            )


_service: Optional[RAGService] = None


def get_rag_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService()
    return _service
