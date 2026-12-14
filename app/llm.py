"""大模型客户端（OpenAI 兼容协议）。

- 配置 API Key 后，可接入豆包、通义、DeepSeek 等兼容接口；
- 未配置时进入本地兜底模式，返回演示文本，保证流程和测试能跑通。

面试要点：对话消息是一个带 role 的列表，system 设定角色与约束，
user / assistant 交替构成多轮上下文；温度、最大 token 等参数在这里统一控制。
"""
from typing import Dict, Iterator, List, Optional

from .config import settings

Message = Dict[str, str]


class LLMService:
    def __init__(self) -> None:
        self.use_api = bool(settings.llm_api_key)
        self._client = None
        if self.use_api:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
            )

    def chat(self, messages: List[Message]) -> str:
        if not self.use_api:
            return self._fallback(messages)

        resp = self._client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.3,
        )
        return resp.choices[0].message.content or ""

    def chat_stream(self, messages: List[Message]) -> Iterator[str]:
        if not self.use_api:
            yield self._fallback(messages)
            return

        stream = self._client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            temperature=0.3,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta

    @staticmethod
    def _fallback(messages: List[Message]) -> str:
        last_user = next(
            (m["content"] for m in reversed(messages) if m["role"] == "user"),
            "",
        )
        return (
            "【本地演示模式：未配置大模型 API Key】\n"
            f"你问的是：{last_user}\n"
            "配置 .env 中的 LLM_API_KEY 后，这里会返回基于检索资料生成的回答。"
        )


_service: Optional[LLMService] = None


def get_llm_service() -> LLMService:
    global _service
    if _service is None:
        _service = LLMService()
    return _service
