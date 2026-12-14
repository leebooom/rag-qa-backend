"""全局配置：从环境变量 / .env 文件读取。

面试要点：把可调参数集中到配置层，避免硬编码在业务逻辑里；
不同环境（开发 / 演示 / 生产）只改配置不改代码。
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env", extra="ignore")

    # 大模型
    llm_api_key: str = ""
    llm_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    llm_model: str = "doubao-pro-32k"

    # Embedding
    embedding_api_key: str = ""
    embedding_base_url: str = "https://ark.cn-beijing.volces.com/api/v3"
    embedding_model: str = "doubao-embedding-text-240715"
    embedding_dim: int = 1024

    # RAG 检索
    top_k: int = 4
    score_threshold: float = 0.35
    chunk_size: int = 300
    chunk_overlap: int = 60
    history_turns: int = 3

    # 存储与服务
    db_path: str = "data/rag.db"
    host: str = "0.0.0.0"
    port: int = 8000

    @property
    def db_file(self) -> Path:
        return BASE_DIR / self.db_path


settings = Settings()
