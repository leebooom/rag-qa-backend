"""pytest 公共夹具：每个测试使用独立临时数据库，并重置单例。"""
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db, embeddings, vectorstore  # noqa: E402
from app.config import settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_db():
    tmp_dir = Path(tempfile.mkdtemp())
    settings.db_path = str(tmp_dir / "test.db")
    db.init_db()

    # 重置全局单例，避免测试间共享内存向量
    vectorstore._store = None
    embeddings._service = None
    yield
