"""切块逻辑单元测试。"""
import pytest

from app.chunker import split_text


def test_split_into_chunks_within_size():
    text = "".join(f"句子{i}。" for i in range(100))
    chunks = split_text(text, chunk_size=50, overlap=10)
    assert len(chunks) > 1
    assert all(len(c) <= 50 for c in chunks)


def test_chunks_have_overlap():
    text = "abcdefghijklmnopqrstuvwxyz"
    chunks = split_text(text, chunk_size=10, overlap=3)
    assert len(chunks) >= 2
    # 相邻块尾部与下一块头部应有重叠字符
    assert chunks[0][-3:] == chunks[1][:3]


def test_empty_text_returns_empty():
    assert split_text("   \n\t ", chunk_size=20, overlap=5) == []


def test_invalid_params_raise():
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=0, overlap=0)
    with pytest.raises(ValueError):
        split_text("abc", chunk_size=10, overlap=10)
