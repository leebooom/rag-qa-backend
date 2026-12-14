"""文本切分：固定字符窗口 + 重叠窗口。

为什么需要重叠：一句话的语义可能被切块边界截断，
相邻块保留一段重叠内容，可以降低关键信息被切断的概率。

面试可追问：切块粒度怎么选？
- 块太大：上下文臃肿、检索不精准、容易超 token；
- 块太小：上下文不完整、回答断章取义；
- 这里用字符数控制，真实项目可按段落 / 句子语义边界切分。
"""
from typing import List


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须在 0 与 chunk_size 之间")

    # 规范化空白：把连续换行/空格压成单个空格，避免块内出现大段空字符
    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    n = len(cleaned)

    while start < n:
        end = min(start + chunk_size, n)
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end == n:
            break
        start = end - overlap  # 滑动步长 = 块长 - 重叠长度

    return chunks
