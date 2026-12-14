"""RAG 检索效果评测脚本。

用法：
    python scripts/eval.py

做两件事：
1. 召回命中率：评测集中每道题的相关文档是否进入 topK 检索结果；
2. 打印每题检索到的来源、分数与内容片段，供人工核对回答是否忠于资料。

说明：本脚本只评估检索环节；生成回答的忠实度需要结合人工抽检或
接入评测数据集进一步判断。
"""
import sys
from pathlib import Path

# 把项目根目录加入 import 路径
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import db  # noqa: E402
from app.config import settings  # noqa: E402
from app.loader import load_directory  # noqa: E402
from app.vectorstore import get_vector_store  # noqa: E402

# 评测集：question 问题，source 期望命中的文档名
EVAL_CASES = [
    {"question": "如何创建 Python 虚拟环境", "source": "python-virtualenv.md"},
    {"question": "FastAPI 用什么命令启动服务", "source": "fastapi-intro.md"},
    {"question": "RAG 的检索生成流程分为哪几步", "source": "rag-basics.md"},
    {"question": "虚拟环境激活之后可以做什么", "source": "python-virtualenv.md"},
]


def ensure_knowledge_loaded(store) -> None:
    if store.stats()["chunks"] > 0:
        return
    knowledge_dir = settings.db_file.parent / "knowledge"
    documents = load_directory(knowledge_dir)
    from app.chunker import split_text

    for doc in documents:
        chunks = split_text(doc["text"], settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            continue
        with db.get_conn() as conn:
            cur = conn.execute(
                "INSERT INTO documents (source, title) VALUES (?, ?)",
                (doc["source"], doc["title"]),
            )
            doc_id = int(cur.lastrowid)
        store.add_chunks(
            [
                {"doc_id": doc_id, "source": doc["source"], "chunk_index": i, "content": c}
                for i, c in enumerate(chunks)
            ]
        )


def main() -> None:
    db.init_db()
    store = get_vector_store()
    store.load_from_db()
    ensure_knowledge_loaded(store)

    hit = 0
    print("=" * 70)
    for case in EVAL_CASES:
        results = store.search(case["question"])
        sources = [r["source"] for r in results]
        is_hit = case["source"] in sources
        hit += int(is_hit)

        print(f"问题：{case['question']}")
        print(f"期望来源：{case['source']} | 命中：{'是' if is_hit else '否'}")
        for r in results:
            print(f"  - [{r['score']}] {r['source']}: {r['content'][:40]}...")
        print("-" * 70)

    total = len(EVAL_CASES)
    print(f"召回命中率：{hit}/{total} = {hit / total:.0%}")
    print("提示：接入真实 embedding 模型后，语义检索命中率通常会明显高于本地兜底词袋向量。")


if __name__ == "__main__":
    main()
