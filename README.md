# RAG 问答后端（纯 Python 手写实现）

一个不依赖 Dify 等低代码平台的 RAG（检索增强生成）后端示例：文档加载 → 切块 → Embedding 向量化 → 向量检索 → 上下文拼接 → 大模型生成 → 引用来源回传。适合作为 AI 应用开发实习岗位的项目作品。

## 技术栈

- Web 框架：FastAPI + Uvicorn
- 大模型 / Embedding：OpenAI 兼容协议客户端（可接 DeepSeek、通义、豆包、硅基流动等）
- 向量运算：NumPy 手写余弦相似度（未使用 FAISS）
- 存储：SQLite（文档块、会话、消息）
- 容器化：Dockerfile + docker-compose.yml
- 测试：pytest

## 功能清单

- 知识库灌入：支持 txt / md / pdf，目录批量导入与单文件上传
- 文本切块：固定字符窗口 + 重叠窗口，参数可配置
- 向量检索：余弦相似度 topK，相似度阈值过滤，返回来源与分数
- 多轮对话：按会话保存历史，注入最近 N 轮上下文
- 可控生成：系统 Prompt 约束模型只依据资料回答、标注引用来源、资料不足时明确拒答
- 两种回答接口：普通一次性回答、SSE 流式输出
- 效果评测：脚本统计检索召回命中率，输出每题命中来源供人工核对

## 目录结构

```
rag-qa-backend/
├── app/
│   ├── main.py            # FastAPI 入口，启动时加载知识库
│   ├── config.py          # 环境变量与可调参数
│   ├── db.py              # SQLite 连接与建表
│   ├── schemas.py         # 请求 / 响应模型
│   ├── loader.py          # 文档加载与清洗
│   ├── chunker.py         # 文本切块
│   ├── embeddings.py      # Embedding 服务（API / 本地兜底）
│   ├── vectorstore.py     # 向量存储与余弦检索
│   ├── llm.py             # 大模型客户端
│   ├── rag.py             # RAG 主流程
│   └── routers/           # 会话 / 文档 / 聊天接口
├── data/knowledge/        # 样例知识库文档
├── scripts/eval.py         # 召回命中率评测
├── tests/                  # pytest 用例
├── docs/architecture.md     # 架构与数据流说明
└── docs/interview.md        # 面试追问与回答口径
```

## 快速开始

### 0. 配置环境变量

复制 `.env.example` 为 `.env`，填入大模型与 Embedding 的 API Key。项目当前使用 DeepSeek 对话 + 硅基流动 bge-m3 向量，示例：

```env
LLM_API_KEY=你的DeepSeek密钥
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-flash

EMBEDDING_API_KEY=你的硅基流动密钥
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DIM=1024
```

> `.env` 已在 `.gitignore` 中，不会上传仓库；仓库只保留 `.env.example` 模板。
> 不填 Key 也能启动：Embedding 退化为本地词袋兜底向量、LLM 返回演示文本，方便跑通流程和单元测试，但不具备真实语义检索能力。

### 方式一：本地虚拟环境运行

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

接口文档：<http://127.0.0.1:8000/docs>

### 方式二：Docker Compose 运行

```powershell
docker compose up -d --build
```

容器内监听 8000 端口，compose 映射到宿主机 **8001**，接口文档：<http://127.0.0.1:8001/docs>

### 灌入样例知识库

服务启动后，先导入 `data/knowledge` 下的文档（按实际端口选择）：

```powershell
# 本地运行
curl -X POST http://127.0.0.1:8000/documents/ingest-directory

# Docker 运行
curl -X POST http://127.0.0.1:8001/documents/ingest-directory
```

## 接口示例

### 创建会话

```bash
POST /sessions
{ "title": "FastAPI 咨询" }
```

### 普通问答

```bash
POST /chat
{ "session_id": 1, "question": "FastAPI 用什么命令启动服务？" }
```

返回：

```json
{
  "session_id": 1,
  "answer": "FastAPI 通常使用 uvicorn 启动服务，命令形如 [1]……",
  "sources": [
    { "chunk_id": 3, "source": "fastapi-intro.md", "score": 0.71, "content": "……" }
  ]
}
```

### 流式问答

```bash
POST /chat/stream
{ "session_id": 1, "question": "什么是 RAG？" }
```

返回 `text/event-stream`，逐片段推送 `delta`，结束标记为 `[DONE]`。

### 其他接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | /health | 健康检查与知识库统计 |
| GET | /sessions | 会话列表 |
| GET | /sessions/{id}/messages | 某会话历史消息（含引用来源） |
| GET | /documents | 已导入文档列表 |
| POST | /documents/upload | 上传单个文档入库 |

## 可调参数（.env）

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| TOP_K | 检索返回条数 | 4 |
| SCORE_THRESHOLD | 相似度下限，低于则丢弃 | 0.35 |
| CHUNK_SIZE | 单块字符数 | 300 |
| CHUNK_OVERLAP | 相邻块重叠字符数 | 60 |
| HISTORY_TURNS | 注入 Prompt 的历史轮数 | 3 |

## 测试与评测

```powershell
# 单元测试
pytest -q

# 检索召回命中率评测
python scripts/eval.py
```

## 可改进方向

- 检索升级：关键词 + 向量混合检索、接入 rerank 重排模型
- 存储升级：向量迁移到 FAISS / Milvus / Pgvector，支持更大规模知识库
- 生成优化：Prompt 模板管理、按资料类型调整回答结构、回答忠实度自动评分
- 工程化：接口鉴权、调用日志与耗时监控、镜像推送到镜像仓库
