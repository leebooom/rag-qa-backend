# FastAPI 简介

FastAPI 是一个现代、高性能的 Python Web 框架，用于构建 RESTful 接口。
它基于类型注解完成请求参数校验，并自动生成 Swagger 交互式文档，默认地址为 `/docs`。

一个最小接口通过 `@app.get` 或 `@app.post` 装饰器定义，函数返回值会被自动序列化为 JSON。
FastAPI 原生支持异步接口，适合对接大模型流式输出等高 IO 场景。

启动服务通常使用 uvicorn，命令形如 `uvicorn app.main:app --reload`，
其中 `--reload` 仅用于开发环境，代码改动后自动重启服务。
