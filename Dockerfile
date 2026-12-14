# 基础镜像：Python 3.10 精简版，和本地虚拟环境版本一致
FROM python:3.10-slim

# 设置工作目录，容器内代码都放在这里
WORKDIR /app

# 先单独复制依赖清单，利用 Docker 层缓存：
# 代码改动不会重新安装依赖，构建更快
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 再复制项目其余代码
COPY . .

# 声明服务端口（仅文档作用，实际映射在 compose 或 -p 参数里做）
EXPOSE 8000

# 启动命令：监听所有网卡的 8000 端口
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]