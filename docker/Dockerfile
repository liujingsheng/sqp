# stock-quant-predict Docker 部署
FROM python:3.11-slim

WORKDIR /app

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Python依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 项目文件
COPY . .

# 初始化数据库
RUN python3 api/database.py

# 端口
EXPOSE 18099

# 启动
CMD ["python3", "api/server.py"]
