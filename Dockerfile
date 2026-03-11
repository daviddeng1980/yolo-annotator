FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --break-system-packages

# 复制应用文件
COPY . .

# 创建必要目录
RUN mkdir -p uploads annotations yolo_export logs

# 暴露端口
EXPOSE 5000

# 启动命令
CMD ["python", "app.py"]
