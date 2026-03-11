# YOLO 图片标注工具 - 部署指南

## 前置要求

- Docker
- Docker Compose

## 快速部署

### 1. 配置 API Key

复制配置模板并填入你的 API Key：

```bash
cp config.json.example config.json
# 编辑 config.json，填入 API Key
```

### 2. 构建并启动

```bash
# 构建镜像并启动容器
docker-compose up -d

# 查看日志
docker-compose logs -f
```

### 3. 访问应用

- HTTP: http://localhost

## 目录结构

部署后会自动创建以下目录：
- `uploads/` - 上传的图片
- `annotations/` - YOLO 标注文件
- `yolo_export/` - 导出数据集
- `logs/` - 日志文件

## 命令

```bash
# 启动
docker-compose up -d

# 停止
docker-compose down

# 重启
docker-compose restart

# 查看日志
docker-compose logs -f app

# 重新构建
docker-compose build --no-cache
```

## 端口

| 服务 | 端口 |
|------|------|
| Nginx HTTP | 80 |
| Nginx HTTPS | 443 |
| Flask (内部) | 5000 |

通过 Nginx 反向代理，只需 80 端口即可访问。

## 数据持久化

所有数据都保存在宿主机目录：
- `./uploads` → 容器 `/app/uploads`
- `./annotations` → 容器 `/app/annotations`
- `./yolo_export` → 容器 `/app/yolo_export`
- `./logs` → 容器 `/app/logs`
