# YOLO Image Annotator

一个基于 AI 的图片标注工具，用于生成 YOLO 格式的训练数据集。

## 功能特性

- 📤 图片上传（拖拽或选择）
- 🤖 AI 自动识别并生成 YOLO 标注
- ✏️ 手动编辑/修正标注
- 📦 批量处理
- 📥 导出 YOLO 格式文件

## 环境要求

- Python 3.8+
- Flask
- Anthropic API Key (Claude)

## 安装

```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或: venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

## 配置

设置环境变量：

```bash
# Linux/Mac
export ANTHROPIC_API_KEY="your-api-key"
export ANTHROPIC_BASE_URL="https://hone.vvvv.ee"  # 可选：使用代理

# Windows
set ANTHROPIC_API_KEY=your-api-key
```

或创建 `.env` 文件：

```
ANTHROPIC_API_KEY=sk-xxx
ANTHROPIC_BASE_URL=https://hone.vvvv.ee
```

## 运行

```bash
python app.py
```

访问 http://localhost:5000

## YOLO 标注格式

导出的 `.txt` 文件格式：
```
<class_id> <x_center> <y_center> <width> <height>
```
所有值为归一化坐标 (0-1)。

## 目录结构

```
yolo-annotator/
├── app.py              # Flask 后端
├── requirements.txt    # Python 依赖
├── static/
│   ├── style.css       # 样式
│   └── script.js       # 前端逻辑
├── templates/
│   └── index.html      # 主页
├── uploads/            # 上传的图片
└── annotations/        # 标注文件
```
