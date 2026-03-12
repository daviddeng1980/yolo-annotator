# YOLO 图片标注工具 - Flask 后端

import os
import json
import re
import hashlib
import base64
import requests
from datetime import datetime
from flask import Flask, request, jsonify, send_from_directory, g
from flask_cors import CORS
from werkzeug.utils import secure_filename

app = Flask(__name__)
CORS(app)

# ========== 配置 ==========

CONFIG_FILE = 'config.json'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

# 默认配置
DEFAULT_CONFIG = {
    "paths": {
        "uploads": "uploads",
        "annotations": "annotations",
        "yolo_export": "yolo_export",
        "logs": "logs"
    },
    "log": {
        "enabled": True,
        "filename": "annotations.txt"
    },
    "prompt": {
        "templates": {
            "default": "请分析这张图片，识别以下物体类别：{labels}。返回严格JSON数组格式：[{{\"label\":\"名称\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.4}}]。坐标归一化0-1，中心点格式。无结果返回[]。"
        },
        "model": "abab6.5s-chat"
    },
    "labels": {
        "groups": [
            {"id": "default", "name": "默认组", "icon": "📦"},
            {"id": "vehicle", "name": "车辆", "icon": "🚗"},
            {"id": "person", "name": "行人", "icon": "🚶"}
        ],
        "items": [
            {"id": "person_001", "group_id": "person", "name_cn": "行人", "name_en": "person", "class_id": 0},
            {"id": "car_001", "group_id": "vehicle", "name_cn": "汽车", "name_en": "car", "class_id": 3},
            {"id": "truck_001", "group_id": "vehicle", "name_cn": "卡车", "name_en": "truck", "class_id": 4},
            {"id": "bus_001", "group_id": "vehicle", "name_cn": "公交车", "name_en": "bus", "class_id": 5}
        ]
    },
    "model": {
        "api_key": "",
        "provider": "minimax",
        "model": "abab6.5s-chat",
        "base_url": "https://api.minimax.chat/v1/text/chatcompletion_v2"
    }
}


def load_config():
    """加载配置文件"""
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return DEFAULT_CONFIG.copy()


def save_config(config):
    """保存配置文件"""
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def get_path(key):
    """获取路径配置"""
    config = load_config()
    return config.get('paths', {}).get(key, key)


# 初始化目录
UPLOAD_DIR = get_path('uploads')
ANNOTATION_DIR = get_path('annotations')
YOLO_EXPORT_DIR = get_path('yolo_export')
LOG_DIR = get_path('logs')

for d in [UPLOAD_DIR, ANNOTATION_DIR, YOLO_EXPORT_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)


# ========== 工具函数 ==========

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def encode_image(image_path):
    """图片转 Base64"""
    with open(image_path, 'rb') as f:
        return base64.b64encode(f.read()).decode('utf-8')


def generate_label_id(name_cn, group_id):
    """自动生成 Label ID"""
    prefix = ''.join([c[0] for c in name_cn[:2] if '\u4e00' <= c <= '\u9fff'])
    if not prefix:
        prefix = group_id[:2]
    hash_suffix = hashlib.md5(name_cn.encode()).hexdigest()[:4]
    return f"{prefix.lower()}_{hash_suffix}"


# ========== 日志系统 ==========

def save_log(action, image_info, detail=""):
    """保存操作日志"""
    config = load_config()
    if not config.get('log', {}).get('enabled', True):
        return
    
    log_file = os.path.join(LOG_DIR, config.get('log', {}).get('filename', 'annotations.txt'))
    
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write("=" * 60 + "\n")
        f.write(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"操作: {action}\n")
        if image_info:
            f.write(f"图片: {image_info.get('filename', 'N/A')}\n")
        if detail:
            f.write(f"详情: {detail}\n")
        f.write("\n")


# ========== API 模型调用 ==========

def call_vision_model(image_path, prompt):
    """调用视觉模型"""
    config = load_config()
    model_config = config.get('model', {})
    
    api_key = model_config.get('api_key', '')
    base_url = model_config.get('base_url', '')
    model_name = model_config.get('model', 'abab6.5s-chat')
    
    if not api_key:
        return [], "请先配置 API Key"
    
    img_base64 = encode_image(image_path)
    
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": model_name,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_base64}"}}
            ]
        }]
    }
    
    try:
        response = requests.post(base_url, headers=headers, json=payload, timeout=60)
        
        if response.status_code != 200:
            return [], f"API 错误: {response.status_code}"
        
        result = response.json()
        
        if result.get('base_resp', {}).get('status_code') != 0:
            return [], f"API 错误: {result.get('base_resp', {}).get('status_msg', '')}"
        
        text = result['choices'][0]['message']['content']
        return text, None
        
    except Exception as e:
        return [], str(e)


def parse_detection_result(text):
    """解析检测结果"""
    annotations = []
    
    # 尝试多种方式提取 JSON
    patterns = [
        r'```json\s*(\[.*?\])\s*```',  # markdown json 块
        r'\[.*\]',  # 任意 JSON 数组
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(1))
                if isinstance(data, list) and len(data) > 0:
                    for item in data:
                        ann = {
                            'label': item.get('label', ''),
                            'x_center': float(item.get('x_center', 0)),
                            'y_center': float(item.get('y_center', 0)),
                            'width': float(item.get('width', 0)),
                            'height': float(item.get('height', 0))
                        }
                        annotations.append(ann)
                    break
            except:
                continue
    
    return annotations


def convert_to_yolo(annotations, label_mapping):
    """转换为 YOLO 格式"""
    yolo_lines = []
    
    for ann in annotations:
        label = ann.get('label', '')
        class_id = label_mapping.get(label, -1)
        
        if class_id >= 0:
            line = f"{class_id} {ann['x_center']:.6f} {ann['y_center']:.6f} {ann['width']:.6f} {ann['height']:.6f}"
            yolo_lines.append(line)
    
    return yolo_lines


# ========== 路由 ==========

# 静态文件
@app.route('/static/<path:filename>')
def serve_static(filename):
    return send_from_directory('static', filename)


@app.route('/')
def index():
    return send_from_directory('templates', 'index.html')


@app.route('/demo')
def demo():
    return send_from_directory('templates', 'demo.html')


# ---------- 前端兼容接口 ----------
@app.route('/list_uploads')
def list_uploads():
    """前端兼容：图片列表"""
    images = []
    
    for f in os.listdir(UPLOAD_DIR):
        if allowed_file(f):
            anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(f)[0] + '.txt')
            has_annotation = os.path.exists(anno_file)
            
            anno_count = 0
            if has_annotation:
                with open(anno_file, 'r') as af:
                    anno_count = len(af.readlines())
            
            images.append({
                'filename': f,
                'url': f'/uploads/{f}',
                'has_annotation': has_annotation,
                'annotation_count': anno_count
            })
    
    return jsonify({'images': images, 'total': len(images)})


@app.route('/annotate', methods=['POST'])
def annotate():
    """前端兼容：AI识别"""
    data = request.json
    filename = data.get('filename', '')
    selected_labels = data.get('labels', [])
    
    if not filename:
        return jsonify({'error': 'No filename'}), 400
    
    filepath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    # 构建 prompt
    config = load_config()
    template = config.get('prompt', {}).get('templates', {}).get('default', '')
    
    labels_config = config.get('labels', {})
    label_names = []
    label_mapping = {}
    
    for item in labels_config.get('items', []):
        name = item.get('name_cn', '')
        if name:
            label_names.append(name)
            label_mapping[name] = item.get('class_id', 0)
    
    if selected_labels:
        label_names = [l for l in label_names if l in selected_labels]
    
    labels_text = "、".join(label_names)
    prompt = template.replace("{labels}", labels_text)
    
    # 调用模型
    result_text, error = call_vision_model(filepath, prompt)
    
    if error:
        return jsonify({'error': error}), 500
    
    # 解析结果
    annotations = parse_detection_result(result_text)
    
    # 转换为 YOLO 格式并保存
    yolo_lines = convert_to_yolo(annotations, label_mapping)
    
    anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')
    with open(anno_file, 'w') as f:
        f.write('\n'.join(yolo_lines))
    
    save_log("AI识别", {'filename': filename}, f"识别到 {len(annotations)} 个物体")
    
    return jsonify({
        'success': True,
        'annotations': annotations,
        'yolo_lines': yolo_lines,
        'count': len(annotations)
    })


@app.route('/save_annotation', methods=['POST'])
def save_annotationCompat():
    """前端兼容：保存标注"""
    data = request.json
    filename = data.get('filename', '')
    annotations = data.get('annotations', [])
    
    if not filename:
        return jsonify({'error': 'No filename'}), 400
    
    anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')
    
    with open(anno_file, 'w') as f:
        f.write('\n'.join(annotations))
    
    save_log("保存标注", {'filename': filename}, f"保存了 {len(annotations)} 个标注")
    
    return jsonify({'success': True})


# ---------- 图片上传 ----------
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    files = request.files.getlist('file')
    uploaded = []
    
    for f in files:
        if f and allowed_file(f.filename):
            filename = secure_filename(f.filename)
            filepath = os.path.join(UPLOAD_DIR, filename)
            f.save(filepath)
            uploaded.append({'filename': filename, 'url': f'/uploads/{filename}'})
    
    return jsonify({'files': uploaded, 'count': len(uploaded)})


@app.route('/uploads/<filename>')
def serve_upload(filename):
    return send_from_directory(UPLOAD_DIR, filename)


# ---------- 图片列表 ----------
@app.route('/api/images', methods=['GET'])
def list_images():
    """获取图片列表"""
    images = []
    
    for f in os.listdir(UPLOAD_DIR):
        if allowed_file(f):
            # 检查是否有标注
            anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(f)[0] + '.txt')
            has_annotation = os.path.exists(anno_file)
            
            # 读取标注数量
            anno_count = 0
            if has_annotation:
                with open(anno_file, 'r') as af:
                    anno_count = len(af.readlines())
            
            images.append({
                'filename': f,
                'url': f'/uploads/{f}',
                'has_annotation': has_annotation,
                'annotation_count': anno_count
            })
    
    return jsonify({'images': images, 'total': len(images)})


# ---------- AI 识别 ----------
@app.route('/api/annotate', methods=['POST'])
def annotate_image():
    """AI 识别图片"""
    data = request.json
    filename = data.get('filename', '')
    selected_labels = data.get('labels', [])
    
    if not filename:
        return jsonify({'error': 'No filename'}), 400
    
    filepath = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    # 构建 prompt
    config = load_config()
    template = config.get('prompt', {}).get('templates', {}).get('default', '')
    
    # 获取标签名称
    labels_config = config.get('labels', {})
    label_names = []
    label_mapping = {}
    
    for item in labels_config.get('items', []):
        name = item.get('name_cn', '')
        if name:
            label_names.append(name)
            label_mapping[name] = item.get('class_id', 0)
    
    # 如果指定了标签，只用指定的
    if selected_labels:
        label_names = [l for l in label_names if l in selected_labels]
    
    labels_text = "、".join(label_names)
    
    # 使用 replace 而不是 format，避免花括号冲突
    prompt = template.replace("{labels}", labels_text)
    
    # 调用模型
    result_text, error = call_vision_model(filepath, prompt)
    
    if error:
        return jsonify({'error': error}), 500
    
    # 解析结果
    annotations = parse_detection_result(result_text)
    
    # 转换为 YOLO 格式并保存
    yolo_lines = convert_to_yolo(annotations, label_mapping)
    
    anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')
    with open(anno_file, 'w') as f:
        f.write('\n'.join(yolo_lines))
    
    # 记录日志
    save_log("AI识别", {'filename': filename}, f"识别到 {len(annotations)} 个物体")
    
    return jsonify({
        'success': True,
        'annotations': annotations,
        'yolo_lines': yolo_lines,
        'count': len(annotations)
    })


# ---------- 标注管理 ----------
@app.route('/api/annotations/<filename>', methods=['GET'])
def get_annotation(filename):
    """获取标注"""
    anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')
    
    if not os.path.exists(anno_file):
        return jsonify({'annotations': []})
    
    with open(anno_file, 'r') as f:
        lines = f.readlines()
    
    return jsonify({
        'filename': filename,
        'annotations': [l.strip() for l in lines if l.strip()]
    })


@app.route('/api/annotations/<filename>', methods=['POST'])
def save_annotation(filename):
    """保存标注"""
    data = request.json
    annotations = data.get('annotations', [])
    
    anno_file = os.path.join(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')
    
    with open(anno_file, 'w') as f:
        f.write('\n'.join(annotations))
    
    # 记录日志
    save_log("保存标注", {'filename': filename}, f"保存了 {len(annotations)} 个标注")
    
    return jsonify({'success': True})


# ---------- 导出 ----------
@app.route('/api/export/<filename>')
def export_yolo(filename):
    """导出 YOLO 格式"""
    return send_from_directory(ANNOTATION_DIR, os.path.splitext(filename)[0] + '.txt')


# ---------- 标签管理 ----------
@app.route('/api/labels', methods=['GET'])
def get_labels():
    """获取标签配置"""
    config = load_config()
    return jsonify(config.get('labels', {}))


@app.route('/api/labels', methods=['POST'])
def save_labels():
    """保存标签配置"""
    data = request.json
    config = load_config()
    config['labels'] = data
    save_config(config)
    return jsonify({'success': True})


@app.route('/api/labels/groups', methods=['POST'])
def add_label_group():
    """添加标签组"""
    data = request.json
    config = load_config()
    
    groups = config.get('labels', {}).get('groups', [])
    groups.append({
        'id': data.get('id', ''),
        'name': data.get('name', ''),
        'icon': data.get('icon', '📦')
    })
    
    config.setdefault('labels', {})['groups'] = groups
    save_config(config)
    
    return jsonify({'success': True})


@app.route('/api/labels/items', methods=['POST'])
def add_label():
    """添加标签"""
    data = request.json
    config = load_config()
    
    # 自动生成 ID
    label_id = generate_label_id(data.get('name_cn', ''), data.get('group_id', 'default'))
    
    label_item = {
        'id': label_id,
        'group_id': data.get('group_id', 'default'),
        'name_cn': data.get('name_cn', ''),
        'name_en': data.get('name_en', ''),
        'class_id': data.get('class_id', 0)
    }
    
    items = config.setdefault('labels', {}).setdefault('items', [])
    items.append(label_item)
    
    save_config(config)
    
    return jsonify({'success': True, 'label': label_item})


# ---------- 配置管理 ----------

@app.route('/api/models', methods=['GET'])
def get_models():
    """获取模型列表（前端兼容）"""
    config = load_config()
    model = config.get('model', {})
    
    # 支持多个模型
    models = []
    
    # MiniMax
    models.append({
        'id': 'minimax',
        'name': 'MiniMax (abab6.5s)',
        'provider': 'minimax',
        'api_key': '***' if model.get('api_key') else '',
        'base_url': 'https://api.minimax.chat/v1/text/chatcompletion_v2',
        'model': 'abab6.5s-chat',
        'enabled': True,
        'has_key': bool(model.get('api_key'))
    })
    
    # Kimi
    models.append({
        'id': 'kimi',
        'name': 'Kimi VL',
        'provider': 'moonshot',
        'api_key': '',
        'base_url': 'https://api.moonshot.cn/v1',
        'model': 'kv-m32k',
        'enabled': False,
        'has_key': False
    })
    
    # GPT-4o
    models.append({
        'id': 'gpt4o',
        'name': 'GPT-4o',
        'provider': 'openai',
        'api_key': '',
        'base_url': 'https://api.openai.com/v1',
        'model': 'gpt-4o',
        'enabled': False,
        'has_key': False
    })
    
    # Claude
    models.append({
        'id': 'claude',
        'name': 'Claude 3.5',
        'provider': 'anthropic',
        'api_key': '',
        'base_url': 'https://api.anthropic.com',
        'model': 'claude-3-5-sonnet-20241022',
        'enabled': False,
        'has_key': False
    })
    
    default_model = model.get('provider', 'minimax')
    
    return jsonify({'models': models, 'default': default_model})


@app.route('/api/models', methods=['POST'])
def save_models():
    """保存模型配置"""
    data = request.json
    models = data.get('models', [])
    default_model = data.get('default', 'minimax')
    
    config = load_config()
    
    # 找到默认模型配置并保存
    for m in models:
        if m.get('id') == default_model and m.get('enabled'):
            config['model'] = {
                'api_key': m.get('api_key', ''),
                'provider': m.get('provider', 'minimax'),
                'model': m.get('model', 'abab6.5s-chat'),
                'base_url': m.get('base_url', 'https://api.minimax.chat/v1/text/chatcompletion_v2')
            }
            break
    
    save_config(config)
    return jsonify({'success': True})


@app.route('/api/config', methods=['GET'])
def get_config():
    """获取配置（隐藏 API Key）"""
    config = load_config()
    # 隐藏敏感信息
    if 'model' in config and 'api_key' in config['model']:
        config['model']['api_key'] = '***' if config['model']['api_key'] else ''
    return jsonify(config)


@app.route('/api/config', methods=['POST'])
def save_config_api():
    """保存配置"""
    data = request.json
    save_config(data)
    return jsonify({'success': True})


@app.route('/api/model/test', methods=['POST'])
def test_model():
    """测试模型连接"""
    data = request.json
    api_key = data.get('api_key', '')
    model_name = data.get('model', 'abab6.5s-chat')
    base_url = data.get('base_url', 'https://api.minimax.chat/v1/text/chatcompletion_v2')
    
    if not api_key:
        return jsonify({'success': True, 'message': 'API Key 为空，跳过测试'})
    
    # 测试调用
    url = "https://api.minimax.chat/v1/text/chatcompletion_v2"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "abab6.5s-chat",
        "messages": [{"role": "user", "content": "hi"}]
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=10)
        if response.status_code == 200:
            return jsonify({'success': True, 'message': '连接成功'})
        else:
            return jsonify({'error': f'错误: {response.status_code}'}), 500
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ---------- 日志 ----------
@app.route('/api/logs', methods=['GET'])
def get_logs():
    """获取日志"""
    config = load_config()
    log_file = os.path.join(LOG_DIR, config.get('log', {}).get('filename', 'annotations.txt'))
    
    if not os.path.exists(log_file):
        return jsonify({'logs': ''})
    
    with open(log_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    return jsonify({'logs': content, 'file': log_file})


# ========== 任务管理 ==========

TASKS_DIR = 'tasks'


def init_tasks_dir():
    """初始化任务根目录"""
    os.makedirs(TASKS_DIR, exist_ok=True)


init_tasks_dir()


def create_task_structure(task_name, description=""):
    """创建任务目录结构"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    
    # 创建子目录
    subdirs = ['logs', 'images', 'annotations', 'yolo']
    for subdir in subdirs:
        os.makedirs(os.path.join(task_dir, subdir), exist_ok=True)
    
    # 创建任务信息文件
    task_info = {
        "name": task_name,
        "description": description,
        "created_at": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "images": [],
        "config": {}
    }
    
    task_json_path = os.path.join(task_dir, 'task.json')
    with open(task_json_path, 'w', encoding='utf-8') as f:
        json.dump(task_info, f, ensure_ascii=False, indent=2)
    
    return task_dir


@app.route('/api/tasks', methods=['GET'])
def list_tasks():
    """获取任务列表"""
    tasks = []
    if os.path.exists(TASKS_DIR):
        for task_name in os.listdir(TASKS_DIR):
            task_dir = os.path.join(TASKS_DIR, task_name)
            if os.path.isdir(task_dir):
                task_json = os.path.join(task_dir, 'task.json')
                if os.path.exists(task_json):
                    with open(task_json, 'r', encoding='utf-8') as f:
                        task_info = json.load(f)
                else:
                    task_info = {"name": task_name, "description": "", "images": []}
                
                # 统计图片数量
                images_dir = os.path.join(task_dir, 'images')
                image_count = len([f for f in os.listdir(images_dir) 
                                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp'))]) if os.path.exists(images_dir) else 0
                
                task_info['image_count'] = image_count
                task_info['path'] = task_dir
                tasks.append(task_info)
    
    return jsonify({'tasks': tasks})


@app.route('/api/tasks', methods=['POST'])
def create_task():
    """创建新任务"""
    data = request.json
    task_name = data.get('name', '').strip()
    description = data.get('description', '')
    
    if not task_name:
        return jsonify({'error': '任务名称不能为空'}), 400
    
    # 检查任务是否已存在
    task_dir = os.path.join(TASKS_DIR, task_name)
    if os.path.exists(task_dir):
        return jsonify({'error': '任务已存在'}), 400
    
    try:
        task_dir = create_task_structure(task_name, description)
        
        # 写入日志
        log_file = os.path.join(task_dir, 'logs', 'task.log')
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 任务创建: {task_name}\n")
        
        return jsonify({'success': True, 'task': {'name': task_name, 'path': task_dir}})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/tasks/<task_name>', methods=['GET'])
def get_task(task_name):
    """获取任务详情"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    if not os.path.exists(task_dir):
        return jsonify({'error': '任务不存在'}), 404
    
    task_json = os.path.join(task_dir, 'task.json')
    if os.path.exists(task_json):
        with open(task_json, 'r', encoding='utf-8') as f:
            task_info = json.load(f)
    else:
        task_info = {"name": task_name, "description": "", "images": []}
    
    # 获取图片列表
    images_dir = os.path.join(task_dir, 'images')
    images = []
    if os.path.exists(images_dir):
        for f in os.listdir(images_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
                # 检查是否有标注
                ann_file = os.path.join(task_dir, 'annotations', f.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt'))
                has_annotation = os.path.exists(ann_file)
                images.append({
                    'filename': f,
                    'url': f'/api/tasks/{task_name}/images/{f}',
                    'has_annotation': has_annotation
                })
    
    task_info['images'] = images
    task_info['path'] = task_dir
    
    return jsonify(task_info)


@app.route('/api/tasks/<task_name>/images', methods=['GET'])
def get_task_images(task_name):
    """获取任务图片列表"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    if not os.path.exists(task_dir):
        return jsonify({'error': '任务不存在'}), 404
    
    images_dir = os.path.join(task_dir, 'images')
    images = []
    if os.path.exists(images_dir):
        for f in os.listdir(images_dir):
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp', '.webp')):
                ann_file = os.path.join(task_dir, 'annotations', os.path.splitext(f)[0] + '.txt')
                has_annotation = os.path.exists(ann_file)
                images.append({
                    'filename': f,
                    'url': f'/api/tasks/{task_name}/images/{f}',
                    'has_annotation': has_annotation
                })
    
    return jsonify({'images': images})


@app.route('/api/tasks/<task_name>/images', methods=['POST'])
def upload_task_image(task_name):
    """上传图片到任务"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    if not os.path.exists(task_dir):
        return jsonify({'error': '任务不存在'}), 404
    
    if 'file' not in request.files:
        return jsonify({'error': '没有文件'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '文件名无效'}), 400
    
    if allowed_file(file.filename):
        filename = secure_filename(file.filename)
        images_dir = os.path.join(task_dir, 'images')
        filepath = os.path.join(images_dir, filename)
        file.save(filepath)
        
        # 更新任务信息
        task_json = os.path.join(task_dir, 'task.json')
        if os.path.exists(task_json):
            with open(task_json, 'r', encoding='utf-8') as f:
                task_info = json.load(f)
        else:
            task_info = {"name": task_name, "images": []}
        
        if filename not in task_info.get('images', []):
            task_info.setdefault('images', []).append(filename)
            with open(task_json, 'w', encoding='utf-8') as f:
                json.dump(task_info, f, ensure_ascii=False, indent=2)
        
        # 写入日志
        log_file = os.path.join(task_dir, 'logs', 'task.log')
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 上传图片: {filename}\n")
        
        return jsonify({'success': True, 'filename': filename, 'url': f'/api/tasks/{task_name}/images/{filename}'})
    
    return jsonify({'error': '不支持的文件类型'}), 400


@app.route('/api/tasks/<task_name>/images/<filename>')
def serve_task_image(task_name, filename):
    """提供任务图片"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    images_dir = os.path.join(task_dir, 'images')
    return send_from_directory(images_dir, filename)


@app.route('/api/tasks/<task_name>/annotations/<filename>', methods=['GET'])
def get_task_annotation(task_name, filename):
    """获取任务标注"""
    task_dir = os.path.join(TASKS_DIR, task_name)
    ann_file = os.path.join(task_dir, 'annotations', filename.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt'))
    
    if os.path.exists(ann_file):
        with open(ann_file, 'r') as f:
            content = f.read()
        return jsonify({'annotations': content})
    return jsonify({'annotations': ''})


@app.route('/api/tasks/<task_name>/annotations/<filename>', methods=['POST'])
def save_task_annotation(task_name, filename):
    """保存任务标注"""
    data = request.json
    annotations = data.get('annotations', '')
    
    task_dir = os.path.join(TASKS_DIR, task_name)
    ann_file = os.path.join(task_dir, 'annotations', filename.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt'))
    
    with open(ann_file, 'w') as f:
        f.write(annotations)
    
    # 写入日志
    log_file = os.path.join(task_dir, 'logs', 'task.log')
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] 保存标注: {filename}\n")
    
    return jsonify({'success': True})


@app.route('/api/tasks/<task_name>/annotate', methods=['POST'])
def annotate_task_image(task_name):
    """AI标注任务图片"""
    data = request.json
    filename = data.get('filename')
    labels = data.get('labels', [])
    
    task_dir = os.path.join(TASKS_DIR, task_name)
    image_path = os.path.join(task_dir, 'images', filename)
    
    if not os.path.exists(image_path):
        return jsonify({'error': '图片不存在'}), 404
    
    config = load_config()
    
    # 构建提示词
    label_names = [l.get('name_cn', l.get('name_en', '')) for l in labels]
    prompt_template = config.get('prompt', {}).get('templates', {}).get('default', '')
    prompt = prompt_template.format(labels=', '.join(label_names))
    
    # 调用模型
    result, error = call_vision_model(image_path, prompt)
    
    if error:
        return jsonify({'error': error}), 500
    
    # 解析结果
    annotations = parse_detection_result(result)
    
    # 转换为YOLO格式
    label_mapping = {l.get('name_cn', l.get('name_en', '')): l.get('class_id', 0) for l in labels}
    yolo_annotations = convert_to_yolo(annotations, label_mapping)
    
    # 保存标注
    ann_filename = filename.replace('.jpg', '.txt').replace('.jpeg', '.txt').replace('.png', '.txt')
    ann_file = os.path.join(task_dir, 'annotations', ann_filename)
    with open(ann_file, 'w') as f:
        f.write(yolo_annotations)
    
    # 写入日志
    log_file = os.path.join(task_dir, 'logs', 'task.log')
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] AI标注: {filename}, 检测到 {len(annotations)} 个目标\n")
    
    return jsonify({
        'success': True,
        'annotations': annotations,
        'yolo': yolo_annotations
    })


# ========== 启动 ==========

# ========== 数据库 ==========

import sqlite3
from contextlib import contextmanager
from flask import g

DB_FILE = 'yolo_annotator.db'

def init_db():
    """初始化数据库"""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    
    # 图片表
    c.execute('''CREATE TABLE IF NOT EXISTS images (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT UNIQUE NOT NULL,
        filepath TEXT NOT NULL,
        has_annotation INTEGER DEFAULT 0,
        annotation_count INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # 标注表
    c.execute('''CREATE TABLE IF NOT EXISTS annotations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        image_id INTEGER NOT NULL,
        label TEXT NOT NULL,
        label_cn TEXT,
        x_center REAL NOT NULL,
        y_center REAL NOT NULL,
        width REAL NOT NULL,
        height REAL NOT NULL,
        is_auto INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (image_id) REFERENCES images (id)
    )''')
    
    # 标签组表
    c.execute('''CREATE TABLE IF NOT EXISTS label_groups (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        icon TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # 标签表
    c.execute('''CREATE TABLE IF NOT EXISTS labels (
        id TEXT PRIMARY KEY,
        group_id TEXT,
        name_cn TEXT NOT NULL,
        name_en TEXT,
        class_id INTEGER,
        description TEXT,
        prompt TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (group_id) REFERENCES label_groups (id)
    )''')
    
    # 模型配置表
    c.execute('''CREATE TABLE IF NOT EXISTS models (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        provider TEXT,
        api_key TEXT,
        base_url TEXT,
        model TEXT,
        enabled INTEGER DEFAULT 0,
        is_default INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    # 操作日志表
    c.execute('''CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT NOT NULL,
        filename TEXT,
        detail TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    
    conn.commit()
    conn.close()

@contextmanager
def get_db():
    """获取数据库连接"""
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# 初始化数据库
init_db()

# ========== 数据库 API ==========

@app.route('/api/db/images', methods=['GET'])
def db_get_images():
    """获取数据库中的图片列表"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM images ORDER BY created_at DESC')
        rows = c.fetchall()
        images = []
        for row in rows:
            images.append({
                'id': row['id'],
                'filename': row['filename'],
                'url': f'/uploads/{row["filename"]}',
                'has_annotation': bool(row['has_annotation']),
                'annotation_count': row['annotation_count']
            })
    return jsonify({'images': images, 'total': len(images)})


@app.route('/api/db/annotations/<int:image_id>', methods=['GET'])
def db_get_annotations(image_id):
    """获取图片的标注"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM annotations WHERE image_id = ?', (image_id,))
        rows = c.fetchall()
        annotations = []
        for row in rows:
            annotations.append({
                'id': row['id'],
                'label': row['label'],
                'label_cn': row['label_cn'],
                'x_center': row['x_center'],
                'y_center': row['y_center'],
                'width': row['width'],
                'height': row['height'],
                'is_auto': bool(row['is_auto'])
            })
    return jsonify({'annotations': annotations})


@app.route('/api/db/annotations', methods=['POST'])
def db_save_annotation():
    """保存标注到数据库"""
    data = request.json
    image_id = data.get('image_id')
    annotations = data.get('annotations', [])
    
    with get_db() as conn:
        c = conn.cursor()
        
        # 删除旧标注
        c.execute('DELETE FROM annotations WHERE image_id = ?', (image_id,))
        
        # 添加新标注
        for ann in annotations:
            c.execute('''INSERT INTO annotations 
                (image_id, label, label_cn, x_center, y_center, width, height, is_auto)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (image_id, ann.get('label', ''), ann.get('label_cn', ''),
                 ann.get('x_center', 0), ann.get('y_center', 0),
                 ann.get('width', 0), ann.get('height', 0), ann.get('is_auto', 0)))
        
        # 更新图片状态
        c.execute('UPDATE images SET has_annotation = ?, annotation_count = ? WHERE id = ?',
                  (1 if annotations else 0, len(annotations), image_id))
        
        conn.commit()
    
    return jsonify({'success': True})


@app.route('/api/db/labels', methods=['GET'])
def db_get_labels():
    """获取标签配置"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM label_groups')
        groups = [dict(row) for row in c.fetchall()]
        c.execute('SELECT * FROM labels')
        items = [dict(row) for row in c.fetchall()]
    
    # 确保有默认标签组
    if not groups:
        groups = [{'id': 'default', 'name': '默认组', 'icon': '📦'}]
        c.execute('INSERT INTO label_groups (id, name, icon) VALUES (?, ?, ?)', ('default', '默认组', '📦'))
        conn.commit()
    
    return jsonify({'groups': groups, 'items': items})


# ========== 标签组管理 API ==========

@app.route('/api/label-groups', methods=['GET'])
def get_label_groups():
    """获取标签组列表"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM label_groups ORDER BY name')
        groups = [dict(row) for row in c.fetchall()]
    return jsonify({'groups': groups})


@app.route('/api/label-groups', methods=['POST'])
def create_label_group():
    """创建标签组"""
    data = request.json
    group_id = data.get('id', 'group_' + datetime.now().strftime('%Y%m%d%H%M%S'))
    name = data.get('name', '')
    icon = data.get('icon', '📦')
    
    if not name:
        return jsonify({'error': '标签组名称不能为空'}), 400
    
    with get_db() as conn:
        c = conn.cursor()
        c.execute('INSERT INTO label_groups (id, name, icon) VALUES (?, ?, ?)',
                 (group_id, name, icon))
        conn.commit()
    
    return jsonify({'success': True, 'group': {'id': group_id, 'name': name, 'icon': icon}})


@app.route('/api/label-groups/<group_id>', methods=['PUT'])
def update_label_group(group_id):
    """更新标签组"""
    data = request.json
    name = data.get('name', '')
    icon = data.get('icon', '📦')
    
    with get_db() as conn:
        c = conn.cursor()
        c.execute('UPDATE label_groups SET name = ?, icon = ? WHERE id = ?', (name, icon, group_id))
        conn.commit()
    
    return jsonify({'success': True})


@app.route('/api/label-groups/<group_id>', methods=['DELETE'])
def delete_label_group(group_id):
    """删除标签组（不能删除default组）"""
    if group_id == 'default':
        return jsonify({'error': '不能删除默认标签组'}), 400
    
    with get_db() as conn:
        c = conn.cursor()
        # 先删除该组下的标签
        c.execute('DELETE FROM labels WHERE group_id = ?', (group_id,))
        c.execute('DELETE FROM label_groups WHERE id = ?', (group_id,))
        conn.commit()
    
    return jsonify({'success': True})


# ========== 标签管理 API ==========

@app.route('/api/db/tags', methods=['GET'])
def get_all_tags():
    """获取所有标签（带组信息）"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('''SELECT l.*, g.name as group_name, g.icon as group_icon 
                     FROM labels l 
                     LEFT JOIN label_groups g ON l.group_id = g.id 
                     ORDER BY g.name, l.class_id''')
        tags = [dict(row) for row in c.fetchall()]
    return jsonify({'tags': tags})


@app.route('/api/db/tags', methods=['POST'])
def create_tag():
    """创建标签"""
    data = request.json
    tag_id = data.get('id', 'tag_' + datetime.now().strftime('%Y%m%d%H%M%S'))
    group_id = data.get('group_id', 'default')
    name_cn = data.get('name_cn', '')
    name_en = data.get('name_en', '')
    class_id = data.get('class_id', 0)
    description = data.get('description', '')
    prompt = data.get('prompt', '')
    
    if not name_cn:
        return jsonify({'error': '标签名称不能为空'}), 400
    
    with get_db() as conn:
        c = conn.cursor()
        c.execute('''INSERT INTO labels (id, group_id, name_cn, name_en, class_id, description, prompt)
                     VALUES (?, ?, ?, ?, ?, ?, ?)''',
                 (tag_id, group_id, name_cn, name_en, class_id, description, prompt))
        conn.commit()
    
    return jsonify({'success': True, 'tag': {'id': tag_id, 'name_cn': name_cn}})


@app.route('/api/db/tags/<tag_id>', methods=['PUT'])
def update_tag(tag_id):
    """更新标签"""
    data = request.json
    group_id = data.get('group_id')
    name_cn = data.get('name_cn')
    name_en = data.get('name_en')
    class_id = data.get('class_id')
    description = data.get('description')
    prompt = data.get('prompt')
    
    with get_db() as conn:
        c = conn.cursor()
        if group_id: c.execute('UPDATE labels SET group_id = ? WHERE id = ?', (group_id, tag_id))
        if name_cn: c.execute('UPDATE labels SET name_cn = ? WHERE id = ?', (name_cn, tag_id))
        if name_en: c.execute('UPDATE labels SET name_en = ? WHERE id = ?', (name_en, tag_id))
        if class_id is not None: c.execute('UPDATE labels SET class_id = ? WHERE id = ?', (class_id, tag_id))
        if description is not None: c.execute('UPDATE labels SET description = ? WHERE id = ?', (description, tag_id))
        if prompt is not None: c.execute('UPDATE labels SET prompt = ? WHERE id = ?', (prompt, tag_id))
        conn.commit()
    
    return jsonify({'success': True})


@app.route('/api/db/tags/<tag_id>', methods=['DELETE'])
def delete_tag(tag_id):
    """删除标签"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('DELETE FROM labels WHERE id = ?', (tag_id,))
        conn.commit()
    
    return jsonify({'success': True})


@app.route('/api/db/labels', methods=['POST'])
def db_save_labels():
    """保存标签配置"""
    data = request.json
    groups = data.get('groups', [])
    items = data.get('items', [])
    
    with get_db() as conn:
        c = conn.cursor()
        c.execute('DELETE FROM label_groups')
        for g in groups:
            c.execute('INSERT INTO label_groups (id, name, icon) VALUES (?, ?, ?)',
                     (g.get('id', ''), g.get('name', ''), g.get('icon', '')))
        
        c.execute('DELETE FROM labels')
        for item in items:
            c.execute('''INSERT INTO labels (id, group_id, name_cn, name_en, class_id, description, prompt)
                VALUES (?, ?, ?, ?, ?, ?, ?)''',
                (item.get('id', ''), item.get('group_id', ''), item.get('name_cn', ''),
                 item.get('name_en', ''), item.get('class_id', 0), item.get('description', ''),
                 item.get('prompt', '')))
        conn.commit()
    
    return jsonify({'success': True})


@app.route('/api/db/models', methods=['GET'])
def db_get_models():
    """获取模型配置"""
    with get_db() as conn:
        c = conn.cursor()
        c.execute('SELECT * FROM models')
        rows = c.fetchall()
        models = []
        default = 'minimax'
        for row in rows:
            model = {
                'id': row['id'], 'name': row['name'], 'provider': row['provider'],
                'api_key': '***' if row['api_key'] else '',
                'base_url': row['base_url'], 'model': row['model'],
                'enabled': bool(row['enabled']), 'has_key': bool(row['api_key'])
            }
            models.append(model)
            if row['is_default']: default = row['id']
        
        if not models:
            models = [{'id': 'minimax', 'name': 'MiniMax (abab6.5s)', 'provider': 'minimax',
                      'api_key': '', 'base_url': 'https://api.minimax.chat/v1/text/chatcompletion_v2',
                      'model': 'abab6.5s-chat', 'enabled': True, 'has_key': False}]
            default = 'minimax'
    
    return jsonify({'models': models, 'default': default})


@app.route('/api/db/models', methods=['POST'])
def db_save_models():
    """保存模型配置"""
    data = request.json
    models = data.get('models', [])
    default_model = data.get('default', 'minimax')
    
    with get_db() as conn:
        c = conn.cursor()
        c.execute('DELETE FROM models')
        for m in models:
            c.execute('''INSERT INTO models (id, name, provider, api_key, base_url, model, enabled, is_default)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)''',
                (m.get('id', ''), m.get('name', ''), m.get('provider', ''),
                 m.get('api_key', ''), m.get('base_url', ''), m.get('model', ''),
                 1 if m.get('enabled') else 0, 1 if m.get('id') == default_model else 0))
        conn.commit()
    
    return jsonify({'success': True})


# ========== 批量AI标注 API ==========

@app.route('/api/ai/batch-annotate', methods=['POST'])
def batch_ai_annotate():
    """批量AI标注
    请求格式: {
        "images": ["img1.jpg", "img2.jpg"],
        "model_id": "minimax",
        "label_ids": ["tag1", "tag2"],
        "task_name": "任务名"
    }
    """
    data = request.json
    images = data.get('images', [])
    model_id = data.get('model_id', 'minimax')
    label_ids = data.get('label_ids', [])
    task_name = data.get('task_name', 'default')
    
    if not images:
        return jsonify({'error': '请选择要标注的图片'}), 400
    
    # 获取标签信息
    with get_db() as conn:
        c = conn.cursor()
        labels = []
        if label_ids:
            placeholders = ','.join(['?'] * len(label_ids))
            c.execute(f'SELECT * FROM labels WHERE id IN ({placeholders})', label_ids)
            labels = [dict(row) for row in c.fetchall()]
        
        # 获取模型配置
        c.execute('SELECT * FROM models WHERE id = ?', (model_id,))
        model_row = c.fetchone()
        if not model_row:
            return jsonify({'error': '模型未配置'}), 400
        
        model_config = {
            'api_key': model_row['api_key'],
            'base_url': model_row['base_url'],
            'model': model_row['model']
        }
    
    if not labels:
        return jsonify({'error': '请选择要识别的标签'}), 400
    
    # 构建提示词
    label_names = [l.get('name_cn', '') for l in labels]
    prompt_template = config.get('prompt', {}).get('templates', {}).get('default', '')
    prompt = prompt_template.format(labels=', '.join(label_names))
    
    results = []
    total_objects = 0
    
    task_dir = os.path.join(TASKS_DIR, task_name)
    
    for idx, img_file in enumerate(images):
        image_path = os.path.join(task_dir, 'images', img_file)
        if not os.path.exists(image_path):
            results.append({'filename': img_file, 'success': False, 'error': '图片不存在'})
            continue
        
        # 调用AI模型
        try:
            result_text, error = call_vision_model(image_path, prompt, model_config)
            if error:
                results.append({'filename': img_file, 'success': False, 'error': error})
                continue
            
            # 解析结果
            annotations = parse_detection_result(result_text)
            
            # 转换为YOLO格式
            label_mapping = {l.get('name_cn'): l.get('class_id', 0) for l in labels}
            yolo_annotations = convert_to_yolo(annotations, label_mapping)
            
            # 保存标注
            ann_filename = os.path.splitext(img_file)[0] + '.txt'
            ann_file = os.path.join(task_dir, 'annotations', ann_filename)
            with open(ann_file, 'w') as f:
                f.write(yolo_annotations)
            
            # 更新数据库
            image_id = None
            with get_db() as conn:
                c = conn.cursor()
                c.execute("SELECT id FROM images WHERE filename = ? AND task_name = ?", (img_file, task_name))
                row = c.fetchone()
                if row:
                    image_id = row['id']
                    c.execute('UPDATE images SET has_annotation = ?, annotation_count = ? WHERE id = ?',
                             (1, len(annotations), image_id))
                    conn.commit()
            
            results.append({
                'filename': img_file,
                'success': True,
                'count': len(annotations),
                'annotations': annotations
            })
            total_objects += len(annotations)
            
        except Exception as e:
            results.append({'filename': img_file, 'success': False, 'error': str(e)})
    
    return jsonify({
        'success': True,
        'total_images': len(images),
        'processed': len([r for r in results if r.get('success')]),
        'total_objects': total_objects,
        'results': results
    })


@app.route('/api/ai/progress', methods=['GET'])
def ai_progress():
    """获取AI标注进度"""
    # 返回当前任务进度（简化版）
    return jsonify({'progress': 100, 'status': 'idle'})


# ========== 启动 ==========

if __name__ == '__main__':
    print(f"""
🚀 YOLO 图片标注工具
   上传目录: {UPLOAD_DIR}
   标注目录: {ANNOTATION_DIR}
   导出目录: {YOLO_EXPORT_DIR}
   日志目录: {LOG_DIR}
   数据库: {DB_FILE}
   
   访问: http://localhost:5000
""")
    app.run(debug=True, host='0.0.0.0', port=8888)
