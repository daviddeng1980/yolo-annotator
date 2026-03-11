# 大模型 Prompt 优化 - 基于 MiniMax 测试

## 1. 测试结果

**模型**: MiniMax `abab6.5s-chat`

**发送的 Prompt**:
```
请识别图片中的物体，返回JSON数组格式：{"label":"类别","x_center":0.5,"y_center":0.5,"width":0.2,"height":0.4}
```

**返回结果**:
```json
[
  {"label": "会议室", "x_center": 0.5, "y_center": 0.5, "width": 0.8, "height": 0.4},
  {"label": "长桌", "x_center": 0.5, "y_center": 0.6, "width": 0.6, "height": 0.1},
  {"label": "椅子", "x_center": 0.4, "y_center": 0.7, "width": 0.1, "height": 0.2}
]
```

---

## 2. 优化后的 Prompt 模板

### 2.1 中文提示词（推荐用于中文模型）

```python
DETECTION_PROMPT = """请分析这张图片，识别以下物体类别：{labels}

返回严格JSON数组格式，不要其他文字：
[{{"label":"物体名称","x_center":0.5,"y_center":0.5,"width":0.2,"height":0.4}}]

要求：
- x_center: 中心X坐标 (0-1)
- y_center: 中心Y坐标 (0-1)  
- width: 宽度 (0-1)
- height: 高度 (0-1)
- 无识别结果时返回空数组：[]"""
```

### 2.2 英文提示词（通用性更好）

```python
DETECTION_PROMPT_EN = """Analyze this image and detect objects: {labels}

Output ONLY valid JSON array:
[{{"label":"object_name","x_center":0.5,"y_center":0.5,"width":0.2,"height":0.4}}]

Rules:
- Coordinates normalized 0-1
- Center point format
- Empty array [] if nothing found
- JSON ONLY, no explanations"""
```

---

## 3. config.json Prompt 配置

```json
{
  "prompt": {
    "templates": {
      "default": "请分析这张图片，识别以下物体类别：{labels}。返回严格JSON数组格式：[{{\"label\":\"名称\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.4}}]。坐标归一化0-1，中心点格式。无结果返回[]。",
      
      "simple": "识别{labels}。JSON：[{{\"label\":\"X\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.4}}]",
      
      "strict": "Detect: {labels}. JSON only: [{{\"label\":\"X\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.4}}]"
    },
    "model": "abab6.5s-chat"
  }
}
```

---

## 4. 代码实现

```python
def build_detection_prompt(selected_labels):
    """构建检测提示词"""
    
    # 构建标签列表
    label_text = "、".join([l["name_cn"] for l in selected_labels])
    
    prompt = f"""请分析这张图片，识别以下物体类别：{label_text}

返回严格JSON数组格式，不要其他文字：
[{{"label":"物体名称","x_center":0.5,"y_center":0.5,"width":0.2,"height":0.4}}]

要求：
- x_center: 中心X坐标 (0-1，从左到右)
- y_center: 中心Y坐标 (0-1，从上到下)
- width: 宽度 (0-1)
- height: 高度 (0-1)
- 无识别结果时返回空数组：[]"""
    
    return prompt


def parse_detection_response(text: str) -> list:
    """解析检测结果"""
    
    import re
    import json
    
    annotations = []
    
    # 尝试提取 JSON 数组
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if not match:
        return annotations
    
    try:
        data = json.loads(match.group())
        if isinstance(data, list):
            for item in data:
                ann = {
                    'label': item.get('label', ''),
                    'x_center': item.get('x_center', 0),
                    'y_center': item.get('y_center', 0),
                    'width': item.get('width', 0),
                    'height': item.get('height', 0)
                }
                annotations.append(ann)
    except:
        pass
    
    return annotations
```

---

## 5. 映射到 YOLO 格式

```python
def convert_to_yolo(annotations, label_mapping):
    """转换为 YOLO 格式
    
    label_mapping: {中文名: class_id}
    """
    yolo_lines = []
    
    for ann in annotations:
        label = ann.get('label', '')
        class_id = label_mapping.get(label, -1)
        
        if class_id >= 0:
            line = f"{class_id} {ann['x_center']:.6f} {ann['y_center']:.6f} {ann['width']:.6f} {ann['height']:.6f}"
            yolo_lines.append(line)
    
    return yolo_lines
```

---

## 6. 注意事项

1. **MiniMax 模型**: `abab6.5s-chat` 支持图像识别
2. **返回格式**: 字段名为 `label`（不是 `class`）
3. **坐标格式**: 已经是归一化的中心点格式
4. **语言**: 返回中文标签名，需要映射到 class_id
