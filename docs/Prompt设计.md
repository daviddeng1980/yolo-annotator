# 大模型 Prompt 设计

## 1. 推荐 Prompt 模板

### 1.1 完整版（推荐）

```
请分析这张图片，识别以下物体类别：{labels}

对于每个识别到的物体，请返回详细信息，包括类别、边界框坐标。

返回格式为严格的 JSON 数组（只返回 JSON，不要其他文字）：
[
  {
    "label_id": "car_001",
    "label_cn": "汽车",
    "label_en": "car", 
    "prompt_used": "请识别图片中的汽车（包括轿车、SUV等），并标注其边界框",
    "x_center": 0.5,
    "y_center": 0.6,
    "width": 0.3,
    "height": 0.4
  }
]

字段说明：
- label_id: 标签的唯一标识符（英文）
- label_cn: 标签中文名称
- label_en: 标签英文名称
- prompt_used: 识别该物体时使用的提示词
- x_center: 边界框中心X坐标（归一化0-1）
- y_center: 边界框中心Y坐标（归一化0-1）
- width: 边界框宽度（归一化0-1）
- height: 边界框高度（归一化0-1）

要求：
1. 所有坐标必须归一化到 0-1 范围
2. 使用边界框中心点坐标，不是左上角
3. 如果图片中没有指定的物体类别，返回空数组 []
4. 只返回 JSON，不要任何解释文字
```

### 1.2 简化版

```
请分析图片，识别：{labels}

返回JSON数组：
[
  {"label_id":"car","label_cn":"汽车","prompt":"请识别汽车","x_center":0.5,"y_center":0.6,"width":0.3,"height":0.4}
]

坐标归一化0-1，中心点格式。只返回JSON。
```

### 1.3 英文版（通用性更好）

```
Analyze this image and detect objects.

Target classes: {labels}

Output strict JSON array only (no other text):
[
  {
    "label": "car",
    "prompt": "detect cars and annotate bounding boxes",
    "x_center": 0.5,
    "y_center": 0.6, 
    "width": 0.3,
    "height": 0.4
  }
]

Rules:
- x_center, y_center: center coordinates (normalized 0-1)
- width, height: box dimensions (normalized 0-1)
- Empty array [] if no objects found
- JSON ONLY, no explanations
```

---

## 2. 完整 Prompt 示例

```python
def build_detection_prompt(selected_labels):
    """构建检测 Prompt"""
    
    # 构建标签列表
    label_parts = []
    for label in selected_labels:
        label_parts.append(f'{label["name_cn"]}({label["name_en"]})')
    
    labels_text = "、".join(label_parts)
    
    prompt = f"""请分析这张图片，识别以下物体类别：{labels_text}

对于每个识别到的物体，请返回详细信息。

返回格式为严格的 JSON 数组（只返回 JSON，不要其他文字）：
[
  {{
    "label_id": "{selected_labels[0]['id']}",
    "label_cn": "{selected_labels[0]['name_cn']}",
    "label_en": "{selected_labels[0]['name_en']}",
    "prompt_used": "{selected_labels[0]['prompt']}",
    "x_center": 0.5,
    "y_center": 0.6,
    "width": 0.3,
    "height": 0.4
  }}
]

字段说明：
- label_id: 标签ID
- label_cn: 中文名称  
- label_en: 英文名称
- prompt_used: 识别该物体使用的提示词
- x_center, y_center: 中心坐标（归一化0-1）
- width, height: 宽高（归一化0-1）

要求：
1. 坐标归一化到 0-1
2. 使用中心点坐标
3. 返回空数组 [] 如果没有目标
4. 只返回 JSON"""
    
    return prompt
```

---

## 3. 各模型返回示例

### Claude 返回
```json
[
  {
    "label_id": "car_001",
    "label_cn": "汽车", 
    "label_en": "car",
    "prompt_used": "请识别图片中的汽车（包括轿车、SUV等），并标注其边界框",
    "x_center": 0.45,
    "y_center": 0.52,
    "width": 0.18,
    "height": 0.12
  },
  {
    "label_id": "person_001", 
    "label_cn": "行人",
    "label_en": "person",
    "prompt_used": "请识别图片中的行人，并标注其位置和边界框",
    "x_center": 0.72,
    "y_center": 0.68,
    "width": 0.08,
    "height": 0.22
  }
]
```

### GPT-4o / Kimi 返回
```json
[{"label_id":"car","label_cn":"汽车","prompt_used":"请识别汽车","x_center":0.5,"y_center":0.6,"width":0.3,"height":0.4}]
```

---

## 4. 解析代码

```python
import re
import json

def parse_detection_response(text: str) -> list:
    """解析检测结果"""
    
    annotations = []
    
    # 尝试找到 JSON 数组
    match = re.search(r'\[.*\]', text, re.DOTALL)
    if not match:
        return annotations
    
    try:
        data = json.loads(match.group())
        if isinstance(data, list):
            for item in data:
                # 标准化字段名
                ann = {
                    'label_id': item.get('label_id') or item.get('label') or item.get('class'),
                    'label_cn': item.get('label_cn', ''),
                    'label_en': item.get('label_en', ''),
                    'prompt_used': item.get('prompt_used') or item.get('prompt', ''),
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

## 5. config.json Prompt 配置

```json
{
  "prompt": {
    "templates": {
      "default": "请分析这张图片，识别以下物体类别：{labels}。返回JSON数组格式，包含label_id、label_cn、label_en、prompt_used、x_center、y_center、width、height。所有坐标归一化0-1，使用中心点格式。",
      
      "simple": "识别{labels}。返回JSON：[{{\"label\":\"X\",\"prompt\":\"Y\",\"x_center\":0.5,\"y_center\":0.6,\"width\":0.3,\"height\":0.4}}]。只返回JSON。"
    },
    "output_fields": [
      "label_id",
      "label_cn", 
      "label_en",
      "prompt_used",
      "x_center",
      "y_center",
      "width",
      "height"
    ]
  }
}
```

---

这样大模型返回的结果会包含：
- 识别到的物体类别
- 边界框坐标
- **识别时使用的提示词**（用于日志记录）

看看这个设计是否满足需求？