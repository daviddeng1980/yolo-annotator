# 大模型图像识别 Prompt 与输出格式调研

## 1. 各大模型视觉识别接口

### 1.1 Claude (Anthropic)

**API 端点：**
```
POST https://api.anthropic.com/v1/messages
```

**请求头：**
```python
headers = {
    "x-api-key": "sk-...",
    "anthropic-version": "2023-06-01",
    "content-type": "application/json"
}
```

**请求体：**
```python
{
    "model": "claude-3-5-sonnet-20241022",
    "max_tokens": 4096,
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "请识别图片中的物体..."},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "..."}}
        ]
    }]
}
```

---

### 1.2 GPT-4o (OpenAI)

**API 端点：**
```
POST https://api.openai.com/v1/chat/completions
```

**请求体：**
```python
{
    "model": "gpt-4o",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "text", "text": "请识别图片中的物体..."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
        ]
    }],
    "max_tokens": 4096
}
```

---

### 1.3 Kimi VL (Moonshot)

**API 端点：**
```
POST https://api.moonshot.cn/v1/chat/completions
```

**请求体：**
```python
{
    "model": "kv-m32k",
    "messages": [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
            {"type": "text", "text": "请识别图片中的物体..."}
        ]
    }],
    "max_tokens": 4096
}
```

---

### 1.4 通义千问 VL (阿里云)

**API 端点：**
```
POST https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
```

**请求体：**
```python
{
    "model": "qwen-vl-max",
    "messages": [{
        "role": "user",
        "content": [
            {"image": "data:image/jpeg;base64,..."},
            {"text": "请识别图片中的物体..."}
        ]
    }],
    "max_tokens": 4096
}
```

---

## 2. 推荐 Prompt 模板

### 2.1 基础识别模板

```python
DETECTION_PROMPT = """请分析这张图片，识别以下物体类别：{labels}

要求：
1. 只识别指定的物体类别，不要识别其他
2. 对于每个识别到的物体，返回边界框坐标
3. 返回格式为 JSON 数组

JSON 格式：
[{{"class": "物体类别ID", "x_center": 0.5, "y_center": 0.5, "width": 0.2, "height": 0.3}}]

其中：
- class: 类别ID（使用英文）
- x_center: 边界框中心X坐标（归一化0-1，从左到右）
- y_center: 边界框中心Y坐标（归一化0-1，从上到下）
- width: 边界框宽度（归一化0-1）
- height: 边界框高度（归一化0-1）

如果图片中没有指定的物体，请返回空数组 []。
只返回 JSON 数据，不要其他文字说明。"""
```

### 2.2 详细检测模板（带置信度）

```python
DETECTION_PROMPT_WITH_CONFIDENCE = """请分析这张图片，检测以下物体：{labels}

对于每个检测到的物体，请提供：
1. 类别名称
2. 边界框坐标（归一化0-1）
3. 置信度（0-1）

返回严格的 JSON 数组格式：
[{{
    "class": "car",
    "x_center": 0.5,
    "y_center": 0.5,
    "width": 0.2,
    "height": 0.15,
    "confidence": 0.95
}}]

要求：
- 坐标必须归一化到 0-1 范围
- 置信度保留2位小数
- 只返回 JSON，不要任何解释"""
```

### 2.3 严格格式模板

```python
STRICT_DETECTION_PROMPT = """Analyze this image and detect objects.

Target classes: {labels}

Output format (strict JSON array only, no other text):
[{{"class":"car","x_center":0.5,"y_center":0.5,"width":0.2,"height":0.3}}]

Rules:
- x_center, y_center: center coordinates (0-1, top-left origin)
- width, height: box dimensions (0-1)
- Return empty array [] if no objects found
- Output JSON ONLY, no explanations"""
```

---

## 3. config.json Prompt 模板配置

```json
{
  "prompt": {
    "templates": {
      "default": "请识别图片中的{labels}，返回JSON数组格式的边界框信息：class、x_center、y_center、width、height（归一化0-1）",
      
      "strict": "Analyze this image. Detect: {labels}. Output ONLY valid JSON array: [{{\"class\":\"X\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.3}}]",
      
      "detailed": "请详细分析图片，识别以下物体：{labels}。对于每个物体，返回类别、边界框坐标、置信度。返回JSON数组格式。"
    },
    "output_format": {
      "fields": ["class", "x_center", "y_center", "width", "height"],
      "normalize": true,
      "confidence": false
    },
    "fallback": {
      "empty_result": "[]",
      "error_result": "[]"
    }
  }
}
```

---

## 4. 响应解析代码

```python
import re
import json

def parse_detection_response(text: str) -> list:
    """解析模型返回的检测结果"""
    
    # 方法1：直接解析 JSON 数组
    try:
        # 尝试找到 JSON 数组
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            result = json.loads(match.group())
            if isinstance(result, list):
                return result
    except:
        pass
    
    # 方法2：提取多个对象
    annotations = []
    
    # 匹配各种格式
    patterns = [
        r'\{"class":\s*"([^"]+)",\s*"x_center":\s*([\d.]+),\s*"y_center":\s*([\d.]+),\s*"width":\s*([\d.]+),\s*"height":\s*([\d.]+)\}',
        r'"class":\s*"([^"]+)"[^}]*"x_center":\s*([\d.]+)[^}]*"y_center":\s*([\d.]+)[^}]*"width":\s*([\d.]+)[^}]*"height":\s*([\d.]+)',
    ]
    
    for pattern in patterns:
        matches = re.finditer(pattern, text)
        for match in matches:
            try:
                annotations.append({
                    "class": match.group(1),
                    "x_center": float(match.group(2)),
                    "y_center": float(match.group(3)),
                    "width": float(match.group(4)),
                    "height": float(match.group(5))
                })
            except:
                continue
    
    return annotations


def validate_annotation(annotation: dict) -> bool:
    """验证标注数据是否有效"""
    
    required_fields = ["class", "x_center", "y_center", "width", "height"]
    
    # 检查字段
    for field in required_fields:
        if field not in annotation:
            return False
    
    # 检查坐标范围
    for coord in ["x_center", "y_center", "width", "height"]:
        value = annotation.get(coord, 0)
        if not (0 <= value <= 1):
            return False
    
    return True


def normalize_bbox(bbox: dict, image_width: int, image_height: int) -> dict:
    """将像素坐标转换为归一化坐标"""
    
    return {
        "class": bbox["class"],
        "x_center": bbox["x"] / image_width,
        "y_center": bbox["y"] / image_height,
        "width": bbox["width"] / image_width,
        "height": bbox["height"] / image_height
    }
```

---

## 5. 各模型输出示例

### Claude 返回示例
```json
{
  "type": "text",
  "text": "Here are the detected objects:\n\n[\n  {\"class\": \"car\", \"x_center\": 0.45, \"y_center\": 0.52, \"width\": 0.18, \"height\": 0.12},\n  {\"class\": \"person\", \"x_center\": 0.72, \"y_center\": 0.68, \"width\": 0.08, \"height\": 0.22}\n]"
}
```

### GPT-4o 返回示例
```json
{
  "choices": [{
    "message": {
      "content": "[{\"class\": \"car\", \"x_center\": 0.45, \"y_center\": 0.52, \"width\": 0.18, \"height\": 0.12}]"
    }
  }]
}
```

### Kimi VL 返回示例
```json
{
  "choices": [{
    "message": {
      "content": "[{\"class\":\"car\",\"x_center\":0.5,\"y_center\":0.5,\"width\":0.2,\"height\":0.15}]"
    }
  }]
}
```

---

## 6. 错误处理

```python
def handle_detection_error(error: Exception, model_name: str) -> dict:
    """处理检测错误"""
    
    error_messages = {
        "rate_limit": "API 请求频率限制，请稍后重试",
        "invalid_api_key": "API Key 无效，请检查配置",
        "network_error": "网络错误，请检查网络连接",
        "image_error": "图片格式错误或无法读取",
        "parse_error": "结果解析失败"
    }
    
    error_type = type(error).__name__
    
    return {
        "success": False,
        "error": error_messages.get(error_type, str(error)),
        "model": model_name
    }
```
