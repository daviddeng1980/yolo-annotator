const YOLO_CLASSES = ['person', 'vehicle', 'traffic_sign', 'car', 'truck', 'bus', 'motorcycle', 'bicycle', 'animal', 'other'];

// 状态
let currentImage = null;
let currentFilename = null;
let annotations = [];
let uploadedFiles = [];
let models = [];
let labels = [];
let selectedLabels = [];
let currentModel = null;

// DOM 元素
const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');
const imageList = document.getElementById('imageList');
const imageCanvas = document.getElementById('imageCanvas');
const annotationList = document.getElementById('annotationList');
const aiAnnotateBtn = document.getElementById('aiAnnotateBtn');
const saveBtn = document.getElementById('saveBtn');
const exportBtn = document.getElementById('exportBtn');
const labelList = document.getElementById('labelList');
const modelSelect = document.getElementById('modelSelect');
const configBtn = document.getElementById('configBtn');
const addLabelBtn = document.getElementById('addLabelBtn');
const configModal = document.getElementById('configModal');
const closeModal = document.getElementById('closeModal');
const configBody = document.getElementById('configBody');
const saveConfigBtn = document.getElementById('saveConfigBtn');

// 初始化
function init() {
    setupDropZone();
    setupEventListeners();
    loadExistingFiles();
    loadModels();
    loadLabels();
}

// 加载模型列表
async function loadModels() {
    try {
        const response = await fetch('/api/db/models');
        const data = await response.json();
        
        models = data.models || [];
        labels = data.labels || [];
        renderModelSelect();
        renderLabels();
    } catch (error) {
        console.error('Load models error:', error);
    }
}

// 加载标签列表
async function loadLabels() {
    try {
        const response = await fetch('/api/db/labels');
        const data = await response.json();
        
        labels = data.labels || [];
        renderLabels();
    } catch (error) {
        console.error('Load labels error:', error);
    }
}

// 渲染标签列表
function renderLabels() {
    labelList.innerHTML = '';
    
    labels.forEach(label => {
        const tag = document.createElement('span');
        tag.className = `label-tag ${selectedLabels.includes(label.id) ? 'selected' : ''}`;
        tag.innerHTML = `
            ${label.name} (${label.name_en})
            <span class="delete-btn" data-id="${label.id}">×</span>
        `;
        
        // 点击选择/取消选择
        tag.addEventListener('click', (e) => {
            if (e.target.classList.contains('delete-btn')) {
                deleteLabel(e.target.dataset.id);
            } else {
                toggleLabel(label.id);
            }
        });
        
        labelList.appendChild(tag);
    });
}

// 切换标签选择
function toggleLabel(labelId) {
    const index = selectedLabels.indexOf(labelId);
    if (index === -1) {
        selectedLabels.push(labelId);
    } else {
        selectedLabels.splice(index, 1);
    }
    renderLabels();
}

// 添加标签
addLabelBtn.addEventListener('click', () => {
    const name = prompt('请输入标签名称（如：狗）:');
    if (!name) return;
    
    const nameEn = prompt('请输入英文名称（如：dog）:') || name;
    const prompt_text = prompt('请输入 AI 提示词（如：请识别图片中的狗）:') || `请识别图片中的${name}`;
    
    const newLabel = {
        id: name.toLowerCase().replace(/\s+/g, '_'),
        name: name,
        name_en: nameEn,
        prompt: prompt_text
    };
    
    labels.push(newLabel);
    saveLabels();
});

// 删除标签
function deleteLabel(labelId) {
    if (!confirm('确定要删除这个标签吗？')) return;
    
    labels = labels.filter(l => l.id !== labelId);
    selectedLabels = selectedLabels.filter(id => id !== labelId);
    saveLabels();
}

// 保存标签配置
async function saveLabels() {
    try {
        await fetch('/api/db/labels', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({labels: labels})
        });
        
        renderLabels();
    } catch (error) {
        console.error('Save labels error:', error);
        alert('保存标签失败');
    }
}

// 渲染模型选择器
function renderModelSelect() {
    modelSelect.innerHTML = '';
    
    models.forEach(model => {
        const option = document.createElement('option');
        option.value = model.id;
        
        let label = model.name;
        if (!model.has_key) label += ' (未配置)';
        else if (model.enabled) label += ' ✓';
        
        option.textContent = label;
        modelSelect.appendChild(option);
        
        if (model.enabled) {
            currentModel = model.id;
            modelSelect.value = model.id;
        }
    });
}

// 打开配置弹窗
function openConfigModal() {
    configModal.style.display = 'block';
    renderConfigForm();
}

// 关闭配置弹窗
function closeConfigModal() {
    configModal.style.display = 'none';
}

// 渲染配置表单
async function renderConfigForm() {
    try {
        const response = await fetch('/api/db/models');
        const data = await response.json();
        
        configBody.innerHTML = '';
        
        data.models.forEach(model => {
            const div = document.createElement('div');
            div.className = 'model-config-item';
            div.innerHTML = `
                <h5>
                    <input type="checkbox" ${model.enabled ? 'checked' : ''} data-id="${model.id}" class="model-enabled">
                    ${model.name}
                    <span style="font-size:0.75rem;color:#888">(${model.provider})</span>
                </h5>
                <input type="text" placeholder="API Key" value="" data-id="${model.id}" class="api-key">
                <input type="text" placeholder="Base URL (可选)" value="" data-id="${model.id}" class="base-url">
                <input type="text" placeholder="模型名称" value="" data-id="${model.id}" class="model-name">
            `;
            configBody.appendChild(div);
        });
    } catch (error) {
        console.error('Render config error:', error);
    }
}

// 保存配置
async function saveConfig() {
    const config = {
        models: [],
        default_model: ''
    };
    
    const items = configBody.querySelectorAll('.model-config-item');
    let enabledCount = 0;
    
    items.forEach(item => {
        const enabledInput = item.querySelector('.model-enabled');
        if (!enabledInput) return;
        
        const id = enabledInput.dataset.id;
        const enabled = enabledInput.checked;
        const apiKeyInput = item.querySelector('.api-key');
        const baseUrlInput = item.querySelector('.base-url');
        const modelNameInput = item.querySelector('.model-name');
        
        const apiKey = apiKeyInput ? apiKeyInput.value : '';
        const baseUrl = baseUrlInput ? baseUrlInput.value : '';
        const modelName = modelNameInput ? modelNameInput.value : '';
        
        // 查找原始配置
        const original = models.find(m => m.id === id) || {};
        
        config.models.push({
            id: id,
            name: original.name || id,
            provider: original.provider || 'unknown',
            api_key: apiKey,
            base_url: baseUrl,
            model: modelName,
            enabled: enabled
        });
        
        if (enabled) {
            config.default_model = id;
            enabledCount++;
        }
    });
    
    // 如果没有启用任何模型，使用第一个
    if (enabledCount === 0 && config.models.length > 0) {
        config.models[0].enabled = true;
        config.default_model = config.models[0].id;
    }
    
    try {
        const response = await fetch('/api/db/models', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(config)
        });
        
        const data = await response.json();
        
        if (data.success) {
            alert('配置保存成功！');
            closeConfigModal();
            loadModels();
        }
    } catch (error) {
        console.error('Save config error:', error);
        alert('保存失败，请重试');
    }
}

// 设置拖拽区域
function setupDropZone() {
    dropZone.addEventListener('click', () => fileInput.click());
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('dragover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('dragover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });
    
    fileInput.addEventListener('change', (e) => {
        handleFiles(e.target.files);
    });
}

// 处理文件上传
async function handleFiles(files) {
    const formData = new FormData();
    
    for (let file of files) {
        formData.append('file', file);
    }
    
    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        // 兼容不同的返回格式
        const files = data.files || data.images || [];
        
        if (files.length > 0) {
            uploadedFiles = [...uploadedFiles, ...files];
            renderImageList();
            selectImage(files[0].filename);
        }
    } catch (error) {
        console.error('Upload error:', error);
        alert('上传失败，请重试');
    }
}

// 加载已有文件
async function loadExistingFiles() {
    try {
        const response = await fetch('/list_uploads');
        const data = await response.json();
        
        // 兼容不同的返回格式
        const files = data.files || data.images || [];
        
        if (files.length > 0) {
            uploadedFiles = files;
            renderImageList();
        }
    } catch (error) {
        console.error('Load files error:', error);
    }
}

// 渲染图片列表
function renderImageList() {
    imageList.innerHTML = '';
    
    uploadedFiles.forEach(file => {
        const li = document.createElement('li');
        li.textContent = file.filename;
        li.addEventListener('click', () => selectImage(file.filename));
        
        if (file.filename === currentFilename) {
            li.classList.add('active');
        }
        
        imageList.appendChild(li);
    });
}

// 选择图片
async function selectImage(filename) {
    currentFilename = filename;
    currentImage = new Image();
    
    const img = new Image();
    img.onload = () => {
        currentImage = img;
        renderCanvas();
        renderImageList();
        updateButtons();
    };
    img.src = `/uploads/${filename}`;
    
    annotations = [];
    renderAnnotations();
}

// 渲染画布
function renderCanvas() {
    const ctx = imageCanvas.getContext('2d');
    
    const maxWidth = 700;
    const maxHeight = 500;
    
    let width = currentImage.width;
    let height = currentImage.height;
    
    if (width > maxWidth) {
        height = height * (maxWidth / width);
        width = maxWidth;
    }
    if (height > maxHeight) {
        width = width * (maxHeight / height);
        height = maxHeight;
    }
    
    imageCanvas.width = width;
    imageCanvas.height = height;
    
    ctx.drawImage(currentImage, 0, 0, width, height);
    
    annotations.forEach((ann, index) => {
        const x = ann.x_center * width;
        const y = ann.y_center * height;
        const w = ann.width * width;
        const h = ann.height * height;
        
        ctx.strokeStyle = '#00d4ff';
        ctx.lineWidth = 2;
        ctx.strokeRect(x - w/2, y - h/2, w, h);
        
        ctx.fillStyle = 'rgba(0, 212, 255, 0.3)';
        ctx.fillRect(x - w/2, y - h/2, w, h);
        
        const className = YOLO_CLASSES[ann.class_id] || 'other';
        ctx.fillStyle = '#000';
        ctx.fillRect(x - w/2, y - h/2 - 20, ctx.measureText(className).width + 10, 20);
        ctx.fillStyle = '#fff';
        ctx.font = '12px Arial';
        ctx.fillText(className, x - w/2 + 5, y - h/2 - 5);
    });
}

// 渲染标注列表
function renderAnnotations() {
    annotationList.innerHTML = '';
    
    annotations.forEach((ann, index) => {
        const div = document.createElement('div');
        div.className = 'annotation-item';
        
        const className = YOLO_CLASSES[ann.class_id] || 'other';
        
        div.innerHTML = `
            <label>类别</label>
            <select class="class-select" data-index="${index}">
                ${YOLO_CLASSES.map((cls, i) => 
                    `<option value="${i}" ${i === ann.class_id ? 'selected' : ''}>${cls}</option>`
                ).join('')}
            </select>
            <div class="coords">
                <input type="number" step="0.01" min="0" max="1" value="${ann.x_center.toFixed(3)}" 
                    data-field="x_center" data-index="${index}" placeholder="x_center">
                <input type="number" step="0.01" min="0" max="1" value="${ann.y_center.toFixed(3)}" 
                    data-field="y_center" data-index="${index}" placeholder="y_center">
                <input type="number" step="0.01" min="0" max="1" value="${ann.width.toFixed(3)}" 
                    data-field="width" data-index="${index}" placeholder="width">
                <input type="number" step="0.01" min="0" max="1" value="${ann.height.toFixed(3)}" 
                    data-field="height" data-index="${index}" placeholder="height">
            </div>
            <button class="btn-delete" data-index="${index}" style="margin-top:8px;background:#ef4444;color:white;border:none;padding:4px 8px;border-radius:4px;cursor:pointer;">删除</button>
        `;
        
        annotationList.appendChild(div);
    });
    
    annotationList.querySelectorAll('.class-select').forEach(select => {
        select.addEventListener('change', (e) => {
            const index = parseInt(e.target.dataset.index);
            annotations[index].class_id = parseInt(e.target.value);
            renderCanvas();
        });
    });
    
    annotationList.querySelectorAll('.coords input').forEach(input => {
        input.addEventListener('change', (e) => {
            const index = parseInt(e.target.dataset.index);
            const field = e.target.dataset.field;
            annotations[index][field] = parseFloat(e.target.value) || 0;
            renderCanvas();
        });
    });
    
    annotationList.querySelectorAll('.btn-delete').forEach(btn => {
        btn.addEventListener('click', (e) => {
            const index = parseInt(e.target.dataset.index);
            annotations.splice(index, 1);
            renderCanvas();
            renderAnnotations();
        });
    });
}

// AI 自动标注
async function aiAnnotate() {
    if (!currentFilename) return;
    
    const selectedModel = modelSelect.value;
    if (!selectedModel) {
        alert('请先选择一个模型');
        return;
    }
    
    aiAnnotateBtn.disabled = true;
    aiAnnotateBtn.textContent = '🤖 识别中...';
    
    try {
        const response = await fetch('/annotate', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                filename: currentFilename,
                model_id: selectedModel,
                selected_labels: selectedLabels  // 传入选中的标签
            })
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('识别失败: ' + data.error);
        } else if (data.annotations) {
            annotations = data.annotations.map(ann => {
                let classId = YOLO_CLASSES.indexOf(ann.class);
                if (classId === -1) classId = YOLO_CLASSES.length - 1;
                
                return {
                    class_id: classId,
                    x_center: ann.x_center,
                    y_center: ann.y_center,
                    width: ann.width,
                    height: ann.height
                };
            });
            
            renderCanvas();
            renderAnnotations();
            updateButtons();
        }
    } catch (error) {
        console.error('Annotate error:', error);
        alert('识别失败，请重试');
    }
    
    aiAnnotateBtn.disabled = false;
    aiAnnotateBtn.textContent = '🤖 AI 自动标注';
}

// 保存标注
async function saveAnnotation() {
    if (!currentFilename) return;
    
    try {
        const response = await fetch('/save_annotation', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({
                filename: currentFilename,
                annotations: annotations
            })
        });
        
        const data = await response.json();
        
        if (data.success) {
            alert('保存成功！');
        }
    } catch (error) {
        console.error('Save error:', error);
        alert('保存失败，请重试');
    }
}

// 导出 YOLO
function exportAnnotation() {
    if (!currentFilename) return;
    
    const baseName = currentFilename.replace(/\.[^/.]+$/, '');
    window.open(`/export/${baseName}.txt`, '_blank');
}

// 更新按钮状态
function updateButtons() {
    const hasImage = currentFilename !== null;
    const hasAnnotations = annotations.length > 0;
    
    aiAnnotateBtn.disabled = !hasImage;
    saveBtn.disabled = !hasImage;
    exportBtn.disabled = !hasAnnotations;
}

// 绑定事件监听器
function setupEventListeners() {
    aiAnnotateBtn.addEventListener('click', aiAnnotate);
    saveBtn.addEventListener('click', saveAnnotation);
    exportBtn.addEventListener('click', exportAnnotation);
    
    modelSelect.addEventListener('change', (e) => {
        currentModel = e.target.value;
    });
    
    configBtn.addEventListener('click', openConfigModal);
    closeModal.addEventListener('click', closeConfigModal);
    saveConfigBtn.addEventListener('click', saveConfig);
    
    window.addEventListener('click', (e) => {
        if (e.target == configModal) {
            closeConfigModal();
        }
    });
}

// 启动
init();
