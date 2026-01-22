# RS Wetland Agent - 遥感湿地智能分析系统

<div align="center">

**基于大语言模型的智能遥感影像分析平台**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/)
[![CrewAI](https://img.shields.io/badge/CrewAI-0.201.1+-green.svg)](https://github.com/joaomdmoura/crewAI)
[![Flask](https://img.shields.io/badge/Flask-2.0+-red.svg)](https://flask.palletsprojects.com/)

</div>

---

## 📋 目录

- [项目简介](#项目简介)
- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [智能体介绍](#智能体介绍)
- [快速开始](#快速开始)
- [使用指南](#使用指南)
- [API接口](#api接口)
- [工具说明](#工具说明)
- [项目结构](#项目结构)

---

## 🌟 项目简介

**RS Wetland Agent** 是一个基于大语言模型（LLM）和多智能体协作框架的智能遥感影像分析系统。该系统专注于湿地遥感分类与分析，通过自然语言交互，自动完成从模型选择、参数配置到影像处理的全流程任务。

### 核心优势

- 🤖 **智能化**: 基于LLM理解自然语言指令，自动规划执行流程
- 🔄 **多智能体协作**: 采用层级化管理，多个专业智能体分工协作
- 🎯 **专业化**: 针对湿地遥感分析场景深度优化
- 🛠️ **工具丰富**: 集成深度学习、机器学习、图像处理等多种方法
- 🌐 **Web化**: 提供REST API，可与前端应用集成

### 适用场景

- ✅ 湿地类型分类（红树林、盐沼、潮滩等）
- ✅ 土地覆盖分类
- ✅ 地物提取与识别
- ✅ 影像增强与边缘检测
- ✅ 多源数据融合分析

---

## 🚀 核心特性

### 1. 自然语言交互
```
用户: "请对这张影像进行红树林分类"
系统: 自动选择mangroveDeeplabv3plus模型，配置最优参数，执行推理
```

### 2. 智能模型选择
- 预训练深度学习模型（DeepLabV3+, UNet++, Mask R-CNN等）
- 传统机器学习方法（K-means聚类、SVM等）
- 文本提示分割（LangSAM）

### 3. 自适应参数配置
系统根据影像特征和任务需求，自动优化：
- 窗口大小（window_size）
- 重叠度（overlap）
- 批次大小（batch_size）
- 置信度阈值（confidence_threshold）

### 4. 多任务协同处理
- 影像分类与分割
- 结果后处理与融合
- 数字图像处理（边缘检测、增强）

---

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                         用户层                               │
│                  (自然语言指令 + 遥感影像)                    │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                      Web API 层                              │
│                  Flask REST API (/api/chat)                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                   智能体协作层 (CrewAI)                      │
│                                                               │
│  ┌────────────────────────────────────────────────────┐    │
│  │          Manager (任务管理协调者)                   │    │
│  │  - 解析用户意图                                     │    │
│  │  - 任务分解与分配                                   │    │
│  │  - 协调子智能体                                     │    │
│  └────────┬───────────────┬───────────────┬──────────┘    │
│           │               │               │                 │
│  ┌────────▼─────┐  ┌─────▼──────┐  ┌─────▼──────┐        │
│  │ Model        │  │ Post-      │  │ Digital    │        │
│  │ Selector     │  │ Processing │  │ Processing │        │
│  │              │  │            │  │            │        │
│  │ 模型分析专家  │  │ 后处理专家  │  │ 数字处理专家│        │
│  └────────┬─────┘  └─────┬──────┘  └─────┬──────┘        │
│           │               │               │                 │
└───────────┼───────────────┼───────────────┼────────────────┘
            │               │               │
            ▼               ▼               ▼
┌─────────────────────────────────────────────────────────────┐
│                        工具层                                │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐    │
│  │ ModelList    │  │ ResultMerge  │  │ EdgeDetection│    │
│  │ RSModelInfer │  │ SaveResult   │  │ ImageEnhance │    │
│  │ KMeans       │  │              │  │              │    │
│  │ LangSAM      │  │              │  │              │    │
│  └──────────────┘  └──────────────┘  └──────────────┘    │
└─────────────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────────────┐
│                      执行层                                  │
│  GeoAI-Py  |  Rasterio  |  OpenCV  |  Scikit-learn         │
└─────────────────────────────────────────────────────────────┘
```

### 工作流程

1. **用户请求** → Web API接收自然语言指令和影像数据
2. **任务解析** → Manager智能体分析任务类型和需求
3. **任务分配** → 根据任务特点分配给对应的专业智能体
4. **工具调用** → 智能体选择合适的工具执行具体操作
5. **结果返回** → 处理结果返回给用户，支持预览和下载

---

## 🤖 智能体介绍

系统采用**层级化多智能体协作**架构（Hierarchical Process），由1个管理者和3个专业智能体组成。

### 1. Manager - 任务管理协调者

**角色**: Task Management Coordinator

**职责**:
- 🎯 解析用户的自然语言指令
- 🔍 判断任务类型（分类/处理/对话）
- 📋 制定任务执行计划
- 👥 协调和调度子智能体
- ⚖️ 确保任务顺序和资源分配

**决策逻辑**:
- 分析用户输入是否需要工具执行
- 区分是实际处理需求还是简单咨询
- 根据任务复杂度决定执行路径

**示例场景**:
```
用户输入: "请对这张影像进行红树林分类"
Manager决策: 
  → 识别为"分类任务"
  → 分配给 Model Selector
  → 后续可能需要 Post-Processing Agent
```

---

### 2. Model Selector - 遥感分析专家

**角色**: Remote Sensing Analysis Specialist

**职责**:
- 🔎 分析影像特征和用户需求
- 🤖 选择最合适的分析方法
- ⚙️ 配置最优参数
- 🚀 执行模型推理
- 📊 生成分析结果

**专业知识**:
- **深度学习模型**: UNet++, DeepLabV3+, Mask R-CNN等
- **机器学习方法**: Random Forest, SVM, Decision Trees
- **无监督学习**: K-means, ISODATA, 层次聚类
- **降维方法**: PCA, t-SNE
- **文本分割**: LangSAM（自然语言提示分割）

**配备工具**:
| 工具 | 用途 |
|------|------|
| `ModelListTool` | 查询可用的预训练模型 |
| `RSModelInferTool` | 执行深度学习模型推理 |
| `KMeansClusteringTool` | K-means无监督分类 |
| `LangSAMTool` | 基于文本提示的语义分割 |

**决策策略**:
1. **优先级**: 预训练模型 > LangSAM > 传统方法
2. **选择逻辑**:
   - 有明确地物类型（如红树林）→ 使用预训练模型
   - 用自然语言描述地物 → 使用LangSAM
   - 通用分类无特定目标 → 使用K-means

**示例场景**:

**场景A: 预训练模型**
```
用户: "识别这张影像中的红树林"
Model Selector:
  1. 查询模型列表 → 找到 mangroveDeeplabv3plus
  2. 分析影像 → 10m分辨率，Sentinel-2
  3. 配置参数 → window_size=256, overlap=128
  4. 执行推理 → 输出分类结果
```

**场景B: 文本提示分割**
```
用户: "提取影像中的水体区域"
Model Selector:
  1. 查询模型列表 → 无水体专用模型
  2. 识别自然语言描述 → "水体"
  3. 使用LangSAM → text_prompt="water body"
  4. 执行分割 → 输出水体掩膜
```

**场景C: 无监督聚类**
```
用户: "对这张影像进行分类，分成5类"
Model Selector:
  1. 识别为通用分类 → 无特定目标
  2. 提取参数 → n_clusters=5
  3. 使用K-means聚类
  4. 输出分类结果
```

---

### 3. Post-Processing Agent - 后处理专家

**角色**: Remote Sensing Classification Post-Processing Specialist

**职责**:
- 🔧 结果质量评估与优化
- 🔄 多结果融合与集成
- 💾 结果保存与输出
- 📈 质量指标计算

**专业技能**:
- 优先级规则融合
- 置信度加权集成
- 空间一致性检查
- 形态学后处理
- 噪声消除

**配备工具**:
| 工具 | 用途 |
|------|------|
| `ResultMergeTool` | 融合多个分类结果 |
| `SaveResultTool` | 保存处理结果到指定位置 |

**触发条件** (智能判断):
- ✅ 用户明确要求融合/集成
- ✅ 同一影像存在多个分类结果
- ✅ 需要合并多张影像的结果
- ✅ 用户要求多类综合分类

**工作流程**:
```
输入: 多个分类结果
  ↓
质量评估 (置信度、一致性)
  ↓
融合策略选择 (优先级/加权/投票)
  ↓
空间后处理 (滤波、形态学)
  ↓
结果优化输出
```

**示例场景**:
```
用户: "请融合红树林和盐沼的分类结果"
Post-Processing Agent:
  1. 接收两个分类结果
  2. 应用优先级规则 (红树林 > 盐沼)
  3. 处理重叠区域
  4. 形态学平滑边界
  5. 保存融合结果
```

---

### 4. Digital Processing Agent - 数字处理专家

**角色**: Remote Sensing Digital Processing Specialist

**职责**:
- 🖼️ 影像增强
- 🔍 边缘检测
- 🎨 空间滤波
- 📐 特征提取

**专业技能**:
- **边缘检测**: Canny, Sobel, Laplacian, 形态学算子
- **影像增强**: 直方图均衡化、对比度调整、降噪
- **空间分析**: 卷积滤波、形态学操作

**配备工具**:
| 工具 | 用途 |
|------|------|
| `EdgeDetectionTool` | 边缘和边界提取 |
| `ImageEnhancementTool` | 影像质量改善 |

**触发条件**:
- 用户请求影像增强
- 需要边缘检测
- 要求对比度调整或降噪

**示例场景**:

**场景A: 边缘检测**
```
用户: "检测这张影像的地物边界"
Digital Processing Agent:
  1. 选择Canny边缘检测
  2. 自动调整阈值参数
  3. 提取边缘信息
  4. 输出边缘图像
```

**场景B: 影像增强**
```
用户: "这张影像太暗了，增强一下"
Digital Processing Agent:
  1. 分析影像直方图
  2. 应用直方图均衡化
  3. 调整对比度
  4. 输出增强影像
```

---

### 🔄 智能体协作示例

#### 复杂任务: 多源湿地分类

```
用户请求: "对这两张影像进行湿地分类，识别红树林和盐沼，然后融合结果"

执行流程:

┌─────────────────────────────────────────┐
│ Manager: 任务分解                        │
│  - 任务1: 红树林分类 (影像A)            │
│  - 任务2: 盐沼分类 (影像B)              │
│  - 任务3: 结果融合                       │
└─────────┬───────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────┐
│ Model Selector: 分类执行                │
│  Step 1: 使用mangroveDeeplabv3plus       │
│          → 输出红树林分类结果            │
│  Step 2: 使用saltMarsh模型              │
│          → 输出盐沼分类结果              │
└─────────┬───────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────┐
│ Post-Processing Agent: 结果融合         │
│  1. 接收两个分类结果                     │
│  2. 应用融合规则                         │
│  3. 空间一致性处理                       │
│  4. 保存最终结果                         │
└─────────────────────────────────────────┘
```

---

## 🚀 快速开始

### 环境要求

- Python >= 3.10
- CUDA支持（推荐，用于GPU加速）
- 8GB+ RAM

### 安装步骤

#### 1. 克隆项目
```bash
git clone <repository-url>
cd "RS Wetland Agent"
```

#### 2. 创建虚拟环境
```bash
# 使用 uv (推荐)
uv venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate     # Windows

# 或使用 conda
conda create -n rsagent python=3.10
conda activate rsagent
```

#### 3. 安装依赖
```bash
# 使用 uv
uv pip install -e .

# 或使用 pip
pip install -r requirements.txt
```

#### 4. 配置环境变量
```bash
# 创建 .env 文件
cp .env.example .env

# 编辑 .env 文件，添加你的 OpenAI API Key
OPENAI_API_KEY=your_api_key_here
```

#### 5. 准备模型文件
将预训练模型放置到 `models/` 目录：
```
models/
  ├── mangroveDeeplabv3plus/
  ├── saltMarsh/
  ├── tidalFlat/
  └── ...
```

#### 6. 启动服务
```bash
cd src
python app.py
```

服务将在 `http://localhost:5000` 启动。

---

## 📖 使用指南

### 方式一: Web API（推荐）

#### 1. 上传影像
```bash
curl -X POST http://localhost:5000/api/upload \
  -F "file=@/path/to/your/image.tif"
```

**响应示例**:
```json
{
  "success": true,
  "filename": "image.tif",
  "file_id": "abc123...",
  "image_preview": "data:image/png;base64,..."
}
```

#### 2. 发送分析请求
```bash
curl -X POST http://localhost:5000/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "请对上传的影像进行红树林分类",
    "user_id": "user123"
  }'
```

**响应示例**:
```json
{
  "success": true,
  "task_id": "task456...",
  "results": [{
    "raw": "成功完成红树林分类，输出文件: output/result.tif",
    "output_images": [{
      "filename": "result.tif",
      "path": "/tmp/result.tif",
      "preview": "data:image/jpeg;base64,..."
    }]
  }]
}
```

### 方式二: Python脚本

```python
from crew import RSCrew

# 初始化智能体系统
crew = RSCrew()

# 执行任务
results = crew.run(
    user_task="请对这张影像进行红树林分类",
    file_path="/path/to/image.tif"
)

# 查看结果
for result in results:
    print(result.raw)
```

---

## 🔧 使用场景示例

### 场景1: 红树林分类
```python
任务描述: "识别Sentinel-2影像中的红树林"

系统执行:
1. Manager分析 → 分类任务
2. Model Selector:
   - 查询模型 → 找到 mangroveDeeplabv3plus
   - 配置参数 → window_size=256, overlap=128
   - 执行推理 → 输出分类结果
3. 返回结果 → GeoTIFF + 预览图
```

### 场景2: 无监督聚类
```python
任务描述: "对这张影像进行聚类分析，分成8类"

系统执行:
1. Manager分析 → 无监督分类任务
2. Model Selector:
   - 选择K-means方法
   - 设置n_clusters=8
   - 执行聚类 → 输出分类图
3. 返回结果 → 聚类结果 + 统计信息
```

### 场景3: 文本提示分割
```python
任务描述: "提取影像中的建筑物和道路"

系统执行:
1. Manager分析 → 文本描述任务
2. Model Selector:
   - 无对应预训练模型
   - 使用LangSAM
   - text_prompt="buildings and roads"
   - 执行分割 → 输出掩膜
3. 返回结果 → 分割结果
```

### 场景4: 影像增强
```python
任务描述: "这张影像对比度太低，增强一下"

系统执行:
1. Manager分析 → 影像处理任务
2. Digital Processing Agent:
   - 选择增强方法
   - 应用直方图均衡化
   - 调整对比度 → 输出增强影像
3. 返回结果 → 增强后影像
```

### 场景5: 结果融合
```python
任务描述: "融合红树林和盐沼的分类结果"

系统执行:
1. Manager分析 → 后处理任务
2. 需要先有两个分类结果
3. Post-Processing Agent:
   - 读取两个结果
   - 应用融合规则
   - 处理重叠区域 → 输出融合结果
4. 返回结果 → 综合分类图
```

---

## 🌐 API接口

### 基础URL
```
http://localhost:5000/api
```

### 接口列表

#### 1. 文件上传
**端点**: `POST /upload`

**请求**:
- Content-Type: `multipart/form-data`
- 参数: `file` (文件对象)

**支持格式**: `.tif`, `.tiff`, `.png`, `.jpg`, `.jpeg`

**响应**:
```json
{
  "success": true,
  "filename": "image.tif",
  "file_id": "uuid",
  "image_preview": "base64_image_data"
}
```

#### 2. 智能对话
**端点**: `POST /chat`

**请求体**:
```json
{
  "message": "用户的自然语言指令",
  "user_id": "用户标识"
}
```

**响应**:
```json
{
  "success": true,
  "task_id": "任务ID",
  "results": [
    {
      "raw": "执行结果描述",
      "output_images": [
        {
          "filename": "result.tif",
          "path": "/path/to/result.tif",
          "preview": "base64_preview"
        }
      ]
    }
  ]
}
```

#### 3. 文件删除
**端点**: `DELETE /delete-file/<file_id>`

**请求**:
- 方法: DELETE
- 路径参数: `file_id` (文件ID，上传时返回的file_id)

**响应**:
```json
{
  "success": true,
  "message": "文件删除成功",
  "file_id": "uuid"
}
```

**错误响应**:
```json
{
  "success": false,
  "error": "文件不存在"
}
```

#### 4. 任务状态查询
**端点**: `GET /task/<task_id>`

**响应**:
```json
{
  "success": true,
  "task": {
    "status": "completed",
    "result": {...}
  }
}
```

---

## 🛠️ 工具说明

### 分类与分割工具

#### ModelListTool
- **功能**: 查询可用的预训练模型
- **返回**: 模型名称、任务类型、架构、编码器等信息

#### RSModelInferTool
- **功能**: 执行深度学习模型推理
- **支持**: 语义分割、实例分割
- **参数**:
  - `model_name`: 模型名称
  - `window_size`: 窗口大小（默认128）
  - `overlap`: 重叠度（默认64）
  - `batch_size`: 批次大小（默认8）
  - `confidence_threshold`: 置信度阈值（实例分割，默认0.95）

#### KMeansClusteringTool
- **功能**: K-means无监督聚类
- **参数**:
  - `n_clusters`: 聚类数量
  - `max_iter`: 最大迭代次数
  - `standardize`: 是否标准化
  - `use_all_bands`: 是否使用所有波段

#### LangSAMTool
- **功能**: 基于文本提示的语义分割
- **参数**:
  - `text_prompt`: 文本描述（如"buildings", "water body"）
  - `confidence_threshold`: 置信度阈值
  - `box_threshold`: 检测框阈值

### 后处理工具

#### ResultMergeTool
- **功能**: 融合多个分类结果
- **策略**: 优先级规则、置信度加权、投票机制

#### SaveResultTool
- **功能**: 保存处理结果
- **格式**: GeoTIFF、PNG等

### 图像处理工具

#### EdgeDetectionTool
- **功能**: 边缘和边界检测
- **方法**: Canny, Sobel, Laplacian, Morphological

#### ImageEnhancementTool
- **功能**: 影像质量改善
- **方法**: 直方图均衡化、对比度调整、降噪、滤波

---

## 📁 项目结构

```
RS Wetland Agent/
├── src/                          # 源代码目录
│   ├── app.py                    # Flask应用入口
│   ├── route.py                  # API路由定义
│   ├── crew.py                   # 智能体系统配置
│   ├── rsTools.py                # 遥感工具集合
│   ├── rag.py                    # RAG知识库管理
│   ├── util.py                   # 工具函数
│   └── model_registry.py         # 模型注册管理
│
├── config/                       # 配置文件目录
│   ├── agents.yaml               # 智能体配置
│   ├── tasks.yaml                # 任务配置
│   └── models.json               # 模型信息配置
│
├── knowledge/                    # 知识库目录
│   ├── wetland_knowledge.txt     # 湿地专业知识
│   ├── model_guide.md            # 模型使用指南
│   └── case_examples.md          # 案例库
│
├── models/                       # 预训练模型目录
│   ├── mangroveDeeplabv3plus/
│   ├── saltMarsh/
│   └── ...
│
├── test/                         # 测试文件目录
│   └── test_rag.py               # RAG测试
│
├── .venv/                        # 虚拟环境
├── pyproject.toml                # 项目配置
├── uv.lock                       # 依赖锁定文件
├── progress.md                   # 任务记忆文件
└── README.md                     # 项目文档
```

---

## 🔧 配置说明

### 智能体配置 (config/agents.yaml)
定义每个智能体的角色、目标和背景知识。

### 任务配置 (config/tasks.yaml)
定义每个任务的描述、指令和期望输出。

### 模型配置 (config/models.json)
注册可用的预训练模型信息：
```json
{
  "mangroveDeeplabv3plus": {
    "name": "mangroveDeeplabv3plus",
    "task": "semantic segmentation",
    "architecture": "deeplabv3plus",
    "encoder": "resnet50",
    "path": "models/mangroveDeeplabv3plus/best_model.pth"
  }
}
```

---

## 📊 性能优化建议

### 1. GPU加速
确保安装CUDA版本的PyTorch以启用GPU加速：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 2. 参数调优
- **大影像**: 增大`window_size`和`batch_size`
- **高精度**: 增大`overlap`到窗口大小的50%
- **速度优先**: 减小`overlap`和`batch_size`

### 3. 内存管理
- 处理大影像时使用滑动窗口
- 及时清理临时文件
- 合理设置`batch_size`避免内存溢出

---

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

### 贡献方式
1. Fork本项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

---

## 📄 许可证

本项目采用 MIT 许可证。详见 [LICENSE](LICENSE) 文件。

---

## 📮 联系方式

- 项目主页: [GitHub Repository]
- 问题反馈: [Issues]
- 邮箱: your.email@example.com

---

## 🙏 致谢

- [CrewAI](https://github.com/joaomdmoura/crewAI) - 多智能体协作框架
- [GeoAI-Py](https://github.com/watercore2001/geoai-py) - 遥感深度学习工具
- [LangSAM](https://github.com/luca-medeiros/lang-segment-anything) - 文本提示分割

---

<div align="center">

**⭐ 如果这个项目对你有帮助，请给个Star！⭐**

Made with ❤️ by RS Wetland Agent Team

</div>
