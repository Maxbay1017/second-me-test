# Second-Me 架构与流程问答 (ProQA)

## 目录

1. [整体架构概述](#一整体架构概述)
2. [L0/L1/L2 三层架构详解](#二l0l1l2-三层架构详解)
3. [如何在不启动前端的情况下通过后端运行完整流程](#三如何在不启动前端的情况下通过后端运行完整流程)
4. [Knowledge Service 知识检索机制](#四knowledge-service-知识检索机制)
5. [AgentLoop 最终交互结构](#五agentloop-最终交互结构)

---

## 一、整体架构概述

### 架构流程图

```
┌─────────────────────────────────────────────────────────────────────┐
│  用户数据 (文档/图片/音频)                                            │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  L0 Layer: 原始数据 → 洞察 (Insight/Summary)                         │
│  入口: lpm_kernel/L0/l0_generator.py → L0Generator                  │
│  - insight()     提取洞察                                             │
│  - summarizer()  生成摘要                                            │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  L1 Layer: 洞察 → 身份/传记 (Biography/Shade/Cluster)                │
│  入口: lpm_kernel/L1/l1_generator.py → L1Generator                 │
│  - gen_global_biography()    全局传记                                 │
│  - gen_shade_for_cluster()  身份shade生成                           │
│  - gen_status_biography()   当前状态传记                             │
│  - gen_topics_for_shades()  主题聚类                                 │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  L2 Layer: 训练数据生成 + LoRA微调                                    │
│  入口: lpm_kernel/L2/l2_generator.py → L2Generator                 │
│  - gen_subjective_data()  生成 preference/diversity/selfqa 数据      │
│  - train.py               执行 LoRA 微调 (SFTTrainer from TRL)      │
└────────────────────────────┬────────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Inference: 微调模型推理 (AgentLoop)                                  │
│  入口: lpm_kernel/api/domains/kernel2/routes_talk.py               │
│  - ChatService.chat()      主对话逻辑                                │
│  - KnowledgeEnhancedStrategy 知识增强策略                            │
│  - local_llm_service       llama.cpp 模型服务                        │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 二、L0/L1/L2 三层架构详解

### 2.1 L0 Layer - 原始数据处理

**模块路径**: `lpm_kernel/L0/`

| 文件 | 功能 |
|------|------|
| `l0_generator.py` | L0Generator 主类 |
| `prompt.py` | L0专用提示词 |
| `models.py` | InsighterInput, SummarizerInput 数据模型 |

**核心方法**:

```python
from L0.l0_generator import L0Generator

l0 = L0Generator(llm_client=your_llm_client)

# 文件 → Insight
insight = l0.insighter(file_path)

# 文本 → Summary
summary = l0.summarizer(text_content)
```

### 2.2 L1 Layer - 身份/传记生成

**模块路径**: `lpm_kernel/L1/`

| 文件 | 功能 |
|------|------|
| `l1_generator.py` | L1Generator 主类 |
| `bio.py` | Bio, Note, Memory, Cluster, Shade 数据模型 |
| `shade_generator.py` | 生成"shades"（身份侧面） |
| `topics_generator.py` | 从笔记生成主题 |
| `status_bio_generator.py` | 生成当前状态传记 |

**核心方法**:

```python
from L1.l1_generator import L1Generator

l1 = L1Generator(llm_client=your_llm_client)

# L0输出 → Biography
bio = l1.gen_global_biography(insights)

# 聚类 → Identity shades
shades = l1.gen_shade_for_cluster(clusters)

# 笔记/Todo/聊天 → 当前状态
status = l1.gen_status_biography(notes, todos)
```

### 2.3 L2 Layer - 训练数据生成与微调

**模块路径**: `lpm_kernel/L2/`

| 文件 | 功能 |
|------|------|
| `l2_generator.py` | L2Generator 主类 |
| `train.py` | LoRA微调（SFTTrainer from TRL） |
| `data.py` | 数据处理工具 |
| `data_pipeline/` | preference, diversity, selfqa 生成器 |
| `memory_manager.py` | 训练记忆管理 |

**核心方法**:

```python
from L2.l2_generator import L2Generator

l2 = L2Generator(llm_client=your_llm_client)

# 生成训练数据
train_data = l2.gen_subjective_data(bio, shades)

# 执行 LoRA 微调
l2.train_lora(train_data)
```

---

## 三、如何在不启动前端的情况下通过后端运行完整流程

### 3.1 启动后端

```bash
cd lpm_kernel
python app.py
# 或指定端口
python app.py --port 8080
```

后端运行在 `http://localhost:8000`

### 3.2 所有流程总览

#### 流程1: 完整流水线 (L0 → L1 → L2 → 训练)

```
POST /api/trainprocess/start
```

**参数**:
```json
{
  "model_name": "llama-3.2",
  "learning_rate": 1e-4,
  "number_of_epochs": 3,
  "data_synthesis_mode": "standard",
  "use_cuda": false
}
```

**完整步骤顺序** (ProcessStep):

| 步骤 | API端点 | 说明 |
|------|---------|------|
| 1 | `POST /api/trainprocess/start` | 启动完整流程 |
| 2 | Health check | 健康检查 |
| 3 | LIST_DOCUMENTS | 列出文档 |
| 4 | GENERATE_DOCUMENT_EMBEDDINGS | 生成文档向量 |
| 5 | CHUNK_DOCUMENT | 分块处理 |
| 6 | CHUNK_EMBEDDING | 块向量生成 |
| 7 | EXTRACT_DIMENSIONAL_TOPICS | 提取主题 (L1) |
| 8 | GENERATE_BIOGRAPHY | 生成传记 (L1) |
| 9 | MODEL_DOWNLOAD | 下载基座模型 |
| 10 | MAP_ENTITY_NETWORK | 实体网络 |
| 11 | DECODE_PREFERENCE_PATTERNS | 偏好模式 |
| 12 | REINFORCE_IDENTITY | 身份强化 |
| 13 | AUGMENT_CONTENT_RETENTION | 内容增强 |
| 14 | TRAIN | LoRA训练 |
| 15 | MERGE_WEIGHTS | 合并权重 |
| 16 | CONVERT_MODEL | 转换模型 |

**查看进度**: `GET /api/trainprocess/progress/<model_name>`
**查看日志**: `GET /api/trainprocess/logs`

#### 流程2: 仅数据处理 (L0 + L1，不训练)

```bash
# Step 1: 扫描文档
POST /api/documents/scan

# Step 2: 分析文档 (L0)
POST /api/documents/analyze

# Step 3: 处理分块
POST /api/documents/chunks/process

# Step 4: 生成文档向量
POST /api/documents/<id>/embedding

# Step 5: 生成块向量
POST /api/documents/<id>/chunk/embedding
```

#### 流程3: 仅训练 (跳过数据处理，从已有L1数据开始)

```bash
POST /api/trainprocess/retrain
# 重置进度到数据处理阶段，然后重新开始训练
```

#### 流程4: 对话交互 (AgentLoop + 微调模型)

```bash
# 对话 (流式)
POST /api/talk/chat
{
  "message": "你好",
  "enable_l0_retrieval": true,
  "enable_l1_retrieval": true,
  "temperature": 0.01,
  "max_tokens": 2000
}

# 对话 (非流式JSON)
POST /api/talk/chat_json

# 高级对话 (多阶段处理)
POST /api/talk/advanced_chat
{
  "requirement": "帮我...",
  "max_iterations": 3,
  "enable_l0_retrieval": true,
  "enable_l1_retrieval": true
}
```

#### 流程5: 数据管理

```bash
# 列出文档
GET /api/documents/list

# 获取文档L0数据
GET /api/documents/<id>/l0

# 获取传记 (L1)
GET /api/kernel/bio

# 列出shades (L1)
GET /api/kernel/shades
```

### 3.3 核心API汇总

| 功能 | 方法 | 路径 |
|------|------|------|
| 启动完整训练流程 | POST | `/api/trainprocess/start` |
| 获取训练进度 | GET | `/api/trainprocess/progress/<model_name>` |
| 获取训练日志 | GET | `/api/trainprocess/logs` |
| 停止训练 | POST | `/api/trainprocess/stop` |
| 重置训练 | POST | `/api/trainprocess/retrain` |
| 扫描文档 | POST | `/api/documents/scan` |
| 分析文档 (L0) | POST | `/api/documents/analyze` |
| 处理分块 | POST | `/api/documents/chunks/process` |
| 生成文档向量 | POST | `/api/documents/<id>/embedding` |
| 生成块向量 | POST | `/api/documents/<id>/chunk/embedding` |
| 对话 | POST | `/api/talk/chat` |
| 高级对话 | POST | `/api/talk/advanced_chat` |
| 列出文档 | GET | `/api/documents/list` |

### 3.4 最简调用示例

```bash
# 1. 启动后端
cd lpm_kernel && python app.py &

# 2. 扫描文档
curl -X POST http://localhost:8000/api/documents/scan

# 3. 分析文档 (L0)
curl -X POST http://localhost:8000/api/documents/analyze

# 4. 启动完整训练流程
curl -X POST http://localhost:8000/api/trainprocess/start \
  -H "Content-Type: application/json" \
  -d '{"model_name": "llama-3.2", "use_cuda": false}'

# 5. 训练完成后，启动对话
curl -X POST http://localhost:8000/api/talk/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "你好", "enable_l0_retrieval": true, "enable_l1_retrieval": true}'
```

---

## 四、Knowledge Service 知识检索机制

### 4.1 知识来源

知识分为 **L0** 和 **L1** 两层，存储在 **ChromaDB** 向量数据库中：

#### L0 知识 (原始文档块)

| 来源 | 说明 |
|------|------|
| 用户上传的文档 | PDF/TXT/Markdown 等原始文件内容 |
| 文档分块 (chunks) | 按 chunk_size 切分的文本片段 |
| 存储位置 | ChromaDB `document_chunks` collection |

**检索方式**:

```python
# knowledge_service.py:L0KnowledgeRetriever
similar_chunks = embedding_service.search_similar_chunks(query, limit=3)
# 返回与query相似度 > 0.7 的最多3个文档块内容
```

#### L1 知识 (身份/Shade)

| 来源 | 说明 |
|------|------|
| `L1Bio` 表 | 用户的全局传记 (content, summary, third_view等) |
| `L1Shade` 表 | 用户的身份"shade" (name, aspect, desc_third_view等) |
| 存储位置 | MySQL数据库 + ChromaDB 向量检索 |

**L1Shade 数据库结构**:

| 字段 | 说明 |
|------|------|
| `name` | Shade名称 (如"技术专家"、"音乐爱好者") |
| `aspect` | 方面 |
| `desc_third_view` | 第三人称描述 |
| `content_third_view` | 第三人称内容 |
| `desc_second_view` | 第二人称描述 |
| `content_second_view` | 第二人称内容 |

### 4.2 检索配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `similarity_threshold` | 0.7 | 相似度阈值 |
| `max_chunks` (L0) | 3 | L0检索返回的最大块数 |
| `max_shades` (L1) | 3 | L1检索返回的最大shade数 |

### 4.3 检索流程

```python
# L0KnowledgeRetriever.retrieve(query)
1. search_similar_chunks(query, limit=3)
2. 过滤相似度 < 0.7 的结果
3. 拼接返回: "\n\n".join(knowledge_parts)

# L1KnowledgeRetriever.retrieve(query)
1. get_latest_global_bio() 获取最新传记
2. 为每个shade生成embedding
3. 计算query与各shade的相似度
4. 过滤并返回top 3相似的shade
```

---

## 五、AgentLoop 最终交互结构

### 5.1 AgentLoop 完整流程图

```
┌─────────────────────────────────────────────────────────────────┐
│                     User Message                                 │
│                     (用户输入)                                    │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│              MultiTurnMessageBuilder                            │
│  构建策略链 (Strategy Chain):                                    │
│  [BasePromptStrategy] → [RoleBasedStrategy] →                   │
│                         [KnowledgeEnhancedStrategy]              │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│           KnowledgeEnhancedStrategy                              │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ 1. 如果 enable_l0_retrieval=true:                        │   │
│  │    L0KnowledgeRetriever.retrieve(user_message)          │   │
│  │    → 从ChromaDB检索相似文档块 (原始知识)                 │   │
│  │    → 拼入prompt: "Reference knowledge:\n<chunk内容>"      │   │
│  │                                                          │   │
│  │ 2. 如果 enable_l1_retrieval=true:                        │   │
│  │    L1KnowledgeRetriever.retrieve(user_message)          │   │
│  │    → 检索相似的Shade (身份侧面)                         │   │
│  │    → 拼入prompt: "Reference shades:\n<shade信息>"        │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    完整 Prompt 组装                              │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ system:                                                  │   │
│  │ [Role System Prompt / Base System Prompt]               │   │
│  │                                                          │   │
│  │ [Reference knowledge:                                    │   │
│  │   <L0检索的文档块内容>  ...]                             │   │
│  │                                                          │   │
│  │ [Reference shades:                                       │   │
│  │   Shade: 技术专家                                        │   │
│  │   Description: ... 相似度: 0.85]                         │   │
│  │                                                          │   │
│  │ user: <用户当前消息>                                      │   │
│  │                                                          │   │
│  │ assistant: <历史对话 (MultiTurn)>                        │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                local_llm_service (llama.cpp)                     │
│         local_llm_service.client.chat.completions.create()       │
│                      ↓ 流式响应                                  │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    返回给用户                                    │
│              (Streaming Response)                               │
└─────────────────────────────────────────────────────────────────┘
```

### 5.2 上下文工程核心代码路径

```python
# 1. 入口: routes_talk.py:chat()
response = chat_service.chat(
    request=body,
    stream=True,
)

# 2. ChatService.chat() → MultiTurnMessageBuilder.build_messages()
messages = message_builder.build_messages()

# 3. 策略链组装 (prompt_builder.py)
for strategy_class in strategy_chain:
    current_strategy = strategy_class(base_strategy=current_strategy)

# 4. KnowledgeEnhancedStrategy.build_prompt()
#    → default_retriever.retrieve(user_message)  # L0
#    → default_l1_retriever.retrieve(user_message)  # L1

# 5. 最终请求
current_client.chat.completions.create(
    messages=messages,  # 包含系统Prompt + 检索到的知识 + 历史 + 当前消息
    temperature=request.temperature,
    max_tokens=request.max_tokens,
    stream=True
)
```

### 5.3 完整上下文结构示例

```
messages = [
    {
        "role": "system",
        "content": "你是一个有帮助的AI助手。\n\nReference knowledge:\n用户在2024年写过一篇关于Python异步编程的技术文章，主要讨论了asyncio和aiohttp的使用...\n\nReference shades:\nShade: 技术专家\nDescription: 对新技术有浓厚兴趣，擅长深入分析技术细节\nSimilarity: 0.82"
    },
    {
        "role": "user",
        "content": "什么是异步编程？"
    },
    {
        "role": "assistant",
        "content": "异步编程是一种..."  // 历史对话
    },
    {
        "role": "user",
        "content": "再详细说说aiohttp"  // 当前消息
    }
]
```

### 5.4 关键文件索引

| 组件 | 路径 |
|------|------|
| Flask入口 | `lpm_kernel/app.py` |
| L0生成器 | `lpm_kernel/L0/l0_generator.py` |
| L1生成器 | `lpm_kernel/L1/l1_generator.py` |
| L2生成器 | `lpm_kernel/L2/l2_generator.py` |
| L2训练 | `lpm_kernel/L2/train.py` |
| LLM服务 | `lpm_kernel/api/services/local_llm_service.py` |
| Chat服务 | `lpm_kernel/api/domains/kernel2/services/chat_service.py` |
| 知识检索 | `lpm_kernel/api/domains/kernel2/services/knowledge_service.py` |
| 提示词构建 | `lpm_kernel/api/domains/kernel2/services/prompt_builder.py` |
| 消息构建 | `lpm_kernel/api/domains/kernel2/services/message_builder.py` |
| 对话路由 | `lpm_kernel/api/domains/kernel2/routes_talk.py` |
| 训练流程 | `lpm_kernel/api/domains/trainprocess/routes.py` |
| 向量存储 | `lpm_kernel/file_data/embedding_service.py` (ChromaDB) |
| 数据库模型 | `lpm_kernel/models/l1.py` |

### 5.5 AgentLoop 本质

**AgentLoop 本质上是一个 RAG (Retrieval-Augmented Generation) 流程**:

1. 用 **L0/L1 检索** 增强上下文
2. 将检索到的 **用户个人知识** (文档块) 和 **身份信息** (Shades) 拼入 System Prompt
3. 让 **微调后的模型** 能够基于用户的个人知识和身份来回答问题
4. 支持 **Multi-Turn** 对话历史

---

*文档生成时间: 2026-03-23*
