# Second Me 后端复现 - 7天课程

## 课程目标
通过7天的学习，复现Second Me后端的核心功能，最终训练出一个可对话的PLM Agent（基于终端）。

## 课程安排

| 天数 | 主题 | 核心功能 | 代码量(预估) |
|------|------|----------|--------------|
| Day 1 | 基础环境搭建 & API入门 | Flask基础、文档上传、L0洞察提取 | ~300行 |
| Day 2 | L1画像生成 -Biography | 用户传记生成、聚类分析 | ~400行 |
| Day 3 | L1画像生成 -Topics & Shades | 主题提取、性格分片 | ~350行 |
| Day 4 | 数据管道构建 | 训练数据预处理、偏好数据生成 | ~500行 |
| Day 5 | 模型微调基础 | LoRA微调、TRL训练入门 | ~400行 |
| Day 6 | 对话系统集成 | Chat服务、Prompt构建、知识库 | ~450行 |
| Day 7 | 完整Pipeline整合 | 端到端训练+对话测试 | ~300行 |

---

## Day 1: 基础环境搭建 & API入门

### 学习目标
- 搭建Python开发环境（使用uv）
- 理解Flask REST API基础
- 实现文档上传和L0洞察提取

### 核心代码
```
day1/
├── pyproject.toml          # 项目配置(uv)
├── src/
│   └── day1/
│       ├── __init__.py
│       ├── app.py                 # Flask主应用
│       ├── l0_insighter.py       # L0洞察提取
│       └── routes/
│           └── documents.py       # 文档上传路由
└── tests/
    └── test_l0.py
```

### 关键实现
1. **Flask应用**: 注册蓝图的REST API
2. **文档上传**: 支持PDF、TXT、Markdown
3. **L0 Generator**: 调用LLM提取文档洞察

### 依赖
- flask
- openai
- pypdf / pdfplumber

---

## Day 2: L1画像生成 - Biography

### 学习目标
- 理解用户画像概念
- 实现全局传记(Global Biography)生成
- 实现聚类(Cluster)分析

### 核心代码
```
day2/
├── src/day1/                     # 继承Day1
└── src/day2/
    ├── l1_generator.py           # L1主生成器
    ├── bio.py                    # 数据模型
    ├── routes/
    │   └── l1.py                 # L1路由
    └── services/
        ├── biography_service.py # 传记生成
        └── cluster_service.py   # 聚类分析
```

### 关键实现
1. **Bio模型**: 用户传记数据结构
2. **Cluster分析**: 基于embedding的聚类
3. **全局传记生成**: 从insights生成用户画像

### 依赖
- langchain
- sentence-transformers
- scikit-learn

---

## Day 3: L1画像生成 - Topics & Shades

### 学习目标
- 实现主题(Topic)提取
- 实现性格分片(Shade)分析
- 生成个性化用户画像

### 核心代码
```
day3/
├── src/day1-2/                   # 继承
└── src/day3/
    ├── topics_generator.py       # 主题生成
    ├── shade_generator.py        # 分片生成
    └── routes/
        └── topics.py
```

### 关键实现
1. **Topic生成**: 从insights提取主题标签
2. **Shade分析**: 用户性格多维度分析
3. **状态传记**: 当前状态生成

---

## Day 4: 数据管道构建

### 学习目标
- 构建训练数据管道
- 生成多种训练数据：Context、Preference、SelfQA、Diversity
- 数据格式化和Tokenization

### 核心代码
```
day4/
├── src/day1-3/
└── src/day4/
    ├── data_pipeline/
    │   ├── context_generator.py  # 上下文数据
    │   ├── preference_generator.py # 偏好数据
    │   ├── selfqa_generator.py   # 自问自答数据
    │   └── diversity_generator.py # 多样性数据
    └── data_prep.py              # 数据准备主逻辑
```

### 关键实现
1. **Context Data**: 用户背景数据生成
2. **Preference Data**: 偏好问答对生成
3. **SelfQA**: 自问自答数据生成
4. **Tokenization**: tiktoken分词

---

## Day 5: 模型微调基础

### 学习目标
- 理解LoRA微调原理
- 使用TRL进行SFT训练
- 模型转换(HF→GGUF)

### 核心代码
```
day5/
├── src/day1-4/
└── src/day5/
    ├── trainer.py                # SFT训练器
    ├── lora_config.py            # LoRA配置
    └── model_converter.py        # 模型格式转换
```

### 关键实现
1. **SFT训练**: 使用TRL的SFTTrainer
2. **LoRA配置**: PEFT LoRA参数设置
3. **模型转换**: HuggingFace → GGUF

### 依赖
- trl
- peft
- transformers
- torch

---

## Day 6: 对话系统集成

### 学习目标
- 实现Chat服务
- 构建Prompt模板
- 集成知识库检索

### 核心代码
```
day6/
├── src/day1-5/
└── src/day6/
    ├── chat_service.py           # 对话服务
    ├── prompt_builder.py         # Prompt构建
    ├── knowledge_retrieval.py    # 知识检索
    └── routes/
        └── chat.py               # 对话路由
```

### 关键实现
1. **Chat服务**: 流式对话响应
2. **Prompt构建**: 系统Prompt + 用户画像
3. **知识检索**: ChromaDB向量检索

### 依赖
- chromadb
- llama-cpp-python

---

## Day 7: 完整Pipeline整合

### 学习目标
- 整合所有模块
- 端到端训练流程
- 终端对话测试

### 核心代码
```
day7/
├── src/
│   ├── pipeline.py               # 完整Pipeline
│   └── terminal_agent.py          # 终端对话Agent
└── main.py                       # 入口脚本
```

### 关键实现
1. **Pipeline编排**: L0→L1→L2完整流程
2. **终端Agent**: 基于llama.cpp的CLI对话
3. **测试验证**: 端到端功能验证

---

## 技术栈

| 类别 | 技术 |
|------|------|
| 包管理 | uv |
| Web框架 | Flask |
| LLM调用 | OpenAI SDK / LangChain |
| 向量数据库 | ChromaDB |
|  Embeddings | sentence-transformers |
| 模型训练 | transformers + peft + trl |
| 模型推理 | llama.cpp |
| 数据库 | SQLAlchemy |

---

## 最终产物

完成7天后，你将拥有：
1. 一个完整的REST API服务
2. 文档→洞察→画像→训练数据的Pipeline
3. 一个微调后的LoRA权重
4. 一个可对话的终端Agent (CLI)

## 使用方法

```bash
# 安装依赖
uv sync

# 启动API
uv run python -m day1.app

# 训练模型
uv run python -m day5.trainer --data data.json

# 终端对话
uv run python -m day7.terminal_agent
```

---

## 注意事项

1. **API Key**: 需要配置OpenAI API Key (或使用本地LLM)
2. **GPU**: Day 5需要GPU支持(建议8GB+显存)
3. **模型**: 需要下载基础模型(推荐Qwen-0.5B或Phi-2)
4. **顺序**: 必须按天数顺序学习，后一天依赖前一天代码
