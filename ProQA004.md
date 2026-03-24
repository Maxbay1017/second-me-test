# Second-Me 架构与流程问答 (ProQA004)

## 目录

1. [资源目录与 API 调用流程](#一资源目录与-api-调用流程)
2. [POST /api/trainprocess/start 完整参数说明](#二post-apitrainprocessstart-完整参数说明)

---

## 一、资源目录与 API 调用流程

### 1.1 资源目录结构

```
lpm_kernel/resources/
├── raw_content/           # ★ 用户放置原始文件
│   ├── document.pdf
│   ├── notes.md
│   └── ...
└── model/                 # 模型文件
    ├── base_model/
    └── output/
```

### 1.2 完整调用流程

**两步完成 L0 → L1 → L2 → 训练 → 得到微调模型：**

```bash
# Step 1: 扫描文件入库
POST /api/documents/scan

# Step 2: 启动完整训练流程
POST /api/trainprocess/start
```

### 1.3 为什么需要先调用 scan

`POST /api/documents/scan` 会：
1. 读取 `resources/raw_content/` 目录下的所有文件
2. 解析文件内容（PDF/TXT/MD/图片/音频等）
3. 将内容存入数据库 `Document` 表的 `raw_content` 字段
4. 返回扫描结果：`{ "code": 0, "data": [{文档列表}] }`

**注意**：`POST /api/trainprocess/start` 本身**不会**自动扫描 `raw_content` 目录，它只从数据库读取已存在的文档。如果数据库为空，直接调用 `start` 会失败。

### 1.4 训练完成后

微调后的 GGUF 模型保存在：
```
resources/model/output/gguf/{model_name}/model.gguf
```

使用 Agent Chat：
```bash
POST /api/talk/chat
{
  "message": "你好",
  "enable_l0_retrieval": true,
  "enable_l1_retrieval": true
}
```

---

## 二、POST /api/trainprocess/start 完整参数说明

### 2.1 请求示例

```bash
curl -X POST http://localhost:5000/api/trainprocess/start \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "learning_rate": 0.0001,
    "number_of_epochs": 3,
    "concurrency_threads": 4,
    "data_synthesis_mode": "default",
    "use_cuda": false,
    "is_cot": false
  }'
```

### 2.2 参数说明

| 参数 | 类型 | 必需 | 默认值 | 说明 |
|------|------|------|--------|------|
| `model_name` | string | **是** | - | HuggingFace 模型名，如 `Qwen/Qwen2.5-0.5B-Instruct` |
| `learning_rate` | float | 否 | 配置值 | 学习率，如 `0.0001` |
| `number_of_epochs` | int | 否 | `3` | 训练轮数 |
| `concurrency_threads` | int | 否 | 配置值 | 数据合成的并发线程数 |
| `data_synthesis_mode` | string | 否 | `"default"` | 数据合成模式 |
| `use_cuda` | bool | 否 | `false` | 是否使用 GPU 训练 |
| `is_cot` | bool | 否 | `false` | 是否启用思维链 |

### 2.3 返回示例

```json
{
  "code": 0,
  "message": "success",
  "data": {
    "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
    "learning_rate": 0.0001,
    "number_of_epochs": 3,
    "concurrency_threads": 4,
    "data_synthesis_mode": "default",
    "use_cuda": false,
    "is_cot": false
  }
}
```

### 2.4 完整流水线步骤

调用 `start` 后，按顺序执行：

| 顺序 | 步骤 | 说明 |
|------|------|------|
| 1 | `MODEL_DOWNLOAD` | 下载基座模型 |
| 2 | `LIST_DOCUMENTS` | 从数据库读取文档 |
| 3 | `GENERATE_DOCUMENT_EMBEDDINGS` | 生成文档向量 |
| 4 | `CHUNK_DOCUMENT` | 文档分块 |
| 5 | `CHUNK_EMBEDDING` | 块向量生成 |
| 6 | `EXTRACT_DIMENSIONAL_TOPICS` | **L0** 提取洞察 |
| 7 | `GENERATE_BIOGRAPHY` | **L1** 生成传记 |
| 8 | `MAP_ENTITY_NETWORK` | **L2** 实体网络 |
| 9 | `DECODE_PREFERENCE_PATTERNS` | **L2** 偏好数据 |
| 10 | `REINFORCE_IDENTITY` | **L2** 身份强化 |
| 11 | `AUGMENT_CONTENT_RETENTION` | **L2** 多样性数据 |
| 12 | `TRAIN` | LoRA 微调 |
| 13 | `MERGE_WEIGHTS` | 合并 LoRA 权重 |
| 14 | `CONVERT_MODEL` | 转换为 GGUF |

### 2.5 监控训练进度

```bash
# 实时日志 SSE 流
GET /api/trainprocess/logs

# 获取进度状态
GET /api/trainprocess/progress/<model_name>

# 停止训练
POST /api/trainprocess/stop
```

---

*文档生成时间: 2026-03-24*
