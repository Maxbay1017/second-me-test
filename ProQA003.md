# Second-Me 架构与流程问答 (ProQA003)

## 目录

1. [L0 之前：文档上传与扫描](#一l0-之前文档上传与扫描)
2. [resources 目录结构](#二resources-目录结构)
3. [Document 完整操作列表](#三document-完整操作列表)

---

## 一、L0 之前：文档上传与扫描

### 完整前置流程

```
用户文件 (PDF/TXT/MD/...)
         │
         ▼
┌─────────────────────────┐
│  1. 扫描文档 (scan)      │  POST /api/documents/scan
│     - 读取文件内容         │
│     - 存入 raw_content    │
│     - 创建 Document 记录   │
└─────────────────────────┘
         │
         ▼
┌─────────────────────────┐
│  2. 分析文档 (analyze)   │  POST /api/documents/analyze
│     - 调用 L0.insighter() │
│     - 调用 L0.summarizer()│
│     - 生成 title/insight  │
└─────────────────────────┘
         │
         ▼
      L0 完成
```

---

## 二、resources 目录结构

### 目录结构

```
lpm_kernel/resources/
├── raw_content/           # ★ 放置待处理的用户文件
│   ├── document.pdf
│   ├── notes.md
│   ├── image.png
│   └── audio.mp3
└── model/                 # 存放模型文件（训练用）
    ├── base_model/
    └── output/
```

**用户需要创建 `raw_content` 目录并放入测试文件**

---

## 三、Document 完整操作列表

### 3.1 支持的文件类型

| 文件类型 | 扩展名 | 处理器 |
|---------|--------|--------|
| **PDF** | `.pdf` | `pdf/processor.py` |
| **IMAGE** | `.jpg`, `.jpeg`, `.png` | `image/processor.py` |
| **DOCX** | `.docx` | (有处理器) |
| **EXCEL** | `.xlsx` | (有处理器) |
| **TEXT** | `.txt` | `text/processor.py` |
| **MARKDOWN** | `.md` | `markdown/processor.py` |

### 3.2 Document 操作 API

| API | 功能 |
|-----|------|
| `POST /api/documents/scan` | 扫描目录，创建 Document 记录 |
| `GET /api/documents/list` | 列出所有文档 |
| `POST /api/documents/analyze` | 分析文档（调用 L0） |
| `GET /api/documents/<id>/l0` | 获取文档 L0 数据 |
| `GET /api/documents/<id>/chunks` | 获取文档分块 |
| `POST /api/documents/<id>/embedding` | 生成文档级向量 |
| `POST /api/documents/<id>/chunk/embedding` | 生成 Chunk 向量 |
| `GET /api/documents/verify-embeddings` | 验证 embeddings 状态 |
| `POST /api/documents/repair` | 修复缺失的 embeddings |

### 3.3 代码调用示例

```python
from lpm_kernel.file_data.document_service import document_service

# 扫描目录
docs = document_service.scan_directory(
    directory_path="/path/to/raw_content",
    recursive=True
)

# 列出所有文档
docs = document_service.list_documents()

# 分析所有文档 (触发 L0)
all_analyzed = document_service.analyze_all_documents()

# 分析单个文档
analyzed = document_service.analyze_document(doc_id)

# 获取文档 L0 数据
l0_data = document_service.get_document_l0(document_id)

# 获取文档分块
chunks = document_service.get_document_chunks(document_id)

# 生成向量
document_service.process_document_embedding(document_id)
document_service.generate_document_chunk_embeddings(document_id)

# 验证 embeddings
results = document_service.verify_document_embeddings(verbose=True)

# 修复缺失的 embeddings
fixed = document_service.repair_documents()
```

### 3.4 Document 数据状态

```
Document.extract_status    # 提取状态 (INITIALIZED → PROCESSING → SUCCESS/FAILED)
Document.embedding_status  # 向量状态
Document.analyze_status   # 分析状态
```

---

## 附录：相关文件路径

| 组件 | 路径 |
|------|------|
| Document Service | `lpm_kernel/file_data/document_service.py` |
| Document DTO | `lpm_kernel/file_data/document_dto.py` |
| Processor 工厂 | `lpm_kernel/file_data/process_factory.py` |
| 文件类型定义 | `lpm_kernel/file_data/core/file_type.py` |
| Base Processor | `lpm_kernel/file_data/processors/processor.py` |
| L0 生成器 | `lpm_kernel/L0/l0_generator.py` |

---

*文档生成时间: 2026-03-23*
