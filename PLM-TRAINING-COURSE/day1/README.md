# Day 1: 基础环境搭建 & API入门

## 学习目标
- 搭建Python开发环境（使用uv）
- 理解Flask REST API基础
- 实现文档上传和L0洞察提取

## 核心功能

### 1. 项目配置
```toml:pyproject.toml
[project]
name = "second-me-day1"
version = "0.1.0"
description = "Day 1: 基础环境搭建 & L0洞察提取"
requires-python = ">=3.10"
dependencies = [
    "flask>=3.0.0",
    "openai>=1.50.0",
    "python-multipart>=0.0.6",
    "pdfplumber>=0.10.3",
    "pydantic>=2.5.0",
    "python-dotenv>=1.0.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0.0",
    "ruff>=0.4.0",
]

[tool.uv]
dev-dependencies = [
    "pytest>=8.0.0",
    "ruff>=0.4.0",
]
```

### 2. 目录结构
```
day1/
├── pyproject.toml
├── .env.example
├── src/
│   └── day1/
│       ├── __init__.py
│       ├── app.py              # Flask应用入口
│       ├── config.py           # 配置管理
│       ├── l0_insighter.py    # L0洞察提取
│       ├── models.py           # 数据模型
│       └── routes/
│           ├── __init__.py
│           └── documents.py   # 文档上传路由
└── tests/
    └── test_l0.py
```

## 实现代码

### 2.1 配置管理
```python:src/day1/config.py
"""配置管理"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载.env文件
load_dotenv()

class Config:
    """应用配置"""

    # API配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # 服务配置
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"

    # 文件上传配置
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./uploads")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", "16 * 1024 * 1024"))  # 16MB
    ALLOWED_EXTENSIONS = {"txt", "md", "pdf", "json"}

    @classmethod
    def init_app(cls, app):
        """初始化应用"""
        # 确保上传目录存在
        Path(cls.UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
```

### 2.2 数据模型
```python:src/day1/models.py
"""数据模型"""
from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field


class Insight(BaseModel):
    """洞察数据模型"""
    file_name: str
    file_type: str
    title: str = ""
    summary: str = ""
    keywords: List[str] = Field(default_factory=list)
    insights: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class Document(BaseModel):
    """文档模型"""
    id: Optional[int] = None
    file_name: str
    file_path: str
    file_type: str
    file_size: int
    content: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)


class UploadResponse(BaseModel):
    """上传响应"""
    success: bool
    message: str
    document: Optional[Document] = None
    insight: Optional[Insight] = None
```

### 2.3 L0洞察提取器
```python:src/day1/l0_insighter.py
"""L0洞察提取器 - 从文档中提取洞察"""
import json
from typing import List, Optional
from openai import OpenAI
from .models import Insight


class L0Insighter:
    """L0级洞察提取器

    从原始文档(图片、音频、PDF、文本)中提取洞察
    """

    def __init__(self, config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def insighter(self, file_name: str, file_type: str, content: str) -> Insight:
        """从文档中提取洞察

        Args:
            file_name: 文件名
            file_type: 文件类型
            content: 文档内容

        Returns:
            Insight对象
        """
        prompt = self._build_insight_prompt(content)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的AI助手，擅长从文档中提取关键信息和洞察。
请分析用户提供的文档，提取以下信息：
1. 文档标题（简短描述性标题）
2. 文档摘要（100字以内）
3. 关键词（3-5个）
4. 核心洞察（1-3个最重要的发现）

请以JSON格式返回结果。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.7,
        )

        result = json.loads(response.choices[0].message.content)

        return Insight(
            file_name=file_name,
            file_type=file_type,
            title=result.get("title", ""),
            summary=result.get("summary", ""),
            keywords=result.get("keywords", []),
            insights=result.get("insights", []),
        )

    def summarizer(self, file_name: str, file_type: str, content: str) -> Insight:
        """生成文档摘要

        Args:
            file_name: 文件名
            file_type: 文件类型
            content: 文档内容

        Returns:
            Insight对象
        """
        prompt = f"""请为以下文档生成简洁的摘要：

{content[:8000]}  # 限制输入长度

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的文档摘要助手。请生成简洁的摘要。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.5,
        )

        summary = response.choices[0].message.content

        return Insight(
            file_name=file_name,
            file_type=file_type,
            summary=summary,
        )

    def _build_insight_prompt(self, content: str) -> str:
        """构建洞察提取的提示词"""
        # 限制内容长度避免超过token限制
        truncated_content = content[:8000]

        return f"""请分析以下文档内容，提取关键信息：

文档内容：
{truncated_content}

请以JSON格式返回以下字段：
{{
    "title": "文档标题",
    "summary": "文档摘要(100字以内)",
    "keywords": ["关键词1", "关键词2", "关键词3"],
    "insights": ["核心洞察1", "核心洞察2"]
}}"""
```

### 2.4 文档上传路由
```python:src/day1/routes/documents.py
"""文档上传路由"""
import os
import uuid
from pathlib import Path
from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
import pdfplumber

from ..models import UploadResponse, Document
from ..l0_insighter import L0Insighter

# 创建Blueprint
document_bp = Blueprint("documents", __name__, url_prefix="/api/documents")


def allowed_file(filename: str) -> bool:
    """检查文件扩展名是否允许"""
    return "." in filename and \
           filename.rsplit(".", 1)[1].lower() in current_app.config["ALLOWED_EXTENSIONS"]


def extract_text_from_file(file_path: str, file_type: str) -> str:
    """从文件中提取文本"""
    if file_type == "pdf":
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                text += page.extract_text() or ""
        return text
    elif file_type in ["txt", "md"]:
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
    elif file_type == "json":
        import json
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return json.dumps(data, ensure_ascii=False, indent=2)
    return ""


@document_bp.route("/upload", methods=["POST"])
def upload_document():
    """上传文档并提取洞察

    POST /api/documents/upload

    Form Data:
        - file: 文件对象
        - extract_insight: 是否提取洞察(默认true)

    Returns:
        JSON: 上传结果和洞察
    """
    # 检查文件
    if "file" not in request.files:
        return jsonify({
            "success": False,
            "message": "No file provided"
        }), 400

    file = request.files["file"]

    if file.filename == "":
        return jsonify({
            "success": False,
            "message": "Empty filename"
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": f"File type not allowed. Allowed: {current_app.config['ALLOWED_EXTENSIONS']}"
        }), 400

    # 保存文件
    filename = secure_filename(file.filename)
    file_type = filename.rsplit(".", 1)[1].lower()

    # 生成唯一文件名
    unique_filename = f"{uuid.uuid4()}_{filename}"
    file_path = os.path.join(current_app.config["UPLOAD_FOLDER"], unique_filename)

    file.save(file_path)
    file_size = os.path.getsize(file_path)

    # 提取文本内容
    content = extract_text_from_file(file_path, file_type)

    # 创建文档对象
    document = Document(
        file_name=filename,
        file_path=file_path,
        file_type=file_type,
        file_size=file_size,
        content=content[:1000],  # 只保存前1000个字符
    )

    # 是否提取洞察
    extract_insight = request.form.get("extract_insight", "true").lower() == "true"
    insight = None

    if extract_insight and content:
        try:
            insighter = L0Insighter(current_app.config)
            insight = insighter.insighter(filename, file_type, content)
        except Exception as e:
            return jsonify({
                "success": False,
                "message": f"Insight extraction failed: {str(e)}"
            }), 500

    return jsonify({
        "success": True,
        "message": "Document uploaded successfully",
        "data": {
            "document": {
                "id": str(uuid.uuid4()),
                "file_name": document.file_name,
                "file_type": document.file_type,
                "file_size": document.file_size,
            },
            "insight": insight.model_dump() if insight else None
        }
    }), 200


@document_bp.route("/list", methods=["GET"])
def list_documents():
    """列出已上传的文档

    GET /api/documents/list

    Returns:
        JSON: 文档列表
    """
    upload_folder = current_app.config["UPLOAD_FOLDER"]
    documents = []

    for filename in os.listdir(upload_folder):
        file_path = os.path.join(upload_folder, filename)
        if os.path.isfile(file_path):
            documents.append({
                "file_name": filename,
                "file_size": os.path.getsize(file_path),
            })

    return jsonify({
        "success": True,
        "data": {"documents": documents}
    }), 200


@document_bp.route("/<doc_id>", methods=["GET"])
def get_document(doc_id: str):
    """获取文档详情

    GET /api/documents/<doc_id>

    Args:
        doc_id: 文档ID

    Returns:
        JSON: 文档详情
    """
    # 简化实现：直接通过文件名查找
    upload_folder = current_app.config["UPLOAD_FOLDER"]

    for filename in os.listdir(upload_folder):
        if filename.startswith(doc_id):
            file_path = os.path.join(upload_folder, filename)
            file_type = filename.rsplit(".", 1)[1].lower()
            content = extract_text_from_file(file_path, file_type)

            return jsonify({
                "success": True,
                "data": {
                    "file_name": filename,
                    "file_type": file_type,
                    "content": content[:5000],  # 限制返回内容
                }
            }), 200

    return jsonify({
        "success": False,
        "message": "Document not found"
    }), 404
```

### 2.5 Flask应用入口
```python:src/day1/app.py
"""Flask应用入口"""
from flask import Flask, jsonify
from .config import Config
from .routes.documents import document_bp


def create_app(config_class=Config):
    """创建Flask应用"""
    app = Flask(__name__)

    # 加载配置
    app.config.from_object(config_class)
    config_class.init_app(app)

    # 注册蓝图
    app.register_blueprint(document_bp)

    # 健康检查路由
    @app.route("/health", methods=["GET"])
    def health_check():
        return jsonify({
            "status": "ok",
            "service": "Second Me - Day1 API"
        }), 200

    # 根路由
    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "service": "Second Me API",
            "version": "0.1.0",
            "day": 1,
            "endpoints": [
                "GET /health - Health check",
                "POST /api/documents/upload - Upload document",
                "GET /api/documents/list - List documents",
                "GET /api/documents/<doc_id> - Get document",
            ]
        }), 200

    return app


# 主入口
if __name__ == "__main__":
    app = create_app()
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
```

### 2.6 初始化文件
```python:src/day1/__init__.py
"""Day 1: 基础环境搭建 & API入门"""
from .app import create_app
from .config import Config
from .models import Insight, Document, UploadResponse
from .l0_insighter import L0Insighter

__all__ = [
    "create_app",
    "Config",
    "Insight",
    "Document",
    "UploadResponse",
    "L0Insighter",
]
```

```python:src/day1/routes/__init__.py
"""路由模块"""
from .documents import document_bp

__all__ = ["document_bp"]
```

```python:src/day1/routes/__init__.py
"""Day 1 路由"""
```

### 2.7 测试文件
```python:tests/test_l0.py
"""L0洞察提取测试"""
import pytest
from unittest.mock import Mock, patch
from day1.models import Insight
from day1.l0_insighter import L0Insighter
from day1.config import Config


class TestL0Insighter:
    """L0洞察提取器测试"""

    @pytest.fixture
    def config(self):
        """测试配置"""
        config = Config()
        config.OPENAI_API_KEY = "test-key"
        return config

    @pytest.fixture
    def insighter(self, config):
        """创建洞察提取器"""
        return L0Insighter(config)

    @patch("day1.l0_insighter.OpenAI")
    def test_insighter(self, mock_openai, insighter):
        """测试洞察提取"""
        # Mock OpenAI响应
        mock_client = Mock()
        mock_response = Mock()
        mock_response.choices = [
            Mock(message=Mock(content='{"title": "Test", "summary": "Test summary", "keywords": ["test"], "insights": ["insight"]}'))
        ]
        mock_client.chat.completions.create.return_value = mock_response
        mock_openai.return_value = mock_client

        result = insighter.insighter("test.pdf", "pdf", "Test content")

        assert isinstance(result, Insight)
        assert result.file_name == "test.pdf"
        assert result.file_type == "pdf"
```

### 2.8 环境变量示例
```bash:.env.example
# OpenAI配置
OPENAI_API_KEY=your-api-key-here
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini

# 服务配置
HOST=0.0.0.0
PORT=8000
DEBUG=true

# 文件上传
UPLOAD_FOLDER=./uploads
MAX_CONTENT_LENGTH=16777216
```

## 运行方法

```bash
# 安装依赖
cd day1
uv sync

# 复制环境变量
cp .env.example .env
# 编辑 .env 填入你的API Key

# 启动服务
uv run python -m day1.app

# 或使用flask run
uv run flask --app day1.app:create_app run --reload
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| GET | / | 服务信息 |
| GET | /health | 健康检查 |
| POST | /api/documents/upload | 上传文档 |
| GET | /api/documents/list | 文档列表 |
| GET | /api/documents/<doc_id> | 获取文档 |

## 测试

```bash
# 运行测试
uv run pytest tests/ -v
```

## 下一步

完成Day 1后，你将：
- 拥有一个运行中的Flask API服务
- 可以上传PDF、TXT、Markdown文档
- 自动从文档中提取洞察(标题、摘要、关键词、核心洞察)

接下来进入Day 2: L1画像生成 - Biography
