# Day 2: L1画像生成 - Biography

## 学习目标
- 理解用户画像概念
- 实现全局传记(Global Biography)生成
- 实现聚类(Cluster)分析

## 核心功能

### 目录结构
```
day2/
├── pyproject.toml          # 继承Day1
├── src/
│   └── day2/
│       ├── __init__.py
│       ├── config.py           # 配置
│       ├── models.py           # 数据模型
│       ├── embedding.py        # Embedding服务
│       ├── cluster_service.py # 聚类服务
│       ├── bio_generator.py   # 传记生成器
│       └── routes/
│           └── l1.py           # L1路由
└── tests/
    └── test_bio.py
```

## 实现代码

### 2.1 数据模型
```python:src/day2/models.py
"""L1数据模型 - Biography"""
from datetime import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class Bio(BaseModel):
    """用户传记"""
    id: Optional[int] = None
    user_id: str = "default"
    content: str = ""
    version: int = 1
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class Note(BaseModel):
    """笔记"""
    id: Optional[int] = None
    user_id: str = "default"
    title: str = ""
    content: str = ""
    note_type: str = "note"  # note, todo, chat
    tags: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class Memory(BaseModel):
    """记忆"""
    id: Optional[int] = None
    user_id: str = "default"
    content: str = ""
    memory_type: str = "general"  # general, fact, preference
    importance: float = 0.5
    created_at: datetime = Field(default_factory=datetime.now)


class Chat(BaseModel):
    """聊天记录"""
    id: Optional[int] = None
    user_id: str = "default"
    role: str = "user"  # user, assistant
    content: str = ""
    created_at: datetime = Field(default_factory=datetime.now)


class Cluster(BaseModel):
    """记忆聚类"""
    id: Optional[int] = None
    user_id: str = "default"
    cluster_id: str = ""
    name: str = ""
    description: str = ""
    keywords: List[str] = Field(default_factory=list)
    memory_ids: List[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.now)


class L1Response(BaseModel):
    """L1生成响应"""
    success: bool
    message: str
    data: Optional[Dict[str, Any]] = None
```

### 2.2 Embedding服务
```python:src/day2/embedding.py
"""Embedding服务 - 使用sentence-transformers生成向量"""
from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """Embedding服务"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        """将文本编码为向量

        Args:
            texts: 文本列表
            normalize: 是否归一化

        Returns:
            numpy数组
        """
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=normalize,
            show_progress_bar=False
        )
        return embeddings

    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """编码单个文本"""
        return self.encode([text], normalize)[0]

    def get_dimension(self) -> int:
        """获取向量维度"""
        return self.model.get_sentence_embedding_dimension()
```

### 2.3 聚类服务
```python:src/day2/cluster_service.py
"""聚类服务 - 使用K-Means进行记忆聚类"""
from typing import List, Tuple, Optional
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from .embedding import EmbeddingService
from .models import Cluster


class ClusterService:
    """聚类服务"""

    def __init__(self, embedding_service: Optional[EmbeddingService] = None):
        self.embedding_service = embedding_service or EmbeddingService()

    def cluster_memories(
        self,
        memories: List[dict],
        n_clusters: Optional[int] = None,
        min_clusters: int = 2,
        max_clusters: int = 10
    ) -> Tuple[List[Cluster], dict]:
        """对记忆进行聚类

        Args:
            memories: 记忆列表 [{"id": "1", "content": "..."}, ...]
            n_clusters: 指定聚类数量(可选)
            min_clusters: 最小聚类数
            max_clusters: 最大聚类数

        Returns:
            (聚类列表, 统计信息)
        """
        if not memories:
            return [], {"error": "No memories to cluster"}

        # 提取文本内容
        contents = [m["content"] for m in memories]
        ids = [m["id"] for m in memories]

        # 生成embeddings
        embeddings = self.embedding_service.encode(contents)

        # 自动确定聚类数
        if n_clusters is None:
            n_clusters = self._find_optimal_clusters(
                embeddings, min_clusters, max_clusters
            )

        # 执行聚类
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=42,
            n_init=10
        )
        labels = kmeans.fit_predict(embeddings)

        # 构建聚类结果
        clusters = []
        for i in range(n_clusters):
            cluster_ids = [ids[j] for j in range(len(ids)) if labels[j] == i]
            cluster_contents = [contents[j] for j in range(len(contents)) if labels[j] == i]

            # 提取关键词(简单取每个聚类的前几个记忆)
            keywords = self._extract_keywords(cluster_contents[:5])

            clusters.append(Cluster(
                cluster_id=f"cluster_{i}",
                name=f"Cluster {i+1}",
                description=f"包含{len(cluster_ids)}条记忆",
                keywords=keywords,
                memory_ids=cluster_ids
            ))

        stats = {
            "n_clusters": n_clusters,
            "n_memories": len(memories),
            "silhouette_score": float(silhouette_score(embeddings, labels)) if n_clusters > 1 else 0.0
        }

        return clusters, stats

    def _find_optimal_clusters(
        self,
        embeddings: np.ndarray,
        min_clusters: int,
        max_clusters: int
    ) -> int:
        """使用轮廓系数找到最优聚类数"""
        n_samples = len(embeddings)

        # 限制聚类数不能超过样本数
        max_clusters = min(max_clusters, n_samples)
        min_clusters = min(min_clusters, n_samples)

        if min_clusters == max_clusters:
            return min_clusters

        best_score = -1
        best_k = min_clusters

        for k in range(min_clusters, max_clusters + 1):
            if k < 2:
                continue
            try:
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
                labels = kmeans.fit_predict(embeddings)
                score = silhouette_score(embeddings, labels)
                if score > best_score:
                    best_score = score
                    best_k = k
            except Exception:
                continue

        return best_k

    def _extract_keywords(self, texts: List[str]) -> List[str]:
        """简单的关键词提取"""
        # 统计词频(简化实现)
        word_freq = {}
        for text in texts:
            words = text.lower().split()
            for word in words:
                if len(word) > 2:
                    word_freq[word] = word_freq.get(word, 0) + 1

        # 返回频次最高的词
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [word for word, _ in sorted_words[:5]]
```

### 2.4 传记生成器
```python:src/day2/bio_generator.py
"""传记生成器 - 从insights和clusters生成用户传记"""
import json
from typing import List, Optional
from openai import OpenAI

from .models import Bio, Cluster
from .config import Config


class BioGenerator:
    """传记生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def gen_global_biography(
        self,
        insights: List[dict],
        clusters: Optional[List[Cluster]] = None
    ) -> Bio:
        """生成全局传记

        Args:
            insights: L0洞察列表
            clusters: 聚类列表(可选)

        Returns:
            Bio对象
        """
        # 构建prompt
        prompt = self._build_bio_prompt(insights, clusters)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的AI传记者，擅长根据用户的行为、兴趣和背景信息生成个性化的用户传记。

请根据提供的洞察信息，生成一个结构化的用户传记，包括：
1. 用户的基本身份和背景
2. 用户的核心兴趣和专长
3. 用户的生活方式和工作特点
4. 用户的重要经历和价值观

传记应该：
- 使用第一人称
- 保持专业但亲切的语气
- 突出用户最显著的特征
- 长度控制在300-500字"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.7,
            max_tokens=1000,
        )

        content = response.choices[0].message.content

        return Bio(
            content=content,
            version=1
        )

    def gen_status_biography(
        self,
        notes: List[dict],
        todos: List[dict],
        chats: List[dict]
    ) -> Bio:
        """生成状态传记 - 反映用户当前状态

        Args:
            notes: 笔记列表
            todos: 待办列表
            chats: 聊天记录

        Returns:
            Bio对象
        """
        # 构建上下文
        context_parts = []

        if notes:
            context_parts.append(f"笔记({len(notes)}条):")
            for note in notes[:5]:
                context_parts.append(f"- {note.get('title', '')}: {note.get('content', '')[:100]}")

        if todos:
            context_parts.append(f"\n待办({len(todos)}条):")
            for todo in todos[:5]:
                context_parts.append(f"- {todo.get('content', '')} (状态: {todo.get('status', 'pending')})")

        if chats:
            context_parts.append(f"\n最近聊天({len(chats)}条):")
            for chat in chats[-5:]:
                context_parts.append(f"- {chat.get('role', '')}: {chat.get('content', '')[:100]}")

        context = "\n".join(context_parts)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个专业的AI助手，擅长分析用户的当前状态。请根据用户提供的信息，生成一个简短的状态描述。"
                },
                {
                    "role": "user",
                    "content": f"请分析以下信息，描述用户的当前状态：\n\n{context}"
                }
            ],
            temperature=0.5,
            max_tokens=300,
        )

        return Bio(
            content=response.choices[0].message.content,
            version=1
        )

    def _build_biography_prompt(
        self,
        insights: List[dict],
        clusters: Optional[List[Cluster]] = None
    ) -> str:
        """构建传记生成的prompt"""
        parts = ["请根据以下洞察信息生成用户传记：\n"]

        # 添加洞察
        for i, insight in enumerate(insights[:10], 1):
            parts.append(f"\n洞察{i}:")
            if insight.get("title"):
                parts.append(f"标题: {insight['title']}")
            if insight.get("summary"):
                parts.append(f"摘要: {insight['summary']}")
            if insight.get("keywords"):
                parts.append(f"关键词: {', '.join(insight['keywords'])}")
            if insight.get("insights"):
                parts.append(f"核心洞察: {', '.join(insight['insights'])}")

        # 添加聚类信息
        if clusters:
            parts.append("\n\n用户聚类分析:")
            for cluster in clusters[:5]:
                parts.append(f"\n- {cluster.name}: {cluster.description}")
                if cluster.keywords:
                    parts.append(f"  关键词: {', '.join(cluster.keywords[:5])}")

        return "\n".join(parts)
```

### 2.5 L1路由
```python:src/day2/routes/l1.py
"""L1路由 - 画像生成"""
from flask import Blueprint, request, jsonify

from ..models import L1Response
from ..embedding import EmbeddingService
from ..cluster_service import ClusterService
from ..bio_generator import BioGenerator
from ..config import Config

# 创建Blueprint
l1_bp = Blueprint("l1", __name__, url_prefix="/api/l1")


@l1_bp.route("/global/generate", methods=["POST"])
def generate_global_bio():
    """生成全局传记

    POST /api/l1/global/generate

    JSON Body:
        {
            "insights": [{"title": "...", "summary": "...", "keywords": [...], "insights": [...]}, ...],
            "clusters": [{"cluster_id": "...", "name": "...", "description": "...", "keywords": [...]}, ...]  // 可选
        }

    Returns:
        JSON: 传记内容
    """
    data = request.get_json()

    if not data or "insights" not in data:
        return jsonify({
            "success": False,
            "message": "insights is required"
        }), 400

    insights = data.get("insights", [])
    clusters_data = data.get("clusters", [])

    try:
        config = Config()
        generator = BioGenerator(config)

        bio = generator.gen_global_biography(insights, clusters_data)

        return jsonify({
            "success": True,
            "message": "Biography generated successfully",
            "data": {
                "content": bio.content,
                "version": bio.version,
            }
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Generation failed: {str(e)}"
        }), 500


@l1_bp.route("/clusters", methods=["POST"])
def cluster_memories():
    """聚类记忆

    POST /api/l1/clusters

    JSON Body:
        {
            "memories": [{"id": "1", "content": "..."}, ...],
            "n_clusters": 5  // 可选
        }

    Returns:
        JSON: 聚类结果
    """
    data = request.get_json()

    if not data or "memories" not in data:
        return jsonify({
            "success": False,
            "message": "memories is required"
        }), 400

    memories = data.get("memories", [])
    n_clusters = data.get("n_clusters")

    try:
        embedding_service = EmbeddingService()
        cluster_service = ClusterService(embedding_service)

        clusters, stats = cluster_service.cluster_memories(
            memories,
            n_clusters=n_clusters
        )

        return jsonify({
            "success": True,
            "message": "Clustering completed",
            "data": {
                "clusters": [c.model_dump() for c in clusters],
                "stats": stats
            }
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Clustering failed: {str(e)}"
        }), 500


@l1_bp.route("/status/generate", methods=["POST"])
def generate_status_bio():
    """生成状态传记

    POST /api/l1/status/generate

    JSON Body:
        {
            "notes": [{"title": "...", "content": "..."}, ...],
            "todos": [{"content": "...", "status": "pending"}, ...],
            "chats": [{"role": "user", "content": "..."}, ...]
        }

    Returns:
        JSON: 状态传记
    """
    data = request.get_json()

    notes = data.get("notes", [])
    todos = data.get("todos", [])
    chats = data.get("chats", [])

    try:
        config = Config()
        generator = BioGenerator(config)

        bio = generator.gen_status_biography(notes, todos, chats)

        return jsonify({
            "success": True,
            "message": "Status biography generated",
            "data": {
                "content": bio.content,
            }
        }), 200

    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Generation failed: {str(e)}"
        }), 500
```

### 2.6 配置(继承Day1)
```python:src/day2/config.py
"""配置 - 继承Day1配置"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载.env
load_dotenv()


class Config:
    """应用配置"""

    # 继承Day1配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Embedding配置
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # 服务配置
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"

    # 文件上传配置
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./uploads")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH", "16 * 1024 * 1024"))
    ALLOWED_EXTENSIONS = {"txt", "md", "pdf", "json"}

    @classmethod
    def init_app(cls, app):
        """初始化应用"""
        Path(cls.UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
```

### 2.7 Flask应用入口
```python:src/day2/app.py
"""Flask应用入口 - Day2"""
from flask import Flask, jsonify
from .config import Config
from day1.routes.documents import document_bp
from .routes.l1 import l1_bp


def create_app(config_class=Config):
    """创建Flask应用"""
    app = Flask(__name__)

    # 加载配置
    app.config.from_object(config_class)
    config_class.init_app(app)

    # 注册蓝图
    app.register_blueprint(document_bp)
    app.register_blueprint(l1_bp)

    # 健康检查
    @app.route("/health", methods=["GET"])
    def health_check():
        return jsonify({"status": "ok", "service": "Second Me - Day2 API"}), 200

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "service": "Second Me API",
            "version": "0.1.0",
            "day": 2,
            "endpoints": [
                "POST /api/documents/upload - Upload document",
                "POST /api/l1/global/generate - Generate biography",
                "POST /api/l1/clusters - Cluster memories",
                "POST /api/l1/status/generate - Generate status bio",
            ]
        }), 200

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(
        host=Config.HOST,
        port=Config.PORT,
        debug=Config.DEBUG,
    )
```

### 2.8 初始化文件
```python:src/day2/__init__.py
"""Day 2: L1画像生成 - Biography"""
from .app import create_app
from .config import Config
from .models import Bio, Note, Memory, Chat, Cluster, L1Response
from .embedding import EmbeddingService
from .cluster_service import ClusterService
from .bio_generator import BioGenerator

__all__ = [
    "create_app",
    "Config",
    "Bio",
    "Note",
    "Memory",
    "Chat",
    "Cluster",
    "L1Response",
    "EmbeddingService",
    "ClusterService",
    "BioGenerator",
]
```

```python:src/day2/routes/__init__.py
"""Day 2 路由"""
from .l1 import l1_bp

__all__ = ["l1_bp"]
```

## 运行方法

```bash
cd day2
uv sync
cp ../day1/.env .env  # 复制环境变量
uv run python -m day2.app
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | /api/l1/global/generate | 生成全局传记 |
| POST | /api/l1/clusters | 聚类记忆 |
| POST | /api/l1/status/generate | 生成状态传记 |

## 测试

```bash
uv run pytest tests/ -v
```

## 下一步

完成Day 2后，你将能够：
- 对用户记忆进行聚类分析
- 生成个性化用户传记
- 根据用户当前状态生成状态传记

接下来进入Day 3: L1画像生成 - Topics & Shades
