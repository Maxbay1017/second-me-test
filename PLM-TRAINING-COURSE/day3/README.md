# Day 3: L1画像生成 - Topics & Shades

## 学习目标
- 实现主题(Topic)提取
- 实现性格分片(Shade)分析
- 生成个性化用户画像

## 核心功能

### 目录结构
```
day3/
├── src/
│   └── day3/
│       ├── __init__.py
│       ├── topics_generator.py    # 主题生成器
│       ├── shade_generator.py     # 分片生成器
│       ├── status_bio_generator.py # 状态传记生成
│       └── routes/
│           └── topics.py           # 主题路由
└── tests/
```

## 实现代码

### 3.1 主题生成器
```python:src/day3/topics_generator.py
"""主题生成器 - 从insights提取主题"""
import json
from typing import List, Dict, Any, Optional
from openai import OpenAI

from ..config import Config
from ..models import Note


class Topic:
    """主题"""
    def __init__(self, id: str, name: str, description: str, keywords: List[str], confidence: float = 1.0):
        self.id = id
        self.name = name
        self.description = description
        self.keywords = keywords
        self.confidence = confidence


class TopicsGenerator:
    """主题生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def gen_topics_for_insights(self, insights: List[Dict[str, Any]]) -> List[Topic]:
        """从洞察生成主题

        Args:
            insights: L0洞察列表

        Returns:
            主题列表
        """
        if not insights:
            return []

        # 构建prompt
        prompt = self._build_topics_prompt(insights)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的用户画像分析师，擅长从用户行为数据中提取主题。

请根据提供的洞察信息，提取3-8个核心主题。每个主题包含：
1. id: 主题唯一标识
2. name: 主题名称(简短)
3. description: 主题描述(50字以内)
4. keywords: 关键词列表(3-5个)
5. confidence: 置信度(0-1之间)

请以JSON数组格式返回。"""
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

        topics = []
        for item in result.get("topics", []):
            topics.append(Topic(
                id=item.get("id", ""),
                name=item.get("name", ""),
                description=item.get("description", ""),
                keywords=item.get("keywords", []),
                confidence=item.get("confidence", 1.0)
            ))

        return topics

    def gen_topics_for_shades(self, shades: List[Dict[str, Any]]) -> List[Topic]:
        """为性格分片生成主题

        Args:
            shades: 性格分片列表

        Returns:
            主题列表
        """
        if not shades:
            return []

        prompt = f"""请为以下性格分片提取相关主题：

{json.dumps(shades, ensure_ascii=False, indent=2)}

请返回JSON数组格式的主题列表。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个主题分析师。请提取相关主题。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.5,
        )

        result = json.loads(response.choices[0].message.content)

        topics = []
        for item in result.get("topics", []):
            topics.append(Topic(
                id=item.get("id", ""),
                name=item.get("name", ""),
                description=item.get("description", ""),
                keywords=item.get("keywords", []),
                confidence=item.get("confidence", 1.0)
            ))

        return topics

    def _build_topics_prompt(self, insights: List[Dict[str, Any]]) -> str:
        """构建主题提取的prompt"""
        parts = ["请分析以下用户洞察，提取核心主题：\n"]

        for i, insight in enumerate(insights[:15], 1):
            parts.append(f"\n洞察{i}:")
            if insight.get("title"):
                parts.append(f"  标题: {insight['title']}")
            if insight.get("keywords"):
                parts.append(f"  关键词: {', '.join(insight['keywords'])}")
            if insight.get("insights"):
                parts.append(f"  洞察: {', '.join(insight['insights'])}")

        parts.append("\n\n请返回JSON格式的主题列表:")
        parts.append('{"topics": [{"id": "...", "name": "...", "description": "...", "keywords": [...], "confidence": 0.9}, ...]}')

        return "\n".join(parts)
```

### 3.2 性格分片生成器
```python:src/day3/shade_generator.py
"""性格分片生成器 - 用户性格多维度分析"""
import json
from typing import List, Dict, Any
from openai import OpenAI

from ..config import Config


class Shade:
    """性格分片"""
    def __init__(
        self,
        id: str,
        name: str,
        description: str,
        traits: List[str],
        examples: List[str],
        topics: List[str]
    ):
        self.id = id
        self.name = name
        self.description = description
        self.traits = traits
        self.examples = examples
        self.topics = topics


class ShadeGenerator:
    """性格分片生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def gen_shade_for_cluster(
        self,
        cluster: Dict[str, Any],
        memories: List[Dict[str, Any]]
    ) -> Shade:
        """为聚类生成性格分片

        Args:
            cluster: 聚类信息
            memories: 记忆列表

        Returns:
            Shade对象
        """
        prompt = self._build_shade_prompt(cluster, memories)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的用户画像分析师，擅长分析用户的性格特征。

请根据提供的聚类信息，分析用户在某一方面的性格特征，生成一个"shade"(分片)。

每个shade包含：
1. id: 唯一标识
2. name: 分片名称(如"技术爱好者"、"音乐达人")
3. description: 描述(100字以内)
4. traits: 特征列表(如["理性", "创新", "实用主义"])
5. examples: 具体例子
6. topics: 相关主题

请以JSON格式返回。"""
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

        return Shade(
            id=result.get("id", ""),
            name=result.get("name", ""),
            description=result.get("description", ""),
            traits=result.get("traits", []),
            examples=result.get("examples", []),
            topics=result.get("topics", [])
        )

    def gen_shades_for_bio(
        self,
        biography: str,
        insights: List[Dict[str, Any]]
    ) -> List[Shade]:
        """从传记生成多个性格分片

        Args:
            biography: 用户传记
            insights: 洞察列表

        Returns:
            Shade列表
        """
        prompt = self._build_bio_shades_prompt(biography, insights)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个专业的用户画像分析师。

请根据用户传记，提取3-6个核心性格分片。每个分片应该代表用户的一个独特方面。

返回JSON格式的shade数组。"""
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

        shades = []
        for item in result.get("shades", []):
            shades.append(Shade(
                id=item.get("id", ""),
                name=item.get("name", ""),
                description=item.get("description", ""),
                traits=item.get("traits", []),
                examples=item.get("examples", []),
                topics=item.get("topics", [])
            ))

        return shades

    def merge_shades(self, shades: List[Shade]) -> List[Shade]:
        """合并相似的性格分片

        Args:
            shades: 原始分片列表

        Returns:
            合并后的分片列表
        """
        if len(shades) <= 5:
            return shades

        # 使用LLM合并
        prompt = f"""以下是一组用户性格分片，请合并相似的分片，保留3-5个最独特的：

{json.dumps([{
    "id": s.id,
    "name": s.name,
    "description": s.description,
    "traits": s.traits,
} for s in shades], ensure_ascii=False, indent=2)}

请返回合并后的JSON数组。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个性格分片合并专家。请合并相似的分片。"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.5,
        )

        result = json.loads(response.choices[0].message.content)

        merged = []
        for item in result.get("shades", []):
            merged.append(Shade(
                id=item.get("id", ""),
                name=item.get("name", ""),
                description=item.get("description", ""),
                traits=item.get("traits", []),
                examples=item.get("examples", []),
                topics=item.get("topics", [])
            ))

        return merged

    def _build_shade_prompt(
        self,
        cluster: Dict[str, Any],
        memories: List[Dict[str, Any]]
    ) -> str:
        """构建shade生成prompt"""
        parts = ["请分析以下聚类，生成性格分片：\n"]

        parts.append(f"聚类: {cluster.get('name', '')} - {cluster.get('description', '')}")
        parts.append(f"关键词: {', '.join(cluster.get('keywords', []))}")

        parts.append("\n相关记忆:")
        for mem in memories[:10]:
            parts.append(f"- {mem.get('content', '')[:100]}")

        return "\n".join(parts)

    def _build_bio_shades_prompt(
        self,
        biography: str,
        insights: List[Dict[str, Any]]
    ) -> str:
        """构建传记分片prompt"""
        parts = ["请根据以下用户传记提取性格分片：\n"]

        parts.append(f"传记:\n{biography}\n")

        if insights:
            parts.append("\n洞察摘要:")
            for ins in insights[:5]:
                if ins.get("keywords"):
                    parts.append(f"- {', '.join(ins['keywords'])}")

        return "\n".join(parts)
```

### 3.3 状态传记生成器
```python:src/day3/status_bio_generator.py
"""状态传记生成器 - 生成当前状态描述"""
import json
from typing import List, Dict, Any
from openai import OpenAI

from ..config import Config


class StatusBioGenerator:
    """状态传记生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def gen_status_bio(
        self,
        notes: List[Dict[str, Any]],
        todos: List[Dict[str, Any]],
        chats: List[Dict[str, Any]]
    ) -> str:
        """生成状态传记

        Args:
            notes: 笔记列表
            todos: 待办列表
            chats: 聊天记录

        Returns:
            状态传记文本
        """
        # 构建上下文
        context = self._build_context(notes, todos, chats)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "你是一个AI助手，擅长分析用户的当前状态。请简洁描述用户当前的状态、关注点和情绪。"
                },
                {
                    "role": "user",
                    "content": context
                }
            ],
            temperature=0.5,
            max_tokens=300,
        )

        return response.choices[0].message.content

    def gen_daily_summary(
        self,
        events: List[Dict[str, Any]]
    ) -> str:
        """生成每日摘要

        Args:
            events: 事件列表

        Returns:
            每日摘要
        """
        if not events:
            return "今天没有记录任何事件。"

        prompt = f"""请为以下今日事件生成简洁摘要(100字以内)：

{json.dumps(events, ensure_ascii=False, indent=2)}"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个日记助手。请生成每日摘要。"},
                {"role": "user", "content": prompt}
            ],
            temperature=0.5,
            max_tokens=200,
        )

        return response.choices[0].message.content

    def _build_context(
        self,
        notes: List[Dict[str, Any]],
        todos: List[Dict[str, Any]],
        chats: List[Dict[str, Any]]
    ) -> str:
        """构建上下文"""
        parts = ["请分析以下信息，描述用户的当前状态：\n"]

        if notes:
            parts.append(f"\n📝 笔记 ({len(notes)}条):")
            for note in notes[:5]:
                parts.append(f"- {note.get('title', '')}: {note.get('content', '')[:80]}")

        if todos:
            pending = [t for t in todos if t.get("status") == "pending"]
            parts.append(f"\n📋 待办 ({len(pending)}条待处理):")
            for todo in pending[:5]:
                parts.append(f"- {todo.get('content', '')}")

        if chats:
            parts.append(f"\n💬 最近聊天:")
            for chat in chats[-3:]:
                role = "用户" if chat.get("role") == "user" else "AI"
                parts.append(f"- {role}: {chat.get('content', '')[:80]}")

        return "\n".join(parts)
```

### 3.4 主题路由
```python:src/day3/routes/topics.py
"""主题路由"""
from flask import Blueprint, request, jsonify
from ..topics_generator import TopicsGenerator
from ..shade_generator import ShadeGenerator
from ..status_bio_generator import StatusBioGenerator
from ..config import Config

topics_bp = Blueprint("topics", __name__, url_prefix="/api/l1")


@topics_bp.route("/topics/generate", methods=["POST"])
def generate_topics():
    """生成主题

    POST /api/l1/topics/generate

    JSON Body:
        {
            "insights": [...]
        }

    Returns:
        JSON: 主题列表
    """
    data = request.get_json()
    insights = data.get("insights", [])

    try:
        config = Config()
        generator = TopicsGenerator(config)
        topics = generator.gen_topics_for_insights(insights)

        return jsonify({
            "success": True,
            "data": {
                "topics": [
                    {
                        "id": t.id,
                        "name": t.name,
                        "description": t.description,
                        "keywords": t.keywords,
                        "confidence": t.confidence
                    }
                    for t in topics
                ]
            }
        }), 200
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@topics_bp.route("/shades/generate", methods=["POST"])
def generate_shades():
    """生成分片

    POST /api/l1/shades/generate

    JSON Body:
        {
            "biography": "...",
            "insights": [...]
        }

    Returns:
        JSON: 分片列表
    """
    data = request.get_json()
    biography = data.get("biography", "")
    insights = data.get("insights", [])

    try:
        config = Config()
        generator = ShadeGenerator(config)
        shades = generator.gen_shades_for_bio(biography, insights)

        return jsonify({
            "success": True,
            "data": {
                "shades": [
                    {
                        "id": s.id,
                        "name": s.name,
                        "description": s.description,
                        "traits": s.traits,
                        "examples": s.examples,
                        "topics": s.topics
                    }
                    for s in shades
                ]
            }
        }), 200
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@topics_bp.route("/shades/merge", methods=["POST"])
def merge_shades():
    """合并分片

    POST /api/l1/shades/merge

    JSON Body:
        {
            "shades": [...]
        }

    Returns:
        JSON: 合并后的分片列表
    """
    data = request.get_json()
    shades_data = data.get("shades", [])

    try:
        config = Config()
        generator = ShadeGenerator(config)

        shades = [
            Shade(
                id=s.get("id", ""),
                name=s.get("name", ""),
                description=s.get("description", ""),
                traits=s.get("traits", []),
                examples=s.get("examples", []),
                topics=s.get("topics", [])
            )
            for s in shades_data
        ]

        merged = generator.merge_shades(shades)

        return jsonify({
            "success": True,
            "data": {
                "shades": [
                    {
                        "id": s.id,
                        "name": s.name,
                        "description": s.description,
                        "traits": s.traits,
                    }
                    for s in merged
                ]
            }
        }), 200
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@topics_bp.route("/status/generate", methods=["POST"])
def generate_status():
    """生成状态传记

    POST /api/l1/status/generate

    JSON Body:
        {
            "notes": [...],
            "todos": [...],
            "chats": [...]
        }

    Returns:
        JSON: 状态传记
    """
    data = request.get_json()

    try:
        config = Config()
        generator = StatusBioGenerator(config)

        status = generator.gen_status_bio(
            data.get("notes", []),
            data.get("todos", []),
            data.get("chats", [])
        )

        return jsonify({
            "success": True,
            "data": {"status_bio": status}
        }), 200
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500
```

## 运行方法

```bash
cd day3
uv sync
uv run python -m day3.app
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | /api/l1/topics/generate | 生成主题 |
| POST | /api/l1/shades/generate | 生成分片 |
| POST | /api/l1/shades/merge | 合并分片 |
| POST | /api/l1/status/generate | 生成状态传记 |

## 下一步

完成Day 3后，你将能够：
- 从洞察中提取主题
- 生成用户性格分片
- 生成当前状态传记

接下来进入Day 4: 数据管道构建
