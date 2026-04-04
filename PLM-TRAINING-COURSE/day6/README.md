# Day 6: 对话系统集成

## 学习目标
- 实现Chat服务
- 构建Prompt模板
- 集成知识库检索

## 核心功能

### 目录结构
```
day6/
├── src/
│   └── day6/
│       ├── chat_service.py           # 对话服务
│       ├── prompt_builder.py        # Prompt构建
│       ├── knowledge_retrieval.py   # 知识检索
│       ├── vector_store.py          # 向量存储
│       ├── routes/
│       │   └── chat.py               # 对话路由
│       └── app.py                   # Flask应用
└── tests/
```

## 实现代码

### 6.1 向量存储
```python:src/day6/vector_store.py
"""向量存储 - 使用ChromaDB"""
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer


class VectorStore:
    """向量存储"""

    def __init__(
        self,
        collection_name: str = "default",
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model

        # 初始化embedding模型
        self.embedding_model = SentenceTransformer(embedding_model)

        # 初始化ChromaDB
        self.client = chromadb.PersistentClient(
            path="./chroma_db",
            settings=Settings(anonymized_telemetry=False)
        )

        # 获取或创建collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add(
        self,
        documents: List[str],
        ids: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ):
        """添加文档到向量库

        Args:
            documents: 文档列表
            ids: ID列表
            metadatas: 元数据列表
        """
        # 生成embeddings
        embeddings = self.embedding_model.encode(documents).tolist()

        self.collection.add(
            documents=documents,
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """查询相似文档

        Args:
            query_text: 查询文本
            n_results: 返回数量
            where: 过滤条件

        Returns:
            相似文档列表
        """
        # 生成query embedding
        query_embedding = self.embedding_model.encode([query_text]).tolist()

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=n_results,
            where=where
        )

        # 格式化结果
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "distance": results["distances"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {}
            })

        return formatted

    def delete(self, ids: List[str]):
        """删除文档

        Args:
            ids: ID列表
        """
        self.collection.delete(ids=ids)

    def get_all(self) -> List[Dict[str, Any]]:
        """获取所有文档"""
        results = self.collection.get()

        documents = []
        for i in range(len(results["ids"])):
            documents.append({
                "id": results["ids"][i],
                "document": results["documents"][i],
                "metadata": results["metadatas"][i] if results["metadatas"] else {}
            })

        return documents

    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()
```

### 6.2 知识检索服务
```python:src/day6/knowledge_retrieval.py
"""知识检索服务"""
from typing import List, Dict, Any, Optional
from .vector_store import VectorStore


class KnowledgeRetrieval:
    """知识检索服务"""

    def __init__(self, vector_store: Optional[VectorStore] = None):
        self.vector_store = vector_store or VectorStore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """检索相关知识

        Args:
            query: 查询文本
            top_k: 返回数量
            filters: 过滤条件

        Returns:
            检索结果列表
        """
        results = self.vector_store.query(
            query_text=query,
            n_results=top_k,
            where=filters
        )

        return results

    def retrieve_with_context(
        self,
        query: str,
        biography: str,
        top_k: int = 3
    ) -> str:
        """检索并构建上下文

        Args:
            query: 用户查询
            biography: 用户传记
            top_k: 返回数量

        Returns:
            上下文字符串
        """
        # 检索知识
        knowledge_results = self.retrieve(query, top_k=top_k)

        # 构建上下文
        context_parts = [f"用户背景: {biography}"]

        if knowledge_results:
            context_parts.append("\n相关知识:")
            for i, result in enumerate(knowledge_results, 1):
                context_parts.append(
                    f"{i}. {result['document']}"
                )

        return "\n".join(context_parts)

    def add_memory(
        self,
        content: str,
        memory_id: str,
        memory_type: str = "general",
        importance: float = 0.5
    ):
        """添加记忆到知识库

        Args:
            content: 记忆内容
            memory_id: 记忆ID
            memory_type: 记忆类型
            importance: 重要程度
        """
        self.vector_store.add(
            documents=[content],
            ids=[memory_id],
            metadatas=[{
                "type": memory_type,
                "importance": importance
            }]
        )

    def search_memories(
        self,
        keyword: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """搜索记忆

        Args:
            keyword: 关键词
            limit: 返回数量

        Returns:
            记忆列表
        """
        return self.vector_store.query(
            query_text=keyword,
            n_results=limit
        )
```

### 6.3 Prompt构建器
```python:src/day6/prompt_builder.py
"""Prompt构建器"""
from typing import List, Dict, Any, Optional


class PromptBuilder:
    """Prompt构建器"""

    def __init__(self):
        self.system_prompt_template = """你是一个AI助手，名字叫Second Me。你是用户的AI分身，了解用户的背景、偏好和性格。

用户传记:
{biography}

性格分片:
{shades}

请根据用户的个性特征，用适合用户的方式回答问题。"""

    def build_system_prompt(
        self,
        biography: str,
        shades: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """构建系统Prompt

        Args:
            biography: 用户传记
            shades: 性格分片

        Returns:
            系统Prompt
        """
        # 格式化性格分片
        shades_text = ""
        if shades:
            shades_text = "\n".join([
                f"- {s.get('name', '')}: {s.get('description', '')[:100]}"
                for s in shades[:5]
            ])

        return self.system_prompt_template.format(
            biography=biography,
            shades=shades_text or "无特殊分片"
        )

    def build_chat_prompt(
        self,
        user_message: str,
        history: Optional[List[Dict[str, Any]]] = None,
        context: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """构建对话Prompt

        Args:
            user_message: 用户消息
            history: 对话历史
            context: 上下文

        Returns:
            消息列表
        """
        messages = []

        # 添加上下文
        if context:
            messages.append({
                "role": "system",
                "content": f"参考信息:\n{context}"
            })

        # 添加历史对话
        if history:
            for msg in history[-10:]:  # 保留最近10条
                messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })

        # 添加当前消息
        messages.append({
            "role": "user",
            "content": user_message
        })

        return messages

    def build_rag_prompt(
        self,
        user_message: str,
        retrieved_knowledge: List[Dict[str, Any]]
    ) -> str:
        """构建RAG Prompt

        Args:
            user_message: 用户消息
            retrieved_knowledge: 检索到的知识

        Returns:
            完整Prompt
        """
        # 构建知识上下文
        knowledge_context = ""
        if retrieved_knowledge:
            knowledge_context = "\n\n参考知识:\n"
            for i, item in enumerate(retrieved_knowledge, 1):
                knowledge_context += f"{i}. {item['document']}\n"

        # 构建完整prompt
        prompt = f"""用户问题: {user_message}
{knowledge_context}

请根据以上信息和你的理解回答用户的问题。如果参考知识不相关，请基于你的理解回答。"""

        return prompt
```

### 6.4 对话服务
```python:src/day6/chat_service.py
"""对话服务"""
import json
from typing import List, Dict, Any, Optional
from openai import OpenAI

from .config import Config
from .prompt_builder import PromptBuilder
from .knowledge_retrieval import KnowledgeRetrieval


class ChatMessage:
    """聊天消息"""
    def __init__(self, role: str, content: str):
        self.role = role
        self.content = content


class ChatService:
    """对话服务"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL
        self.prompt_builder = PromptBuilder()
        self.knowledge_retrieval = KnowledgeRetrieval()

        # 用户配置缓存
        self.user_configs = {}

    def chat(
        self,
        user_id: str,
        message: str,
        use_rag: bool = True,
        stream: bool = False
    ) -> Dict[str, Any]:
        """处理对话

        Args:
            user_id: 用户ID
            message: 用户消息
            use_rag: 是否使用RAG
            stream: 是否流式输出

        Returns:
            对话结果
        """
        # 获取用户配置
        user_config = self.user_configs.get(user_id, {})

        # 构建系统Prompt
        biography = user_config.get("biography", "用户没有设置传记")
        shades = user_config.get("shades", [])
        system_prompt = self.prompt_builder.build_system_prompt(biography, shades)

        # 获取对话历史
        history = user_config.get("history", [])

        # RAG检索
        context = None
        if use_rag:
            context = self.knowledge_retrieval.retrieve_with_context(
                message,
                biography,
                top_k=3
            )

        # 构建消息
        messages = [{"role": "system", "content": system_prompt}]

        if context:
            messages.append({"role": "system", "content": f"参考信息:\n{context}"})

        # 添加历史
        for msg in history[-10:]:
            messages.append({
                "role": msg.get("role", "user"),
                "content": msg.get("content", "")
            })

        # 添加当前消息
        messages.append({"role": "user", "content": message})

        # 调用API
        if stream:
            return self._stream_chat(user_id, message, messages)
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.7,
                max_tokens=1000,
            )

            assistant_message = response.choices[0].message.content

            # 更新历史
            self._update_history(user_id, message, assistant_message)

            return {
                "message": assistant_message,
                "usage": response.usage.model_dump() if response.usage else {}
            }

    def _stream_chat(
        self,
        user_id: str,
        message: str,
        messages: List[Dict[str, Any]]
    ):
        """流式对话"""
        # 注意：简化实现，实际需要使用 SSE
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=1000,
            stream=False  # 简化实现
        )

        assistant_message = response.choices[0].message.content

        # 更新历史
        self._update_history(user_id, message, assistant_message)

        return {
            "message": assistant_message,
            "stream": True
        }

    def _update_history(self, user_id: str, user_msg: str, assistant_msg: str):
        """更新对话历史"""
        if user_id not in self.user_configs:
            self.user_configs[user_id] = {"history": []}

        history = self.user_configs[user_id]["history"]
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": assistant_msg})

        # 保留最近20条
        self.user_configs[user_id]["history"] = history[-20:]

    def set_user_config(
        self,
        user_id: str,
        biography: str = "",
        shades: List[Dict[str, Any]] = None,
        memories: List[str] = None
    ):
        """设置用户配置

        Args:
            user_id: 用户ID
            biography: 用户传记
            shades: 性格分片
            memories: 记忆列表
        """
        if user_id not in self.user_configs:
            self.user_configs[user_id] = {
                "history": [],
                "biography": "",
                "shades": [],
                "memories": []
            }

        config = self.user_configs[user_id]

        if biography:
            config["biography"] = biography

        if shades:
            config["shades"] = shades

        if memories:
            # 添加到知识库
            for i, mem in enumerate(memories):
                self.knowledge_retrieval.add_memory(
                    content=mem,
                    memory_id=f"{user_id}_mem_{i}",
                    memory_type="user_memory"
                )
            config["memories"] = memories

    def get_history(self, user_id: str) -> List[Dict[str, Any]]:
        """获取对话历史"""
        return self.user_configs.get(user_id, {}).get("history", [])

    def clear_history(self, user_id: str):
        """清空对话历史"""
        if user_id in self.user_configs:
            self.user_configs[user_id]["history"] = []
```

### 6.5 对话路由
```python:src/day6/routes/chat.py
"""对话路由"""
from flask import Blueprint, request, jsonify, stream_with_context
from ..chat_service import ChatService
from ..config import Config

chat_bp = Blueprint("chat", __name__, url_prefix="/api/chat")


def get_chat_service():
    """获取对话服务实例"""
    config = Config()
    return ChatService(config)


@chat_bp.route("/send", methods=["POST"])
def send_message():
    """发送消息

    POST /api/chat/send

    JSON Body:
        {
            "user_id": "user123",
            "message": "你好",
            "use_rag": true,  // 可选
            "stream": false   // 可选
        }

    Returns:
        JSON: 对话结果
    """
    data = request.get_json()

    user_id = data.get("user_id", "default")
    message = data.get("message")
    use_rag = data.get("use_rag", True)
    stream = data.get("stream", False)

    if not message:
        return jsonify({"success": False, "message": "message is required"}), 400

    try:
        service = get_chat_service()
        result = service.chat(user_id, message, use_rag=use_rag, stream=stream)

        return jsonify({
            "success": True,
            "data": result
        }), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@chat_bp.route("/config", methods=["POST"])
def set_user_config():
    """设置用户配置

    POST /api/chat/config

    JSON Body:
        {
            "user_id": "user123",
            "biography": "用户传记内容",
            "shades": [{"name": "...", "description": "..."}],
            "memories": ["记忆1", "记忆2"]
        }

    Returns:
        JSON: 设置结果
    """
    data = request.get_json()

    user_id = data.get("user_id", "default")
    biography = data.get("biography", "")
    shades = data.get("shades", [])
    memories = data.get("memories", [])

    try:
        service = get_chat_service()
        service.set_user_config(user_id, biography, shades, memories)

        return jsonify({
            "success": True,
            "message": "User config updated"
        }), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@chat_bp.route("/history", methods=["GET"])
def get_history():
    """获取对话历史

    GET /api/chat/history?user_id=user123

    Returns:
        JSON: 对话历史
    """
    user_id = request.args.get("user_id", "default")

    try:
        service = get_chat_service()
        history = service.get_history(user_id)

        return jsonify({
            "success": True,
            "data": {"history": history}
        }), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@chat_bp.route("/clear", methods=["POST"])
def clear_history():
    """清空对话历史

    POST /api/chat/clear

    JSON Body:
        {
            "user_id": "user123"
        }

    Returns:
        JSON: 结果
    """
    data = request.get_json()
    user_id = data.get("user_id", "default")

    try:
        service = get_chat_service()
        service.clear_history(user_id)

        return jsonify({
            "success": True,
            "message": "History cleared"
        }), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500
```

### 6.6 Flask应用
```python:src/day6/app.py
"""Flask应用 - Day6"""
from flask import Flask, jsonify
from .config import Config
from .routes.chat import chat_bp

# 导入Day1-5的路由
from day1.routes.documents import document_bp
from day2.routes.l1 import l1_bp
from day3.routes.topics import topics_bp


def create_app(config_class=Config):
    """创建Flask应用"""
    app = Flask(__name__)
    app.config.from_object(config_class)
    config_class.init_app(app)

    # 注册蓝图
    app.register_blueprint(document_bp)
    app.register_blueprint(l1_bp)
    app.register_blueprint(topics_bp)
    app.register_blueprint(chat_bp)

    # 健康检查
    @app.route("/health", methods=["GET"])
    def health_check():
        return jsonify({"status": "ok", "service": "Second Me - Day6 API"}), 200

    @app.route("/", methods=["GET"])
    def index():
        return jsonify({
            "service": "Second Me API",
            "version": "0.1.0",
            "day": 6,
            "endpoints": [
                "POST /api/chat/send - 发送消息",
                "POST /api/chat/config - 设置用户配置",
                "GET /api/chat/history - 获取对话历史",
                "POST /api/chat/clear - 清空对话历史",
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

## 运行方法

```bash
cd day6
uv sync
uv run python -m day6.app
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | /api/chat/send | 发送消息 |
| POST | /api/chat/config | 设置用户配置 |
| GET | /api/chat/history | 获取对话历史 |
| POST | /api/chat/clear | 清空对话历史 |

## 使用示例

```python
# 设置用户配置
requests.post("/api/chat/config", json={
    "user_id": "user1",
    "biography": "我是一个程序员...",
    "shades": [{"name": "技术爱好者", "description": "..."}],
    "memories": ["我喜欢Python", "我在腾讯工作"]
})

# 发送消息
response = requests.post("/api/chat/send", json={
    "user_id": "user1",
    "message": "你好，介绍一下自己"
})
print(response.json())
```

## 下一步

完成Day 6后，你将能够：
- 实现基于用户画像的对话
- 使用RAG检索知识
- 管理对话历史

接下来进入Day 7: 完整Pipeline整合
