# Second-Me 架构与流程问答 (ProQA01)

## 目录

1. [L0 阶段支持的原数据类型](#一l0-阶段支持的原数据类型)
2. [Strategy Chain 策略链详解](#二strategy-chain-策略链详解)
3. [Role 系统配置](#三role-系统配置)

---

## 一、L0 阶段支持的原数据类型

### 1.1 支持的数据类型

根据 `lpm_kernel/utils.py` 中的 `DataType` 枚举：

```python
class DataType(Enum):
    DOCUMENT = "DOCUMENT"   # PDF、Markdown 等文档
    WEBSITE = "WEBSITE"     # 网页
    IMAGE = "IMAGE"         # 图片
    TABLE = "TABLE"         # 表格
    AUDIO = "AUDIO"         # 音频
    TEXT = "TEXT"           # 纯文本
```

### 1.2 各数据类型的 L0 处理方式

```python
# l0_generator.py:insighter() 根据 datatype 分发到不同处理器

if datatype == DataType.IMAGE:
    insight, title = self._insighter_image(...)   # 图片 → 洞察
elif datatype == DataType.AUDIO:
    insight, title = self._insighter_audio(...)   # 音频 → 洞察
else:
    insight, title = self._insighter_doc(...)    # 文档/网页/表格/文本 → 洞察
```

| 数据类型 | L0处理器 | 处理内容 | 输出格式 |
|----------|----------|----------|----------|
| **IMAGE** | `_insighter_image()` | 解析图片内容，理解图像语义 | title + overview + breakdown |
| **AUDIO** | `_insighter_audio()` | 解析音频/语音转文字，理解语义 | 带时间戳的洞察 breakdown |
| **DOCUMENT** | `_insighter_doc()` | PDF、Markdown 等文档解析 | title + overview + breakdown |
| **WEBSITE** | `_insighter_doc()` | 网页内容提取和解析 | title + overview + breakdown |
| **TABLE** | `_insighter_doc()` | 表格数据结构化 | title + overview + breakdown |
| **TEXT** | `_insighter_doc()` | 纯文本处理 | title + overview + breakdown |

### 1.3 L0 洞察生成流程

```
用户上传 ( IMAGE / AUDIO / DOCUMENT / WEBSITE / TABLE / TEXT )
       │
       ▼
L0Generator.insighter(inputs)
       │
       ├── IMAGE → _insighter_image() → 3阶段处理
       │            1. insight_image_parser    (分类: Emotion/Knowledge)
       │            2. insight_image_overview  (生成Overview)
       │            3. insight_image_breakdown (生成详细breakdown)
       │
       ├── AUDIO → _insighter_audio() → 语音分段处理
       │            1. insight_audio_parser    (解析语音内容)
       │            2. insight_audio_overview  (生成Overview)
       │            3. insight_audio_breakdown (按时间段生成breakdown)
       │
       └── DOC   → _insighter_doc() → 文档分块处理
                    1. insight_doc_overview    (生成Overview)
                    2. insight_doc_breakdown   (生成分段breakdown)
```

### 1.4 Summarizer 摘要生成

```python
# 洞察生成后，进一步生成摘要
L0Generator.summarizer(inputs) → {
    "title": "标题",
    "summary": "摘要内容",
    "keywords": ["关键词1", "关键词2"]
}
```

---

## 二、Strategy Chain 策略链详解

### 2.1 策略链结构

```
[BasePromptStrategy] → [RoleBasedStrategy] → [KnowledgeEnhancedStrategy]
       │                    │                        │
       ▼                    ▼                        ▼
   最基础Prompt          角色Prompt             知识增强Prompt
   (空或系统消息)      (加载角色配置)         (追加L0/L1检索结果)
```

### 2.2 BasePromptStrategy - 基础层

```python
class BasePromptStrategy(SystemPromptStrategy):
    def build_prompt(self, request, context=None) -> str:
        """返回原始 system prompt 或空字符串"""
        if request.messages:
            for message in request.messages:
                if message.get('role') == 'system':
                    return message.get('content', '')
        return ""  # 默认返回空
```

**作用**: 返回原始 system prompt 或空字符串，**不做任何增强**。

### 2.3 RoleBasedStrategy - 角色层

```python
class RoleBasedStrategy(SystemPromptStrategy):
    def __init__(self, base_strategy: SystemPromptStrategy):
        self.base_strategy = base_strategy

    def build_prompt(self, request, context=None) -> str:
        # 优先从 metadata.role_id 获取角色配置
        role_id = request.metadata.get('role_id') if request.metadata else None

        if role_id:
            role = role_service.get_role_by_uuid(role_id)
            if role:
                return role.system_prompt  # 返回角色的 system prompt

        # 否则回退到 base_strategy
        return self.base_strategy.build_prompt(request, context)
```

**作用**:
- 如果请求指定了 `role_id`，加载该角色的 system prompt
- 否则回退到 BasePromptStrategy

### 2.4 KnowledgeEnhancedStrategy - 知识增强层

```python
class KnowledgeEnhancedStrategy(SystemPromptStrategy):
    def __init__(self, base_strategy: SystemPromptStrategy):
        self.base_strategy = base_strategy

    def build_prompt(self, request, context=None) -> str:
        base_prompt = self.base_strategy.build_prompt(request, context)

        knowledge_sections = []
        user_message = self.get_user_message(request)  # 提取用户消息

        # L0 检索
        if enable_l0_retrieval:
            l0_knowledge = default_retriever.retrieve(user_message)
            if l0_knowledge:
                knowledge_sections.append(f"Reference knowledge:\n{l0_knowledge}")

        # L1 检索
        if enable_l1_retrieval:
            l1_knowledge = default_l1_retriever.retrieve(user_message)
            if l1_knowledge:
                knowledge_sections.append(f"Reference shades:\n{l1_knowledge}")

        # 拼接到 base_prompt
        if knowledge_sections:
            return base_prompt + "\n\n" + "\n\n".join(knowledge_sections)

        return base_prompt
```

**作用**:
- 在 base_prompt 基础上，**追加 L0/L1 检索到的知识**
- `enable_l0_retrieval=true` → 追加相关文档块
- `enable_l1_retrieval=true` → 追加相关身份 shade

### 2.5 策略链组装方式

```python
# 策略链从底向上构建：
current_strategy = BasePromptStrategy()                      # 最底层：基础
current_strategy = RoleBasedStrategy(current_strategy)       # 中间：角色
current_strategy = KnowledgeEnhancedStrategy(current_strategy)  # 顶层：知识增强

# 最终 build_prompt() 输出示例：
"""
你是一个有帮助的AI助手。                    ← Base (原始system prompt)

Reference knowledge:                          ← KnowledgeEnhanced (L0检索)
用户在2024年写了一篇关于Python异步编程的技术文章...

Reference shades:                            ← KnowledgeEnhanced (L1检索)
Shade: 技术专家
Description: 对新技术有浓厚兴趣...
"""
```

### 2.6 策略链使用场景

| 场景 | 策略链 | 说明 |
|------|--------|------|
| 简单对话（无角色、无知识检索） | `BasePromptStrategy` | 仅用原始 system prompt |
| 使用角色 | `Base → RoleBased` | 加载角色配置的 system prompt |
| 完整 RAG 对话 | `Base → RoleBased → KnowledgeEnhanced` | system + 角色 + L0/L1 知识 |

**默认完整链路** (chat_service.py):

```python
self.default_strategy_chain = [BasePromptStrategy, RoleBasedStrategy]
# 如果 enable_l0_retrieval 或 enable_l1_retrieval 为 true，再追加 KnowledgeEnhancedStrategy
```

---

## 三、Role 系统配置

### 3.1 Role 数据库模型

```python
class Role(Base):
    __tablename__ = "roles"

    id = Column(Integer, primary_key=True)
    uuid = Column(String(64), unique=True)      # 角色唯一标识
    name = Column(String(100), unique=True)    # 角色名称
    description = Column(String(500))          # 角色描述
    system_prompt = Column(Text)              # ★ 用户自定义的 System Prompt
    icon = Column(String(100))                # 角色图标
    is_active = Column(Boolean, default=True)  # 是否激活
    enable_l0_retrieval = Column(Boolean, default=True)   # 是否启用L0检索
    enable_l1_retrieval = Column(Boolean, default=True)   # 是否启用L1检索
```

### 3.2 Role 的创建 API

```python
# POST /api/role
CreateRoleRequest:
    name: str                    # 角色名称
    description: str             # 角色描述
    system_prompt: str          # ★ 用户自定义 System Prompt
    icon: Optional[str]          # 图标
    enable_l0_retrieval: bool    # 是否启用L0知识检索
    enable_l1_retrieval: bool    # 是否启用L1身份检索
```

### 3.3 Role 的更新 API

```python
# PUT /api/role/<uuid>
UpdateRoleRequest:
    name: Optional[str]
    description: Optional[str]
    system_prompt: Optional[str]     # ★ 可随时修改
    icon: Optional[str]
    is_active: Optional[bool]
    enable_l0_retrieval: Optional[bool]
    enable_l1_retrieval: Optional[bool]
```

### 3.4 Role 在 AgentLoop 中的使用

```python
# RoleBasedStrategy.build_prompt()
role_id = request.metadata.get('role_id')

if role_id:
    role = role_service.get_role_by_uuid(role_id)  # 从数据库加载
    return role.system_prompt  # 返回用户配置的 system prompt
```

### 3.5 Role 的完整配置示例

用户在创建角色时可配置：

```json
{
  "name": "技术顾问",
  "description": "专注于编程和技术的AI助手",
  "system_prompt": "你是一位资深的软件工程师，擅长Python、Go和系统架构设计。在回答技术问题时，你会先分析问题的本质，然后给出简洁高效的解决方案。",
  "icon": "💻",
  "enable_l0_retrieval": true,
  "enable_l1_retrieval": true
}
```

### 3.6 Role 的知识检索配置

| 配置项 | 说明 |
|--------|------|
| `enable_l0_retrieval` | 是否在对话时启用**文档知识检索** |
| `enable_l1_retrieval` | 是否在对话时启用**身份Shade检索** |

> 这意味着用户可以为不同角色配置**不同的知识检索策略**，比如：
> - "技术顾问"角色 → 只检索 L0 技术文档
> - "私人助理"角色 → 同时检索 L0 + L1

### 3.7 Role 管理相关 API

| 功能 | 方法 | 路径 |
|------|------|------|
| 创建角色 | POST | `/api/role` |
| 获取所有角色 | GET | `/api/role` |
| 获取单个角色 | GET | `/api/role/<uuid>` |
| 更新角色 | PUT | `/api/role/<uuid>` |
| 删除角色 | DELETE | `/api/role/<uuid>` |
| 分享角色 | POST | `/api/role/share` |

---

## 附录：相关文件索引

| 组件 | 路径 |
|------|------|
| L0数据类型定义 | `lpm_kernel/utils.py` (DataType) |
| L0生成器 | `lpm_kernel/L0/l0_generator.py` |
| L0提示词 | `lpm_kernel/L0/prompt.py` |
| 策略链构建 | `lpm_kernel/api/domains/kernel2/services/prompt_builder.py` |
| Role服务 | `lpm_kernel/api/domains/kernel2/services/role_service.py` |
| Role数据模型 | `lpm_kernel/api/domains/kernel2/dto/role_dto.py` |
| Chat服务 | `lpm_kernel/api/domains/kernel2/services/chat_service.py` |

---

*文档生成时间: 2026-03-23*
