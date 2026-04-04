# Day 4: 数据管道构建

## 学习目标
- 构建训练数据管道
- 生成多种训练数据：Context、Preference、SelfQA、Diversity
- 数据格式化和Tokenization

## 核心功能

### 目录结构
```
day4/
├── src/
│   └── day4/
│       ├── data_pipeline/
│       │   ├── __init__.py
│       │   ├── context_generator.py   # 上下文数据
│       │   ├── preference_generator.py # 偏好数据
│       │   ├── selfqa_generator.py   # 自问自答数据
│       │   └── diversity_generator.py # 多样性数据
│       ├── data_prep.py              # 数据准备主逻辑
│       ├── tokenizer.py              # Tokenization
│       └── routes/
│           └── data.py               # 数据路由
└── tests/
```

## 实现代码

### 4.1 上下文数据生成器
```python:src/day4/data_pipeline/context_generator.py
"""上下文数据生成器 - 生成用户背景数据"""
import json
from typing import List, Dict, Any
from openai import OpenAI

from ...config import Config


class ContextData:
    """上下文数据结构"""
    def __init__(
        self,
        instruction: str,
        input: str,
        output: str,
        context_type: str = "biography"
    ):
        self.instruction = instruction
        self.input = input
        self.output = output
        self.context_type = context_type


class ContextGenerator:
    """上下文数据生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def generate_context_data(
        self,
        biography: str,
        insights: List[Dict[str, Any]],
        clusters: List[Dict[str, Any]],
        n_samples: int = 10
    ) -> List[ContextData]:
        """生成上下文训练数据

        Args:
            biography: 用户传记
            insights: 洞察列表
            clusters: 聚类列表
            n_samples: 生成数量

        Returns:
            上下文数据列表
        """
        prompt = self._build_context_prompt(biography, insights, clusters, n_samples)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个训练数据生成专家，擅长生成对话式训练数据。

请根据用户画像信息，生成用于微调LLM的上下文数据。
每条数据包含：
- instruction: 指令(用户可能的提问)
- input: 输入上下文(背景信息)
- output: 期望输出(AI应该怎么回答)

请生成JSON数组格式的数据。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
        )

        result = json.loads(response.choices[0].message.content)

        data_list = []
        for item in result.get("data", []):
            data_list.append(ContextData(
                instruction=item.get("instruction", ""),
                input=item.get("input", ""),
                output=item.get("output", ""),
                context_type=item.get("context_type", "biography")
            ))

        return data_list

    def generate_intro_data(
        self,
        biography: str,
        name: str = "用户"
    ) -> ContextData:
        """生成自我介绍数据

        Args:
            biography: 用户传记
            name: 用户名称

        Returns:
            上下文数据
        """
        prompt = f"""请根据以下用户传记，生成一条自我介绍的指令数据：

传记：{biography}

请返回JSON格式：
{{
    "instruction": "请介绍一下你自己",
    "input": "用户传记: {biography}",
    "output": "AI的自我介绍(100字以内)"
}}"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个数据生成器。"},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.7,
        )

        result = json.loads(response.choices[0].message.content)

        return ContextData(
            instruction=result.get("instruction", ""),
            input=result.get("input", ""),
            output=result.get("output", ""),
            context_type="intro"
        )

    def _build_context_prompt(
        self,
        biography: str,
        insights: List[Dict[str, Any]],
        clusters: List[Dict[str, Any]],
        n_samples: int
    ) -> str:
        """构建prompt"""
        parts = [f"请生成{n_samples}条上下文训练数据：\n"]

        parts.append(f"\n用户传记:\n{biography}\n")

        if insights:
            parts.append("\n用户洞察:")
            for ins in insights[:5]:
                if ins.get("keywords"):
                    parts.append(f"- {', '.join(ins['keywords'])}")

        if clusters:
            parts.append("\n用户聚类:")
            for c in clusters[:3]:
                parts.append(f"- {c.get('name', '')}: {c.get('description', '')}")

        parts.append('\n\n请返回JSON格式: {"data": [{"instruction": "...", "input": "...", "output": "...", "context_type": "..."}, ...]}')

        return "\n".join(parts)
```

### 4.2 偏好数据生成器
```python:src/day4/data_pipeline/preference_generator.py
"""偏好数据生成器 - 生成偏好问答对"""
import json
from typing import List, Dict, Any
from openai import OpenAI

from ...config import Config


class PreferenceData:
    """偏好数据结构"""
    def __init__(
        self,
        question: str,
        preferred_answer: str,
        rejected_answer: str,
        reason: str = ""
    ):
        self.question = question
        self.preferred_answer = preferred_answer
        self.rejected_answer = rejected_answer
        self.reason = reason


class PreferenceGenerator:
    """偏好数据生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def generate_preference_qa(
        self,
        biography: str,
        shades: List[Dict[str, Any]],
        n_samples: int = 10
    ) -> List[PreferenceData]:
        """生成偏好问答数据(用于DPO训练)

        Args:
            biography: 用户传记
            shades: 性格分片
            n_samples: 生成数量

        Returns:
            偏好数据列表
        """
        prompt = self._build_preference_prompt(biography, shades, n_samples)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个训练数据生成专家。

请根据用户画像，生成用于DPO(Direct Preference Optimization)的偏好数据。
每条数据包含：
- question: 问题
- preferred_answer: 更好的回答(符合用户偏好)
- rejected_answer: 较差的回答
- reason: 选择理由

确保preferred_answer体现了用户的个性和偏好。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
        )

        result = json.loads(response.choices[0].message.content)

        data_list = []
        for item in result.get("data", []):
            data_list.append(PreferenceData(
                question=item.get("question", ""),
                preferred_answer=item.get("preferred_answer", ""),
                rejected_answer=item.get("rejected_answer", ""),
                reason=item.get("reason", "")
            ))

        return data_list

    def generate_opinion_data(
        self,
        biography: str,
        topics: List[str]
    ) -> List[PreferenceData]:
        """生成观点偏好数据

        Args:
            biography: 用户传记
            topics: 主题列表

        Returns:
            偏好数据列表
        """
        prompt = f"""请根据用户传记生成观点偏好数据：

传记：{biography}
主题：{', '.join(topics)}

请返回JSON数组，每条包含question, preferred_answer, rejected_answer。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个观点生成专家。"},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
        )

        result = json.loads(response.choices[0].message.content)

        return [
            PreferenceData(
                question=item.get("question", ""),
                preferred_answer=item.get("preferred_answer", ""),
                rejected_answer=item.get("rejected_answer", ""),
                reason=item.get("reason", "")
            )
            for item in result.get("data", [])
        ]

    def _build_preference_prompt(
        self,
        biography: str,
        shades: List[Dict[str, Any]],
        n_samples: int
    ) -> str:
        """构建偏好prompt"""
        parts = [f"请生成{n_samples}条偏好训练数据：\n"]

        parts.append(f"\n用户传记:\n{biography}\n")

        if shades:
            parts.append("\n性格分片:")
            for shade in shades[:3]:
                parts.append(f"- {shade.get('name', '')}: {shade.get('description', '')[:100]}")

        parts.append('\n\n请返回JSON格式: {"data": [{"question": "...", "preferred_answer": "...", "rejected_answer": "...", "reason": "..."}, ...]}')

        return "\n".join(parts)
```

### 4.3 自问自答数据生成器
```python:src/day4/data_pipeline/selfqa_generator.py
"""自问自答数据生成器 - 生成Self-Q&A训练数据"""
import json
from typing import List, Dict, Any
from openai import OpenAI

from ...config import Config


class SelfQAData:
    """自问自答数据结构"""
    def __init__(
        self,
        question: str,
        answer: str,
        context: str = "",
        category: str = "general"
    ):
        self.question = question
        self.answer = answer
        self.context = context
        self.category = category


class SelfQAGenerator:
    """自问自答数据生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL

    def generate_selfqa(
        self,
        biography: str,
        memories: List[Dict[str, Any]],
        n_samples: int = 15
    ) -> List[SelfQAData]:
        """生成自问自答数据

        Args:
            biography: 用户传记
            memories: 记忆列表
            n_samples: 生成数量

        Returns:
            SelfQA数据列表
        """
        prompt = self._build_selfqa_prompt(biography, memories, n_samples)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个训练数据生成专家。

请根据用户画像和记忆，生成自问自答训练数据。
每条数据包含：
- question: 用户可能问的问题
- answer: 期望AI生成的回答
- context: 回答需要的上下文(可选)
- category: 分类(如"personal", "preference", "fact", "opinion")

确保问题多样化，覆盖不同类型。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
        )

        result = json.loads(response.choices[0].message.content)

        data_list = []
        for item in result.get("data", []):
            data_list.append(SelfQAData(
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                context=item.get("context", ""),
                category=item.get("category", "general")
            ))

        return data_list

    def generate_faq(
        self,
        biography: str,
        shades: List[Dict[str, Any]]
    ) -> List[SelfQAData]:
        """生成FAQ数据

        Args:
            biography: 用户传记
            shades: 性格分片

        Returns:
            SelfQA数据列表
        """
        prompt = f"""请根据用户传记生成FAQ数据：

传记：{biography}

性格分片：
{json.dumps(shades[:3], ensure_ascii=False, indent=2)}

请生成JSON数组，包含question, answer, category字段。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个FAQ生成专家。"},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.7,
        )

        result = json.loads(response.choices[0].message.content)

        return [
            SelfQAData(
                question=item.get("question", ""),
                answer=item.get("answer", ""),
                context=item.get("context", ""),
                category=item.get("category", "faq")
            )
            for item in result.get("data", [])
        ]

    def _build_selfqa_prompt(
        self,
        biography: str,
        memories: List[Dict[str, Any]],
        n_samples: int
    ) -> str:
        """构建SelfQA prompt"""
        parts = [f"请生成{n_samples}条自问自答数据：\n"]

        parts.append(f"\n用户传记:\n{biography}\n")

        if memories:
            parts.append("\n用户记忆:")
            for mem in memories[:10]:
                parts.append(f"- {mem.get('content', '')[:100]}")

        parts.append('\n\n请返回JSON格式: {"data": [{"question": "...", "answer": "...", "context": "...", "category": "..."}, ...]}')

        return "\n".join(parts)
```

### 4.4 多样性数据生成器
```python:src/day4/data_pipeline/diversity_generator.py
"""多样性数据生成器 - 增加训练数据多样性"""
import json
import random
from typing import List, Dict, Any
from openai import OpenAI

from ...config import Config


class DiversityData:
    """多样性数据结构"""
    def __init__(
        self,
        scenario: str,
        user_message: str,
        assistant_response: str,
        style: str = "casual"
    ):
        self.scenario = scenario
        self.user_message = user_message
        self.assistant_response = assistant_response
        self.style = style


class DiversityGenerator:
    """多样性数据生成器"""

    def __init__(self, config: Config):
        self.config = config
        self.client = OpenAI(
            api_key=config.OPENAI_API_KEY,
            base_url=config.OPENAI_BASE_URL,
        )
        self.model = config.OPENAI_MODEL
        self.styles = ["casual", "formal", "humorous", "empathetic", "concise"]

    def generate_diversity_data(
        self,
        base_data: List[Dict[str, Any]],
        n_variations: int = 5
    ) -> List[DiversityData]:
        """生成多样性变体

        Args:
            base_data: 基础数据
            n_variations: 每条数据的变体数

        Returns:
            多样性数据列表
        """
        if not base_data:
            return []

        # 随机选择基础数据
        samples = random.sample(base_data, min(len(base_data), 3))

        prompt = self._build_diversity_prompt(samples, n_variations)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": """你是一个数据增强专家。

请为每条基础数据生成多个风格变体。
- scenario: 场景描述
- user_message: 用户消息(不同表达方式)
- assistant_response: 助手回复(保持一致的核心信息)
- style: 风格(casual/formal/humorous/empathetic/concise)

确保变体保持核心信息不变，但表达方式多样化。"""
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"},
            temperature=0.9,
        )

        result = json.loads(response.choices[0].message.content)

        data_list = []
        for item in result.get("data", []):
            data_list.append(DiversityData(
                scenario=item.get("scenario", ""),
                user_message=item.get("user_message", ""),
                assistant_response=item.get("assistant_response", ""),
                style=item.get("style", "casual")
            ))

        return data_list

    def generate_edge_cases(
        self,
        biography: str,
        n_samples: int = 5
    ) -> List[DiversityData]:
        """生成边界情况数据

        Args:
            biography: 用户传记
            n_samples: 生成数量

        Returns:
            多样性数据列表
        """
        prompt = f"""请根据用户传记生成边界情况训练数据：

传记：{biography}

请生成{n_samples}条边界情况数据，包含：
- 模糊/不完整的问题
- 冲突的指令
- 超出知识范围的问题
- 需要澄清的问题

每条包含scenario, user_message, assistant_response, style。"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "你是一个边界情况生成专家。"},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0.8,
        )

        result = json.loads(response.choices[0].message.content)

        return [
            DiversityData(
                scenario=item.get("scenario", ""),
                user_message=item.get("user_message", ""),
                assistant_response=item.get("assistant_response", ""),
                style=item.get("style", "empathetic")
            )
            for item in result.get("data", [])
        ]

    def _build_diversity_prompt(
        self,
        samples: List[Dict[str, Any]],
        n_variations: int
    ) -> str:
        """构建多样性prompt"""
        parts = [f"请为以下数据生成{n_variations}个风格变体：\n"]

        for i, sample in enumerate(samples, 1):
            parts.append(f"\n样本{i}:")
            if sample.get("question"):
                parts.append(f"  问题: {sample['question']}")
            if sample.get("answer"):
                parts.append(f"  回答: {sample['answer'][:200]}")

        parts.append('\n\n请返回JSON格式: {"data": [{"scenario": "...", "user_message": "...", "assistant_response": "...", "style": "..."}, ...]}')

        return "\n".join(parts)
```

### 4.5 Tokenizer工具
```python:src/day4/tokenizer.py
"""Tokenizer工具 - 使用tiktoken进行tokenization"""
import tiktoken
from typing import List


class Tokenizer:
    """Tokenizer工具"""

    def __init__(self, model: str = "cl100k_base"):
        """初始化Tokenizer

        Args:
            model: tiktoken模型
        """
        self.encoding = tiktoken.get_encoding(model)

    def count_tokens(self, text: str) -> int:
        """计算token数量

        Args:
            text: 文本

        Returns:
            token数量
        """
        return len(self.encoding.encode(text))

    def truncate(self, text: str, max_tokens: int) -> str:
        """截断文本到指定token数

        Args:
            text: 文本
            max_tokens: 最大token数

        Returns:
            截断后的文本
        """
        tokens = self.encoding.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self.encoding.decode(tokens[:max_tokens])

    def batch_encode(self, texts: List[str]) -> List[List[int]]:
        """批量编码

        Args:
            texts: 文本列表

        Returns:
            token列表
        """
        return [self.encoding.encode(text) for text in texts]

    def batch_decode(self, token_lists: List[List[int]]) -> List[str]:
        """批量解码

        Args:
            token_lists: token列表

        Returns:
            文本列表
        """
        return [self.encoding.decode(tokens) for tokens in token_lists]


def estimate_training_cost(
    data: List[dict],
    price_per_1k_tokens: float = 0.001
) -> dict:
    """估算训练成本

    Args:
        data: 训练数据列表
        price_per_1k_tokens: 每1000 token的价格

    Returns:
        成本估算
    """
    tokenizer = Tokenizer()

    total_tokens = 0
    for item in data:
        # 估算每个样本的token
        text = f"{item.get('instruction', '')} {item.get('input', '')} {item.get('output', '')}"
        total_tokens += tokenizer.count_tokens(text)

    return {
        "total_samples": len(data),
        "total_tokens": total_tokens,
        "estimated_cost": total_tokens * price_per_1k_tokens / 1000,
    }
```

### 4.6 数据准备主逻辑
```python:src/day4/data_prep.py
"""数据准备主逻辑"""
import json
from typing import List, Dict, Any
from pathlib import Path

from .data_pipeline.context_generator import ContextGenerator, ContextData
from .data_pipeline.preference_generator import PreferenceGenerator, PreferenceData
from .data_pipeline.selfqa_generator import SelfQAGenerator, SelfQAData
from .data_pipeline.diversity_generator import DiversityGenerator, DiversityData
from .tokenizer import Tokenizer, estimate_training_cost
from .config import Config


class DataPipeline:
    """数据管道"""

    def __init__(self, config: Config):
        self.config = config
        self.context_gen = ContextGenerator(config)
        self.preference_gen = PreferenceGenerator(config)
        self.selfqa_gen = SelfQAGenerator(config)
        self.diversity_gen = DiversityGenerator(config)
        self.tokenizer = Tokenizer()

    def generate_all_training_data(
        self,
        biography: str,
        insights: List[Dict[str, Any]],
        clusters: List[Dict[str, Any]],
        shades: List[Dict[str, Any]],
        memories: List[Dict[str, Any]],
        topics: List[str]
    ) -> dict:
        """生成所有训练数据

        Args:
            biography: 用户传记
            insights: 洞察列表
            clusters: 聚类列表
            shades: 性格分片
            memories: 记忆列表
            topics: 主题列表

        Returns:
            包含所有类型数据的字典
        """
        # 1. 生成上下文数据
        context_data = self.context_gen.generate_context_data(
            biography, insights, clusters, n_samples=10
        )

        # 2. 生成偏好数据
        preference_data = self.preference_gen.generate_preference_qa(
            biography, shades, n_samples=10
        )

        # 3. 生成SelfQA数据
        selfqa_data = self.selfqa_gen.generate_selfqa(
            biography, memories, n_samples=15
        )

        # 4. 生成多样性数据
        base_for_diversity = [
            {"question": q.question, "answer": q.answer}
            for q in selfqa_data
        ]
        diversity_data = self.diversity_gen.generate_diversity_data(
            base_for_diversity, n_variations=5
        )

        return {
            "context": [self._serialize_context(d) for d in context_data],
            "preference": [self._serialize_preference(d) for d in preference_data],
            "selfqa": [self._serialize_selfqa(d) for d in selfqa_data],
            "diversity": [self._serialize_diversity(d) for d in diversity_data],
        }

    def save_training_data(
        self,
        data: dict,
        output_path: str = "./training_data"
    ) -> dict:
        """保存训练数据到文件

        Args:
            data: 训练数据
            output_path: 输出目录

        Returns:
            保存的文件信息
        """
        Path(output_path).mkdir(parents=True, exist_ok=True)

        saved_files = {}

        # 保存各类型数据
        for data_type, items in data.items():
            filepath = Path(output_path) / f"{data_type}.jsonl"
            with open(filepath, "w", encoding="utf-8") as f:
                for item in items:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            saved_files[data_type] = str(filepath)

        # 保存合并的数据(用于SFT)
        all_sft = data.get("context", []) + data.get("selfqa", []) + data.get("diversity", [])
        sft_path = Path(output_path) / "train_sft.jsonl"
        with open(sft_path, "w", encoding="utf-8") as f:
            for item in all_sft:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        saved_files["sft"] = str(sft_path)

        # 保存DPO数据
        dpo_path = Path(output_path) / "train_dpo.jsonl"
        with open(dpo_path, "w", encoding="utf-8") as f:
            for item in data.get("preference", []):
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        saved_files["dpo"] = str(dpo_path)

        # 估算成本
        cost = estimate_training_cost(all_sft)
        cost["dpo_samples"] = len(data.get("preference", []))

        return {
            "files": saved_files,
            "stats": {
                "sft_samples": len(all_sft),
                "dpo_samples": len(data.get("preference", [])),
                "total_tokens": cost.get("total_tokens", 0),
            }
        }

    def _serialize_context(self, d: ContextData) -> dict:
        return {
            "instruction": d.instruction,
            "input": d.input,
            "output": d.output,
        }

    def _serialize_preference(self, d: PreferenceData) -> dict:
        return {
            "prompt": d.question,
            "chosen": d.preferred_answer,
            "rejected": d.rejected_answer,
        }

    def _serialize_selfqa(self, d: SelfQAData) -> dict:
        return {
            "instruction": d.question,
            "input": d.context,
            "output": d.answer,
        }

    def _serialize_diversity(self, d: DiversityData) -> dict:
        return {
            "instruction": d.user_message,
            "input": d.scenario,
            "output": d.assistant_response,
        }
```

## 运行方法

```bash
cd day4
uv sync
uv run python -m day4.app
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | /api/data/generate | 生成所有训练数据 |
| POST | /api/data/context | 生成上下文数据 |
| POST | /api/data/preference | 生成偏好数据 |
| POST | /api/data/selfqa | 生成SelfQA数据 |
| POST | /api/data/diversity | 生成多样性数据 |
| GET | /api/data/cost估算 | 估算训练成本 |

## 数据格式

### SFT训练数据 (JSONL)
```json
{"instruction": "请介绍一下你自己", "input": "用户传记: ...", "output": "我是..."}
```

### DPO训练数据 (JSONL)
```json
{"prompt": "你喜欢什么音乐?", "chosen": "我喜欢古典音乐...", "rejected": "我不知道"}
```

## 下一步

完成Day 4后，你将能够：
- 生成多种类型的训练数据
- 使用tokenizer进行数据处理
- 估算训练成本

接下来进入Day 5: 模型微调基础
