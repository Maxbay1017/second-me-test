# Day 7: 完整Pipeline整合

## 学习目标
- 整合所有模块
- 端到端训练流程
- 终端对话测试

## 核心功能

### 目录结构
```
day7/
├── src/
│   └── day7/
│       ├── pipeline.py               # 完整Pipeline
│       ├── terminal_agent.py        # 终端对话Agent
│       ├── config.py                 # 配置
│       └── scripts/
│           └── run_pipeline.py       # 运行脚本
└── main.py                          # 入口
```

## 实现代码

### 7.1 完整Pipeline
```python:src/day7/pipeline.py
"""完整Pipeline - L0→L1→L2端到端"""
import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path

# 导入各阶段模块
from day1.l0_insighter import L0Insighter
from day2.embedding import EmbeddingService
from day2.cluster_service import ClusterService
from day2.bio_generator import BioGenerator
from day3.topics_generator import TopicsGenerator
from day3.shade_generator import ShadeGenerator
from day3.status_bio_generator import StatusBioGenerator
from day4.data_pipeline.context_generator import ContextGenerator
from day4.data_pipeline.preference_generator import PreferenceGenerator
from day4.data_pipeline.selfqa_generator import SelfQAGenerator
from day4.data_pipeline.diversity_generator import DiversityGenerator
from day4.data_prep import DataPipeline
from day5.trainer import train_model
from day6.chat_service import ChatService
from day6.knowledge_retrieval import KnowledgeRetrieval
from .config import Config


class SecondMePipeline:
    """Second Me完整Pipeline"""

    def __init__(self, config: Config):
        self.config = config
        self.user_id = "default"

        # 初始化各阶段服务
        self.l0_insighter = L0Insighter(config)
        self.embedding_service = EmbeddingService()
        self.cluster_service = ClusterService(self.embedding_service)
        self.bio_generator = BioGenerator(config)
        self.topics_generator = TopicsGenerator(config)
        self.shade_generator = ShadeGenerator(config)
        self.status_bio_generator = StatusBioGenerator(config)
        self.context_generator = ContextGenerator(config)
        self.preference_generator = PreferenceGenerator(config)
        self.selfqa_generator = SelfQAGenerator(config)
        self.diversity_generator = DiversityGenerator(config)
        self.data_pipeline = DataPipeline(config)
        self.chat_service = ChatService(config)
        self.knowledge_retrieval = KnowledgeRetrieval()

        # 数据存储
        self.documents = []
        self.insights = []
        self.clusters = []
        self.bio = None
        self.topics = []
        self.shades = []
        self.training_data = None

    def process_document(self, file_path: str) -> Dict[str, Any]:
        """处理单个文档 (L0)

        Args:
            file_path: 文档路径

        Returns:
            洞察结果
        """
        # 读取文件
        file_name = os.path.basename(file_path)
        file_type = file_name.split(".")[-1]

        # 提取文本
        if file_type == "pdf":
            import pdfplumber
            content = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    content += page.extract_text() or ""
        else:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

        # L0洞察提取
        insight = self.l0_insighter.insighter(file_name, file_type, content)

        self.documents.append({
            "file_name": file_name,
            "file_type": file_type,
            "content": content
        })
        self.insights.append(insight.model_dump())

        return insight.model_dump()

    def process_documents(self, folder_path: str) -> List[Dict[str, Any]]:
        """批量处理文档 (L0)

        Args:
            folder_path: 文档文件夹

        Returns:
            洞察列表
        """
        results = []
        folder = Path(folder_path)

        for file_path in folder.iterdir():
            if file_path.is_file():
                try:
                    result = self.process_document(str(file_path))
                    results.append(result)
                    print(f"Processed: {file_path.name}")
                except Exception as e:
                    print(f"Error processing {file_path.name}: {e}")

        return results

    def generate_profile(self) -> Dict[str, Any]:
        """生成用户画像 (L1)

        Returns:
            画像数据
        """
        # 1. 聚类
        memories = [
            {"id": str(i), "content": ins.get("summary", "")}
            for i, ins in enumerate(self.insights)
        ]

        self.clusters, stats = self.cluster_service.cluster_memories(memories)

        # 2. 生成传记
        self.bio = self.bio_generator.gen_global_biography(
            self.insights,
            self.clusters
        )

        # 3. 生成主题
        self.topics = self.topics_generator.gen_topics_for_insights(self.insights)

        # 4. 生成分片
        self.shades = self.shade_generator.gen_shades_for_bio(
            self.bio.content,
            self.insights
        )

        return {
            "biography": self.bio.content,
            "clusters": [c.model_dump() for c in self.clusters],
            "topics": [
                {"id": t.id, "name": t.name, "keywords": t.keywords}
                for t in self.topics
            ],
            "shades": [
                {"id": s.id, "name": s.name, "traits": s.traits}
                for s in self.shades
            ]
        }

    def generate_training_data(
        self,
        output_dir: str = "./training_data"
    ) -> Dict[str, Any]:
        """生成训练数据 (L2 Data)

        Args:
            output_dir: 输出目录

        Returns:
            数据统计
        """
        # 生成各类训练数据
        context_data = self.context_generator.generate_context_data(
            self.bio.content,
            self.insights,
            self.clusters,
            n_samples=10
        )

        preference_data = self.preference_generator.generate_preference_qa(
            self.bio.content,
            self.shades,
            n_samples=10
        )

        selfqa_data = self.selfqa_generator.generate_selfqa(
            self.bio.content,
            [{"content": ins.get("summary", "")} for ins in self.insights],
            n_samples=15
        )

        # 格式化数据
        formatted_context = [
            {"instruction": d.instruction, "input": d.input, "output": d.output}
            for d in context_data
        ]

        formatted_preference = [
            {"prompt": d.question, "chosen": d.preferred_answer, "rejected": d.rejected_answer}
            for d in preference_data
        ]

        formatted_selfqa = [
            {"instruction": d.question, "input": d.context, "output": d.answer}
            for d in selfqa_data
        ]

        # 合并SFT数据
        all_sft = formatted_context + formatted_selfqa

        # 保存数据
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 保存SFT数据
        with open(f"{output_dir}/train_sft.jsonl", "w", encoding="utf-8") as f:
            for item in all_sft:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        # 保存DPO数据
        with open(f"{output_dir}/train_dpo.jsonl", "w", encoding="utf-8") as f:
            for item in formatted_preference:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        # 保存传记和配置
        with open(f"{output_dir}/profile.json", "w", encoding="utf-8") as f:
            json.dump({
                "biography": self.bio.content,
                "shades": [
                    {"id": s.id, "name": s.name, "description": s.description, "traits": s.traits}
                    for s in self.shades
                ]
            }, f, ensure_ascii=False, indent=2)

        return {
            "sft_samples": len(all_sft),
            "dpo_samples": len(formatted_preference),
            "output_dir": output_dir
        }

    def train(
        self,
        model_name: str = "phi-2",
        output_dir: str = "./output"
    ) -> Dict[str, Any]:
        """训练模型 (L2 Training)

        Args:
            model_name: 模型名称
            output_dir: 输出目录

        Returns:
            训练结果
        """
        train_data_path = "./training_data/train_sft.jsonl"

        if not os.path.exists(train_data_path):
            return {"error": "Training data not found. Run generate_training_data first."}

        result = train_model(
            train_data_path=train_data_path,
            output_dir=output_dir,
            model_name=model_name,
            num_train_epochs=3,
        )

        return result

    def setup_chat(self) -> bool:
        """设置聊天服务"""
        if not self.bio:
            return False

        # 设置用户配置
        self.chat_service.set_user_config(
            user_id=self.user_id,
            biography=self.bio.content,
            shades=[
                {"id": s.id, "name": s.name, "description": s.description}
                for s in self.shades
            ],
            memories=[ins.get("summary", "") for ins in self.insights[:10]]
        )

        return True

    def chat(self, message: str) -> str:
        """对话

        Args:
            message: 用户消息

        Returns:
            AI回复
        """
        result = self.chat_service.chat(
            user_id=self.user_id,
            message=message,
            use_rag=True
        )

        return result.get("message", "")

    def run_full_pipeline(
        self,
        documents_folder: str,
        model_name: str = "phi-2"
    ) -> Dict[str, Any]:
        """运行完整Pipeline

        Args:
            documents_folder: 文档文件夹
            model_name: 模型名称

        Returns:
            Pipeline结果
        """
        results = {
            "stages": {}
        }

        # Stage 1: L0 - 文档处理
        print("=" * 50)
        print("Stage 1: L0 - Document Processing")
        print("=" * 50)
        insights = self.process_documents(documents_folder)
        results["stages"]["l0"] = {
            "documents_processed": len(insights),
            "insights": insights
        }
        print(f"Processed {len(insights)} documents")

        # Stage 2: L1 - 用户画像
        print("=" * 50)
        print("Stage 2: L1 - Profile Generation")
        print("=" * 50)
        profile = self.generate_profile()
        results["stages"]["l1"] = profile
        print(f"Generated biography: {len(profile['biography'])} chars")
        print(f"Generated {len(profile['shades'])} shades")

        # Stage 3: L2 - 训练数据
        print("=" * 50)
        print("Stage 3: L2 - Training Data Generation")
        print("=" * 50)
        training_result = self.generate_training_data()
        results["stages"]["l2_data"] = training_result
        print(f"Generated {training_result['sft_samples']} SFT samples")
        print(f"Generated {training_result['dpo_samples']} DPO samples")

        # Stage 4: L2 - 模型训练
        print("=" * 50)
        print("Stage 4: L2 - Model Training")
        print("=" * 50)
        print("Training skipped in demo mode. Use train() method to train.")
        results["stages"]["l2_train"] = {
            "message": "Skipped. Call train() method to train."
        }

        # Stage 5: Chat Setup
        print("=" * 50)
        print("Stage 5: Chat Setup")
        print("=" * 50)
        self.setup_chat()
        results["stages"]["chat"] = {"status": "ready"}

        print("=" * 50)
        print("Pipeline Complete!")
        print("=" * 50)

        return results
```

### 7.2 终端对话Agent
```python:src/day7/terminal_agent.py
"""终端对话Agent - CLI版本PLM Agent"""
import os
import sys
import json
from pathlib import Path


class TerminalAgent:
    """终端对话Agent"""

    def __init__(self, config_path: str = "./training_data/profile.json"):
        self.config_path = config_path
        self.profile = None
        self.chat_history = []

        # 加载配置
        self._load_profile()

    def _load_profile(self):
        """加载用户配置"""
        if os.path.exists(self.config_path):
            with open(self.config_path, "r", encoding="utf-8") as f:
                self.profile = json.load(f)
            print(f"Loaded profile: {self.profile.get('biography', '')[:100]}...")
        else:
            print("Warning: No profile found. Please run pipeline first.")
            self.profile = {"biography": "", "shades": []}

    def build_system_prompt(self) -> str:
        """构建系统Prompt"""
        biography = self.profile.get("biography", "用户没有设置传记")
        shades = self.profile.get("shades", [])

        prompt = f"""你叫Second Me，是用户的AI分身。

用户传记:
{biography}

性格特点:
"""
        for shade in shades:
            prompt += f"- {shade.get('name', '')}: {shade.get('description', '')}\n"

        prompt += """
请根据用户的背景和性格，用适合用户的方式回答问题。
保持简洁、真诚、亲切的语气。
"""
        return prompt

    def format_history(self) -> list:
        """格式化历史记录"""
        messages = []
        for msg in self.chat_history[-10:]:
            messages.append({
                "role": msg["role"],
                "content": msg["content"]
            })
        return messages

    def chat(self, user_input: str, model: str = None) -> str:
        """对话

        Args:
            user_input: 用户输入
            model: 模型名称(可选)

        Returns:
            AI回复
        """
        from openai import OpenAI

        # 获取API配置
        api_key = os.getenv("OPENAI_API_KEY", "")
        base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        if not api_key:
            return "Error: OPENAI_API_KEY not set"

        client = OpenAI(api_key=api_key, base_url=base_url)

        # 构建消息
        messages = [{"role": "system", "content": self.build_system_prompt()}]
        messages.extend(self.format_history())
        messages.append({"role": "user", "content": user_input})

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.7,
                max_tokens=500,
            )

            assistant_msg = response.choices[0].message.content

            # 更新历史
            self.chat_history.append({"role": "user", "content": user_input})
            self.chat_history.append({"role": "assistant", "content": assistant_msg})

            return assistant_msg

        except Exception as e:
            return f"Error: {str(e)}"

    def run_interactive(self):
        """交互式对话"""
        print("\n" + "=" * 50)
        print("  Second Me Terminal Agent")
        print("  (输入 'quit' 或 'exit' 退出)")
        print("=" * 50 + "\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ["quit", "exit", "q"]:
                    print("\nGoodbye!")
                    break

                # 显示思考中
                print("AI: ", end="", flush=True)

                # 获取回复
                response = self.chat(user_input)
                print(response + "\n")

            except KeyboardInterrupt:
                print("\n\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")


def main():
    """主入口"""
    import argparse

    parser = argparse.ArgumentParser(description="Second Me Terminal Agent")
    parser.add_argument("--config", "-c", default="./training_data/profile.json",
                        help="Profile config path")
    parser.add_argument("--model", "-m", default=None,
                        help="Model to use")
    args = parser.parse_args()

    # 创建Agent
    agent = TerminalAgent(config_path=args.config)

    # 检查profile
    if not agent.profile or not agent.profile.get("biography"):
        print("Error: No profile found. Please run pipeline first.")
        print("Example: python -m day7.scripts.run_pipeline --docs ./documents")
        sys.exit(1)

    # 启动交互式对话
    agent.run_interactive()


if __name__ == "__main__":
    main()
```

### 7.3 运行脚本
```python:src/day7/scripts/run_pipeline.py
"""运行Pipeline脚本"""
import os
import sys
import argparse
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from day7.pipeline import SecondMePipeline
from day7.config import Config


def main():
    parser = argparse.ArgumentParser(description="Run Second Me Pipeline")
    parser.add_argument("--docs", "-d", required=True,
                        help="Documents folder path")
    parser.add_argument("--model", "-m", default="phi-2",
                        help="Model to use for training")
    parser.add_argument("--skip-train", action="store_true",
                        help="Skip training stage")
    parser.add_argument("--train-only", action="store_true",
                        help="Only run training (requires existing profile)")
    args = parser.parse_args()

    # 创建Pipeline
    config = Config()
    pipeline = SecondMePipeline(config)

    if args.train_only:
        # 仅训练
        result = pipeline.train(model_name=args.model)
        print(f"Training result: {result}")
    else:
        # 完整Pipeline
        result = pipeline.run_full_pipeline(
            documents_folder=args.docs,
            model_name=args.model
        )

        print("\n" + "=" * 50)
        print("Pipeline Result:")
        print("=" * 50)
        print(json.dumps(result, ensure_ascii=False, indent=2))

        # 保存结果
        output_path = Path("./pipeline_output.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    main()
```

### 7.4 主入口
```python:main.py
"""Second Me - 7天课程最终版"""

import os
import sys
from pathlib import Path


def main():
    """主入口"""
    print("=" * 60)
    print("  Second Me - 7天课程复现")
    print("  训练你的AI分身")
    print("=" * 60)

    # 检查环境
    print("\n检查环境...")

    # 检查Python版本
    if sys.version_info < (3, 10):
        print("Error: Python 3.10+ required")
        sys.exit(1)

    # 检查API Key
    if not os.getenv("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY not set")
        print("Please set your API key:")
        print("  export OPENAI_API_KEY=your-key-here")

    print("\n可用命令:")
    print("  1. 运行Pipeline: python -m day7.main --docs ./documents")
    print("  2. 启动终端Agent: python -m day7.terminal_agent")
    print("  3. 启动API服务: python -m day6.app")
    print("  4. 模型训练: python -m day5.trainer --data ./data.jsonl")

    # 解析参数
    if len(sys.argv) > 1:
        command = sys.argv[1]

        if command == "--docs":
            docs_path = sys.argv[2] if len(sys.argv) > 2 else "./documents"
            from day7.scripts.run_pipeline import main as run_pipeline
            sys.argv = ["run_pipeline", "--docs", docs_path]
            run_pipeline()

        elif command == "--agent":
            from day7.terminal_agent import main as run_agent
            run_agent()

        elif command == "--api":
            from day6.app import main as run_api
            run_api()

        else:
            print(f"Unknown command: {command}")
    else:
        print("\n请选择要执行的操作:")
        print("  python main.py --docs ./documents  # 运行完整Pipeline")
        print("  python main.py --agent              # 启动终端Agent")
        print("  python main.py --api                # 启动API服务")


if __name__ == "__main__":
    main()
```

### 7.5 配置
```python:src/day7/config.py
"""Day 7配置 - 继承前几天的配置"""
import os
from pathlib import Path
from dotenv import load_dotenv

# 加载.env
load_dotenv()


class Config:
    """应用配置"""

    # OpenAI配置
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Embedding配置
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # 服务配置
    HOST = os.getenv("HOST", "0.0.0.0")
    PORT = int(os.getenv("PORT", "8000"))
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"

    # 文件配置
    UPLOAD_FOLDER = os.getenv("UPLOAD_FOLDER", "./uploads")
    CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    TRAINING_DATA_PATH = os.getenv("TRAINING_DATA_PATH", "./training_data")
    OUTPUT_PATH = os.getenv("OUTPUT_PATH", "./output")

    @classmethod
    def init_app(cls, app):
        """初始化应用"""
        Path(cls.UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
        Path(cls.CHROMA_DB_PATH).mkdir(parents=True, exist_ok=True)
        Path(cls.TRAINING_DATA_PATH).mkdir(parents=True, exist_ok=True)
        Path(cls.OUTPUT_PATH).mkdir(parents=True, exist_ok=True)
```

## 运行方法

```bash
cd day7
uv sync

# 方法1: 运行完整Pipeline
uv run python -m day7.scripts.run_pipeline --docs ./sample_documents

# 方法2: 启动终端Agent
uv run python -m day7.terminal_agent

# 方法3: 启动API服务
uv run python -m day7.app

# 方法4: 直接运行main.py
uv run python main.py --docs ./sample_documents
```

## 使用流程

### 1. 准备文档
```bash
# 创建示例文档
mkdir -p sample_documents
echo "我是一名软件工程师,喜欢Python和AI。我目前在大厂工作,业余时间喜欢研究新技术。" > sample_documents/bio.txt
echo "我最近在学习机器学习,特别是transformers和LLM。我希望能够训练自己的AI助手。" > sample_documents/notes.txt
```

### 2. 运行Pipeline
```bash
uv run python -m day7.scripts.run_pipeline --docs ./sample_documents
```

### 3. 启动终端Agent
```bash
uv run python -m day7.terminal_agent
```

### 4. 对话测试
```
You: 你好,请介绍一下自己
AI: 你好!我叫Second Me,是你的AI分身。我了解你的背景 - 你是一名软件工程师,喜欢Python和AI技术...
```

## 最终成果

完成7天后,你将拥有:

1. **REST API服务** - 支持文档上传、用户画像生成、训练数据生成、模型训练、对话
2. **用户画像系统** - L0洞察提取 → L1传记/分片/主题生成
3. **训练数据Pipeline** - Context、Preference、SelfQA、Diversity数据生成
4. **模型微调能力** - SFT + DPO训练
5. **终端对话Agent** - 基于用户画像的个性化对话

## 下一步

- 使用GPU训练更大模型
- 优化Prompt模板
- 添加更多数据源
- 部署到生产环境

## 项目结构总览

```
PLM-TRAINING-COURSE/
├── pyproject.toml          # uv项目配置
├── README.md              # 课程总览
├── day1/                  # 基础环境 + L0
├── day2/                  # L1 - Biography
├── day3/                  # L1 - Topics/Shades
├── day4/                  # 数据管道
├── day5/                  # 模型微调
├── day6/                  # 对话系统
└── day7/                  # 完整Pipeline
```
