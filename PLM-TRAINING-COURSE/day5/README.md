# Day 5: 模型微调基础

## 学习目标
- 理解LoRA微调原理
- 使用TRL进行SFT训练
- 模型转换(HF→GGUF)

## 核心功能

### 目录结构
```
day5/
├── src/
│   └── day5/
│       ├── trainer.py                # SFT训练器
│       ├── dpo_trainer.py           # DPO训练器
│       ├── lora_config.py            # LoRA配置
│       ├── model_converter.py        # 模型格式转换
│       ├── routes/
│       │   └── train.py               # 训练路由
│       └── scripts/
│           └── download_model.py     # 模型下载脚本
└── tests/
```

## 实现代码

### 5.1 LoRA配置
```python:src/day5/lora_config.py
"""LoRA配置"""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LoRAConfig:
    """LoRA微调配置"""

    # 模型配置
    base_model: str = "microsoft/phi-2"  # 基础模型
    model_type: str = "phi"  # 模型类型

    # LoRA配置
    lora_r: int = 16  # LoRA秩
    lora_alpha: int = 32  # LoRA alpha
    lora_dropout: float = 0.05  # Dropout
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ])

    # 训练配置
    learning_rate: float = 3e-4
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 1
    warmup_steps: int = 100
    max_seq_length: int = 512
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500

    # 优化配置
    optim: str = "adamw_torch"
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # 其他
    fp16: bool = True
    logging_dir: str = "./logs"
    output_dir: str = "./output"

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "r": self.lora_r,
            "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout,
            "target_modules": self.target_modules,
            "bias": "none",
            "task_type": "CAUSAL_LM",
        }


# 预定义配置
LORA_CONFIGS = {
    "phi-2": LoRAConfig(
        base_model="microsoft/phi-2",
        model_type="phi",
        lora_r=16,
        target_modules=["q_proj", "k_proj", "v_proj", "dense"],
    ),
    "qwen-0.5b": LoRAConfig(
        base_model="Qwen/Qwen2-0.5B",
        model_type="qwen2",
        lora_r=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ),
    "llama-7b": LoRAConfig(
        base_model="meta-llama/Llama-2-7b-hf",
        model_type="llama",
        lora_r=64,
        lora_alpha=128,
    ),
}
```

### 5.2 SFT训练器
```python:src/day5/trainer.py
"""SFT训练器 - 使用TRL的SFTTrainer"""
import os
import json
from pathlib import Path
from typing import Optional, List
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer

from .lora_config import LoRAConfig
from .config import Config


class SFTTrainerWrapper:
    """SFT训练器封装"""

    def __init__(
        self,
        config: LoRAConfig,
        app_config: Config
    ):
        self.lora_config = config
        self.app_config = app_config
        self.model = None
        self.tokenizer = None
        self.trainer = None

    def setup(self):
        """初始化模型和tokenizer"""
        print(f"Loading base model: {self.lora_config.base_model}")

        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.lora_config.base_model,
            trust_remote_code=True,
            use_fast=False,
        )

        # 设置pad token
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # 加载模型
        model_kwargs = {
            "trust_remote_code": True,
            "torch_dtype": torch.float16 if self.lora_config.fp16 else torch.float32,
        }

        # 检查是否使用GPU
        if torch.cuda.is_available():
            model_kwargs["device_map"] = "auto"
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(
            self.lora_config.base_model,
            **model_kwargs
        )

        # 配置LoRA
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_config.lora_r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
            target_modules=self.lora_config.target_modules,
            bias="none",
        )

        # 应用LoRA
        self.model = get_peft_model(self.model, peft_config)
        self.model.print_trainable_parameters()

        print("Model loaded and LoRA configured!")

    def train(
        self,
        train_data: List[dict],
        output_dir: Optional[str] = None
    ):
        """执行训练

        Args:
            train_data: 训练数据列表
            output_dir: 输出目录
        """
        if self.model is None:
            self.setup()

        output_dir = output_dir or self.lora_config.output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 准备训练数据
        from datasets import Dataset

        def format_data(item):
            """格式化训练数据"""
            text = f"{item.get('instruction', '')}\n{item.get('output', '')}"
            return {"text": text}

        formatted_data = [format_data(d) for d in train_data]
        dataset = Dataset.from_list(formatted_data)

        # 训练参数
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=self.lora_config.num_train_epochs,
            per_device_train_batch_size=self.lora_config.per_device_train_batch_size,
            gradient_accumulation_steps=self.lora_config.gradient_accumulation_steps,
            learning_rate=self.lora_config.learning_rate,
            warmup_steps=self.lora_config.warmup_steps,
            logging_steps=self.lora_config.logging_steps,
            save_steps=self.lora_config.save_steps,
            max_grad_norm=self.lora_config.max_grad_norm,
            fp16=self.lora_config.fp16 and torch.cuda.is_available(),
            dataloader_num_workers=0,
            report_to="none",
            save_total_limit=3,
        )

        # 数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # 用于 causal LM
        )

        # 创建trainer
        self.trainer = SFTTrainer(
            model=self.model,
            train_dataset=dataset,
            args=training_args,
            data_collator=data_collator,
            tokenizer=self.tokenizer,
            max_seq_length=self.lora_config.max_seq_length,
        )

        # 开始训练
        print("Starting training...")
        self.trainer.train()
        print("Training completed!")

        # 保存模型
        self.save(output_dir)

    def save(self, output_dir: str):
        """保存模型"""
        if self.model is None:
            return

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # 保存LoRA权重
        self.model.save_pretrained(output_path)

        # 保存tokenizer
        if self.tokenizer:
            self.tokenizer.save_pretrained(output_path)

        print(f"Model saved to {output_dir}")

    def load(self, checkpoint_dir: str):
        """加载模型"""
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        # 加载基础模型
        base_model = AutoModelForCausalLM.from_pretrained(
            self.lora_config.base_model,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        # 加载LoRA权重
        self.model = PeftModel.from_pretrained(
            base_model,
            checkpoint_dir,
            is_trainable=False
        )

        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint_dir,
            trust_remote_code=True
        )

        print(f"Model loaded from {checkpoint_dir}")


def train_model(
    train_data_path: str,
    output_dir: str,
    model_name: str = "phi-2",
    **kwargs
) -> dict:
    """训练模型的入口函数

    Args:
        train_data_path: 训练数据路径(JSONL)
        output_dir: 输出目录
        model_name: 模型名称
        **kwargs: 其他参数

    Returns:
        训练结果
    """
    # 加载配置
    from .lora_config import LORA_CONFIGS

    if model_name not in LORA_CONFIGS:
        return {"error": f"Unknown model: {model_name}"}

    lora_config = LORA_CONFIGS[model_name]

    # 更新配置
    for key, value in kwargs.items():
        if hasattr(lora_config, key):
            setattr(lora_config, key, value)

    lora_config.output_dir = output_dir

    # 加载训练数据
    train_data = []
    with open(train_data_path, "r", encoding="utf-8") as f:
        for line in f:
            train_data.append(json.loads(line))

    if not train_data:
        return {"error": "No training data found"}

    # 创建训练器并训练
    app_config = Config()
    trainer = SFTTrainerWrapper(lora_config, app_config)
    trainer.train(train_data, output_dir)

    return {
        "success": True,
        "output_dir": output_dir,
        "samples": len(train_data),
    }
```

### 5.3 DPO训练器
```python:src/day5/dpo_trainer.py
"""DPO训练器 - 使用TRL的DPOTrainer"""
import json
from pathlib import Path
from typing import List, Optional
import torch
from transformers import AutoTokenizer
from trl import DPOTrainer, DPOConfig

from .lora_config import LoRAConfig
from .config import Config


class DPOTrainerWrapper:
    """DPO训练器封装"""

    def __init__(self, config: LoRAConfig, app_config: Config):
        self.lora_config = config
        self.app_config = app_config
        self.trainer = None

    def train(
        self,
        dpo_data: List[dict],
        output_dir: str,
        base_model: Optional[str] = None
    ):
        """执行DPO训练

        Args:
            dpo_data: DPO训练数据 [{"prompt": "...", "chosen": "...", "rejected": "..."}, ...]
            output_dir: 输出目录
            base_model: 基础模型路径
        """
        from peft import LoraConfig, get_peft_model, TaskType
        from transformers import AutoModelForCausalLM

        base_model_path = base_model or self.lora_config.base_model

        print(f"Loading base model: {base_model_path}")

        # 加载模型和tokenizer
        model = AutoModelForCausalLM.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            base_model_path,
            trust_remote_code=True
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # 配置LoRA
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_config.lora_r,
            lora_alpha=self.lora_config.lora_alpha,
            lora_dropout=self.lora_config.lora_dropout,
            target_modules=self.lora_config.target_modules,
        )

        model = get_peft_model(model, peft_config)
        model.print_trainable_parameters()

        # DPO配置
        dpo_config = DPOConfig(
            output_dir=output_dir,
            num_train_epochs=self.lora_config.num_train_epochs,
            per_device_train_batch_size=2,
            learning_rate=self.lora_config.learning_rate,
            beta=0.1,  # DPO beta参数
            logging_steps=self.lora_config.logging_steps,
            save_steps=self.lora_config.save_steps,
            fp16=True,
        )

        # 准备数据
        from datasets import Dataset

        dataset = Dataset.from_list(dpo_data)

        # 创建trainer
        self.trainer = DPOTrainer(
            model=model,
            args=dpo_config,
            train_dataset=dataset,
            tokenizer=tokenizer,
        )

        # 训练
        print("Starting DPO training...")
        self.trainer.train()
        print("DPO training completed!")

        # 保存
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir)
        tokenizer.save_pretrained(output_dir)

        return {"success": True, "output_dir": output_dir}
```

### 5.4 模型转换器
```python:src/day5/model_converter.py
"""模型转换器 - HuggingFace转GGUF"""
import os
import subprocess
from pathlib import Path
from typing import Optional


class ModelConverter:
    """模型格式转换器"""

    def __init__(self):
        self.llama_cpp_path = os.getenv("LLAMA_CPP_PATH", "./llama.cpp")

    def convert_hf_to_gguf(
        self,
        model_path: str,
        output_path: str,
        model_type: str = "qwen2",
        quantize: str = "Q4_K_M"
    ) -> dict:
        """转换HuggingFace模型到GGUF格式

        Args:
            model_path: HuggingFace模型路径
            output_path: 输出路径
            model_type: 模型类型
            quantize: 量化方法

        Returns:
            转换结果
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        output_file = output_dir / "model.gguf"

        # 使用llama.cpp的convert.py
        convert_script = Path(self.llama_cpp_path) / "convert.py"

        if not convert_script.exists():
            return {"error": "llama.cpp not found, please install llama.cpp"}

        # 转换命令
        cmd = [
            "python",
            str(convert_script),
            model_path,
            "--outfile", str(output_file),
            "--outtype", "f16"
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True)

            # 量化(可选)
            if quantize:
                quantize_cmd = [
                    str(Path(self.llama_cpp_path) / "quantize"),
                    str(output_file),
                    str(output_file).replace(".gguf", f"-{quantize}.gguf"),
                    quantize
                ]
                subprocess.run(quantize_cmd, check=True)

            return {
                "success": True,
                "output_path": str(output_file),
            }

        except subprocess.CalledProcessError as e:
            return {"error": str(e)}

    def merge_lora(
        self,
        base_model: str,
        lora_path: str,
        output_path: str
    ) -> dict:
        """合并LoRA权重

        Args:
            base_model: 基础模型路径
            lora_path: LoRA权重路径
            output_path: 输出路径

        Returns:
            合并结果
        """
        try:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM
            import torch

            # 加载基础模型
            base = AutoModelForCausalLM.from_pretrained(
                base_model,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )

            # 加载LoRA并合并
            model = PeftModel.from_pretrained(base, lora_path)
            merged = model.merge_and_unload()

            # 保存
            Path(output_path).mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(output_path)

            return {
                "success": True,
                "output_path": output_path,
            }

        except Exception as e:
            return {"error": str(e)}


def convert_and_quantize(
    model_path: str,
    output_dir: str,
    quantize_type: str = "Q4_K_M"
) -> dict:
    """转换并量化模型

    Args:
        model_path: 模型路径
        output_dir: 输出目录
        quantize_type: 量化类型

    Returns:
        结果
    """
    converter = ModelConverter()

    # 转换
    result = converter.convert_hf_to_gguf(
        model_path,
        output_dir,
        quantize=quantize_type
    )

    return result
```

### 5.5 训练路由
```python:src/day5/routes/train.py
"""训练路由"""
from flask import Blueprint, request, jsonify
from ..trainer import SFTTrainerWrapper, train_model
from ..dpo_trainer import DPOTrainerWrapper
from ..lora_config import LORA_CONFIGS, LoRAConfig
from ..config import Config

train_bp = Blueprint("train", __name__, url_prefix="/api/train")


@train_bp.route("/sft", methods=["POST"])
def start_sft_training():
    """开始SFT训练

    POST /api/train/sft

    JSON Body:
        {
            "data_path": "./training_data/train_sft.jsonl",
            "output_dir": "./output/phi-2-lora",
            "model": "phi-2",  // 可选
            "epochs": 3,
            "batch_size": 4
        }

    Returns:
        JSON: 训练状态
    """
    data = request.get_json()

    data_path = data.get("data_path")
    output_dir = data.get("output_dir", "./output")
    model_name = data.get("model", "phi-2")

    if not data_path:
        return jsonify({"success": False, "message": "data_path is required"}), 400

    try:
        result = train_model(
            train_data_path=data_path,
            output_dir=output_dir,
            model_name=model_name,
            num_train_epochs=data.get("epochs", 3),
            per_device_train_batch_size=data.get("batch_size", 4),
        )

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@train_bp.route("/dpo", methods=["POST"])
def start_dpo_training():
    """开始DPO训练

    POST /api/train/dpo

    JSON Body:
        {
            "data_path": "./training_data/train_dpo.jsonl",
            "base_model": "./output/phi-2-lora",
            "output_dir": "./output/dpo"
        }

    Returns:
        JSON: 训练状态
    """
    data = request.get_json()

    data_path = data.get("data_path")
    base_model = data.get("base_model")
    output_dir = data.get("output_dir", "./output/dpo")

    if not data_path:
        return jsonify({"success": False, "message": "data_path is required"}), 400

    try:
        import json

        # 加载DPO数据
        dpo_data = []
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                dpo_data.append(json.loads(line))

        if not dpo_data:
            return jsonify({"success": False, "message": "No DPO data found"}), 400

        # 配置
        lora_config = LORA_CONFIGS.get("phi-2", LoRAConfig())
        app_config = Config()

        # 训练
        trainer = DPOTrainerWrapper(lora_config, app_config)
        result = trainer.train(dpo_data, output_dir, base_model)

        return jsonify(result), 200

    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500


@train_bp.route("/status", methods=["GET"])
def get_training_status():
    """获取训练状态

    GET /api/train/status

    Returns:
        JSON: 状态信息
    """
    return jsonify({
        "status": "ready",
        "available_models": list(LORA_CONFIGS.keys()),
    }), 200
```

### 5.6 模型下载脚本
```python:src/day5/scripts/download_model.py
"""模型下载脚本"""
import os
from huggingface_hub import snapshot_download


def download_model(
    model_name: str = "microsoft/phi-2",
    output_dir: str = "./models/phi-2"
) -> str:
    """下载HuggingFace模型

    Args:
        model_name: 模型名称
        output_dir: 输出目录

    Returns:
        模型路径
    """
    print(f"Downloading model: {model_name}")

    model_path = snapshot_download(
        repo_id=model_name,
        cache_dir=output_dir,
        local_files_only=False,
    )

    print(f"Model downloaded to: {model_path}")
    return model_path


if __name__ == "__main__":
    import sys

    model = sys.argv[1] if len(sys.argv) > 1 else "microsoft/phi-2"
    output = sys.argv[2] if len(sys.argv) > 2 else f"./models/{model.split('/')[-1]}"

    download_model(model, output)
```

## 运行方法

```bash
cd day5
uv sync

# 安装额外依赖
uv pip install trl peft datasets

# 下载模型
uv run python -m day5.scripts.download_model

# 开始训练
uv run python -m day5.app
```

## API端点

| 方法 | 端点 | 描述 |
|------|------|------|
| POST | /api/train/sft | 开始SFT训练 |
| POST | /api/train/dpo | 开始DPO训练 |
| GET | /api/train/status | 获取训练状态 |

## 命令行训练

```bash
# SFT训练
uv run python -m day5.trainer --data ./training_data/train_sft.jsonl --output ./output

# 下载模型
uv run python -m day5.scripts.download_model microsoft/phi-2 ./models/phi-2
```

## 依赖

```toml
[dependencies]
transformers>=4.47.0
torch>=2.5.0
peft>=0.14.0
trl>=0.13.0
datasets>=3.0.0
accelerate>=0.30.0
```

## 下一步

完成Day 5后，你将能够：
- 使用LoRA进行模型微调
- 执行SFT和DPO训练
- 转换模型格式

接下来进入Day 6: 对话系统集成
