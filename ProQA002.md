# Second-Me 架构与流程问答 (ProQA002)

## 目录

1. [L2 训练阶段是否包含 DPO 训练](#一l2-训练阶段是否包含-dpo-训练)

---

## 一、L2 训练阶段是否包含 DPO 训练

### 1.1 回答

**是的，L2 Layer 包含 DPO 训练。** 完整的训练流程是：

```
SFT (Supervised Fine-Tuning)  →  DPO (Direct Preference Optimization)
       (LoRA)                          (可选的第二阶段)
```

### 1.2 DPO 相关文件结构

```
lpm_kernel/L2/dpo/
├── dpo_train.py        # DPO训练脚本 (使用TRL的DPOTrainer)
├── dpo_data.py         # DPO数据生成 (生成chosen/rejected对)
├── dpo_pipeline.sh     # 一键DPO流程脚本
├── merge_dpo_weight.sh # 合并DPO权重
├── prompt.py           # DPO专用提示词
└── README.md           # 使用文档
```

### 1.3 DPO 完整流程 (dpo_pipeline.sh)

```bash
# Step 1: 生成DPO数据
python lpm_kernel/L2/dpo/dpo_data.py

# Step 2: DPO训练
python lpm_kernel/L2/dpo/dpo_train.py \
    --num_train_epochs 2 \
    --learning_rate 5e-6 \
    --lora_r 32 \
    --lora_alpha 64 \
    --batch_size 4

# Step 3: 合并权重
python lpm_kernel/L2/merge_lora_weights.py \
    --base_model_path "resources/model/output/merged_model" \
    --lora_adapter_path "resources/model/output/dpo_model/adapter" \
    --output_model_path "resources/model/output/dpo_model/merged_model"
```

### 1.4 DPO 数据生成流程 (dpo_data.py)

```
1. load_and_sample_data()     加载SFT阶段数据并采样

2. generate_all_traces()      对每个样本，用SFT模型生成3个不同回答(temperature=0.7)

3. compare_eval()             两两比较3个回答，用GPT-4o判断哪个更好
   - trace1 vs trace2
   - trace1 vs trace3
   - trace2 vs trace3

4. compare_traces()           统计胜率，选出chosen(最佳)和rejected(最差)

5. 输出: dpo_direct.json
   {
     "prompt": {"system": "...", "user": "..."},
     "chosen": "最好的回答",
     "rejected": "最差回答"
   }
```

### 1.5 DPO 训练配置 (dpo_train.py)

```python
from trl import DPOConfig, DPOTrainer

training_args = DPOConfig(
    num_train_epochs=2,
    learning_rate=5e-6,
    per_device_train_batch_size=4,
    beta=0.1,              # DPO温度参数
    loss_type="sigmoid",   # DPO损失类型
    # ...其他参数
)

dpo_trainer = DPOTrainer(
    model,
    tokenizer=tokenizer,
    args=training_args,
    train_dataset=dataset,
    peft_config=lora_config,  # 可选LoRA
)
```

### 1.6 SFT vs DPO 对比

| 阶段 | 方法 | 数据格式 | 目标 |
|------|------|----------|------|
| **SFT** | LoRA + SFTTrainer | `(prompt, response)` | 学习如何正确回答 |
| **DPO** | LoRA + DPOTrainer | `(prompt, chosen, rejected)` | 偏好优化，学习哪个回答更好 |

**DPO 是在 SFT 之后的可选阶段**，用于进一步对齐模型的输出质量，通过对比学习（chosen vs rejected）让模型更懂得生成优质回答。

---

*文档生成时间: 2026-03-23*
