# 2026-08-16 工作状态总结

日期：2026-08-16

## 今日目标

完成 `tamako1912sjtu/mental_vlm_dataset` 的本地准备、Qwen3-VL-8B-Instruct 模型准备、训练环境确认，并跑通第一次 LoRA 微调与评估，建立可复用的训练/评估脚本。

## 环境信息

- 机器：AutoDL 云服务器
- GPU：NVIDIA GeForce RTX 5090，32 GB 显存
- CUDA/PyTorch：`torch 2.8.0+cu128`
- 关键库：`transformers 4.57.1`、`peft 0.17.1`、`bitsandbytes 0.49.2`
- 模型本地路径：`/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct`
- 数据本地路径：`/root/autodl-tmp/mental-vlm-training/data/hf_dataset`

## 已完成工作

### 1. 数据准备

- 使用 Hugging Face token 从 `tamako1912sjtu/mental_vlm_dataset` 下载完整数据集。
- 清理 root 分区上失败的模型临时缓存，释放空间。
- 确认数据集结构：
  - `train/metadata.jsonl`：179 条自动通过样本
  - `review/metadata.jsonl`：9 条需人工复核样本
  - 无现成 ASR 文本，`audio_content_review` 全部为 `pending`
- 编写 `tools/build_qwen3vl_training_data.py`，将数据集转换为 Qwen3-VL 官方视频对话格式。
- 按 `creator_id` + `source_bvid` 分组划分训练/验证/测试集，比例为 80/10/10：
  - train：143 条
  - val：17 条
  - test：19 条
- 划分后按博主分布：
  - 萌小希（mengxiaoxi）：train 111 / val 13 / test 14
  - Tico（tico）：train 18 / val 3 / test 3
  - 小小可（xiaoxiaoke）：train 14 / val 1 / test 2

### 2. 模型准备

- 将 `Qwen/Qwen3-VL-8B-Instruct` 下载到数据盘：
  - `/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct`
  - 约 17 GB，4 个 safetensors shard
- 验证 processor 和模型可正常加载。

### 3. 训练脚本

- 编写 `training/train_qwen3vl_lora.py`：
  - 支持 LoRA / QLoRA
  - 冻结 vision encoder / projector，只训 language_model attention 层
  - 支持自定义 video fps / min_frames / max_frames
  - 自动 label masking（只计算 assistant 答案部分的 loss）
  - 保存 adapter 和 processor

### 4. 训练迭代

初始尝试普通 BF16 LoRA 时，batch_size=1、8 帧视频即 OOM。按训练笔记建议切换到 QLoRA。

| 版本 | prompt 关键改进 | epochs | val loss | 主要观察 |
|---|---|---|---|---|
| v0.1 | 简单 prompt | 1 | 1.74 | 输出 JSON，但 current/desired 心理状态为字符串，不 follow schema |
| v0.2 | 增加 nested schema 说明、排除动物 | 3 | 1.18 | 结构接近 schema，但枚举值常写成中文，漏 observation_mode |
| **v0.3** | 明确枚举英文值、强制 observation_mode | 3 | **1.17** | 当前最佳，schema 合规率开始上升 |

- 训练配置：
  - LoRA r=8, alpha=16, dropout=0.05
  - target_modules：`model.language_model.layers.\d+.self_attn.(q_proj|k_proj|v_proj|o_proj)`
  - QLoRA 4-bit（nf4，double quant，bf16 compute）
  - batch_size=1，gradient_accumulation=8
  - gradient checkpointing + `use_reentrant=False`
  - 显存峰值约 20.5 GB

### 5. 评估脚本与结果

- 编写 `training/evaluate_qwen3vl.py`：
  - 支持加载基础模型或 adapter
  - prompt-only 推理（不泄露答案）
  - 自动解析 JSON、schema 校验、计算人物数量/energy/情绪等指标
  - 按博主输出 breakdown

#### 验证集（17 条）对比

| 指标 | 基础模型 zero-shot | adapter v0.3 |
|---|---|---|
| 有效 JSON 率 | 100% | 82.4% |
| Schema 有效率 | 0% | 5.9% |
| 人物数量匹配率 | 5.9% | **76.5%** |
| 当前 energy 准确率 | 0% | **70.6%** |
| 期望 energy 准确率 | 0% | **41.2%** |
| 情绪标签相似度 | ~0 | 0.17 |
| 期望动作偏置数 | 0 | 1 |

#### 测试集（19 条）adapter v0.3

| 指标 | 数值 |
|---|---|
| 有效 JSON 率 | 68.4% |
| Schema 有效率 | 15.8% |
| 人物数量匹配率 | 42.1% |
| 当前 energy 准确率 | 76.9% |
| 期望 energy 准确率 | 38.5% |

### 6. 关键结论

- 单卡 32GB 无法以 BF16 普通 LoRA 训练 8 帧视频，QLoRA 是可行方案。
- Adapter 在 143 条样本、3 轮训练后已经显著学到心理状态预测任务：人物数量匹配和 energy 分类提升明显。
- Schema 完全合规仍是瓶颈。当前主要问题：
  - `attitude_and_trust` 有时写成对象/字符串，或把 `stance` 写成 `attitude`。
  - 个别样本漏字段（`person_description`、`confidence`、`observed_evidence`）。
  - 少量样本 JSON 截断或不完整。
- 纯视觉基线已经能看到效果，ASR 加入后预计还能提升。

## 新增/修改文件

```text
training/train_qwen3vl_lora.py
training/evaluate_qwen3vl.py
tools/build_qwen3vl_training_data.py
data/training/qwen3vl_v0.1/
outputs/qwen3vl_mental_lora_v0.3/final_adapter/
outputs/eval_base_val/
outputs/eval_adapter_val_v0.3/
outputs/eval_adapter_test_v0.3/
docs/2026-08-16-work-summary.zh-CN.md
```

## 遗留问题

1. ASR 文本尚未生成和加入训练（数据集中 `audio_content_review` 仍为 pending）。
2. 通用回放数据未准备，无法跑领域:通用=1:1 的对比实验。
3. 推理阶段尚未做 schema 强制解码（constrained decoding）。
4. 视频解码目前使用 torchvision 回退，会报 deprecation warning；可后续迁移到 torchcodec。

## 下一步候选方向（明天决策）

1. **推理时强制 schema**：使用 `outlines` / `lm-format-enforcer` / transformers 的 constrained decoding，让输出 100% schema 合法。
2. **继续优化训练**：提高 LoRA rank、增加 one-shot 示例、对训练答案做更严格对齐。
3. **通用回放 1:1 实验**：准备通用 VQA/视频描述数据并混合训练。
4. **生成 ASR 后训练 ASR 版本**。

---

Co-Authored-By: Claude <noreply@anthropic.com>
