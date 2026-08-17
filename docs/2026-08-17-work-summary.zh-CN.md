# 2026-08-17 工作状态总结

日期：2026-08-17

## 今日目标

在 2026-08-16 已跑通的 Qwen3-VL LoRA 微调基础上，解决评估指标严苛、硬性指标偏低的问题，接入更合理的语义评估手段，并验证 schema 强制解码对推理稳定性的提升。

## 环境信息

| 项目 | 结果 |
|---|---|
| GPU | NVIDIA GeForce RTX 5090 |
| 显存 | 32 GB |
| CUDA / PyTorch | 12.8 / 2.8.0+cu128 |
| transformers | 4.57.1 |
| 基础模型 | `/root/autodl-tmp/models/Qwen/Qwen3-VL-8B-Instruct` |
| 当前最佳 adapter | `outputs/qwen3vl_mental_lora_v0.3/final_adapter` |

## 已完成工作

### 1. 接入 LLM-as-judge

- 新增 `training/llm_judge.py`，使用硅基流动 `Qwen/Qwen2.5-7B-Instruct` API。
- 对以下自由文本维度按 0-5 分打分：
  - `scene_summary`
  - `current_emotion_label`
  - `desired_emotion_label`
  - `attention_focus`
  - `current_need_or_concern`
  - `communication_intent`
  - `desired_self_state`
  - `desired_interaction_state`
- 已处理 judge 输出格式不稳定的问题（自动提取分数、clamp 到 0-5、忽略多余 key）。

### 2. 接入 constrained decoding

- 在 `training/evaluate_qwen3vl.py` 中集成 `lm-format-enforcer`。
- 推理时根据 `MentalExpectationPrediction` 的 JSON Schema 强制模型只能输出 schema-valid JSON。

### 3. 接入 BGE 语义相似度

- 下载 `BAAI/bge-small-zh-v1.5` 到 `/root/autodl-tmp/models/hf_cache`。
- 对自由文本字段计算 BGE 余弦相似度，作为比字符串相似度更合理的语义指标。

### 4. 跑通完整评估

使用 v0.3 adapter，在 val / test 上同时运行：
- constrained decoding（保证 JSON/schema 合规）
- LLM-as-judge（语义质量）
- BGE 语义相似度

## 关键结果

### 硬性指标（test 集）

| 指标 | v0.3 无强制 | v0.3 + constrained |
|---|---|---|
| 有效 JSON 率 | 68.4% | **100%** |
| Schema 合规率 | 15.8% | **100%** |
| 人物数量匹配率 | 42.1% | **100%** |
| current_energy 准确率 | 76.9% | **78.9%** |
| desired_energy 准确率 | 38.5% | **68.4%** |

### 语义质量分（LLM judge，0-5）

| 维度 | val | test |
|---|---|---|
| scene_summary | 3.29 | 2.84 |
| current_emotion_label | 3.50 | 3.44 |
| desired_emotion_label | 3.30 | 3.40 |
| attention_focus | 3.20 | 3.36 |
| current_need_or_concern | 3.64 | 3.53 |
| communication_intent | 3.42 | 3.36 |
| desired_self_state | 3.67 | 3.64 |
| desired_interaction_state | 3.55 | 3.38 |

### BGE 语义相似度（0-1）

| 维度 | val | test |
|---|---|---|
| scene_summary | 0.773 | 0.768 |
| current_emotion_label | 0.672 | 0.625 |
| desired_emotion_label | 0.679 | 0.740 |
| attention_focus | 0.679 | 0.735 |
| current_need_or_concern | 0.731 | 0.728 |
| communication_intent | 0.665 | 0.688 |
| desired_self_state | 0.640 | 0.672 |
| desired_interaction_state | 0.763 | 0.762 |

## 主要结论

1. **constrained decoding 非常有效**：schema 合规率从 15.8% 提升到 100%，desired_energy 准确率从 38.5% 提升到 68.4%。
2. **自由文本预测其实不差**：LLM judge 3.3-3.6 分、BGE 相似度 0.62-0.77，说明之前字符串 accuracy 0% 过于严苛。
3. **当前最佳方案**：推理时用 constrained decoding + LLM judge / BGE 评估，部署稳定性较好。

## 今日新增/修改文件

- `training/llm_judge.py`（新增）
- `training/evaluate_qwen3vl.py`（大幅更新）
- `docs/2026-08-17-work-summary.zh-CN.md`（本文档）

已提交到 Git：

```
2b0e396 Add LLM judge, constrained decoding, and BGE similarity to evaluation pipeline
```

## 遇到的问题

1. **BGE 初次加载失败**：`/root/.cache/huggingface/hub` 里的 `BAAI/bge-small-zh-v1.5` 缓存不完整。后通过用户提供的代理转发，重新下载完整模型到 `/root/autodl-tmp/models/hf_cache`。
2. **constrained decoding 首样本较慢**：生成阶段约 8-10 分钟完成 17-19 条样本，主要是 schema 前缀校验的 CPU 开销，但结果稳定。
3. **1-shot prompt 方案被放弃**：用户认为 1-shot 更适合推理端而非训练端，决定换方向/换 worker，不再继续 v0.4 训练迭代。

## 明天/后续候选方向

1. **从训练端提升模型本身输出质量**：
   - 提高 LoRA rank（r=16/32）
   - 增加 epoch + early stopping
   - 对 desired state 字段加权 loss
   - 优化 prompt 中的字段描述和枚举约束（不加 1-shot 示例）
2. **继续优化评估**：
   - 引入更大量的 BGE/large 模型
   - 用 LLM judge 做 pair-wise 对比评估
3. **补 ASR 文本分支**：用户此前决定暂缓，但后续上线大概率需要。
4. **扩充数据**：当前训练集仅 143 条，长期提升空间最大的方向。

## 备注

- 未提交到 Git 的内容：`configs/api_key.yaml`（含 API key）、`data/`、`outputs/`、模型权重。
- 当前分支：`main`，最新 commit `2b0e396`。
