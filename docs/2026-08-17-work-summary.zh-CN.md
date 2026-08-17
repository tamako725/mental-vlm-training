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
| 当前最佳 adapter | `outputs/qwen3vl_mental_lora_v0.4/final_adapter` |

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

---

## 下午/晚间追加：数据扩充与 v0.4 训练

### 1. 完成两位新博主的数据扩充

- 新增博主：
  - `xiguaba`（西瓜爸很忙）：56 条；
  - `yitong`（一筒的饲养员）：56 条。
- 所有片段均经过实际视频切片观看、连续性检查和音视频完整性检查。
- 新增 112 条全部通过音视频与时长检查。
- 新增标注由 Codex 独立完成，不调用其他 LLM 生成标签。
- 初版“所有人物”标注因人物目标漂移被否决并仅作为审计材料保留。
- 最终新增版本采用“主要出镜成人照护者”目标：
  - 112 个样本；
  - 114 个人物预测；
  - 109 条自动通过；
  - 3 条因面部/可见度较弱进入人工复核。
- 合并数据版本：`data/generated/real_interaction_300_v0.5`
  - 总样本 300；
  - 自动通过 288；
  - 待人工复核 12；
  - 人物预测 329。

### 2. 构建防泄漏训练划分

- 保留 v0.1 的旧 train/val/test 划分不变，以维持和 v0.3 的可比性。
- 新数据按 `creator_id + source_bvid` 分组划分，禁止同一原视频的不同切片跨集合。
- 训练数据目录：`data/training/qwen3vl_v0.4`
- 最终划分：
  - train：233（旧 143 + 新 90）；
  - val：27（旧 17 + 新 10）；
  - test：28（旧 19 + 新 9）。
- 12 条待复核样本未进入训练。
- 旧数据保留“所有可观察人类”提示，新数据使用“主要成人照护者”提示；这一双目标体系后来被确认是潜在口径漂移来源。

### 3. 完成 Qwen3-VL v0.4 QLoRA 训练

- 配置：
  - QLoRA 4-bit；
  - LoRA r=16，alpha=32，dropout=0.05；
  - language attention q/k/v/o；
  - batch size=1，gradient accumulation=8；
  - learning rate=1e-4；
  - 3 epochs，共 90 optimizer steps。
- 训练稳定，无 OOM、坏视频或数据路径错误。
- 峰值显存约 22 GB。
- 验证损失：
  - epoch 1：1.1932；
  - epoch 2：1.0600；
  - epoch 3：1.0372。
- 最终 adapter：`outputs/qwen3vl_mental_lora_v0.4/final_adapter`

### 4. v0.4 评估结果

#### 固定旧测试集（19 条，与 v0.3 可直接比较）

| 指标 | v0.3 constrained | v0.4 constrained |
|---|---:|---:|
| JSON / Schema 合规率 | 100% | 100% |
| 人物数量匹配率 | 100% | 100% |
| current energy | 78.9% | **84.2%** |
| desired energy | 68.4% | **73.7%** |

固定测试集 BGE 各字段约 0.662-0.791；LLM judge 各字段约 2.89-3.70。旧分布能力有所提升，但未达到 Energy 90%、LLM 4.2、BGE 0.9 的目标。

#### 扩展测试集（28 条）

- JSON / Schema / 人物数量匹配率：100%；
- current energy：64.3%；
- desired energy：57.1%；
- LLM judge：约 2.96-3.54；
- BGE：约 0.68-0.80。

新增 9 条测试样本：

- `xiguaba`：current 40%，desired 20%；
- `yitong`：current 0%，desired 25%。

这说明 v0.4 在旧分布上进步，但对新增博主/新原视频的泛化不足。

### 5. 修复评估器 BGE 缺陷

- 发现人物级 BGE 字段此前错误地把整条 prediction 传给 person-level extractor，导致人物字段出现 `null`。
- 已修复为：
  - scene summary 按 record 计算；
  - 其余字段按匹配后的 person 计算；
  - 多人物样本先做样本内平均。
- 新增 `tools/recompute_evaluation_semantics.py`，可复用已有预测重算 BGE，并重试失败的 LLM judge 项，无需重复视频推理。
- LLM judge API 偶尔返回截断 JSON；持续失败项保留为缺失，不伪造分数。

### 6. Energy 泛化诊断

- 新增验证集 10 条：
  - current energy 70%；
  - desired energy 70%；
  - `yitong` 4/4 全对；
  - `xiguaba` current/desired 均为 50%。
- 新增测试集失败并非统一预测成 medium：
  - `xiguaba` 常见 high→medium、medium→low，整体偏保守；
  - `yitong` 同时出现 medium→high、medium→low、low→medium，表现为场景域偏移/边界不稳定。
- 新数据训练标签约 65%-70% 为 medium，low/high 边界样本较少。
- 完整报告：`outputs/energy_generalization_v0.4.json`

### 7. 检查新增标签是否把动作当心理状态

- 对新增 112 条与旧数据进行了字段级规则审计和重点错例复核。
- 结论：
  - `desired_self_state` 主要描述放松、安心、被理解、有照护把握等内部状态；
  - `desired_interaction_state` 主要描述安全、亲密、相互回应等关系结果；
  - 未发现普遍把“抱、摸、走过去”等物理动作直接作为心理目标；
  - communication intent 中的动作通常是表达手段，核心仍是安抚、求助、保护或建立联系。
- 真正可疑的是 Energy 标准在三种概念间摇摆：
  1. 身体活动量；
  2. 情绪强度；
  3. 心理唤醒/投入程度。
- 因此当前更准确的判断是：新增文本心理标签总体合格，但 Energy 的心理尺度可能受到动作幅度影响，与旧数据存在标注口径漂移。
- 审计报告：`outputs/psychological_vs_action_audit.json`

## 明日明确接续点

1. 暂不直接训练 v0.5。
2. 先制定统一 Energy rubric，明确 Energy 表示心理唤醒水平而非动作量：
   - low：困倦、退缩、深度放松等低唤醒；
   - medium：稳定投入、正常交流与可调节照护；
   - high：明显兴奋、紧迫、激烈焦虑或高度动员；
   - 仅有动作证据而心理唤醒不可辨时使用 unknown。
3. 对旧、新数据抽样盲复标，验证标注尺度漂移；必要时只统一复标 300 条的 current/desired energy，不重做所有文本字段。
4. 统一 `target_agent` 任务定义，避免旧数据“所有人物”和新数据“主要成人照护者”并存。
5. 完成标签校准后再构建 v0.5：
   - Energy 分层/加权采样；
   - LoRA 扩展到 language attention + MLP；
   - r=16、3 epochs；
   - 只用新增验证集选 checkpoint，保留测试集不参与调参。

## 本轮新增重要文件

- `tools/build_qwen3vl_expanded_training_data.py`
- `tools/select_qwen3vl_conversations.py`
- `tools/analyze_energy_generalization.py`
- `tools/audit_psychological_vs_action_labels.py`
- `tools/recompute_evaluation_semantics.py`
- `data/training/qwen3vl_v0.4/`
- `outputs/qwen3vl_mental_lora_v0.4/`
- `outputs/eval_adapter_test_v0.4_constrained_fixed/`
- `outputs/eval_adapter_test_v0.4_constrained_expanded/`
- `outputs/eval_adapter_val_expansion_v0.4_diagnostic/`
