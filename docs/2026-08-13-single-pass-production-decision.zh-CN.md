# 2026-08-13 单次生成效果与生产方案

## 决定

后续数据生产采用“单次低推理生成 + 本地质量门 + 人工抽查”，不再默认进行中等推理复跑。

原因是当前要验证和扩大的是一次生成能力。自动复跑会提高成本和耗时，也会掩盖单次 pipeline 的真实通过率。质量门只负责隔离值得人工查看的结果，不调用模型修正答案。

## 首批 30 条的一次生成效果

- 输入片段：30 条，三位博主各 10 条。
- 原始响应：30/30 JSON 有效，30 个 sample ID，无重复。
- 正式解析：30/30 成功。
- 人物预测：32 人；2 条视频为双人预测。
- 本地心理质量门：29/30 通过，通过率 96.7%。
- 严格自动候选集：28/30；该集合同时排除质量门失败和低置信度样本。
- 人物总体置信度：平均 0.884；最低 0.63。
- 动作偏置：1 条被标记，即 `tico_007`。
- 低置信度：`tico_008` 的 `person_01` 为 0.63。
- 人物串样：快速通读未发现。
- 系统性预测物理动作：快速通读未发现。

`tico_007` 的主要互动目标仍然是“与猫形成轻松、有回应且共同投入的玩耍互动”，方向正确；被标记是因为期望自身状态中包含“确认自己的引导有效”，规则认为它略靠近行为效果。因此该条进入人工检查队列，不触发模型复跑。

## 对效果的判断

这批结果足以证明 pipeline 可以进入扩大生成阶段，但不能把 96.7% 称作真实心理预测准确率。它表示格式、字段约束和动作偏置等本地规则的一次通过率。心理推断是否符合人类判断，仍需通过人工抽查和后续校对误差统计确认。

快速通读显示，输出已经稳定地区分：

- 人物当前的情绪、关注、需要和交流意图。
- 人物希望达到或维持的心理状态。
- 人物希望形成的互动关系状态。

主要不足是人猫互动片段中“亲密、回应、安全、陪伴”等用语重复较多。这与首批场景同质性也有关。扩大采集时应增加不同人物、关系、情绪和冲突程度的真实片段，避免训练数据过度模板化。

## 正式生产流程

1. 对新切片生成无标签输入清单。
2. 使用 `run.py prepare-mental` 生成隔离任务，每条最多抽取 6 帧。输入清单不在媒体目录下时，通过 `--media-root` 指定相对视频路径的根目录。
3. 使用 `tools/run_mental_single_pass.ps1` 单次运行：
   - Codex 低推理。
   - 每个微批次 3 条独立样本。
   - 支持断点续跑。
   - 不挂载人工标签或结果视频。
4. 自动进行正式解析和本地质量检查。
5. 自动导出 Markdown、CSV 和 JSONL。
6. 质量门不通过或置信度低于 0.72 的样本进入人工检查队列，但不自动复跑。
7. 自动候选集排除人工检查队列中的全部 sample ID，避免低置信度结果直接混入训练候选。
8. 人工抽查结果用于统计错误类型，并决定是否更新下一版 prompt。

已有任务目录可这样完成单遍整理；它会复用已有响应，不会重新调用已完成样本：

```powershell
.\tools\run_mental_single_pass.ps1 `
  -TaskDirectory .\outputs\mental_expectation_v0.3\codex_mental_tasks_20260812-203643 `
  -ResponsesFile .\outputs\mental_expectation_v0.3\codex_mental_tasks_20260812-203643\responses.low.jsonl
```

新任务不指定 `ResponsesFile` 时，默认写入 `responses.single_pass.jsonl`。

## 当前结果位置

- 正式归档目录：`data/generated/real_interaction_30_v0.3/`
- 原始单次响应：`data/generated/real_interaction_30_v0.3/raw_single_pass_responses.jsonl`
- 全部正式预测：`data/generated/real_interaction_30_v0.3/predictions.jsonl`
- 严格自动候选：`data/generated/real_interaction_30_v0.3/auto_accepted_predictions.jsonl`
- 人工关注队列：`data/generated/real_interaction_30_v0.3/human_review_queue.jsonl`
- 中文可读版：`data/generated/real_interaction_30_v0.3/readable/mental_state_expectations.zh-CN.md`
- CSV：`data/generated/real_interaction_30_v0.3/readable/mental_state_expectations.csv`
- 训练结构 JSONL：`data/generated/real_interaction_30_v0.3/readable/mental_state_expectations.jsonl`

旧 `outputs/` 实验目录已在正式数据包生成并校验后清理；`outputs/` 只用于以后可重建的运行中间文件。
