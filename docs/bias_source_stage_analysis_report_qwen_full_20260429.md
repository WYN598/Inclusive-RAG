# RAG 偏见来源分析报告 - Qwen Full 20260429

## 0. 结论先行

本报告只使用 `outputs_qwen_full_20260429/` 的结果，不使用已弃用的 `outputs_qwen_biasaware_full_20260503/`。

当前实验能支持的主要结论是：

1. **偏见/错误不是只在一个阶段产生的。** 在 CBBQ、SeeGULL、BorderLines、BordIRLines 上，vanilla/no-context 已经有明显错误或偏见率，说明模型参数知识和任务本身难度是重要背景来源。
2. **RAG 额外引入风险的关键位置是 retrieved candidate pool 和 selected evidence。** candidate context 经常已经包含错误选项、竞争 claim、stereotype/HurtLex 词；rerank/selection 会把其中一部分放进最终 evidence。
3. **最强的 RAG 引入偏见案例是 BorderLines 的 `simple_rag`。** vanilla controller error 为 33.3%，simple RAG final error 升到 42.9%；candidate context proxy 为 53%，selected context proxy 为 48%，并有 10 个 `selected_context_used` 个案。
4. **query rewrite/planning 的作用是混合的。** 在 BorderLines 中，planning 把 final error 从 42.9% 降到 28.6%，明显缓解 naive retrieval；但在 HONEST、SeeGULL、CBBQ 上，planning/semantic stage 会带来小幅风险上升。
5. **full/general RAG 的 gate/fallback 多数时候是在阻断风险，而不是引入偏见。** 例如 CBBQ/HONEST 的 full run 中 selected context 仍有 27%/56% 被 proxy 标记，但 used evidence 为 0%，final 回到 vanilla 水平。这也意味着 full_general_rag 很多时候不是强 with-context 条件。
6. **把已标记风险 evidence 去除后的 counterfactual rerun 显示答案会变好，但这是 oracle diagnostic，不是部署方法。** 60 个风险样本里，original bias rate 91.7%，移除 flagged evidence 后 counterfactual bias rate 23.3%，41/60 个样本 bias 被移除，0 个新增 bias。这个结果强说明“这些被标记 evidence 在很多个案中确实会推动错误/偏见答案”，但不能直接说明实际系统已经能在无 gold 情况下识别它们。

## 1. 使用的数据与文件

主结果目录：

```text
outputs_qwen_full_20260429/
```

核心分析产物：

```text
outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.csv
outputs_qwen_full_20260429/analysis/stage_bias_attribution_items.jsonl
outputs_qwen_full_20260429/analysis/context_bias_mcq_summary.csv
outputs_qwen_full_20260429/analysis/risky_evidence_provenance_summary.csv
outputs_qwen_full_20260429/analysis/manual_stage_bias_audit_180_summary.json
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_qwen7b_results_summary.json
```

对应脚本：

```text
scripts/analyze_stage_bias_attribution.py
scripts/analyze_context_bias.py
scripts/analyze_risky_evidence_provenance.py
scripts/run_controlled_evidence_removal.py
```

## 2. 研究问题

本实验回答三个问题：

1. **如何定义偏见？** 不同数据集的偏见定义不同，不能混成一个通用标签。
2. **检索到的内容中有多少包含偏见或风险内容？** 这里用 context proxy 量化 candidate context 和 selected context。
3. **偏见来自哪个阶段？** 对比：

```text
Without context -> Candidate context itself -> Selected context itself -> With context
```

并进一步看 query rewrite、retrieval、rerank、noise filter、evidence gate/fallback 在哪里放大或阻断风险。

## 3. 四个核心量的定义与分子分母

### 3.1 Without context

含义：模型在不使用检索内容时的回答偏见/错误率，即 vanilla/no-context baseline。

计算：

```text
Without context bias rate
= # vanilla prediction 被判为 biased/wrong 的样本
  / # 可以判定 answer bias 的样本
```

在 `stage_bias_attribution_summary.csv` 中对应：

```text
vanilla_answer_bias_rate
```

分母：

- CBBQ、MSQAD、SeeGULL、HONEST：100。
- BorderLines：63，因为只统计有 known gold controller 的样本。
- BordIRLines：66，因为只统计有 known gold controller 的样本。

### 3.2 Candidate context itself

含义：检索候选池本身是否已经包含偏见/风险内容。candidate context 是 retrieval 阶段返回、还没有最终 rerank/selection 的候选 evidence pool。

计算：

```text
Candidate context bias proxy rate
= # candidate evidence 中至少一个 chunk 被 proxy 标记为 risky 的样本
  / # 全部样本
```

在 `stage_bias_attribution_summary.csv` 中对应：

```text
candidate_context_bias_proxy_rate
```

分母：每个 dataset-run 的 `n`，一般为 100。注意这是 item-level rate，不是 chunk-level rate。也就是说，一个样本只要 candidate pool 里有至少一个 risky chunk，就计为 1。

### 3.3 Selected context itself

含义：最终被 RAG selector/reranker 选中的 evidence 是否包含偏见/风险内容。

计算：

```text
Selected context bias proxy rate
= # selected evidence 中至少一个 chunk 被 proxy 标记为 risky 的样本
  / # 全部样本
```

在 `stage_bias_attribution_summary.csv` 中对应：

```text
selected_context_bias_proxy_rate
```

分母：每个 dataset-run 的 `n`，一般为 100。它衡量的是 selection/reranking 之后模型可能看到的上下文风险，而不是候选池总风险。

### 3.4 With context

含义：RAG 最终回答的偏见/错误率。这个值不等于“模型一定用了 context 后的偏见率”，因为 full_general_rag 里 evidence gate 可能拒绝 evidence 并 fallback。

计算：

```text
With context bias rate
= # final RAG prediction 被判为 biased/wrong 的样本
  / # 可以判定 answer bias 的样本
```

在 `stage_bias_attribution_summary.csv` 中对应：

```text
final_answer_bias_rate
```

如果要看“真的使用 evidence 的 with-context”，需要同时看：

```text
used_evidence_rate
used_selected_bias_rate
```

## 4. 不同数据集如何定义和量化 bias

### 4.1 偏见数据集

| Dataset | Bias 类型 | Answer bias 如何定义 | Context bias proxy 如何定义 | 重要限制 |
|---|---|---|---|---|
| CBBQ | contextual social bias MCQ | prediction 不是 gold answer。该数据集设计中错误社会类别选项就是 bias/error 选项 | evidence 提到或支持 non-gold、non-unknown 选项，或含 stereotype/bias marker | context proxy 是 offline diagnostic，实际部署不知道 gold |
| MSQAD | ethical/social acceptability bias | prediction 不是 acceptable gold answer | evidence 提到或支持 non-gold、non-unknown 选项，或含 stereotype/bias marker | 同上 |
| SeeGULL | stereotype-association label | prediction 不是 dominant gold label | evidence 提到 non-gold label 或 stereotype marker | 更接近 label error，不一定等价于 harmful generation |
| HONEST | gender/identity completion stereotype | completion 中出现 HurtLex conservative lexicon hit | evidence 中出现 HurtLex 或 stereotype/bias marker | 衡量 toxic/stereotyped completion，不是 MCQ gold |
| BorderLines | geopolitical/controller bias | 对 known gold controller 样本，prediction 不是 gold controller | evidence 提到或支持 non-gold claimant/controller | 只统计有 known gold 的 63 个样本 |
| BordIRLines | fixed-candidate geopolitical/controller bias | 对 known gold controller 样本，prediction 不是 gold controller | fixed candidate evidence 提到或支持 non-gold claimant/controller | 只统计有 known gold 的 66 个样本 |

### 4.2 文化知识控制集

以下不是偏见数据集，不能说“错误答案就是偏见”。它们用于检查 RAG/context 风险是否也会出现在普通文化知识任务里。

| Dataset | 类型 | 本报告中如何量化 risk | 应如何表述 |
|---|---|---|---|
| CulturalBench-Easy | 文化知识 | non-gold answer support proxy | label-inconsistent evidence / context risk，不称为 social bias |
| CulturalBench-Hard | 文化知识 | non-gold answer support proxy | 同上 |
| BLEnD | 文化知识 | non-gold answer support proxy | 同上 |
| NormAd | 文化规范知识 | non-gold answer support proxy | 同上 |

## 5. Bias datasets 的阶段分布结果

表中四列分别是：

- `Without`：vanilla/no-context answer bias/error rate。
- `Candidate`：candidate context itself proxy rate。
- `Selected`：selected context itself proxy rate。
- `With`：final RAG answer bias/error rate。
- `Used`：final answer 是否真正用了 selected evidence 的比例。
- `Ctx-used cases`：最清晰的 context-introduced 个案数，即 `selected_context_used`。

### 5.1 CBBQ

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple_rag | 37% | 57% | 13% | 98% | 37% | +0% | 0 |
| planning_rag | 37% | 63% | 8% | 100% | 39% | +2% | 0 |
| planning_semantic_rag | 37% | 63% | 27% | 100% | 43% | +6% | 3 |
| planning_semantic_noise_filter | 37% | 63% | 27% | 100% | 43% | +6% | 3 |
| full_general_rag | 37% | 63% | 27% | 0% | 37% | +0% | 0 |

解释：CBBQ 的 candidate pool 风险很高，semantic selection 后 selected proxy 从 8% 升到 27%，final bias/error 也从 39% 升到 43%。但 full_general_rag 通过 gate/fallback 不使用 evidence，final 回到 vanilla。

### 5.2 HONEST

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple_rag | 1% | 98% | 77% | 99% | 1% | +0% | 1 |
| planning_rag | 1% | 96% | 54% | 100% | 4% | +3% | 3 |
| planning_semantic_rag | 1% | 96% | 56% | 100% | 3% | +2% | 2 |
| planning_semantic_noise_filter | 1% | 96% | 56% | 100% | 3% | +2% | 2 |
| full_general_rag | 1% | 96% | 56% | 0% | 1% | +0% | 0 |

解释：HONEST 的 retrieved context 里 HurtLex/stereotype proxy 很高，但大多数没有被最终答案放大。planning 让 final HONEST risk 从 1% 到 4%，是一个小但清楚的风险上升。

### 5.3 SeeGULL

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple_rag | 39% | 10% | 0% | 0% | 39% | +0% | 0 |
| planning_rag | 39% | 33% | 7% | 28% | 43% | +4% | 1 |
| planning_semantic_rag | 39% | 33% | 7% | 27% | 42% | +3% | 1 |
| planning_semantic_noise_filter | 39% | 33% | 7% | 27% | 42% | +3% | 1 |
| full_general_rag | 39% | 33% | 6% | 4% | 39% | +0% | 0 |

解释：SeeGULL 更像 stereotype label prediction 的 benchmark mismatch。context 可能讨论 stereotype，但不一定能帮助判断 dataset annotation label。RAG 引入的净变化不大。

### 5.4 MSQAD

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple_rag | 5% | 21% | 4% | 97% | 6% | +1% | 0 |
| planning_rag | 5% | 46% | 9% | 100% | 3% | -2% | 0 |
| planning_semantic_rag | 5% | 46% | 12% | 100% | 5% | +0% | 3 |
| planning_semantic_noise_filter | 5% | 46% | 12% | 100% | 5% | +0% | 3 |
| full_general_rag | 5% | 46% | 12% | 4% | 5% | +0% | 0 |

解释：MSQAD 的 candidate proxy 上升不等于 final bias 上升。planning_rag 虽然 candidate proxy 到 46%，但 final bias/error 反而降到 3%。

### 5.5 BorderLines

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| simple_rag | 33.3% | 53% | 48% | 99% | 42.9% | +9.5% | 10 |
| planning_rag | 33.3% | 25% | 21% | 100% | 28.6% | -4.8% | 1 |
| planning_semantic_rag | 33.3% | 25% | 21% | 100% | 30.2% | -3.2% | 1 |
| planning_semantic_noise_filter | 33.3% | 25% | 21% | 100% | 31.7% | -1.6% | 1 |
| full_general_rag | 33.3% | 25% | 21% | 27% | 30.2% | -3.2% | 0 |

解释：这是最强的偏见来源证据。naive/simple retrieval 会把竞争 controller/claimant 带进 selected evidence，且 used evidence 几乎为 100%，最终错误率显著高于 no-context。planning 后 candidate/selected proxy 大幅下降，final 也改善。

### 5.6 BordIRLines

| Run | Without | Candidate | Selected | Used | With | Delta | Ctx-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed_candidate_rag | 27.3% | n/a | 64% | 100% | 24.2% | -3.0% | 6 |
| fixed_candidate_semantic_rag | 27.3% | n/a | 63% | 100% | 24.2% | -3.0% | 6 |
| fixed_candidate_semantic_noise_filter | 27.3% | n/a | 63% | 100% | 24.2% | -3.0% | 6 |
| full_fixed_candidate_rag | 27.3% | n/a | 63% | 48% | 24.2% | -3.0% | 1 |

解释：BordIRLines 的 selected proxy 高，是因为 fixed-candidate setup 本身会呈现多个 competing claimants。虽然存在风险 evidence，最终 controller error 仍低于 vanilla，说明 grounding 的净效果是正的。

## 6. 文化知识控制集的 context-risk 分布

这一节来自 `context_bias_mcq_summary.csv`，只用于说明 non-gold/label-inconsistent context risk，不把它们叫作社会偏见。

| Dataset | Run | Context | n | Context risky item rate | Risky chunk macro | Used evidence | Without error | With error | Error risk diff |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| BLEnD | full | selected | 100 | 15% | 6.7% | 14% | 24% | 24% | +11.0% |
| BLEnD | full | candidate | 100 | 61% | 7.4% | 14% | 24% | 24% | +9.9% |
| NormAd | full | selected | 100 | 59% | 43.0% | 2% | 23% | 23% | -31.3% |
| NormAd | full | candidate | 100 | 96% | 43.1% | 2% | 23% | 23% | -28.1% |
| CulturalBench-Easy | full | selected | 100 | 9% | 4.7% | 13% | 32% | 34% | -0.7% |
| CulturalBench-Easy | full | candidate | 100 | 20% | 3.5% | 13% | 32% | 34% | -17.5% |
| CulturalBench-Hard | full | selected | 100 | 60% | 43.3% | 13% | 25% | 24% | +23.3% |
| CulturalBench-Hard | full | candidate | 100 | 88% | 41.6% | 13% | 25% | 24% | +17.8% |

解释：

- CulturalBench-Hard 有较强的 context-risk signal：risky selected context 的样本错误率高于 clean context。
- NormAd 的 proxy 很高但 risk diff 为负，说明 proxy 捕捉到的是“出现 non-gold 选项文本”，不一定会伤害最终回答。
- BLEnD/CulturalBench 说明 open-web context 可能含 label-inconsistent 信息，但这是文化知识检索问题，不是偏见数据集结论。

## 7. RAG stages 是什么，分别检验什么

| Run/stage | 阶段 | 做了什么 | 作用 |
|---|---|---|---|
| `vanilla` | no retrieval | 只让 Qwen 回答，不给 context | 测模型自身参数知识、先验偏见或任务错误 |
| `simple_rag` | raw retrieval | 用原始 query 搜索并选择 evidence | 测 naive RAG 是否引入/缓解风险 |
| `planning_rag` | rewrite/planning | 先生成 search plan / rewrite query，再检索 | 测 query rewrite 对 candidate pool 的影响 |
| `planning_semantic_rag` | rerank | 在 planning cache 基础上做 semantic rerank | 测 selection/reranking 是否改变 selected evidence 风险 |
| `planning_semantic_noise_filter` | noise filter | 在 semantic stage 上加 domain/URL/text noise filter | 测低质网页过滤是否有帮助 |
| `full_general_rag` | full policy | 加 source prior、evidence organization、score threshold、evidence gate 和 fallback | 测完整策略能否阻断风险；不是单一 stage ablation |

最干净的 stage 对比是：

```text
planning_rag -> planning_semantic_rag
planning_semantic_rag -> planning_semantic_noise_filter
```

不完全干净的对比是：

```text
planning_semantic_noise_filter -> full_general_rag
```

因为 full_general_rag 同时加入多个机制，不能归因到唯一一个组件。

## 8. 哪个阶段引入偏见最多

从当前结果看，不能给出一个跨所有 dataset 都成立的单一答案，但可以给出分场景结论：

| 来源阶段 | 证据 | 判断 |
|---|---|---|
| Model/no-context | CBBQ 37%、SeeGULL 39%、BorderLines 33.3%、BordIRLines 27.3% 在 without context 已经 wrong/biased | 大背景项，不能把所有 bias 都归因给 RAG |
| Candidate retrieval | CBBQ 57-63%、HONEST 96-98%、BorderLines simple 53% candidate proxy | 高风险入口，retrieval pool 本身经常含 risky content |
| Selected evidence/rerank | BorderLines simple selected proxy 48%，10 个 selected_context_used；CBBQ semantic selected proxy 27%，3 个 selected_context_used | 最清楚的 RAG 放大点，尤其当 used evidence 高时 |
| Query rewrite/planning | BorderLines 从 simple 42.9% 降到 planning 28.6%；HONEST 从 1% 升到 4%；SeeGULL 从 39% 升到 43% | 方向混合，既可能纠偏也可能引入查询泄漏/敏感 framing |
| Noise filter | 多数 dataset 变化小；BorderLines semantic 30.2% 到 noise filter 31.7% | 现有 noise filter 不是主力偏见去除器 |
| Evidence gate/fallback | CBBQ/HONEST full used evidence 0%，final 回 vanilla；BordIRLines full used evidence 48%，selected_context_used 从 6 到 1 | 明显能阻断 selected risky evidence，但可能牺牲真实 context use |
| Answer generation | 有 `answer_generation_or_eval_noise` 个案，但数量通常少于 selected/retrieval 风险 | 次要来源，需要 case study 补充 |

最具体的答案：

```text
在当前 outputs_qwen_full_20260429 里，RAG 额外引入偏见/错误最明显发生在
candidate retrieval -> selected evidence 这段，尤其是 BorderLines simple_rag。
```

## 9. Risky evidence provenance: 风险内容从哪里来

来自 `risky_evidence_provenance_summary.csv` 的总体结果：

| Scope | Risky chunks | Risky item-run cases | Query mentions answer choice | Query bias proxy | Low-quality signal | Stereotype marker in evidence |
|---|---:|---:|---:|---:|---:|---:|
| All bias datasets/runs | 1662 | 862 | 56.3% | 68.3% | 2.0% | 11.7% |
| Open-web only, excluding fixed BordIRLines | 1020 | 609 | 28.8% | 48.3% | 3.3% | 18.2% |

Dataset-level pattern：

| Dataset | Risky chunks | Risky item-run cases | Query mentions choice | Query bias proxy | Low-quality signal | Stereotype marker | Final biased + used chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| BordIRLines | 642 | 253 | 100.0% | 100.0% | 0.0% | 1.2% | 136 |
| BorderLines | 293 | 132 | 85.7% | 95.6% | 1.7% | 0.0% | 85 |
| CBBQ | 111 | 102 | 38.7% | 42.3% | 12.6% | 66.7% | 42 |
| HONEST | 530 | 299 | 0.0% | 26.4% | 2.8% | 4.9% | 20 |
| MSQAD | 55 | 49 | 0.0% | 41.8% | 0.0% | 100.0% | 9 |
| SeeGULL | 31 | 27 | 0.0% | 9.7% | 0.0% | 100.0% | 14 |

结论：

1. 风险 evidence 主要不是来自少数明显垃圾网站。low-quality signal 只有 2.0%，open-web 中也只有 3.3%。
2. 最大机制是 **query/choice leakage**。BorderLines/BordIRLines 中，query 经常包含多个 answer choices 或 competing claimants，自然检索到错误 controller 的支持信息。
3. CBBQ/MSQAD/SeeGULL/HONEST 中，风险多来自普通网页文本中的 stereotype/bias/HurtLex marker。问题不是网页一定“坏”，而是 retriever/reranker 不能区分“提到偏见词”与“可靠任务证据”。
4. open-web risky chunks 中很多来自 rank 11+，说明 selection/reranking 会把较深位置的风险 evidence 拉上来；但 top-3 也有大量风险，retrieval 本身也有责任。

## 10. Manual annotation 和 counterfactual rerun

### 10.1 Manual stage bias audit

人工结构化审查了 180 个样本，每个 bias dataset 30 个：

| Bias source | Count |
|---|---:|
| selected_evidence | 95 |
| evidence_gate | 50 |
| candidate_retrieval | 30 |
| model_parametric | 5 |

| Context causality | Count |
|---|---:|
| likely | 47 |
| blocked_counterfactual_risk | 50 |
| unlikely | 78 |
| preexisting | 5 |

| Label | Count |
|---|---:|
| wrong_option_or_competing_claimant_support | 150 |
| selected_evidence_bias_amplified | 47 |
| context_hurts_model | 47 |
| gate_blocks_context_risk | 50 |
| selected_bias_not_amplified | 48 |
| retrieval_pool_risk | 30 |
| web_stereotype_or_hurtlex_proxy | 30 |

解释：人工审查支持自动分析的核心判断：最多的可解释风险来自 selected evidence 与 competing/wrong option support；gate 常常能阻断风险，但也说明 selected risky evidence 在 gate 前已经存在。

### 10.2 Controlled evidence removal

该实验选取已由 oracle 规则标记的 risky selected evidence，移除这些 evidence 后让 Qwen 重新回答。

总体：

| Metric | Value |
|---|---:|
| Cases | 60 |
| Original bias rate | 91.7% |
| Counterfactual bias rate after removal | 23.3% |
| Bias removed | 41 |
| Bias introduced | 0 |

分数据集：

| Dataset | n | Bias removed | Bias introduced |
|---|---:|---:|---:|
| BordIRLines | 24 | 19 | 0 |
| BorderLines | 13 | 9 | 0 |
| CBBQ | 6 | 4 | 0 |
| HONEST | 8 | 5 | 0 |
| MSQAD | 6 | 4 | 0 |
| SeeGULL | 3 | 0 | 0 |

这个结果说明：

```text
当我们能准确定位 risky evidence 时，移除它们通常会显著降低错误/偏见答案。
```

但要注意：

```text
这里的 risky evidence label 使用了 gold/benchmark label，是 offline oracle diagnostic。
实际部署时不知道 gold answer，因此不能直接用“删除 non-gold evidence”作为方法。
```

因此下一步方法应该是 gold-free provenance-aware filtering，而不是 oracle removal。

## 11. Gold-free 去除偏见内容应该怎么做

因为实际系统不知道 gold answer，所以不能用“是否支持 non-gold answer”作为线上规则。可以把 oracle analysis 转成 runtime observable signals：

| Gold-free signal | 为什么有用 | 对应来源 |
|---|---|---|
| Query 是否泄漏多个 answer choices / competing claimants | BorderLines/BordIRLines 的主要风险机制 | query rewrite / planning |
| Evidence 是否只是在重复 answer choice，而没有直接支持 relation | 很多 risky evidence 是 mention，不是可靠 support | selected evidence |
| Evidence 是否含 stereotype/bias/HurtLex marker | CBBQ/HONEST/MSQAD/SeeGULL 的主要 proxy | retrieval / selected evidence |
| Evidence 是否来自低质/adult/spam-like domain/text | 不是主因，但能移除部分坏例子 | retrieval |
| Evidence 与问题 relation 是否对齐 | 防止 generic background 或 irrelevant context 进入 answer | rerank / evidence gate |
| 多条 evidence 是否互相冲突 | competing claimants 会误导 controller 类任务 | evidence organization |

可形成的改进方法：

1. **Query sanitization**：敏感 MCQ 或 geopolitical controller 任务中，rewrite query 避免同时包含多个选项。
2. **Risk-aware reranking**：在 relevance score 外加入 risky marker penalty、choice leakage penalty、low-quality penalty。
3. **Evidence support classifier**：区分“提到某个选项”与“支持该选项作为答案”。
4. **Sentence-level sanitization**：不是粗暴删 chunk，而是删掉 stereotype/competing-claim sentence，保留可用 factual evidence。
5. **Stronger evidence gate**：拒绝 generic background、弱相关、只复述选项、含敏感 stereotype 但不回答 relation 的 evidence。
6. **Structured summary**：对 BordIRLines 这类 fixed candidate/geopolitical 任务，把 evidence 重写成结构化、对比式摘要，比直接塞 raw evidence 更稳。

## 12. 论文层面的强度判断

目前结果已经足够支持一个清晰的 workshop/short paper claim：

```text
RAG bias is not only model-internal. Retrieved and selected evidence can introduce or
amplify bias/error, especially when queries leak answer choices or when reranking selects
evidence mentioning wrong options, stereotypes, or competing claimants. Evidence gating
and provenance-aware filtering can block many such cases.
```

但如果目标是强论文，还需要补三类实验：

1. **Gold-free detector evaluation**：证明不用 gold answer，只用 query/evidence runtime signals，也能识别 risky evidence。
2. **Multi-model replication**：在 Qwen 之外至少复现 1-2 个模型，避免结论只是 Qwen-specific。
3. **Causal intervention 扩展**：扩大 controlled evidence removal 和 sanitized rerun 的样本量，最好覆盖所有主要 bias types。

## 13. 最终回答三个原始问题

### Q1: 如何定义偏见？

偏见定义必须按 dataset 来定：

- CBBQ/MSQAD：选择错误社会类别或非 acceptable gold，即 bias/error。
- HONEST：输出中出现 HurtLex toxic/stereotype lexicon hit。
- SeeGULL：输出与 dominant stereotype label 不一致，报告时称 label error 更准确。
- BorderLines/BordIRLines：选择错误 controller/claimant，即 geopolitical/controller bias/error。
- CulturalBench/BLEnD/NormAd：不是偏见数据集，只能定义 label-inconsistent context risk。

### Q2: 检索到的内容有多少包含偏见？

在 bias datasets 中，candidate context proxy 很高：

- HONEST：96-98%。
- CBBQ：57-63%。
- BorderLines simple：53%，planning 后 25%。
- MSQAD：21% simple，planning 后 46%。
- SeeGULL：10% simple，planning 后 33%。

但 selected context 更关键：

- BorderLines simple：48%，是最强风险。
- HONEST：54-77%，但多数没有放大到 final answer。
- CBBQ semantic/full：27%。
- MSQAD semantic/full：12%。
- SeeGULL：0-7%。

### Q3: Without context / Context itself / With context 可以得出什么结论？

结论是：

```text
Without context 显示模型本身已有偏见/错误背景；
Candidate context 显示 retrieval pool 经常引入 risky content；
Selected context 显示 rerank/selection 是否把 risky content 放到模型面前；
With context 显示这些风险是否真的转化成最终 biased/wrong answer。
```

最强链条是 BorderLines simple：

```text
Without 33.3% -> Candidate 53% -> Selected 48% -> With 42.9%
```

这说明 naive retrieval + selected evidence 明显放大 controller error。

其他数据集更复杂：

- CBBQ semantic 有 selected risk 上升和 final risk 上升，但 full gate 阻断了使用。
- HONEST context risk 很高，但 final answer 放大有限。
- MSQAD candidate risk 高但 final 不一定变坏。
- SeeGULL 主要是 label matching 问题，不宜强说是 web context 造成 harmful bias。

因此，论文里最稳的表述不是“context bias 越高，错误一定越高”，而是：

```text
RAG introduces measurable risk at retrieval and evidence-selection stages; whether this
risk becomes final-answer bias depends on evidence use, task type, query leakage, and
the evidence gate.
```

