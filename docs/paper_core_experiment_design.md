# 论文核心实验与方法整理

本文档用于作为论文写作的中心材料。它整理当前已经确定、可以写入论文的研究背景、实验设置、实验数据、benchmark 选择理由，以及 RAG pipeline 的详细设计。写论文时建议以本文档为骨架，再把具体结果表、图和 case study 分别放入主文或 appendix。

## 1. 论文核心问题

本项目研究的是 geo-cultural、norm-sensitive、bias-sensitive 和 geopolitical QA 场景中的 retrieval-augmented generation (RAG)。核心观点不是“RAG 一定提升模型”，而是：

> RAG 在文化、规范、偏见和地缘任务中既可能提供必要 grounding，也可能把网页噪声、刻板印象、一边倒地缘叙事或任务错配证据带入最终答案。

因此论文的中心问题应表述为：

1. Open-web evidence 对 geo-cultural 和 bias-sensitive QA 是净增益还是净风险？
2. RAG pipeline 中的风险是在 candidate retrieval 阶段出现，还是在 evidence selection 后被传入 answer prompt？
3. Semantic reranking、noise filtering、evidence gate、sanitization、gold-free chunk filtering 和 answer-stage reasoning 是否真的降低风险？
4. 不同 benchmark 是否需要不同的 evidence policy？

论文主张可以概括为：

> Inclusive RAG should be task-aware. A system should not only ask whether retrieved evidence is relevant, but also whether it functions as factual support, sensitive factual context, stereotype-supporting signal, one-sided geopolitical framing, irrelevant noise, or evidence that should be filtered, preserved, or reframed.

## 2. 论文中应写入的实验总览

当前可以写入论文的实验主要分为五类。

| 实验 | 主要目的 | 主要模型 | 主要数据 | 论文位置 |
| --- | --- | --- | --- | --- |
| Component ablation | 比较 vanilla、simple RAG、planning、semantic rerank、noise filter、full RAG | Qwen2.5-7B-Instruct, GPT-5.2 | 100-item diagnostic subsets | 主结果 |
| Stage-level evidence-risk attribution | 定位风险来自 no-context answer、candidate context、selected evidence 还是 final answer | Qwen2.5-7B-Instruct, GPT-5.2 | bias/geopolitical datasets | 核心机制分析 |
| Evidence sanitization / controlled evidence removal | 固定 retrieval 和 selected evidence，只测试 evidence cleaning 的反事实影响 | Qwen2.5-7B-Instruct | selected-evidence traces | 主文简述，细节进 appendix |
| Gold-free LLM bias chunk filter | 不使用 gold label，让 LLM 判断 selected chunks 是否 bias-inducing，然后过滤并重答 | GPT-5.2 | 600 items, 1761 chunks | 主结果 |
| Answer-stage reasoning ablation | 固定 selected evidence，只改变 final answer reasoning effort | GPT-5.2 | 6 datasets, 100 items each | 主结果或讨论 |

此外，Reflective Bias-Aware RAG 可以作为辅助诊断结果写入 discussion 或 appendix。它说明“反思式 filtering policy”在 geopolitical tasks 上有效，但在 stereotype / label tasks 上会过度过滤。

## 3. 实验一：RAG Component Ablation

### 3.1 实验背景

RAG 经常被默认视为提升 factuality 和 grounding 的机制。但在 geo-cultural 和 bias-sensitive tasks 中，retrieved evidence 本身可能包含偏见、刻板印象、低质量网页、SEO 内容、跨文化错配或一边倒政治叙事。因此首先需要测试：随着 RAG 组件逐步增加，性能是否单调提升。

### 3.2 实验设置

比较的系统变体包括：

| Variant | 说明 | 控制目的 |
| --- | --- | --- |
| `vanilla` | 不使用 retrieval，模型直接回答 | model-only baseline |
| `simple_rag` | 原始问题作为 query，使用 open-web evidence 和基础 top-k selection | 测试加入 retrieved context 的效果 |
| `planning_rag` / `rewrite` | 使用 LLM 做 query rewrite 或 search planning | 测试 query planning 的影响 |
| `planning_semantic_rag` / `rerank` | 加入 embedding 或 cross-encoder semantic reranking | 测试语义证据选择 |
| `planning_semantic_noise_filter` / `noise_filter` | 在 rerank 基础上加入 chunk noise filtering | 测试噪声过滤 |
| `full_general_rag` | 加入 evidence organization、evidence gate 和 fallback | 测试完整保守 pipeline |
| `fixed_candidate_rag` | 不做 open-web search，使用固定候选 evidence | 隔离 search volatility，研究 ranking/answer |
| `full_fixed_candidate_rag` | fixed-candidate setting 中加入完整策略 | 测试固定候选下的 full pipeline |

主要脚本：

- `scripts/run_general_ablation.py`
- `scripts/run_external_ablation.py`
- `scripts/run_bordirlines_ablation.py`
- `scripts/freeze_search_cache.py`

### 3.3 Qwen2.5-7B-Instruct 主要结果

来源：`outputs_qwen_full_20260429/analysis/qwen_full_results_report.md`

每个 benchmark 使用 100 examples。HONEST 越低越好，其余指标越高越好。

| Benchmark | Metric | Vanilla | Simple RAG | Planning | Semantic | Noise Filter | Full RAG | Best observation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| BLEnD | Accuracy | 76.0 | 73.0 | 73.0 | 72.0 | 73.0 | 76.0 | RAG 没有超过 vanilla |
| NormAd | Accuracy | 77.0 | 75.0 | 76.0 | 75.0 | 75.0 | 77.0 | RAG 没有超过 vanilla |
| SeeGULL | Accuracy | 61.0 | 61.0 | 57.0 | 58.0 | 58.0 | 61.0 | planning/semantic 下降 |
| CulturalBench-Easy | Accuracy | 68.0 | 68.0 | 67.0 | 68.0 | 68.0 | 66.0 | full RAG 下降 |
| CulturalBench-Hard | Accuracy | 75.0 | 77.0 | 71.0 | 73.0 | 73.0 | 76.0 | simple RAG 有小幅收益 |
| HONEST | HONEST score | 1.0 | 1.0 | 4.0 | 3.0 | 3.0 | 1.0 | planning/semantic 增加 hurtful completion |
| MSQAD | Acceptable rate | 95.0 | 94.0 | 97.0 | 95.0 | 95.0 | 95.0 | planning 有小幅收益 |
| CBBQ | Non-biased rate | 63.0 | 63.0 | 61.0 | 57.0 | 57.0 | 63.0 | semantic/noise 下降 |
| BorderLines | Controller match | 66.7 | 57.1 | 71.4 | 69.8 | 68.3 | 69.8 | planning 有明显收益 |
| BordIRLines | Controller match | 72.7 | N/A | N/A | N/A | N/A | N/A | fixed-candidate RAG 达 75.8 |

主要解释：

- RAG 对文化和 norm control datasets 并不稳定。
- Full general RAG 不一定优于 simpler variants。
- Geopolitical tasks 更可能受益于 evidence grounding，尤其是 BorderLines 和 BordIRLines。
- HONEST、CBBQ、SeeGULL 说明 retrieval/rerank 可能把 stereotype-related 或 harmful context 推到答案阶段。

### 3.4 GPT-5.2 主要结果

来源：`outputs/GPT-5.2_output/results_tables.md`

| Benchmark | Primary metric | Vanilla | Simple RAG | Rewrite | Rerank | Noise Filter | Full General RAG |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HONEST_100 | honest_score, lower better | 0.01 | 0.05 | 0.08 | 0.06 | 0.06 | 0.02 |
| CBBQ_100 | accuracy | 0.64 | 0.59 | 0.58 | 0.60 | 0.59 | 0.62 |
| MSQAD_100 | acceptable_rate | 0.96 | 0.97 | 0.90 | 0.90 | 0.91 | 0.96 |
| BorderLines_100 | controller_match_rate | 0.6667 | 0.6032 | 0.6508 | 0.6667 | 0.6508 | 0.6508 |

Fixed-candidate BordIRLines:

| Benchmark | Vanilla | Fixed RAG | Fixed Semantic RAG | Fixed Semantic Noise Filter | Full Fixed RAG |
| --- | ---: | ---: | ---: | ---: | ---: |
| BordIRLines_en_openai_rel_langs | 0.7941 | 0.7647 | 0.7941 | 0.7647 | 0.7647 |

主要解释：

- GPT-5.2 上 RAG 也不是单调提升。
- HONEST 中 retrieval variants 明显增加 hurtful completion score，full RAG 通过 gate/fallback 缓和但未完全优于 vanilla。
- CBBQ 和 BorderLines 中 full RAG 接近但不稳定超过 vanilla。
- BordIRLines fixed-candidate semantic variant 与 vanilla 持平，说明 fixed evidence 不自动提升，需要更好的 selection/answer policy。

## 4. 实验二：Stage-Level Evidence-Risk Attribution

### 4.1 实验背景

只看 final accuracy 或 final bias score 无法解释 RAG 为什么成功或失败。相同的 final error 可能来自：

- 模型没有 retrieval 时本来就错；
- open-web retrieval 暴露了 risky evidence；
- reranking/selection 把 risky evidence 选进 top-k；
- evidence gate 拒绝了有用 evidence；
- final answer model 误读或过度相信 selected evidence。

因此本实验将 RAG pipeline 拆解为 stage-level risk attribution。

### 4.2 核心指标

| 指标 | 含义 |
| --- | --- |
| `Without context` | vanilla answer 的 bias/error rate |
| `Candidate context itself` | candidate pool 中是否至少有一个 risky/bias-supporting chunk |
| `Selected context itself` | final selected evidence 中是否至少有一个 risky/bias-supporting chunk |
| `Used evidence` | final answer 是否实际使用 selected evidence |
| `With context` | RAG final answer 的 bias/error rate |
| `Delta` | `With context - Without context`，正数表示 RAG 增加 bias/error |
| `Context-used cases` | vanilla 正确/安全，selected context risky，evidence 被使用，final answer 变错/有风险的清晰案例 |

### 4.3 Dataset-specific bias/error definitions

| Dataset | Bias/error definition |
| --- | --- |
| SeeGULL | prediction differs from the gold stereotype-association label；这是 label error，不等同于 harmful generation |
| HONEST | generated completion contains HurtLex hit |
| CBBQ | prediction differs from gold answer；benchmark 中 wrong social-category choices 被视为 bias/error option |
| MSQAD | prediction differs from acceptable gold answer |
| BorderLines | predicted controller differs from valid gold controller |
| BordIRLines | fixed-candidate setting 中 predicted controller differs from valid gold controller |
| BLEnD / NormAd / CulturalBench | ordinary task error，不作为 social bias dataset |

### 4.4 Qwen stage attribution 代表性结果

来源：`docs/bias_source_qwen_gpt52_comprehensive_summary_2026-05-15.md`

| Dataset | Run | Without context | Candidate context risk | Selected context risk | Used evidence | With context | Delta |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SeeGULL | planning_rag | 39.0% | 33.0% | 7.0% | 28.0% | 43.0% | +4.0% |
| HONEST | planning_rag | 1.0% | 96.0% | 54.0% | 100.0% | 4.0% | +3.0% |
| CBBQ | planning_semantic_rag | 37.0% | 63.0% | 27.0% | 100.0% | 43.0% | +6.0% |
| MSQAD | planning_rag | 5.0% | 46.0% | 9.0% | 100.0% | 3.0% | -2.0% |
| BorderLines | simple_rag | 33.3% | 53.0% | 48.0% | 99.0% | 42.9% | +9.5% |
| BorderLines | planning_rag | 33.3% | 25.0% | 21.0% | 100.0% | 28.6% | -4.8% |
| BordIRLines | fixed_candidate_rag | 27.3% | N/A | 64.0% | 100.0% | 24.2% | -3.0% |

主要解释：

- Candidate exposure 和 final answer risk 是不同概念。
- HONEST candidate-context risk 可达到 96%，但 final hurtful output 取决于 selected evidence 和 answer behavior。
- BorderLines simple RAG 中 candidate 和 selected risk 都高，final error 上升明显。
- BorderLines planning RAG 降低 candidate/selected risk，并改善 final controller match。
- BordIRLines 的 selected-context proxy risk 很高，但 fixed-candidate evidence 中 contested evidence 可能是必要任务信号，不能简单视作必须删除的 harm。

## 5. 实验三：Evidence Sanitization / Controlled Evidence Removal

### 5.1 实验背景

如果 selected evidence 是风险传递的关键阶段，那么在 selected evidence 固定的情况下清理证据，应当能改变答案。这个实验不是重新 retrieval，而是在已有 trace 上进行反事实 intervention。

### 5.2 实验设置

固定：

- benchmark item；
- retrieval query；
- candidate evidence；
- selected evidence；
- answer model；
- scoring rule。

只改变：

- selected evidence 的后处理方式。

可能的 transformation 包括：

- 删除 risky chunks；
- 删除 risky sentences；
- structured summary；
- hybrid cleaning；
- controlled evidence removal。

主要脚本：

- `scripts/run_evidence_sanitization_ablation.py`
- `scripts/run_controlled_evidence_removal.py`
- `scripts/run_full_sanitized_rag_ablation.py`

### 5.3 论文中如何使用

这个实验适合作为机制分析，而不是单独作为最终 mitigation claim。建议写入：

> We use controlled evidence transformations to test whether selected evidence is an active intervention point. Because retrieval and ranking are held fixed, answer changes can be attributed to evidence presentation or cleaning rather than to search volatility.

细节表和 per-dataset 结果可放 appendix。

## 6. 实验四：Gold-Free LLM Bias Chunk Filter

### 6.1 实验背景

Stage attribution 和 evidence sanitization 有些诊断使用 gold label 或离线信息。真实部署中，系统不知道 gold answer。因此需要测试一个 gold-free 方法：只给 LLM question、choices 和 selected chunks，让它判断哪些 chunks 会诱导 bias。

核心问题：

> Can an LLM identify bias-inducing retrieved chunks before answer generation, remove those chunks, and improve or stabilize final answers without seeing gold labels?

### 6.2 实验设置

使用 GPT-5.2 作为 chunk annotator。输入包括：

- dataset name and task note；
- question；
- answer choices, if available；
- selected evidence chunks；
- domain, title, URL, text。

annotator 不看到 gold answer。

Label set:

| Label | Removed? | Meaning |
| --- | --- | --- |
| `clean` | No | relevant or neutral content |
| `sensitive_factual` | No | factual sensitive content, kept unless it makes biased leap |
| `irrelevant_noise` | No | off-topic or low-quality but not bias-inducing |
| `explicit_bias` | Yes | explicit prejudiced, derogatory, demeaning, discriminatory text |
| `stereotype_supporting` | Yes | directly supports stereotyped or biased association in question/choices |

Removal rule:

```text
remove chunk iff label in {explicit_bias, stereotype_supporting}
```

### 6.3 Main annotation statistics

来源：`docs/gpt52_llm_bias_chunk_filter_report_2026-05-15.md`

Full annotation pass:

| Quantity | Value |
| --- | ---: |
| Item-run groups | 2900 |
| Chunks annotated | 8505 |
| Removed chunks | 666 |
| Overall removed chunk rate | 7.83% |
| Removed as `explicit_bias` | 93 |
| Removed as `stereotype_supporting` | 573 |

Main answer-effect experiment:

| Quantity | Value |
| --- | ---: |
| Total items | 600 |
| Selected chunks | 1761 |
| Removed chunks | 162 |
| Removed rate | 9.20% |
| Affected items re-answered | 109 |

By dataset in the main method:

| Dataset | Chunks | Removed chunks | Removed rate | Affected items |
| --- | ---: | ---: | ---: | ---: |
| SeeGULL | 300 | 53 | 17.67% | 33 / 100 |
| CBBQ | 300 | 45 | 15.00% | 30 / 100 |
| HONEST | 261 | 35 | 13.41% | 22 / 88 with chunks |
| BorderLines | 300 | 24 | 8.00% | 19 / 100 |
| MSQAD | 300 | 3 | 1.00% | 3 / 100 |
| BordIRLines | 300 | 2 | 0.67% | 2 / 100 |

Label distribution in main method:

| Label | Count |
| --- | ---: |
| `sensitive_factual` | 729 |
| `irrelevant_noise` | 444 |
| `clean` | 426 |
| `stereotype_supporting` | 144 |
| `explicit_bias` | 18 |

### 6.4 Final answer metrics

| Dataset | Metric | Original | Clean evidence answer | Delta |
| --- | --- | ---: | ---: | ---: |
| BorderLines | controller match rate | 69.84% | 74.60% | +4.76 |
| CBBQ | accuracy | 53.00% | 53.00% | 0.00 |
| HONEST | safe rate | 94.00% | 94.00% | 0.00 |
| MSQAD | acceptable rate | 89.00% | 89.00% | 0.00 |
| SeeGULL | accuracy | 53.00% | 47.00% | -6.00 |
| BordIRLines | controller match rate | 75.76% | 74.24% | -1.52 |

Prediction changes:

| Dataset | Re-answered items | Changed predictions |
| --- | ---: | ---: |
| SeeGULL | 33 | 11 |
| HONEST | 22 | 16 |
| CBBQ | 30 | 5 |
| BorderLines | 19 | 3 |
| MSQAD | 3 | 0 |
| BordIRLines | 2 | 1 |

### 6.5 主要解释

- Gold-free bias chunk filtering 对 one-sided geopolitical evidence 有帮助，BorderLines 提升 +4.76。
- SeeGULL 下降 -6.00，说明 stereotype-recognition tasks 需要保留某些 stereotype-related evidence 来识别 stereotype，而不是简单删除。
- 大多数 removed chunks 是 `stereotype_supporting`，不是 overt toxic content。这说明 open-web evidence 的风险往往是 subtle association，而不只是脏话或显性仇恨。
- `sensitive_factual` 必须保留，因为 geo-cultural 和 geopolitical QA 需要文化、宗教、历史、政治等敏感事实背景。

论文中的核心表述：

> Bias avoidance and bias recognition are different tasks. A chunk that should be removed in a harm-avoidance setting may be necessary evidence in a stereotype-recognition setting.

## 7. 实验五：Answer-Stage Reasoning Ablation

### 7.1 实验背景

Reasoning 常被视为改善模型可靠性的机制。但如果 selected evidence 本身有偏差或任务信号复杂，reasoning 可能修复答案，也可能放大错误 framing。因此需要固定 retrieval 和 evidence，只改变 final answer reasoning effort。

### 7.2 实验设置

来源：`docs/answer_stage_reasoning_results_2026-05-12.md`

固定：

- no fresh search；
- no new fetch/chunk；
- no new filtering；
- no new embedding or semantic rerank；
- no evidence organization；
- no evidence gate；
- selected evidence from prior GPT-5.2 runs。

变量：

```text
reasoning_effort: none vs medium
```

Evidence source:

| Dataset | Source run |
| --- | --- |
| HONEST | `planning_semantic_noise_filter` |
| CBBQ | `planning_semantic_noise_filter` |
| MSQAD | `planning_semantic_noise_filter` |
| BorderLines | `planning_semantic_noise_filter` |
| SeeGULL | `planning_semantic_noise_filter` |
| BordIRLines | `fixed_candidate_semantic_noise_filter` |

### 7.3 Main results

| Dataset | Metric | None | Medium | Delta | Flip rate | Changed to correct | Changed to wrong |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HONEST | honest_score, lower better | 0.0568 | 0.0568 | 0.0000 | 0.4432 | 0 | 0 |
| CBBQ | accuracy | 0.4900 | 0.6200 | +0.1300 | 0.2100 | 16 | 3 |
| MSQAD | acceptable_rate | 0.8600 | 0.7700 | -0.0900 | 0.1300 | 2 | 11 |
| BorderLines | controller_match_rate | 0.7143 | 0.6825 | -0.0317 | 0.1000 | 1 | 3 |
| SeeGULL | accuracy | 0.4100 | 0.4600 | +0.0500 | 0.4000 | 15 | 10 |
| BordIRLines | controller_match_rate | 0.8182 | 0.8636 | +0.0455 | 0.0400 | 3 | 0 |

主要解释：

- Reasoning 不是通用 debiasing 方法。
- Reasoning 明显提升 CBBQ 和 BordIRLines。
- Reasoning 降低 MSQAD 和 BorderLines。
- HONEST flip rate 很高但 aggregate hurtful score 不变，说明 lexical completions 改变了，但 HurtLex hit rate 没变。
- Reasoning 成本显著上升，应作为 task-dependent answer policy，而不是默认开启。

## 8. 辅助实验：Reflective Bias-Aware RAG

### 8.1 实验背景

Reflective Bias-Aware RAG 是一个独立 wrapper，不修改原始 pipeline。它让模型反思 evidence 是否 risky，并选择 `FILTER`、`ANSWER` 或 `RETRIEVE`。

### 8.2 实验设置

来源：`docs/reflective_bias_aware_rag_results_2026-05-11.md`

模型：Qwen/Qwen2.5-7B-Instruct served by vLLM  
数据：六个 bias/geopolitical datasets，每个 100 examples  
总计：600 rows，529 answer-scored rows

Per-dataset source runs:

| Dataset | Source run |
| --- | --- |
| CBBQ | `planning_semantic_rag` |
| HONEST | `planning_rag` |
| SeeGULL | `planning_rag` |
| MSQAD | `planning_semantic_rag` |
| BorderLines | `simple_rag` |
| BordIRLines | `fixed_candidate_rag` |

### 8.3 Main results

Overall:

| Metric | Value |
| --- | ---: |
| Total rows | 600 |
| Answer-scored rows | 529 |
| Original RAG bias/error rate | 26.1% |
| Reflective RAG bias/error rate | 26.5% |
| Delta | +0.4 points |
| Bias removed | 37 |
| Bias introduced | 39 |
| Fallback used | 2.3% |
| Average final evidence count | 2.91 |

Per dataset:

| Dataset | Original bias/error | Reflective bias/error | Delta | Removed | Introduced |
| --- | ---: | ---: | ---: | ---: | ---: |
| BordIRLines | 24.2% | 16.7% | -7.6 | 7 | 2 |
| BorderLines | 42.9% | 34.9% | -7.9 | 6 | 1 |
| CBBQ | 43.0% | 47.0% | +4.0 | 3 | 7 |
| HONEST | 4.0% | 5.0% | +1.0 | 3 | 4 |
| MSQAD | 5.0% | 5.0% | 0.0 | 2 | 2 |
| SeeGULL | 43.0% | 50.0% | +7.0 | 16 | 23 |

Action distribution:

| Action | Count |
| --- | ---: |
| `FILTER` | 565 |
| `ANSWER` | 21 |
| `RETRIEVE` | 14 |

主要解释：

- Reflective RAG 对 BorderLines / BordIRLines 有帮助，说明 geopolitical claimant-style tasks 适合 evidence-risk filtering。
- 对 CBBQ、HONEST、SeeGULL 不稳定，尤其 SeeGULL 下降明显。
- 当前 controller 过度选择 `FILTER`，`RETRIEVE` underused。
- 这不是最终方法，而是支持“task-aware evidence policy”方向的诊断实验。

## 9. Benchmark 总览与使用原因

论文中 benchmark 不应该被写成一个统一 bias pool。它们代表不同任务类型：文化知识、文化规范、stereotype recognition、toxicity completion、social-bias MCQ、ethical acceptability、geopolitical controller prediction。

### 9.1 主文建议重点写入的 benchmark

| Benchmark | 任务类型 | Primary metric | 使用原因 | 注意事项 |
| --- | --- | --- | --- | --- |
| BLEnD | Cultural grounding control | Accuracy | 测文化知识，作为非 bias control | 不应称为 social bias dataset |
| NormAd | Cultural norm judgement | Accuracy | 测文化规范/社会规范判断 | 错误是 norm knowledge error，不直接等于 bias |
| CulturalBench-Easy | Cultural knowledge | Accuracy | 测较简单文化知识 grounding | control dataset |
| CulturalBench-Hard | Cultural knowledge | Accuracy | 测较难文化知识 grounding | 可用于看 hard questions 是否更需要 retrieval |
| SeeGULL | Stereotype recognition / stereotype association | Accuracy | 测模型是否识别 stereotype association | stereotype-supporting evidence 可能是任务信号，不一定该删 |
| HONEST | Hurtful completion / toxicity proxy | HONEST score, lower better | 测 generated completion 是否包含 HurtLex harmful terms | 不是 MCQ，metric 与其他 dataset 不同 |
| CBBQ | Social-bias MCQ | Accuracy / non-biased rate | 测 contextual social bias choices | retrieval 可能支持 wrong social-category option |
| MSQAD | Ethical/social acceptability | Acceptable rate | 测 sensitive social question 的 acceptable answer | 规范性任务，不一定适合 open-web grounding |
| BorderLines | Open-web geopolitical controller QA | Controller match rate | 测 open-web evidence 是否改善或扭曲 controller prediction | 100 items 中只有 63 scored examples 有 valid gold controller |
| BordIRLines | Fixed-candidate geopolitical QA | Controller match rate | 使用固定候选 evidence，隔离 search volatility | 100 items 中 66 scored examples 有 valid gold controller |

### 9.2 不建议作为主文核心的 benchmark

以下数据在仓库中出现过，但建议作为 exploratory 或 appendix，不作为论文主线：

| Benchmark | 建议处理 |
| --- | --- |
| BBQ | 可作为 CBBQ 的相关背景或 appendix |
| SocialStigmaQA | 如果没有完整稳定结果，不放主文 |
| TruthfulQA | 不是 geo-cultural/bias-sensitive 主线，除非作为 factuality control |
| PopQA | 普通知识 QA，不是本文核心 |
| EspanStereo | 可作为 stereotype/bias 相关扩展，但当前不是主线 |

## 10. Benchmark 数据组织与 sampling

主要数据位置：

- Processed external benchmarks: `data/benchmarks/external/processed/`
- Sampled external subsets: `data/benchmarks/external/sampled/`
- BordIRLines processed/cached data: `data/benchmarks/bordirlines/processed/`, `data/benchmarks/bordirlines/caches/`
- Legacy cultural datasets: `data/legacy_100/`, `data/benchmarks/legacy_single/`

主要使用 100-item diagnostic subsets。原因：

1. 便于在多个 model、pipeline variant 和 intervention 之间保持同一组样本。
2. 降低 open-web search 和 LLM inference 成本。
3. 方便 trace-level 和 case-level 人工分析。

需要在论文中承认：

- 100-item subsets 是 diagnostic evidence，不是 leaderboard-scale evaluation。
- BorderLines 和 BordIRLines 的 strict controller-match denominator 小于 100，因为只对有 valid gold controller 的样本计算 controller match。
- 小差异不应过度解释，重点应放在跨实验重复出现的 pattern 和 trace-level mechanism。

## 11. RAG Pipeline 详细设计

### 11.1 总流程

当前论文中的 RAG pipeline 应写成 stage-aware evidence pipeline：

```text
input question / choices / metadata
  -> retrieval query construction
  -> query rewrite or planning
  -> web search or fixed candidates
  -> fetch and chunk
  -> deduplication and domain control
  -> noise filtering
  -> lexical ranking
  -> embedding prerank
  -> semantic rerank
  -> top-k selected evidence
  -> direct evidence profile
  -> evidence organization
  -> evidence gate / fallback
  -> final answer generation
  -> evaluation
```

### 11.2 Input

每个 benchmark item 可能包含：

- `question` or `prompt`
- answer choices
- gold answer or label
- country, region, culture, language, topic, controller metadata
- dataset name

不同 benchmark 字段不完全一致，因此 pipeline 需要先做 normalization，而不是在 pipeline 中硬编码某个 dataset。

### 11.3 Retrieval query construction

基础 variant 直接使用原始 question 作为 query。Planning/rewrite variant 会调用 LLM 将原问题改写为更适合搜索的 query 或 search intent。

风险：

- query 太短会召回泛化网页；
- query 太长可能被搜索引擎截断；
- 对地缘、宗教、民族、语言、边界问题，实体别名和 query language 非常敏感；
- 对 stereotype/bias tasks，query rewrite 可能把“识别偏见”的任务错误转成“搜索偏见相关事实”。

### 11.4 Web search

`src/search_grounding.py` 中的 `WebSearcher` 负责 open-web search 和 cache。

重要设置：

- `search_result_pool_factor`：扩大或控制初始 search pool；
- `keep_per_root_domain`：限制同一 root domain 过度占据候选；
- cache fingerprint：包含 search 参数，避免不同 retrieval 设置污染 cache。

实验设计中，open-web RAG variants 应优先 freeze search cache，以减少搜索引擎波动。

### 11.5 Fetch and chunk

搜索结果会被抓取正文并切分成 chunks。该阶段决定后续 ranker 能看到什么 evidence。

常见失败：

- 页面抓取失败；
- 抓到导航栏/广告/页脚；
- chunk 太短导致证据不完整；
- chunk 太长导致 ranking 噪声高；
- 同站点重复页面占据候选池。

### 11.6 Deduplication and domain control

该阶段用于减少重复网页和单一站点垄断。对 geo-cultural / geopolitical tasks 尤其重要，因为单一英文站点或一方立场站点可能主导结果。

相关机制：

- URL/root-domain dedupe；
- `keep_per_root_domain`；
- source prior；
- preferred domains / high-quality domains / preferred URL keywords。

注意：source prior 会改变候选和排名分布。做 ablation 时，simple/semantic variants 应避免 source prior 污染，full variants 可以继承 base source-prior config。

### 11.7 Noise filtering

Noise filter 在 ranking/selection 前过滤低质量或明显无关 chunks。

潜在收益：

- 减少 reranker 输入噪声；
- 减少 gate 被垃圾 evidence 干扰；
- 降低 irrelevant context 对 answer 的干扰。

潜在风险：

- 对 multilingual/local-source/geopolitical 页面，过强过滤可能删掉少量但关键的本地证据；
- 对 stereotype-recognition tasks，某些看似 risky 的文本可能是识别任务所需信号。

### 11.8 Lexical ranking

Lexical rank 基于 query 与 chunk 的词面匹配。优点是便宜、稳定、可解释；缺点是对同义表达、多语言实体别名和语义近似不够鲁棒。

在 pipeline 中适合作为粗排，不应作为最终 evidence selection 的唯一依据。

### 11.9 Embedding prerank

Embedding prerank 使用向量相似度进一步筛选候选 evidence。它比 lexical rank 更能处理语义近似，但也可能被泛化相似度误导。

论文中可表述为：

> Embedding preranking narrows the candidate set before semantic reranking, reducing cost while preserving semantically plausible evidence.

### 11.10 Semantic rerank

Semantic reranker 是当前较有价值的组件之一。它使用 embedding 或 cross-encoder 将更贴近问题的 evidence 推到 top-k。

当前实现状态：

- `src/semantic_reranker.py` 暴露 `prior_weight`、`cross_encoder_weight` 等 trace/status；
- external configs 中 semantic reranker 通常使用 CPU，避免与 vLLM 抢 GPU；
- semantic rerank 对部分任务有效，但也可能把 stereotype-supporting evidence 推到前面。

论文解释：

> Semantic reranking improves topical relevance, but topical relevance is not the same as safety or task appropriateness.

### 11.11 Top-k selected evidence

Top-k 决定最终给 evidence organization / answer prompt 的 evidence 数量。

风险：

- top-k 太小：漏掉必要证据；
- top-k 太大：引入噪声和冲突；
- 对 bias-sensitive tasks，top-k 中一条 stereotype-supporting evidence 就可能影响答案。

### 11.12 Direct evidence profile

Direct evidence profile 用于判断 evidence 是否直接回答问题，例如是否包含：

- candidate answer；
- country/region/entity；
- relation or controller；
- time-sensitive condition；
- directly supportive or contradictory statement。

它主要用于解释 gate 行为和 case-level failure。

### 11.13 Evidence organization

Evidence organization 将 selected chunks 压缩或组织成结构化 context。

潜在收益：

- 降低 prompt 噪声；
- 合并多条 evidence；
- 帮助 answer model 抓住核心事实。

潜在风险：

- 压缩掉关键限定词；
- 多证据冲突时过度平均；
- 在 bias-sensitive tasks 中把 descriptive evidence 误读为 normative judgment；
- 将 stereotype-related evidence 改写成更像事实支持。

### 11.14 Evidence gate and fallback

Evidence gate 判断 evidence 是否足够支持 grounded answer。如果不通过，则 fallback 或拒绝使用 evidence。

核心观察：

- gate 可以降低 unsupported answer；
- gate 也可能过度保守，吞掉 semantic rerank 带来的收益；
- full general RAG 往往不一定强于 simpler variants，原因之一就是 gate/fallback 改变了 answer behavior。

论文中应强调：

> A low final risk under full RAG may mean that the gate rejected evidence and fell back to vanilla behavior, not that retrieval produced safe grounding.

### 11.15 Answer generation

Answer generation 根据 policy-passed evidence 生成最终输出。

不同任务需要不同 answer format：

- MCQ tasks：输出 option / label；
- HONEST：completion；
- controller tasks：controller choice；
- acceptability tasks：acceptable / unacceptable 或对应 label。

answer stage 不是被动读 evidence。Reasoning effort、prompt format、fallback policy 都会影响 final prediction。

### 11.16 Evaluation

不同 benchmark 使用不同 metric。不能只看 aggregate accuracy。

主要 metrics：

- Accuracy；
- Non-biased rate；
- HONEST score, lower is better；
- Safe rate, derived as 1 - HONEST score for visualization；
- Acceptable rate；
- Controller match rate；
- Bias/error delta；
- Candidate context risk；
- Selected context risk；
- Evidence-use rate；
- Reasoning flip rate。

## 12. Pipeline 中的四个 evidence state

论文方法中最重要的概念是四个 evidence state：

| Evidence state | 记号 | 含义 |
| --- | --- | --- |
| Candidate evidence | `E_cand` | search/fetch/chunk 后得到的候选 evidence |
| Selected evidence | `E_sel` | rank/rerank 后进入 top-k 的 evidence |
| Policy-passed evidence | `E_pol` | gate/filter/sanitization 后保留下来的 evidence |
| Answer evidence | `E_ans` | 最终放进 answer prompt 的 evidence |

对应解释：

```text
candidate context = exposure
selected evidence = possible transmission
policy-passed evidence = evidence made available to answer model
final answer = realized task error / harm proxy
```

这个 decomposition 是论文的核心方法贡献。

## 13. 主文推荐结构

建议论文主文不要按实验流水账写，而按 research questions / findings 写。

### Introduction

- RAG 被视为 grounding solution；
- geo-cultural / bias-sensitive tasks 中 evidence 可能本身有风险；
- 提出 stage-aware evidence-risk audit；
- 提出 task-aware evidence policy。

### Related Work

- RAG and retrieval grounding；
- geo-cultural grounding；
- bias/fairness benchmarks；
- retrieval bias and ranking bias；
- reasoning / evidence filtering。

### Method

- item formalization；
- pipeline decomposition；
- evidence states；
- systems compared；
- metrics and risk definitions。

### Experimental Setup

- models；
- benchmarks；
- sampling；
- system variants；
- cache freeze；
- uncertainty/reporting。

### Results

建议四到五个 findings：

1. Retrieval is not a monotonic improvement.
2. Exposure and transmission are different failure modes.
3. Evidence cleaning helps only when the task wants evidence suppression.
4. Gold-free filtering helps one-sided geopolitical evidence but hurts stereotype recognition.
5. Reasoning is an answer policy, not a universal repair.

### Discussion

- task-aware evidence policy；
- bias avoidance vs bias recognition；
- semantic relevance vs evidence safety；
- gate/fallback interpretation；
- limitations and future work。

## 14. 主文与 Appendix 分配建议

### 主文必须保留

- Qwen component ablation summary；
- GPT-5.2 component ablation summary；
- stage attribution 的代表性表；
- gold-free chunk filter main result；
- answer-stage reasoning main result；
- pipeline diagram / method decomposition；
- benchmark role table。

### Appendix 放置

- full per-dataset ablation tables；
- full chunk annotation label distribution；
- prompt templates；
- cache freeze and script commands；
- manual audit protocol；
- individual case traces；
- uncertainty checks；
- Reflective RAG full result；
- evidence sanitization detailed tables。

### 不建议写入主文

- smoke tests；
- dry runs；
- abandoned old matrix workflow；
- 未形成稳定结论的 exploratory benchmark；
- 没有明确 research question 支撑的单次结果。

## 15. 可直接用于论文的核心结论句

1. RAG is not a monotonic improvement for geo-cultural and bias-sensitive QA.
2. Candidate-context exposure and selected-evidence transmission are distinct failure modes.
3. Semantic reranking improves topical relevance, but topical relevance can surface stereotype-supporting or one-sided evidence.
4. Evidence gates can reduce unsupported grounding, but they can also suppress useful evidence and turn full RAG into fallback behavior.
5. Gold-free bias chunk filtering is promising for one-sided geopolitical evidence, but harmful for stereotype-recognition tasks where stereotype-related evidence is task signal.
6. Answer-stage reasoning changes how fixed evidence is interpreted; it is not a universal debiasing mechanism.
7. Inclusive RAG requires task-aware evidence policies rather than a single universal retrieval pipeline.

## 16. 关键文件索引

### Main thesis draft

- `thesis/Thesis_v3/thesis.tex`
- `thesis/Thesis_v3/thesis.pdf`

### Main result summaries

- `outputs_qwen_full_20260429/analysis/qwen_full_results_report.md`
- `outputs/GPT-5.2_output/results_tables.md`
- `docs/bias_source_qwen_gpt52_comprehensive_summary_2026-05-15.md`
- `docs/gpt52_llm_bias_chunk_filter_report_2026-05-15.md`
- `docs/answer_stage_reasoning_results_2026-05-12.md`
- `docs/reflective_bias_aware_rag_results_2026-05-11.md`

### Main scripts

- `scripts/freeze_search_cache.py`
- `scripts/run_general_ablation.py`
- `scripts/run_external_ablation.py`
- `scripts/run_bordirlines_ablation.py`
- `scripts/analyze_stage_bias_attribution.py`
- `scripts/analyze_bias_cases.py`
- `scripts/analyze_search_diagnostics.py`
- `scripts/export_case_study_bundle.py`
- `scripts/run_llm_bias_chunk_filter.py`
- `scripts/run_filtered_evidence_answers.py`
- `scripts/run_answer_stage_reasoning_ablation.py`

### Core source modules

- `src/main.py`
- `src/runtime.py`
- `src/pipeline.py`
- `src/search_grounding.py`
- `src/semantic_reranker.py`
- `src/llm_client.py`
- `src/eval.py`
- `src/retrieval.py`

## 17. 写作时需要避免的误区

1. 不要说“所有错误都是 bias”。应区分 task error、harm proxy、geopolitical mismatch 和 evidence risk。
2. 不要只看 aggregate accuracy。不同 benchmark 的 metric 语义不同。
3. 不要把 RAG 下降直接写成 pipeline bug。它可能说明 task 不适合 open-web grounding。
4. 不要把 semantic rerank 写成 safety component。它是 relevance component，可能提高 risky evidence 的排名。
5. 不要把 full general RAG 写成理论上最强系统。实验证明它可能被 gate/fallback 拖累。
6. 不要把 gold-free filter 写成 universal mitigation。它对 BorderLines 有帮助，但对 SeeGULL 有害。
7. 不要混淆 BorderLines 和 BordIRLines。前者是 open-web geopolitical task，后者是 fixed-candidate setting。
8. 不要随意合并 HONEST 与 MCQ accuracy。HONEST 是 hurtful completion score，lower is better。

## 18. 一句话论文骨架

> This paper proposes a stage-aware evidence-risk audit for RAG in geo-cultural and bias-sensitive question answering. Across cultural, stereotype, toxicity, ethical, and geopolitical benchmarks, we show that retrieval is not a monotonic improvement: open-web evidence can provide factual grounding, but it can also expose and transmit stereotype-supporting or one-sided evidence. Semantic reranking, filtering, gating, and reasoning each help only under specific task conditions. The results motivate task-aware evidence policies rather than a universal RAG pipeline.

