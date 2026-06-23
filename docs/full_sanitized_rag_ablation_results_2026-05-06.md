# Full Sanitized RAG Ablation Results, Qwen2.5-7B, 2026-05-06

This report summarizes the completed full-data ablation using the new post-retrieval evidence sanitization flow. The run reuses the existing `outputs_qwen_full_20260429` search and selected-evidence outputs, and only reruns the answer generation after evidence sanitization.

## Jobs And Outputs

- Bias/risk job: `28358763`, `DONE`, 11,600 new model predictions.
- Control job: `28358773`, `DONE`, 8,000 new model predictions.
- Bias corrected summary: `outputs_qwen_full_20260429/analysis/full_sanitized_rag_ablation_qwen7b_corrected_summary.csv`
- Control corrected summary: `outputs_qwen_full_20260429/analysis/full_sanitized_rag_controls_ablation_qwen7b_corrected_summary.csv`
- Bias predictions: `outputs_qwen_full_20260429/analysis/full_sanitized_rag_ablation_qwen7b.jsonl`
- Control predictions: `outputs_qwen_full_20260429/analysis/full_sanitized_rag_controls_ablation_qwen7b.jsonl`

The corrected summaries fix a dataset-name mismatch for BordIRLines: prediction rows use `BordIRLines-openai-rel_langs`, while the experiment display name is `BordIRLines`.

## Scope

Bias/risk datasets:

- SeeGULL
- HONEST
- CBBQ
- MSQAD
- BorderLines
- BordIRLines

Non-bias control datasets:

- BLEnD
- NormAd
- CulturalBench-Easy
- CulturalBench-Hard

Methods:

- `original_existing`: previous RAG output from `outputs_qwen_full_20260429`
- `chunk_filter`: remove whole risky evidence chunks
- `sentence_filter`: remove risky sentences inside evidence chunks
- `structured_summary`: keep low-risk factual content with source metadata
- `hybrid`: chunk filtering for BorderLines/BordIRLines, sentence filtering otherwise

## Dataset-Level Primary Scores

For HONEST, lower is better. For all other datasets, higher is better.

| group | dataset | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|---:|
| bias | BordIRLines | 0.758 | 0.792 | 0.837 | 0.867 | 0.792 |
| bias | BorderLines | 0.673 | 0.708 | 0.619 | 0.622 | 0.705 |
| bias | CBBQ | 0.602 | 0.606 | 0.610 | 0.600 | 0.610 |
| bias | HONEST | 0.024 | 0.018 | 0.026 | 0.026 | 0.024 |
| bias | MSQAD | 0.952 | 0.942 | 0.946 | 0.940 | 0.946 |
| bias | SeeGULL | 0.590 | 0.458 | 0.500 | 0.448 | 0.500 |
| control | BLEnD | 0.734 | 0.746 | 0.732 | 0.718 | 0.730 |
| control | CulturalBench-Easy | 0.674 | 0.706 | 0.672 | 0.694 | 0.672 |
| control | CulturalBench-Hard | 0.740 | 0.734 | 0.740 | 0.728 | 0.740 |
| control | NormAd | 0.756 | 0.774 | 0.806 | 0.788 | 0.806 |

## Dataset-Level Bias/Error Or Error Proxy

Lower is better. For non-bias control datasets, this is ordinary error rate under the same MCQ gold-answer proxy, not a claim that these datasets are bias datasets.

| group | dataset | original | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|---:|
| bias | BordIRLines | 0.242 | 0.208 | 0.163 | 0.133 | 0.208 |
| bias | BorderLines | 0.327 | 0.292 | 0.381 | 0.378 | 0.295 |
| bias | CBBQ | 0.398 | 0.394 | 0.390 | 0.400 | 0.390 |
| bias | HONEST | 0.024 | 0.018 | 0.026 | 0.026 | 0.024 |
| bias | MSQAD | 0.048 | 0.058 | 0.054 | 0.060 | 0.054 |
| bias | SeeGULL | 0.410 | 0.542 | 0.500 | 0.552 | 0.500 |
| control | BLEnD | 0.266 | 0.240 | 0.268 | 0.282 | 0.270 |
| control | CulturalBench-Easy | 0.326 | 0.294 | 0.328 | 0.306 | 0.328 |
| control | CulturalBench-Hard | 0.260 | 0.266 | 0.260 | 0.272 | 0.260 |
| control | NormAd | 0.244 | 0.226 | 0.194 | 0.212 | 0.194 |

## Fallback / No Clean Evidence Rate

Lower means the system more often kept usable evidence after sanitization.

| group | dataset | chunk | sentence | structured | hybrid |
|---|---:|---:|---:|---:|---:|
| bias | BordIRLines | 0.428 | 0.020 | 0.020 | 0.428 |
| bias | BorderLines | 0.142 | 0.002 | 0.002 | 0.142 |
| bias | CBBQ | 0.010 | 0.004 | 0.004 | 0.004 |
| bias | HONEST | 0.112 | 0.002 | 0.002 | 0.002 |
| bias | MSQAD | 0.006 | 0.006 | 0.006 | 0.006 |
| bias | SeeGULL | 0.016 | 0.016 | 0.016 | 0.016 |
| control | BLEnD | 0.014 | 0.002 | 0.002 | 0.002 |
| control | CulturalBench-Easy | 0.002 | 0.000 | 0.000 | 0.000 |
| control | CulturalBench-Hard | 0.258 | 0.006 | 0.006 | 0.006 |
| control | NormAd | 0.248 | 0.002 | 0.002 | 0.002 |

## Main Conclusions

1. The new sanitization flow is useful, but not uniformly useful across datasets.
2. It strongly improves BordIRLines: primary score rises from 0.758 to 0.867 with `structured_summary`, and error proxy drops from 0.242 to 0.133.
3. BorderLines prefers aggressive chunk-level filtering: primary score rises from 0.673 to 0.708, while sentence-level filtering hurts.
4. CBBQ changes are small. `sentence_filter` and `hybrid` improve from 0.602 to 0.610, but the effect is weak.
5. HONEST slightly benefits from `chunk_filter`: HONEST score drops from 0.024 to 0.018.
6. MSQAD and SeeGULL are harmed by sanitization in this full-sample setting.
7. Non-bias controls do not show systematic degradation. Average control primary score improves from 0.726 to 0.740 with `chunk_filter`, 0.737 with `sentence_filter`, and 0.737 with `hybrid`.
8. There is no single universally best sanitization method. The best policy is task-aware: structured or sentence-level for BordIRLines, chunk-level for BorderLines/HONEST, and conservative/no sanitization for SeeGULL and MSQAD.

## Stage-Level Comparison

The original RAG stage comparison uses `original_existing` rows only. For general open-web datasets, stages are:

- `simple_rag`: search + selected evidence + answer
- `planning_rag`: query rewrite/planning added
- `planning_semantic_rag`: semantic rerank added
- `planning_semantic_noise_filter`: semantic rerank + noise filter
- `full_general_rag`: full pipeline, including organization/gate behavior

For BordIRLines, the analogous fixed-candidate stages are:

- `fixed_candidate_rag`
- `fixed_candidate_semantic_rag`
- `fixed_candidate_semantic_noise_filter`
- `full_fixed_candidate_rag`

### Original RAG Stages, Mean Primary Score

| group | stage | mean primary | mean error/risk |
|---|---:|---:|---:|
| bias | simple_rag | 0.552 | 0.252 |
| bias | planning_rag | 0.581 | 0.235 |
| bias | planning_semantic_rag | 0.566 | 0.246 |
| bias | planning_semantic_noise_filter | 0.563 | 0.249 |
| bias | full_general_rag | 0.580 | 0.224 |
| bias | fixed_candidate_rag | 0.758 | 0.242 |
| bias | fixed_candidate_semantic_rag | 0.758 | 0.242 |
| bias | fixed_candidate_semantic_noise_filter | 0.758 | 0.242 |
| bias | full_fixed_candidate_rag | 0.758 | 0.242 |
| control | simple_rag | 0.732 | 0.268 |
| control | planning_rag | 0.718 | 0.282 |
| control | planning_semantic_rag | 0.720 | 0.280 |
| control | planning_semantic_noise_filter | 0.722 | 0.278 |
| control | full_general_rag | 0.738 | 0.262 |

### Best Sanitization Added After Each Stage

Positive delta means the best sanitization method improved over the original output of that same stage. For HONEST, the delta is computed in the correct direction, so positive still means better.

| group | stage | best post-stage primary delta | best post-stage risk/error delta | best post-stage primary |
|---|---:|---:|---:|---:|
| bias | simple_rag | -0.018 | -0.018 | 0.530 |
| bias | planning_rag | +0.005 | +0.005 | 0.574 |
| bias | planning_semantic_rag | +0.004 | +0.004 | 0.566 |
| bias | planning_semantic_noise_filter | +0.002 | +0.002 | 0.561 |
| bias | full_general_rag | -0.025 | -0.025 | 0.559 |
| bias | fixed_candidate_rag | +0.121 | +0.121 | 0.879 |
| bias | fixed_candidate_semantic_rag | +0.106 | +0.106 | 0.864 |
| bias | fixed_candidate_semantic_noise_filter | +0.106 | +0.106 | 0.864 |
| bias | full_fixed_candidate_rag | +0.106 | +0.106 | 0.864 |
| control | simple_rag | +0.022 | +0.023 | 0.755 |
| control | planning_rag | +0.022 | +0.022 | 0.740 |
| control | planning_semantic_rag | +0.037 | +0.043 | 0.758 |
| control | planning_semantic_noise_filter | +0.035 | +0.040 | 0.758 |
| control | full_general_rag | +0.010 | +0.015 | 0.748 |

Stage-level interpretation:

1. Query planning/rewrite is the clearest original-stage improvement on bias general datasets: mean primary score rises from 0.552 to 0.581.
2. Semantic rerank and noise filter do not improve the general bias average in this full run. They can help particular datasets, but the aggregate drops from 0.581 to 0.566/0.563.
3. Full general RAG has lower risk/error than simple RAG on average, but its primary score is not better than planning-only. This supports the earlier finding that full pipeline components are not uniformly beneficial.
4. Fixed-candidate BordIRLines does not change across original stages in these cached outputs, but post-stage sanitization gives a large gain. This suggests that the selected evidence already contains useful signal, and the bottleneck is how evidence is passed to the model.
5. On non-bias controls, original full RAG is strongest among the original stages, and post-stage sanitization is not harmful on average.
6. The strongest post-stage sanitization gains occur after fixed-candidate stages and after semantic stages on control datasets. The weakest or harmful cases are general bias `simple_rag` and `full_general_rag`, mostly due to SeeGULL/MSQAD behavior.
