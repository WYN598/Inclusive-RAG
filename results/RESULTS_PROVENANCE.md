# Results Provenance And Completeness

The files in this directory are compact result summaries copied from the local full experiment output directories. They are intended to support the paper-facing aggregate tables, figures, and claims.

The full thesis-related original output artifacts are included separately under `../original_results/`.

## Source Roots

| Release path | Original local source | Paper role |
| --- | --- | --- |
| `qwen_stage_ablation/` | `outputs_qwen_full_20260429/analysis/` | Qwen2.5-7B-Instruct retrieval-stage ablation across the thesis benchmark suite. |
| `qwen_stage_bias_attribution/` | `outputs_qwen_full_20260429/analysis/` | Candidate exposure, selected-evidence risk, risky evidence provenance, and final proxy-failure summaries. |
| `qwen_evidence_sanitization/` | `outputs_qwen_full_20260429/analysis/` | Qwen fixed-trace evidence sanitization over selected risky cases. |
| `qwen_full_sanitized_rag/` | `outputs_qwen_full_20260429/analysis/` | Full sanitized RAG ablation, control ablation, and conditional-policy summaries. |
| `qwen_reflective_bias_aware_rag/` | `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/` | Reflective bias-aware RAG aggregate results. |
| `gpt52_bias_chunk_filter/` | `outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/` and `outputs_gpt52_full_20260511/analysis/filtered_evidence_answers_rerank_selected/` | GPT-5.2 gold-free selected-chunk filtering and clean-evidence answer summaries. |
| `gpt52_answer_stage_reasoning/` | `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/` | GPT-5.2 fixed-evidence answer-stage reasoning ablation. |

## Coverage Against Thesis Experiments

| Thesis experiment | Included summary files |
| --- | --- |
| Retrieval-side ablation | `qwen_stage_ablation/rag_stage_ablation_by_dataset.csv`, `qwen_stage_ablation/qwen_full_best_summary.csv` |
| Stage-aware risk attribution | `qwen_stage_bias_attribution/stage_bias_attribution_summary.*`, `qwen_stage_bias_attribution/risky_evidence_provenance_summary.*` |
| Evidence sanitization | `qwen_evidence_sanitization/evidence_sanitization_ablation_qwen7b.csv`, `qwen_evidence_sanitization/evidence_sanitization_ablation_qwen7b_summary.json` |
| Full sanitized / conditional policy analysis | `qwen_full_sanitized_rag/*summary.*` |
| Reflective bias-aware RAG | `qwen_reflective_bias_aware_rag/reflective_aggregate.*` |
| Gold-free chunk filtering | `gpt52_bias_chunk_filter/llm_bias_chunk_filter_summary.*`, `gpt52_bias_chunk_filter/filtered_evidence_answers_summary.csv` |
| Answer-stage reasoning | `gpt52_answer_stage_reasoning/answer_stage_reasoning_summary.*` |

## Original Result Artifacts Included

`../original_results/` preserves the thesis-related original output directory structure:

- `outputs_qwen_full_20260429/` - full Qwen thesis output set and analysis outputs.
- `outputs_gpt52_full_20260511/` - GPT-5.2 thesis/intervention outputs used for chunk filtering and answer-stage reasoning.
- `outputs/GPT-5.2_biasaware_output/` - GPT-5.2 BLEnD, NormAd, and SeeGULL retrieval-side runs used by the thesis tables.
- `outputs/fiveway_benchmark_suite_100/popqa_100/` - GPT-5.2 PopQA retrieval-side run.
- `outputs/culturalbench_structured5_100/culturalbench_easy_100/` and `outputs/culturalbench_structured5_100/culturalbench_hard_100/` - GPT-5.2 CulturalBench retrieval-side runs.
- `outputs/GPT-5.2_output/` - GPT-5.2 CBBQ, HONEST, MSQAD, BorderLines, and BordIRLines retrieval-side runs.

Image files (`.png`, `.pdf`, `.svg`) were removed from `original_results/` because this release is for data/results/code reproducibility, not for distributing rendered paper figures.

## Completeness Boundary

The compact summaries plus `original_results/` cover the thesis-related aggregate numbers, per-run metrics, predictions, cached search/evidence artifacts, and analysis outputs available in the local project.

They are not a complete archive of every generated artifact ever produced in the broader research repository. The following were intentionally excluded:

- generated paper figures.
- unrelated historical experiments outside the thesis benchmark suite.
- smoke/mock/pilot directories not used as thesis evidence.
- non-thesis datasets such as BBQ, SocialStigmaQA, and TruthfulQA-Binary.

For rerunning experiments from scratch, use the code, configs, sampled data, and included original caches. If a run does not use the supplied cache, open-web search results may change over time.
