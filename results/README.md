# Result Summaries

This directory contains compact CSV/JSON summaries for the paper-facing experiments. It intentionally excludes full prediction files, search traces, search caches, and LLM usage logs.

## Contents

| Directory | Source root | Purpose |
| --- | --- | --- |
| `qwen_stage_ablation/` | `outputs_qwen_full_20260429/analysis/` | Main Qwen stage ablation table across datasets. |
| `qwen_stage_bias_attribution/` | `outputs_qwen_full_20260429/analysis/` | Stage attribution and risky evidence provenance summaries. |
| `qwen_evidence_sanitization/` | `outputs_qwen_full_20260429/analysis/` | Qwen evidence sanitization ablation over selected risky cases. |
| `qwen_full_sanitized_rag/` | `outputs_qwen_full_20260429/analysis/` | Full sanitized RAG, controls, and conditional policy summaries. |
| `qwen_reflective_bias_aware_rag/` | `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/` | Reflective bias-aware RAG aggregate result. |
| `gpt52_bias_chunk_filter/` | `outputs_gpt52_full_20260511/analysis/` | GPT-5.2 gold-free bias chunk filtering and clean-evidence answer summaries. |
| `gpt52_answer_stage_reasoning/` | `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/` | GPT-5.2 final-answer reasoning ablation summaries. |

## Reproducibility Notes

- The full per-item predictions and traces remain under local `outputs*` directories and are not included here because they are large.
- `results/` files are sufficient for README tables and paper-facing aggregate claims.
- For qualitative case studies, use the local `outputs*` directories or export smaller case bundles with `scripts/export_case_study_bundle.py`.
