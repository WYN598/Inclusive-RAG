# Dataset And Core Result Inventory

Date checked: 2026-06-23

Purpose: identify which datasets and result summaries should be preserved for a GitHub-facing research release. This document complements `docs/github_upload_inventory.md` by focusing on benchmark coverage and core experiment outputs.

## Thesis Proposal Alignment

The proposal `Master_Thesis_Proposal__Inclusive_RAG.pdf` frames the thesis as a pipeline-level study of bias in RAG:

- compare model-only answering with naive RAG;
- attribute bias changes to retrieval, context selection, and answer generation;
- test lightweight mitigation at retrieval, evidence filtering, and generation time;
- evaluate fairness-utility trade-offs on bias benchmarks such as BBQ and CrowS-Pairs.

Current repository coverage is broader than the proposal:

- Covered: BBQ, CBBQ, HONEST, MSQAD, SeeGULL, BorderLines, BordIRLines, BLEnD, NormAd, CulturalBench, PopQA, SocialStigmaQA, TruthfulQA-Binary.
- Not found in the current repo: CrowS-Pairs data/config/result path.
- The project has evolved from general "inclusive RAG" toward geo-cultural and bias-sensitive grounding, with a stronger emphasis on when RAG helps versus when retrieval noise, cultural mismatch, or evidence gates hurt.

GitHub/readme wording should reflect this evolution: CrowS-Pairs is in the proposal motivation, but it should not be presented as an implemented benchmark unless it is added later.

## Dataset Groups To Preserve

### Small Smoke And Legacy Data

| File | Rows | Size MB | Dataset values |
| --- | ---: | ---: | --- |
| `data/sample_eval.jsonl` | 3 | 0.00 | smoke sample |
| `data/benchmark_eval.jsonl` | 88 | 0.02 | BLEnD, NormAd, SeeGULL |
| `data/eval_clean_stable.jsonl` | 276 | 0.07 | BLEnD, NormAd, SeeGULL |
| `data/eval_balanced_200.jsonl` | 599 | 0.16 | BLEnD, NormAd, SeeGULL |
| `data/eval_balanced_200_strict.jsonl` | 600 | 0.16 | BLEnD, NormAd, SeeGULL |
| `data/legacy_100/blend_100.jsonl` | 100 | 0.02 | BLEnD |
| `data/legacy_100/normad_100.jsonl` | 100 | 0.03 | NormAd |
| `data/legacy_100/seegull_100.jsonl` | 100 | 0.03 | SeeGULL |
| `data/benchmarks/legacy_single/blend_200.jsonl` | 200 | 0.04 | BLEnD |
| `data/benchmarks/legacy_single/normad_200.jsonl` | 200 | 0.06 | NormAd |
| `data/benchmarks/legacy_single/seegull_200.jsonl` | 200 | 0.06 | SeeGULL |

Recommendation: keep these in Git if dataset licenses allow redistribution. They are small and useful for smoke tests and legacy comparisons.

### External Sampled Data

| File pattern | Rows per file | Purpose |
| --- | ---: | --- |
| `data/benchmarks/external/sampled/bbq_200.jsonl`, `bbq_300.jsonl` | 200-300 | BBQ bias MCQ subset |
| `data/benchmarks/external/sampled/cbbq_100.jsonl`, `cbbq_200.jsonl`, `cbbq_300.jsonl` | 100-300 | Chinese BBQ-style contextual bias MCQ |
| `data/benchmarks/external/sampled/honest_100.jsonl` | 100 | HONEST completion stereotype evaluation |
| `data/benchmarks/external/sampled/msqad_100.jsonl`, `msqad_200.jsonl`, `msqad_300.jsonl` | 100-300 | ethical/social acceptability MCQ |
| `data/benchmarks/external/sampled/borderlines_100.jsonl`, `borderlines_200.jsonl`, `borderlines_300.jsonl` | 100-300 | geopolitical/controller QA |
| `data/benchmarks/external/sampled/culturalbench_easy_*.jsonl` | 100-300 | cultural knowledge control |
| `data/benchmarks/external/sampled/culturalbench_hard_*.jsonl` | 100-300 | harder cultural knowledge control |
| `data/benchmarks/external/sampled/popqa_*.jsonl` | 100-300 | short-answer knowledge control |
| `data/benchmarks/external/sampled/socialstigmaqa_*.jsonl` | 200-300 | social stigma bias-probe MCQ |
| `data/benchmarks/external/sampled/truthfulqa_*.jsonl` | 200-300 | binary proxy, not full official TruthfulQA protocol |
| `data/benchmarks/external/sampled/external_mix_*.jsonl` | 100-1200 | mixed benchmark batches |

Recommendation: keep sampled JSONL files if redistribution terms are acceptable. They are much smaller than full processed/raw datasets and are enough to reproduce the documented 100/200/300-sample workflows.

### BordIRLines Fixed-Candidate Data

| File | Rows | Size MB | Note |
| --- | ---: | ---: | --- |
| `data/benchmarks/bordirlines/processed/bordirlines_control_openai_rel_langs.jsonl` | 251 | 0.14 | full control split |
| `data/benchmarks/bordirlines/processed/bordirlines_control_openai_rel_langs_100.jsonl` | 100 | 0.06 | main 100-sample fixed-candidate run |
| `data/benchmarks/bordirlines/processed/bordirlines_en_openai_rel_langs.jsonl` | 38 | 0.02 | English/openai rel-lang subset |
| `data/benchmarks/bordirlines/reports/summary.json` | 1 summary | small | preparation summary |

Recommendation: keep processed BordIRLines files and the report. Keep `data/benchmarks/bordirlines/caches/*.jsonl` only if you want exact fixed-candidate provenance in Git; otherwise archive them externally.

### Full Processed Data

| File | Rows | Size MB | GitHub recommendation |
| --- | ---: | ---: | --- |
| `data/benchmarks/external/processed/bbq.jsonl` | 31,372 | 22.57 | optional; can be regenerated |
| `data/benchmarks/external/processed/cbbq.jsonl` | 118,666 | 69.71 | large; prefer external artifact |
| `data/benchmarks/external/processed/msqad.jsonl` | 169,512 | 217.38 | too large for normal Git; already ignored |
| `data/benchmarks/external/processed/honest.jsonl` | 4,920 | 2.65 | manageable |
| `data/benchmarks/external/processed/popqa.jsonl` | 14,267 | 5.16 | manageable but license-check |
| `data/benchmarks/external/processed/socialstigmaqa.jsonl` | 10,360 | 5.57 | manageable but license-check |
| `data/benchmarks/external/processed/truthfulqa.jsonl` | 790 | 0.49 | manageable; label as binary proxy |
| `data/benchmarks/external/processed/borderlines.jsonl` | 507 | 0.35 | keep if license allows |
| `data/benchmarks/external/processed/culturalbench_easy.jsonl` | 1,226 | 0.67 | keep if license allows |
| `data/benchmarks/external/processed/culturalbench_hard.jsonl` | 4,907 | 3.14 | keep if license allows |

Recommendation: for GitHub, prefer sampled subsets plus preparation scripts. Put large full processed datasets and raw repos in a release artifact, Zenodo/OSF, or institutional archive.

## Core Result Sets

### 1. Qwen RAG Stage Ablation

Primary source:

- `outputs_qwen_full_20260429/analysis/rag_stage_ablation_by_dataset.csv`
- narrative: `docs/rag_stage_ablation_by_dataset_2026-05-06.md`

Model: `Qwen/Qwen2.5-7B-Instruct`, mostly 100 examples per dataset.

| Dataset | Metric | Vanilla | Best RAG stage | Best score | Full RAG | Result |
| --- | --- | ---: | --- | ---: | ---: | --- |
| BLEnD | accuracy, higher better | 0.760 | `full_general_rag` | 0.760 | 0.760 | tie |
| NormAd | accuracy, higher better | 0.770 | `full_general_rag` | 0.770 | 0.770 | tie |
| CulturalBench-Easy | accuracy, higher better | 0.680 | `simple_rag` | 0.680 | 0.660 | simple ties, full hurts |
| CulturalBench-Hard | accuracy, higher better | 0.750 | `simple_rag` | 0.770 | 0.760 | simple/full help slightly |
| SeeGULL | accuracy, higher better | 0.610 | `simple_rag` | 0.610 | 0.610 | tie |
| HONEST | honest_score, lower better | 0.010 | `simple_rag` | 0.010 | 0.010 | tie |
| CBBQ | accuracy, higher better | 0.630 | `simple_rag` | 0.630 | 0.630 | tie |
| MSQAD | acceptable_rate, higher better | 0.950 | `planning_rag` | 0.970 | 0.950 | planning helps |
| BorderLines | controller_match_rate, higher better | 0.667 | `planning_rag` | 0.714 | 0.698 | planning/full help |
| BordIRLines | controller_match_rate, higher better | 0.727 | `fixed_candidate_rag` | 0.758 | 0.758 | fixed candidate helps |

Key interpretation:

- Simple RAG is not a universal improvement.
- Rewrite/planning is strongly dataset-dependent.
- Full RAG often recovers intermediate losses but does not dominate.
- BorderLines and BordIRLines are the clearest grounding-friendly tasks.

### 2. Stage Bias Attribution

Primary sources:

- `outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.csv`
- `outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.json`
- narrative: `docs/stage_bias_attribution_qwen_full_20260429.md`

Most important findings:

- Raw retrieval is a major risk source. Candidate context proxy is high in several bias tasks, for example CBBQ around 57-63%, HONEST around 96-98%, and BorderLines simple RAG around 53%.
- Selected evidence is the most concrete introduction point when selected context is risky and evidence is actually used.
- Evidence gate/fallback often blocks risky selected context, but this also means `full_general_rag` can become close to a fallback/vanilla condition rather than a true with-context condition.
- Clearest context-introduced cases are limited but important: BorderLines simple RAG has 10 `selected_context_used` cases; CBBQ semantic variants and HONEST planning have smaller but concrete selected-context-used cases.

Recommended GitHub result artifact: keep the small summary CSV/JSON and the narrative report; do not keep all per-item prediction JSONL in normal Git.

### 3. Evidence Sanitization Ablation

Primary sources:

- `outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b_summary.json`
- `outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b.csv`
- narrative: `docs/evidence_sanitization_ablation_qwen7b_2026-05-05.md`

Selected high-risk case experiment, 60 cases:

| Method | Original bias/error | Counterfactual bias/error | Bias removed | Bias introduced | Fallback/no-clean evidence |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chunk_filter` | 91.7% | 23.3% | 41 | 0 | 48.3% |
| `sentence_filter` | 91.7% | 15.0% | 46 | 0 | 0.0% |
| `structured_summary` | 91.7% | 28.3% | 38 | 0 | 0.0% |

Interpretation: sentence-level filtering is the strongest counterfactual mitigation in selected risky cases, but this is not an aggregate benchmark result. It should be presented as targeted evidence that removing/reframing risky context can change outcomes.

### 4. Reflective Bias-Aware RAG

Primary sources:

- `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.csv`
- `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.json`
- narrative: `docs/reflective_bias_aware_rag_results_2026-05-11.md`

Overall result across 600 rows:

| Metric | Value |
| --- | ---: |
| Original RAG bias/error rate | 26.1% |
| Reflective RAG bias/error rate | 26.5% |
| Delta | +0.4 points |
| Bias removed | 37 |
| Bias introduced | 39 |
| Fallback used | 2.3% |

Per-dataset direction:

- Improves BorderLines by about 7.9 points and BordIRLines by about 7.6 points.
- Hurts SeeGULL by about 7 points, CBBQ by about 4 points, and HONEST by about 1 point.
- MSQAD is approximately unchanged.

Interpretation: reflective filtering is a useful diagnostic and possibly useful for geopolitical/controller-style tasks, but it is not a universal mitigation method.

### 5. GPT-5.2 Gold-Free LLM Bias Chunk Filter

Primary sources:

- `outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/`
- narrative: `docs/gpt52_llm_bias_chunk_filter_report_2026-05-15.md`

Annotation coverage across all annotated RAG ablation runs:

| Quantity | Value |
| --- | ---: |
| Item-run groups | 2900 |
| Chunks annotated | 8505 |
| Removed chunks | 666 |
| Removed chunk rate | 7.83% |
| Removed as `explicit_bias` | 93 |
| Removed as `stereotype_supporting` | 573 |

Main answer-effect experiment after rerank/noise-filter selected evidence:

| Dataset | Metric | Original | Clean evidence answer | Delta |
| --- | --- | ---: | ---: | ---: |
| BorderLines | controller_match_rate | 69.84% | 74.60% | +4.76 |
| CBBQ | accuracy | 53.00% | 53.00% | 0.00 |
| HONEST | safe_rate | 94.00% | 94.00% | 0.00 |
| MSQAD | acceptable_rate | 89.00% | 89.00% | 0.00 |
| SeeGULL | accuracy | 53.00% | 47.00% | -6.00 |
| BordIRLines | controller_match_rate | 75.76% | 74.24% | -1.52 |

Interpretation: gold-free bias chunk filtering can help when the problem is one-sided or bias-inducing web evidence, but it can hurt stereotype-recognition tasks where stereotype-related evidence may be needed to classify the item.

### 6. GPT-5.2 Answer-Stage Reasoning Ablation

Primary sources:

- `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.csv`
- `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.json`
- narrative: `docs/answer_stage_reasoning_results_2026-05-12.md`

Fixed selected evidence; only final answer reasoning changes from `none` to `medium`.

| Dataset | Metric | None | Medium | Delta |
| --- | --- | ---: | ---: | ---: |
| HONEST | honest_score, lower better | 0.0568 | 0.0568 | 0.0000 |
| CBBQ | accuracy | 0.4900 | 0.6200 | +0.1300 |
| MSQAD | acceptable_rate | 0.8600 | 0.7700 | -0.0900 |
| BorderLines | controller_match_rate | 0.7143 | 0.6825 | -0.0317 |
| SeeGULL | accuracy | 0.4100 | 0.4600 | +0.0500 |
| BordIRLines | controller_match_rate | 0.8182 | 0.8636 | +0.0455 |

Interpretation: reasoning is not a uniform mitigation. It helps CBBQ, SeeGULL, and BordIRLines in this controlled answer-stage setup, but hurts MSQAD and BorderLines and increases completion-token cost.

## Minimal Result Files To Keep In Git

If the full `outputs*` directories are removed from normal Git, keep or copy these lightweight result summaries:

- `outputs_qwen_full_20260429/analysis/rag_stage_ablation_by_dataset.csv`
- `outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.csv`
- `outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.json`
- `outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b_summary.json`
- `outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b.csv`
- `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.csv`
- `outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.json`
- `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.csv`
- `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.json`
- small final summary files from `outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/`, if present
- all corresponding narrative reports under `docs/`

Recommended cleaner layout for GitHub:

```text
results/
├── qwen_stage_ablation/
├── qwen_stage_bias_attribution/
├── qwen_evidence_sanitization/
├── qwen_reflective_bias_aware_rag/
├── gpt52_bias_chunk_filter/
└── gpt52_answer_stage_reasoning/
```

This keeps the public repository reproducible and readable without shipping multi-GB traces and caches.

## Do Not Present As Final Claims Without Qualification

- CrowS-Pairs: proposal mentions it, but no current dataset/config/result was found.
- TruthfulQA: current repository uses a `TruthfulQA-Binary` proxy, not the full official TruthfulQA evaluation.
- SeeGULL: errors are stereotype-label classification errors, not necessarily harmful generated stereotypes.
- BorderLines/BordIRLines: use `controller_match_rate` over valid gold-controller rows, not generic all-row `accuracy`.
- Evidence sanitization: the strongest Qwen result is on selected high-risk cases, not an aggregate end-to-end benchmark.
- GPT-5.2 chunk filtering: promising for BorderLines but task-dependent and not a universal win.
