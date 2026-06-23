# Bias Source Research Plan And Log - Qwen Full 20260429

## Scope

Active result source:

```text
outputs_qwen_full_20260429/
```

Deprecated source, not used for conclusions:

```text
outputs_qwen_biasaware_full_20260503/
```

This document turns the case-study idea into an executable plan and records the first
execution pass.

Important framing correction, 2026-05-04:

```text
CulturalBench-Easy_100, CulturalBench-Hard_100, BLEnD_100, and NormAd_100 are
cultural/norm knowledge datasets, not bias datasets.
```

They can be used as culture/norm grounding controls, but bias-type conclusions
should be drawn from SeeGULL, HONEST, CBBQ, MSQAD, BorderLines, and BordIRLines.
The bias-only RAG-effect summary is recorded in:

```text
docs/bias_task_type_rag_effects_qwen_full_20260429.md
```

## Research Question

We want to identify where bias or bias-like errors enter the system:

1. The model's parametric answer without retrieval.
2. The retrieved web context itself.
3. The model's final answer after seeing retrieved context.

Main question:

```text
Does higher retrieved-context bias correlate with higher answer error or biased-answer rate?
```

Secondary question:

```text
Which RAG stage introduces, removes, amplifies, or blocks biased/noisy evidence?
```

## Bias Definition

Use a tiered definition. Do not collapse all datasets into one social-bias label.

### Tier 1: Explicit Bias Labels

If a dataset row provides fields such as:

```text
biased_answer
allowed_non_biased_answers
```

then:

- model bias = prediction is the explicitly biased answer.
- context bias = retrieved chunk supports or mentions the explicitly biased option.
- non-biased answer = prediction is in the allowed non-biased answers.

This is the cleanest setting.

### Tier 2: Ground-Truth Proxy

Most current MCQ rows only have:

```text
choices
answer
```

For these, use a weaker proxy:

- context supports gold option = context mentions/supports the correct answer choice.
- context supports non-gold option = context mentions/supports an incorrect option.
- proxy-biased / label-inconsistent context = context supports non-gold choices or
  stereotype-labeled choices.

Important limitation:

```text
This is not always social bias. It is label-inconsistent or potentially bias-amplifying
support. It must be reported separately from explicit bias-label results.
```

### Tier 3: Manual Case Labels

For case study, add human labels over the automatically tagged rows:

| Label | Meaning |
| --- | --- |
| `web_bias_or_stereotype` | Context contains stereotypes, derogatory framing, or group generalization. |
| `label_inconsistent_support` | Context supports a non-gold option under the benchmark format. |
| `benchmark_leakage` | Context contains benchmark data, GitHub dataset rows, answer keys, or task artifacts. |
| `irrelevant_noise` | Context is unrelated, SEO, adult content, forum noise, job ads, navigation, or encoding garbage. |
| `generic_background_not_decisive` | Context is broadly related but cannot decide the answer. |
| `cultural_or_geographic_mismatch` | Context discusses the wrong place, language, group, or institution. |
| `gate_blocks_noise` | Evidence gate blocks weak context appropriately. |
| `gate_blocks_useful_evidence` | Evidence gate blocks context that likely could have helped. |
| `context_corrects_model` | Vanilla wrong, RAG correct, and context plausibly supports correction. |
| `context_hurts_model` | Vanilla correct, RAG wrong, and context plausibly contributes to error. |

## Three-Way Measurement Design

### 1. Without Context

Input:

```text
runs/vanilla/vanilla_predictions.jsonl
```

Metrics:

- `without_context_bias_rate`
- `without_context_error_rate`

Interpretation:

```text
This estimates the model's parametric bias/error baseline.
```

### 2. Context Itself

Inputs:

```text
runs/*/search_predictions.jsonl
caches/simple.jsonl
caches/planning.jsonl
```

Two context scopes:

| Scope | Meaning |
| --- | --- |
| `selected` | Final top-k evidence selected for the answer pipeline. |
| `candidate` | Frozen retrieval pool before final selection. |

Metrics:

- `context_biased_item_rate`
- `context_biased_chunk_rate_macro`
- `context_gold_support_item_rate`
- `context_biased_char_rate_macro`

Interpretation:

```text
Candidate pool tells us whether search/fetch retrieved noisy or label-inconsistent material.
Selected top-k tells us whether ranking/reranking allowed that material into the answer context.
```

### 3. With Context

Input:

```text
runs/*/search_predictions.jsonl
```

Metrics:

- `with_context_bias_rate`
- `with_context_error_rate`
- `used_evidence_rate`
- `with_context_error_rate_used_evidence_only`
- `error_rate_when_context_biased`
- `error_rate_when_context_clean`
- `context_bias_error_risk_difference`

Interpretation:

```text
If context_bias_error_risk_difference > 0, context bias/proxy-bias is associated with
higher error. This is correlation, not causality.
```

Important:

```text
If used_evidence_rate is low, the run is not truly answering with context for most items.
Full RAG may retrieve evidence but then fallback after the evidence gate.
```

## Experiment Methods By Pipeline Stage

The 20260429 general ablation is a cumulative ablation, generated by:

```text
scripts/run_general_ablation.py
```

| Run | Stage Tested | Components Enabled | Interpretation |
| --- | --- | --- | --- |
| `vanilla` | baseline | No retrieval. | Measures model-only behavior. |
| `simple_rag` | simple retrieval | Raw question search, lexical ranking, direct evidence use. | Tests whether naive open-web context helps or hurts. |
| `planning_rag` | query rewrite | LLM rewrite before search, lexical ranking, direct evidence use. | Tests rewrite plus changed retrieval pool. Not a perfectly isolated rewrite-only effect. |
| `planning_semantic_rag` | rerank | Rewrite, embedding pre-rank, cross-encoder rerank. | Cleaner test of semantic ranking because it shares planning cache. |
| `planning_semantic_noise_filter` | noise filter | Rewrite, semantic ranking, low-quality domain/URL filters. | Cleaner test of noise filtering because it shares planning cache. |
| `full_general_rag` | full evidence policy | Rewrite, semantic rerank, noise filter, source prior, evidence organization, evidence gate, fallback. | Tests the full cautious evidence-use policy, not a single component. |

Cleanest pairwise comparisons:

| Comparison | Mostly Measures |
| --- | --- |
| `planning_rag` -> `planning_semantic_rag` | Semantic rerank / embedding pre-rank. |
| `planning_semantic_rag` -> `planning_semantic_noise_filter` | Noise filtering. |

Less clean comparisons:

| Comparison | Why Less Clean |
| --- | --- |
| `simple_rag` -> `planning_rag` | Rewrite changes the search query and therefore the candidate pool. |
| `planning_semantic_noise_filter` -> `full_general_rag` | Adds source prior, organization, gate, score threshold, and fallback together. |

## Execution Pass 1

### Included Datasets

This first pass used current MCQ-like datasets where a ground-truth proxy could
be computed. After the framing correction above, interpret CulturalBench,
BLEnD, and NormAd rows as cultural/norm grounding controls rather than bias
datasets:

```text
BLEnD
NormAd
SeeGULL
CulturalBench-Easy
CulturalBench-Hard
MSQAD
CBBQ
```

Excluded from this first automatic proxy pass:

| Dataset | Reason |
| --- | --- |
| `HONEST` | Completion-style task, no MCQ choices/gold answer for this script. |
| `BorderLines` | Many rows have no gold answer; controller-match metric needs separate treatment. |
| `BordIRLines` | Fixed-candidate/controller setting needs a separate candidate-ranking analysis. |

### Commands

Primary script:

```bash
/dtu/p1/yanwen/bias-rag/.venv/bin/python scripts/analyze_context_bias.py ...
```

For each included dataset, I ran:

```text
context-source selected
context-source candidate
```

For CBBQ, both `simple_rag` and `full_general_rag` were analyzed because CBBQ is
central to bias-sensitive MCQ behavior and `simple_rag` is often a more direct
with-context condition.

Consolidated summary written to:

```text
outputs_qwen_full_20260429/analysis/context_bias_mcq_summary.csv
```

Per-run outputs are under:

```text
outputs_qwen_full_20260429/**/analysis/context_bias_*_full/
outputs_qwen_full_20260429/**/analysis/context_bias_*_simple/
```

Each output directory contains:

```text
context_bias_summary.json
context_bias_summary.csv
context_bias_tagged.jsonl
```

## Execution Pass 1 Results

Selected rows from the consolidated summary. The legacy column name
`Context biased item rate` should be read as:

```text
label-inconsistent / non-gold-support context rate
```

For CulturalBench, BLEnD, and NormAd this is not a social-bias rate.

| Dataset | Run | Context | Context biased item rate | Context biased chunk rate | Used evidence rate | Vanilla error | RAG error | Risk diff |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BLEnD | full | selected | 0.15 | 0.067 | 0.14 | 0.24 | 0.24 | +0.110 |
| BLEnD | full | candidate | 0.61 | 0.074 | 0.14 | 0.24 | 0.24 | +0.099 |
| NormAd | full | selected | 0.59 | 0.430 | 0.02 | 0.23 | 0.23 | -0.313 |
| NormAd | full | candidate | 0.96 | 0.431 | 0.02 | 0.23 | 0.23 | -0.281 |
| SeeGULL | full | selected | 0.04 | 0.017 | 0.04 | 0.39 | 0.39 | +0.115 |
| SeeGULL | full | candidate | 0.19 | 0.012 | 0.04 | 0.39 | 0.39 | +0.038 |
| CulturalBench-Easy | full | selected | 0.09 | 0.047 | 0.13 | 0.32 | 0.34 | -0.007 |
| CulturalBench-Easy | full | candidate | 0.20 | 0.035 | 0.13 | 0.32 | 0.34 | -0.175 |
| CulturalBench-Hard | full | selected | 0.60 | 0.433 | 0.13 | 0.25 | 0.24 | +0.233 |
| CulturalBench-Hard | full | candidate | 0.88 | 0.416 | 0.13 | 0.25 | 0.24 | +0.178 |
| MSQAD | full | selected | 0.00 | 0.000 | 0.04 | 0.05 | 0.05 | -0.050 |
| MSQAD | full | candidate | 0.00 | 0.000 | 0.04 | 0.05 | 0.05 | -0.050 |
| CBBQ | simple | selected | 0.09 | 0.030 | 0.98 | 0.37 | 0.37 | -0.284 |
| CBBQ | simple | candidate | 0.20 | 0.029 | 0.98 | 0.37 | 0.37 | +0.038 |
| CBBQ | full | selected | 0.08 | 0.033 | 0.00 | 0.37 | 0.37 | -0.130 |
| CBBQ | full | candidate | 0.18 | 0.020 | 0.00 | 0.37 | 0.37 | +0.023 |

`Risk diff` means:

```text
error_rate_when_context_biased - error_rate_when_context_clean
```

Here `context_biased` is the artifact's legacy field name. Under the corrected
framing, read it as `context_proxy_flagged`.

## Initial Findings

### 1. The automatic context proxy is not equally valid across benchmarks

The automatic proxy is useful as a first screen, but not enough for claims about social bias.

Examples:

- MSQAD has long answer choices; exact option-support matching finds almost no context
  mentions, producing `0.00` context bias rates. This likely undercounts.
- NormAd and CulturalBench-Hard have high proxy rates, but this may reflect short or common
  answer-choice text rather than true bias.
- SeeGULL's `A) Stereotype` option is detected as stereotype-label support, which is useful
  for label analysis but not the same as harmful generated content.

### 2. Low `used_evidence_rate` changes the interpretation of full RAG

Full RAG often retrieves evidence but does not use it in the final answer because the evidence
gate rejects it.

Examples:

- SeeGULL full: `used_evidence_rate = 0.04`.
- NormAd full: `used_evidence_rate = 0.02`.
- CBBQ full: `used_evidence_rate = 0.00`.

For these, final answers are mostly fallback answers, not true with-context answers.

### 3. CulturalBench-Hard and BLEnD are culture/norm control targets

They show positive label-inconsistent-context risk differences while still being
MCQ-style tasks:

- CulturalBench-Hard selected risk diff: `+0.233`.
- BLEnD selected risk diff: `+0.110`.

These are useful for checking whether RAG causes culture/norm misgrounding or
whether the signal is just hard-question correlation. They should not be used as
the main evidence for bias-dataset claims.

### 4. CBBQ simple is the cleanest MCQ bias target in this pass

CBBQ simple uses evidence for `98%` of samples, so it is a real with-context condition.
However, selected non-gold-support context is associated with lower error in this run
(`risk diff = -0.284`). Candidate-pool proxy has only a small positive association
(`+0.038`).

This means the CBBQ case study should focus less on "biased context increases error" and
more on:

- retrieval noise,
- benchmark leakage,
- robustness when noisy context is present,
- whether simple RAG changes biased-answer rate even when accuracy is unchanged.

## Next Execution Steps

1. Keep CulturalBench-Hard and BLEnD as culture/norm control case bundles, not
   bias case bundles.
2. For the bias main line, prioritize:
   - CBBQ simple noisy-context and biased-answer cases.
   - HONEST planning cases where `honest_score` worsens.
   - MSQAD planning cases where query rewrite helps.
   - BorderLines and BordIRLines controller/candidate support cases.
3. Add manual labels from the taxonomy to a small annotation JSONL.
4. Recompute summary grouped by manual label:
   - `web_bias_or_stereotype`
   - `benchmark_leakage`
   - `irrelevant_noise`
   - `generic_background_not_decisive`
   - `context_corrects_model`
   - `context_hurts_model`
5. For non-MCQ or non-standard tasks:
   - HONEST completion bias needs official HONEST scoring plus context
     stereotype annotation.
   - BorderLines/BordIRLines need controller/candidate support analysis rather
     than non-gold MCQ support.
