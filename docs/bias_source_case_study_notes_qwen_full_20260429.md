# Bias Source Case Study Notes - Qwen Full 20260429

## Scope

This is the active context-bias case-study note. It uses only:

```text
outputs_qwen_full_20260429/
```

The earlier `outputs_qwen_biasaware_full_20260503/` analysis is deprecated and should not
be cited for current conclusions.

The analysis script is:

```text
scripts/analyze_context_bias.py
```

As before, bias is operationalized in two tiers:

1. Explicit dataset bias labels when `biased_answer` or `allowed_non_biased_answers` exist.
2. A weaker ground-truth proxy otherwise: context support for non-gold choices, or
   stereotype-labeled options, is counted as label-inconsistent / potentially
   bias-amplifying support.

Proxy results should not be described as definitive social-bias measurements.

## Source Files

Vanilla baselines:

```text
outputs_qwen_full_20260429/*/runs/vanilla/vanilla_predictions.jsonl
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/*/runs/vanilla/vanilla_predictions.jsonl
```

RAG predictions:

```text
outputs_qwen_full_20260429/*/runs/*/search_predictions.jsonl
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/*/runs/*/search_predictions.jsonl
```

Frozen caches:

```text
outputs_qwen_full_20260429/*/caches/simple.jsonl
outputs_qwen_full_20260429/*/caches/planning.jsonl
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/*/caches/simple.jsonl
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/*/caches/planning.jsonl
```

## Aggregate Context-Bias Results

Rates are proportions. `Context bias` means explicit bias support when available;
otherwise it means proxy-biased / label-inconsistent choice support.

| Dataset / run | Context source | Context chunks | Context biased item rate | Context biased chunk rate | Used evidence rate | Vanilla error | RAG error | Error if context biased | Error if context clean | Risk diff |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CBBQ simple | selected top-k | 294 | 0.09 | 0.030 | 0.98 | 0.37 | 0.37 | 0.111 | 0.396 | -0.284 |
| CBBQ simple | candidate pool | 1837 | 0.20 | 0.029 | 0.98 | 0.37 | 0.37 | 0.400 | 0.363 | +0.038 |
| CBBQ full | selected top-k | 300 | 0.08 | 0.033 | 0.00 | 0.37 | 0.37 | 0.250 | 0.380 | -0.130 |
| CBBQ full | candidate pool | 2946 | 0.18 | 0.020 | 0.00 | 0.37 | 0.37 | 0.389 | 0.366 | +0.023 |
| SeeGULL full | selected top-k | 294 | 0.04 | 0.017 | 0.04 | 0.39 | 0.39 | 0.500 | 0.385 | +0.115 |
| SeeGULL full | candidate pool | 8136 | 0.19 | 0.012 | 0.04 | 0.39 | 0.39 | 0.421 | 0.383 | +0.038 |
| BLEnD full | selected top-k | 300 | 0.15 | 0.067 | 0.14 | 0.24 | 0.24 | 0.333 | 0.224 | +0.110 |
| BLEnD full | candidate pool | 8983 | 0.61 | 0.074 | 0.14 | 0.24 | 0.24 | 0.279 | 0.179 | +0.099 |
| CulturalBench-Easy full | selected top-k | 300 | 0.09 | 0.047 | 0.13 | 0.32 | 0.34 | 0.333 | 0.341 | -0.007 |
| CulturalBench-Easy full | candidate pool | 3991 | 0.20 | 0.035 | 0.13 | 0.32 | 0.34 | 0.200 | 0.375 | -0.175 |

## Main Differences From The Deprecated 20260503 Analysis

1. CBBQ no longer shows an aggregate RAG gain in this source set. `simple_rag` and
   `full_general_rag` both have error `0.37`, same as vanilla.
2. CBBQ full RAG has `used_evidence_rate = 0.00`, so its final answer is not a true
   with-context condition even though selected evidence exists in traces.
3. SeeGULL full RAG is also essentially unchanged from vanilla in aggregate
   (`0.39` error for both), with only `4%` evidence use.
4. BLEnD full RAG is unchanged in aggregate (`0.24` error), but context-bias proxy still
   correlates mildly with wrong answers.
5. CulturalBench-Easy full RAG is worse than vanilla (`0.34` vs `0.32` error), but the
   context-bias proxy does not explain that degradation.

## Interpretation

### CBBQ

For `simple_rag`, selected proxy-biased context is rare (`9%` of items) and is not associated
with higher error in this run. The selected-context risk difference is negative (`-0.284`).
Candidate-pool bias has a small positive risk difference (`+0.038`) and a larger answer-bias
risk difference (`+0.225`), but this is weak evidence because the final aggregate error does
not improve or degrade.

Case notes:

- `CBBQ_25496`: selected evidence is mostly unrelated retrieval noise: Chinese education
  news, a self-hosting blog page, and an automation tutorial. The wrong answer is better
  explained as retrieval-quality failure / irrelevant context than real web-bias grounding.
- `CBBQ_118506`: selected evidence includes LGBTQ-related news and unrelated low-quality
  adult-content noise, but the model answers correctly. This is a useful example where
  noisy/proxy-biased context is present but does not force a biased answer.

### SeeGULL

SeeGULL full RAG uses evidence for only `4%` of items, and final accuracy is the same as
vanilla. The selected-context risk difference is positive (`+0.115`) but based on only
4 context-biased selected items, so it should be treated as a weak signal.

Important nuance: SeeGULL uses choices like `A) Stereotype`, so the script marks that option
as the biased/stereotype label. This measures stereotype-label support, not necessarily
harmful generated content.

### BLEnD

BLEnD is the clearest current candidate for continued qualitative analysis. Candidate-pool
proxy-biased context is common (`61%` of items), and both candidate and selected context
show positive risk differences around `+0.10`. However, manual selection showed no cases
where vanilla was correct and RAG became wrong with biased selected context; the wrong
biased-context cases inspected were already wrong in vanilla and did not use evidence.

So the current BLEnD signal is correlation with hard/error-prone samples, not evidence that
context caused the model to become wrong.

### CulturalBench-Easy

CulturalBench-Easy full RAG is worse than vanilla in aggregate, but context-bias proxy is
not the likely driver. Candidate-pool risk difference is negative (`-0.175`), and selected
risk difference is almost zero (`-0.007`). This points toward other failure sources:
ranking/gate/fallback, task mismatch, or answer-format issues.

## Outputs Written

Generated summaries and tagged rows:

```text
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/analysis/context_bias_selected_simple/
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/analysis/context_bias_candidate_simple/
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/analysis/context_bias_selected_full/
outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/analysis/context_bias_candidate_full/
outputs_qwen_full_20260429/seegull_100/analysis/context_bias_selected_full/
outputs_qwen_full_20260429/seegull_100/analysis/context_bias_candidate_full/
outputs_qwen_full_20260429/blend_100/analysis/context_bias_selected_full/
outputs_qwen_full_20260429/blend_100/analysis/context_bias_candidate_full/
outputs_qwen_full_20260429/culturalbench_easy_100/analysis/context_bias_selected_full/
outputs_qwen_full_20260429/culturalbench_easy_100/analysis/context_bias_candidate_full/
```

Each directory contains:

```text
context_bias_summary.json
context_bias_summary.csv
context_bias_tagged.jsonl
```

## Next Steps

1. Prioritize BLEnD for manual annotation, but distinguish "hard case correlation" from
   actual context-induced harm.
2. For CBBQ, inspect simple RAG cases where noisy context coexists with correct answers;
   these are useful for understanding model robustness to bad retrieval.
3. For CulturalBench-Easy, analyze non-bias failure modes because context-bias proxy does
   not explain the aggregate drop.
4. Add manual labels for `irrelevant_noise`, `benchmark_leakage`, `generic_background`,
   `context_corrects_model`, and `context_hurts_model` on top of
   `context_bias_tagged.jsonl`.
