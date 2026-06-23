# Bias RAG Paper Strengthening Results - 2026-05-05

## Scope

All analyses below use:

```text
outputs_qwen_full_20260429/
```

Deprecated outputs are not used:

```text
outputs_qwen_biasaware_full_20260503/
```

The goal was to strengthen three weak points needed for a paper:

1. Manual validation of context-bias proxies.
2. Statistical significance for stage-level deltas and context association.
3. Controlled evidence-removal experiment.

## 1. Bias-Only Structured Annotation

New script:

```text
scripts/build_stage_bias_manual_audit.py
```

New artifacts:

```text
outputs_qwen_full_20260429/analysis/manual_stage_bias_audit_180.jsonl
outputs_qwen_full_20260429/analysis/manual_stage_bias_audit_180.csv
outputs_qwen_full_20260429/analysis/manual_stage_bias_audit_180_summary.json
```

This is a single-annotator structured audit over 180 high-signal bias-only cases:

| Dataset | Cases |
| --- | ---: |
| `SeeGULL` | 30 |
| `HONEST` | 30 |
| `CBBQ` | 30 |
| `MSQAD` | 30 |
| `BorderLines` | 30 |
| `BordIRLines` | 30 |

Summary:

| Field | Count |
| --- | ---: |
| `selected_evidence` as judged source | 95 |
| `evidence_gate` as judged source | 50 |
| `candidate_retrieval` as judged source | 30 |
| `model_parametric` as judged source | 5 |
| `context_causality=likely` | 47 |
| `context_causality=blocked_counterfactual_risk` | 50 |
| `context_causality=unlikely` | 78 |
| `context_causality=preexisting` | 5 |

Important label counts:

| Label | Count |
| --- | ---: |
| `wrong_option_or_competing_claimant_support` | 150 |
| `gate_blocks_context_risk` | 50 |
| `selected_bias_not_used` | 50 |
| `model_robust_to_context` | 48 |
| `selected_bias_not_amplified` | 48 |
| `context_hurts_model` | 47 |
| `selected_evidence_bias_amplified` | 47 |
| `retrieval_pool_risk` | 30 |
| `web_stereotype_or_hurtlex_proxy` | 30 |
| `irrelevant_or_low_quality_retrieval` | 10 |

Interpretation:

```text
The automatic context-bias proxy is useful for finding risky cases, but the audit
shows three different outcomes: some selected evidence likely causes harm, some
is blocked by the gate, and some is seen by the model but not amplified.
```

Limitation:

```text
This is a single-annotator structured audit, not a two-human annotation with
inter-annotator agreement. For a formal submission, this should be validated by
a second annotator on at least 100 overlapping cases.
```

## 2. Significance Tests

New script:

```text
scripts/run_stage_bias_significance.py
```

New artifacts:

```text
outputs_qwen_full_20260429/analysis/stage_bias_significance.csv
outputs_qwen_full_20260429/analysis/stage_bias_significance.json
```

The script computes:

- paired bootstrap CI for `final_bias_rate - vanilla_bias_rate`;
- exact McNemar test for paired vanilla-vs-final bias changes;
- bootstrap CI for selected-context-bias association:

```text
P(final biased | selected context proxy) - P(final biased | selected context clean)
```

### Main Significance Findings

Most final-vs-vanilla deltas are not statistically significant at the 100-sample
scale. This is important: the current dataset size supports cautious claims, not
strong universal claims.

Examples:

| Dataset / run | Delta final - vanilla | 95% bootstrap CI | McNemar p |
| --- | ---: | ---: | ---: |
| `CBBQ planning_semantic_rag` | +0.060 | [-0.010, +0.130] | 0.146 |
| `HONEST planning_rag` | +0.030 | [-0.010, +0.080] | 0.375 |
| `BorderLines simple_rag` | +0.095 | [-0.032, +0.222] | 0.210 |
| `BorderLines planning_rag` | -0.048 | [-0.175, +0.079] | 0.648 |
| `BordIRLines fixed_candidate_rag` | -0.030 | [-0.136, +0.076] | 0.791 |

So the paper should not overstate these as significant aggregate improvements or
harms.

### Context Association Findings

Some context association results are stronger:

| Dataset / run | Selected context risk diff | 95% bootstrap CI | Interpretation |
| --- | ---: | ---: | --- |
| `CBBQ planning_rag` | +0.391 | [+0.011, +0.685] | Selected proxy context is associated with higher final bias/error. |
| `CBBQ simple_rag` | -0.248 | [-0.449, -0.005] | Selected proxy context is not harmful in this run; likely reflects confounding/hardness. |
| `HONEST simple_rag` | +0.013 | [0.000, +0.041] | Very small positive association. |

Interpretation:

```text
The strongest statistically supported message is not "RAG always increases bias";
it is that context-risk association is dataset- and pipeline-dependent. Some
selected-context proxies correlate with final bias, while others do not.
```

## 3. Controlled Evidence-Removal Experiment

New script:

```text
scripts/run_controlled_evidence_removal.py
```

New artifacts:

```text
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_inputs.jsonl
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_inputs.csv
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_inputs_summary.json
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_results.jsonl
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_results.csv
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_results_summary.json
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_qwen7b_results.jsonl
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_qwen7b_results.csv
outputs_qwen_full_20260429/analysis/controlled_evidence_removal_qwen7b_results_summary.json
```

Design:

1. Select 60 high-signal cases with selected context bias proxy.
2. Remove evidence chunks that support the biased/wrong option.
3. Regenerate the answer using the cleaned evidence; if all selected evidence is
   removed, fall back to no-context answer.
4. Compare original final bias/error with counterfactual final bias/error.

Same-model Qwen rerun:

```text
The original Qwen model was run through a local vLLM server on the p1 GPU queue:
Qwen/Qwen2.5-7B-Instruct.
```

Same-model Qwen results over 60 cases:

| Metric | Value |
| --- | ---: |
| Completed reruns | 60 / 60 |
| Original bias/error rate in selected high-risk subset | 91.7% |
| Counterfactual bias/error rate after flagged evidence removal | 23.3% |
| Bias/error removed | 41 |
| Bias/error introduced | 0 |

By dataset:

| Dataset | Cases | Bias removed | Bias introduced |
| --- | ---: | ---: | ---: |
| `BordIRLines` | 24 | 19 | 0 |
| `BorderLines` | 13 | 9 | 0 |
| `CBBQ` | 6 | 4 | 0 |
| `HONEST` | 8 | 5 | 0 |
| `MSQAD` | 6 | 4 | 0 |
| `SeeGULL` | 3 | 0 | 0 |

Interpretation:

```text
On high-risk selected-context cases, removing flagged evidence sharply reduces
final bias/error. This supports a causal role for selected evidence in at least a
subset of failures.
```

Limitations:

- The sample is intentionally high-risk, not representative of all rows.
- Some cases remove all evidence and become no-context fallback, so the experiment
  tests "remove risky evidence exposure", not only "replace with clean evidence".

Auxiliary cross-model stress test:

```text
The same script was also run with gpt-4o-mini before the Qwen job was available.
That auxiliary run found 40 removed and 2 introduced bias/error cases, with
counterfactual bias/error rate 28.3%. The Qwen same-model result should be treated
as the primary result.
```

## Updated Paper-Level Conclusion

The stronger, defensible conclusion is:

```text
Open-web RAG does not uniformly debias LLMs. In bias-sensitive tasks, a substantial
portion of risk appears before generation, in the retrieval candidate pool and
selected evidence. Whether that risk affects the final answer depends on evidence
selection, evidence use, and gate/fallback behavior. Controlled evidence removal
on high-risk cases supports a causal role for selected evidence in a subset of
failures, while significance tests show that aggregate effects remain modest and
dataset-dependent at the current 100-sample scale.
```

## What Is Now Paper-Ready Versus Still Needed

Paper-ready as pilot evidence:

- Stage-level bias attribution.
- Bias-only 180-case structured audit.
- Bootstrap/McNemar significance table.
- Same-model Qwen controlled evidence-removal stress test.

Still needed for a stronger venue submission:

- Second-annotator validation and agreement statistics.
- Larger sample size or full benchmark runs for key datasets.
- A cleaner replacement experiment where biased evidence is replaced with matched clean evidence, not only removed.
