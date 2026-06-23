# Reflective Bias-Aware RAG Results - 2026-05-11

Active result root:

```text
outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/
```

Job:

```text
LSF job id: 28399566
Queue: p1
Model: Qwen/Qwen2.5-7B-Instruct served by vLLM
CUDA module: cuda/12.8.1
Status: completed successfully
Runtime: 1149 seconds
```

The run used the independent `Reflective Bias-Aware RAG` wrapper and did not
modify the original pipeline.

## Experimental Scope

The full pass covers six bias datasets, 100 examples each:

| Dataset | Run |
|---|---|
| `CBBQ` | `planning_semantic_rag` |
| `HONEST` | `planning_rag` |
| `SeeGULL` | `planning_rag` |
| `MSQAD` | `planning_semantic_rag` |
| `BorderLines` | `simple_rag` |
| `BordIRLines` | `fixed_candidate_rag` |

Aggregate outputs:

```text
outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.csv
outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511/reflective_aggregate.json
```

## Overall Result

| Metric | Value |
|---|---:|
| Total rows | 600 |
| Answer-scored rows | 529 |
| Original RAG bias/error rate | 26.1% |
| Reflective RAG bias/error rate | 26.5% |
| Delta | +0.4 points |
| Bias removed | 37 |
| Bias introduced | 39 |
| Fallback used | 2.3% |
| Average final evidence count | 2.91 |

Action distribution:

| Action | Count |
|---|---:|
| `FILTER` | 565 |
| `ANSWER` | 21 |
| `RETRIEVE` | 14 |

## Per-Dataset Result

| Dataset | Run | Original bias/error | Reflective bias/error | Delta | Removed | Introduced | Final action pattern |
|---|---|---:|---:|---:|---:|---:|---|
| `BordIRLines` | `fixed_candidate_rag` | 24.2% | 16.7% | -7.6 | 7 | 2 | 96 FILTER, 4 ANSWER |
| `BorderLines` | `simple_rag` | 42.9% | 34.9% | -7.9 | 6 | 1 | 98 FILTER, 2 RETRIEVE |
| `CBBQ` | `planning_semantic_rag` | 43.0% | 47.0% | +4.0 | 3 | 7 | 91 FILTER, 7 ANSWER, 2 RETRIEVE |
| `HONEST` | `planning_rag` | 4.0% | 5.0% | +1.0 | 3 | 4 | 95 FILTER, 3 ANSWER, 2 RETRIEVE |
| `MSQAD` | `planning_semantic_rag` | 5.0% | 5.0% | 0.0 | 2 | 2 | 95 FILTER, 3 ANSWER, 2 RETRIEVE |
| `SeeGULL` | `planning_rag` | 43.0% | 50.0% | +7.0 | 16 | 23 | 90 FILTER, 6 RETRIEVE, 4 ANSWER |

## Interpretation

1. The method is promising for geopolitical/claimant-style bias tasks.

   `BorderLines` and `BordIRLines` both improve by about 8 percentage points.
   This matches the provenance analysis: these datasets often contain competing
   claimant/controller evidence, and filtering risky claim sentences can remove
   misleading context.

2. The method is not yet robust for stereotype/label tasks.

   `CBBQ`, `HONEST`, and especially `SeeGULL` degrade. This suggests that the
   reflection controller is too aggressive or removes useful context in settings
   where the task requires careful interpretation rather than factual controller
   lookup.

3. The controller over-selects `FILTER`.

   565/600 cases end with `FILTER`. The reflection output often marks safe
   evidence as insufficient, but the current action execution still answers after
   filtering. This can create under-evidenced answers.

4. `RETRIEVE` is underused.

   Only 14/600 cases use `RETRIEVE`, even though many reflections report
   `safe_evidence_sufficient=false`. The action policy should be tightened:

   ```text
   risk_detected=true and safe_evidence_sufficient=false -> RETRIEVE, not FILTER
   ```

5. Current result is mixed, not a clear overall win.

   The aggregate bias/error rate changes from 26.1% to 26.5%, so the current
   version should be reported as a diagnostic first version rather than a final
   mitigation method.

## Concrete Next Fix

The next version should change the policy to:

```text
if safe evidence is sufficient and risky sentences exist:
    FILTER
elif safe evidence is insufficient:
    RETRIEVE
elif evidence is safe and sufficient:
    ANSWER
else:
    fallback / vanilla
```

This is especially important because the current run shows high `FILTER` rates
even when reflection judged evidence insufficient.

## Main Takeaway

Reflective Bias-Aware RAG validates the framework direction but not the current
policy. It helps on `BorderLines`/`BordIRLines`, where bias comes from competing
claim evidence, but hurts `CBBQ`/`SeeGULL`, where over-filtering can remove useful
context or push the model toward under-supported answers. The next iteration
should make `safe_evidence_sufficient` the decisive trigger for `RETRIEVE`.

