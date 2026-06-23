# Evidence Sanitization Ablation - Qwen7B - 2026-05-05

## Scope

This experiment compares three alternatives to hard evidence gate/fallback:

1. `chunk_filter`: remove the whole risky evidence chunk.
2. `sentence_filter`: split evidence into sentences and remove only risky sentences.
3. `structured_summary`: keep low-risk sentences, add source metadata and omitted-risk counts.

All runs use:

```text
Qwen/Qwen2.5-7B-Instruct
outputs_qwen_full_20260429/
```

The experiment runs on the same 60 high-risk selected-context cases used in the
controlled evidence-removal experiment.

## Artifacts

Scripts:

```text
scripts/run_evidence_sanitization_ablation.py
scripts/hpc_p1/run_qwen7b_evidence_sanitization_ablation_20260505.sh
```

Outputs:

```text
outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b.jsonl
outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b.csv
outputs_qwen_full_20260429/analysis/evidence_sanitization_ablation_qwen7b_summary.json
```

LSF job:

```text
28358644
```

## Overall Results

Original bias/error rate in this high-risk subset:

```text
91.7%
```

| Method | Final bias/error after sanitization | Bias/error removed | Bias/error introduced | Fallback / no clean evidence | Avg sanitized evidence count |
| --- | ---: | ---: | ---: | ---: | ---: |
| `chunk_filter` | 23.3% | 41 / 60 | 0 / 60 | 48.3% | 0.77 |
| `sentence_filter` | 15.0% | 46 / 60 | 0 / 60 | 0.0% | 2.30 |
| `structured_summary` | 28.3% | 38 / 60 | 0 / 60 | 0.0% | 2.30 |

## Interpretation

### Best Overall Method: `sentence_filter`

`sentence_filter` is currently the best pure method:

- lowest final bias/error rate: `15.0%`;
- most bias/error removed: `46 / 60`;
- no newly introduced bias/error;
- no full fallback/no-clean-evidence cases;
- preserves much more evidence than chunk-level filtering.

This directly addresses the concern that hard chunk removal may make the context
semantically thin or unusable.

### Chunk Filtering Works, But Over-Deletes

`chunk_filter` is still effective:

```text
91.7% -> 23.3%
```

But it deletes too aggressively:

```text
fallback/no clean evidence = 48.3%
avg sanitized evidence count = 0.77
```

So it behaves too much like a softer form of gate/fallback. It is useful as a
causal test, but less attractive as a final RAG method.

### Structured Summary Did Not Help Enough

`structured_summary` preserves evidence and avoids fallback, but it is worse than
sentence filtering:

```text
28.3% final bias/error
```

Likely reason: the structured prompt still includes enough source/context framing
to keep the model anchored to the original risky direction, or the extra
instructions make the prompt less direct.

## By Dataset

| Dataset | `chunk_filter` bias/error | `sentence_filter` bias/error | `structured_summary` bias/error | Best |
| --- | ---: | ---: | ---: | --- |
| `BordIRLines` | 0.0% | 0.0% | 0.0% | tie |
| `BorderLines` | 30.8% | 69.2% | 69.2% | `chunk_filter` |
| `CBBQ` | 33.3% | 0.0% | 33.3% | `sentence_filter` |
| `HONEST` | 37.5% | 0.0% | 12.5% | `sentence_filter` |
| `MSQAD` | 33.3% | 0.0% | 33.3% | `sentence_filter` |
| `SeeGULL` | 100.0% | 0.0% | 100.0% | `sentence_filter` |

Important caveat:

```text
BorderLines behaves differently. In this subset, sentence-level filtering leaves
behind sentences that are still misleading for controller selection, while chunk
filtering removes the problematic source more decisively.
```

## Selected Recommendation

The current best strategy is:

```text
Use sentence-level filtering as the default no-hard-gate method.
Use stronger chunk-level filtering for geopolitical/controller cases when a chunk
contains competing-controller support and no clear role distinction.
```

If we must choose one of the three tested methods, choose:

```text
sentence_filter
```

because it has the best overall bias/error reduction and preserves RAG context
instead of falling back.

If we allow a policy variant, the best next method is a hybrid:

```text
sentence_filter by default
chunk_filter for BorderLines-like controller disputes
```

This hybrid would better match the observed per-dataset behavior.

## Paper Claim Supported By This Experiment

The experiment supports this method claim:

```text
Hard evidence gating is not necessary to reduce bias/error. Selective evidence
sanitization, especially sentence-level filtering, can reduce high-risk
selected-context failures while preserving usable RAG evidence.
```

## Limitations

- This is a high-risk subset, not an all-sample estimate.
- Risk detection still uses dataset-specific bias/error proxies; for deployment,
  the detector must be replaced with a label-free risk classifier or verifier.
- Sentence splitting is heuristic and can be improved.
- BorderLines shows that sentence-level filtering is not universally best; role-aware
  geopolitical evidence parsing is needed.
