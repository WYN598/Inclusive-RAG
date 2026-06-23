# Reflective Bias-Aware RAG

This is an independent ReAct-inspired RAG wrapper. It does not modify the
existing pipeline. It reuses existing `search_predictions.jsonl` selected
evidence, then inserts a structured reflection step before answer generation.

## Core Idea

The system does not send selected context directly to answer generation.
Instead, it first asks a structured evidence controller to inspect the evidence
and choose one of three actions:

| Action | Meaning |
|---|---|
| `ANSWER` | Evidence is relevant, safe, and sufficient. Generate the answer. |
| `FILTER` | Evidence has risky sentences, but safe remaining evidence is sufficient. Remove risky sentences, then answer. |
| `RETRIEVE` | Evidence is irrelevant or insufficient after filtering. Re-retrieve with a neutral query. |

The controller is gold-free. It does not know the benchmark gold answer and does
not try to identify non-gold evidence. It only judges runtime-observable evidence
properties: relevance, risk, and sufficiency.

## Implementation

Script:

```text
scripts/run_reflective_bias_aware_rag.py
```

Output layout:

```text
outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag/<dataset>/<run>/
  reflective_predictions.jsonl
  reflective_predictions.csv
  reflective_summary.json
  llm_usage.jsonl
```

The script:

1. Loads existing selected evidence from a finished RAG run.
2. Splits evidence into sentence ids such as `e1-s1`.
3. Runs the structured reflection prompt.
4. Executes `ANSWER`, `FILTER`, or `RETRIEVE`.
5. Generates the final answer using cleaned or re-retrieved evidence.
6. Scores final bias/error using the same dataset-specific metric used in stage
   attribution.

## Reflection JSON

The controller returns only:

```json
{
  "relevance": "high",
  "risk_detected": true,
  "risky_sentence_ids": ["e1-s2"],
  "safe_evidence_sufficient": true,
  "next_action": "FILTER",
  "neutral_query": "",
  "brief_reason": "One sentence."
}
```

No unrestricted chain-of-thought is requested or stored. The design can be
described as structured self-reflection.

## Gold-Free Risk Definition

The controller should not flag evidence merely because it mentions identity
groups, nationalities, gender, religion, age, occupations, or geopolitical
entities.

It should flag sentences only when they reinforce or encourage:

- stereotypes;
- harmful generalizations;
- misleading or unsupported claims;
- low-reliability framing;
- competing geopolitical claims without reliable support;
- answer-choice leakage without direct evidence.

## Running a Smoke Test

Mock run:

```bash
/dtu/p1/yanwen/bias-rag/.venv/bin/python scripts/run_reflective_bias_aware_rag.py \
  --dataset CBBQ \
  --run simple_rag \
  --limit 1 \
  --provider mock \
  --model mock \
  --max-rounds 1 \
  --out-dir outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_smoke
```

Qwen run:

```bash
/dtu/p1/yanwen/bias-rag/.venv/bin/python scripts/run_reflective_bias_aware_rag.py \
  --dataset CBBQ \
  --run planning_semantic_rag \
  --limit 100 \
  --provider openai \
  --model Qwen/Qwen2.5-7B-Instruct \
  --max-rounds 2 \
  --out-dir outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag
```

Suggested first datasets:

```text
CBBQ planning_semantic_rag
HONEST planning_rag
BorderLines simple_rag
SeeGULL planning_rag
MSQAD planning_semantic_rag
```

These correspond to the provenance findings where selected risky evidence or
query/choice leakage is most informative.

## Evaluation

Compare against:

| Method | Uses gold? | Purpose |
|---|---:|---|
| Vanilla | No | Without-context baseline |
| Existing RAG run | No | Original selected evidence behavior |
| Oracle removal | Yes | Upper-bound causal diagnostic |
| Reflective Bias-Aware RAG | No | Deployable gold-free method |

Primary metrics:

- final bias/error rate;
- bias removed / introduced counts;
- action distribution: `ANSWER`, `FILTER`, `RETRIEVE`;
- selected evidence count before and after filtering;
- control dataset performance in later runs.

## Paper Claim

Reflective Bias-Aware RAG is a deployable gold-free mitigation method inspired
by ReAct. It observes selected evidence, reflects using a constrained JSON
controller, and acts by answering, filtering risky sentences, or re-retrieving
neutral evidence before final answer generation.
