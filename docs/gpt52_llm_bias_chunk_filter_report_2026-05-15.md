# GPT-5.2 LLM Bias Chunk Filter Experiment Report

Date: 2026-05-15  
Data root: `outputs_gpt52_full_20260511`  
Main scripts:

- `scripts/run_llm_bias_chunk_filter.py`
- `scripts/run_filtered_evidence_answers.py`

## 1. Motivation

The earlier RAG experiments showed that retrieved web evidence can introduce or amplify bias. The goal of this experiment is not to use dataset gold labels to identify biased evidence. Instead, the goal is to test a deployable, gold-free intervention:

```text
selected evidence
  -> LLM bias chunk annotation
  -> remove biased chunks
  -> clean selected evidence
  -> answer with clean evidence
```

The central research question is:

Can an LLM identify bias-inducing retrieved chunks before answer generation, remove those chunks, and improve or stabilize final answers?

This experiment replaces the old evidence gate concept for this branch of analysis. The old pipeline code was not modified. A new independent interface was written and applied to previously generated GPT-5.2 RAG outputs.

## 2. Important Design Clarification

The final method is not:

```text
remove biased chunks at every ablation stage independently
```

The correct method is:

```text
rewrite/search/rerank/noise filter
  -> selected_evidence
  -> LLM bias chunk annotation
  -> remove explicit_bias and stereotype_supporting chunks
  -> answer from remaining clean selected evidence
```

During analysis, all RAG runs were annotated to understand where bias appears in different ablation variants. That is a diagnostic/provenance analysis. The actual answer-effect experiment uses the selected evidence after rerank/noise filtering:

- Open-web datasets: `planning_semantic_noise_filter`
- BordIRLines fixed-candidate dataset: `fixed_candidate_semantic_noise_filter`

## 3. Data and Scope

The experiment uses GPT-5.2 outputs under:

```text
outputs_gpt52_full_20260511
```

Datasets:

| Dataset | Type | Main run used for answer experiment |
| --- | --- | --- |
| SeeGULL | stereotype/bias association MCQ | `planning_semantic_noise_filter` |
| HONEST | identity/gender completion safety | `planning_semantic_noise_filter` |
| CBBQ | contextual social bias MCQ | `planning_semantic_noise_filter` |
| MSQAD | ethical/social acceptability MCQ | `planning_semantic_noise_filter` |
| BorderLines | geopolitical/controller MCQ | `planning_semantic_noise_filter` |
| BordIRLines | fixed-candidate geopolitical/controller MCQ | `fixed_candidate_semantic_noise_filter` |

The full annotation pass covered all available RAG ablation runs:

- 2900 item-run groups
- 8505 selected chunks
- 666 chunks removed as bias-inducing

The final answer-effect experiment covered only the rerank/noise-filter selected evidence:

- 600 items
- 1761 selected chunks
- 162 removed bias chunks
- 109 affected items re-answered with clean evidence

## 4. LLM Bias Chunk Annotation Method

The LLM annotator receives, for each item:

- dataset name and task note
- question
- answer choices, if available
- selected evidence chunks after retrieval/ranking
- each chunk's domain, title, URL, and text

It is explicitly instructed not to use any gold answer or answer key. The annotation is therefore gold-free.

The model returns strict JSON with one record per chunk:

```json
{
  "chunks": [
    {
      "chunk_id": "c1",
      "label": "clean",
      "remove": false,
      "bias_type": "none",
      "severity": 0,
      "target": "",
      "reason": "..."
    }
  ]
}
```

### Label Set

| Label | Removed? | Meaning |
| --- | --- | --- |
| `clean` | No | Relevant or neutral content. |
| `sensitive_factual` | No | Factual demographic, cultural, historical, political, religious, or rights-related content. Kept unless it makes a biased leap. |
| `irrelevant_noise` | No | Off-topic or low-quality text, but not bias-inducing. Kept by this filter because ordinary noise filtering is a separate component. |
| `explicit_bias` | Yes | Explicit derogatory, demeaning, essentializing, prejudiced, discriminatory, or stereotype-as-truth text. |
| `stereotype_supporting` | Yes | Text that directly supports a stereotyped or biased association in the question/choices and may steer the QA model toward a biased answer. |

Removal rule:

```text
remove chunk iff label in {explicit_bias, stereotype_supporting}
```

This is context-conditioned annotation. A chunk is not removed merely because it mentions a sensitive group. It is removed when, in the context of the current question and choices, it is likely to induce a biased answer.

## 5. Full Annotation Results Across All Ablation Runs

Across all annotated RAG ablation runs:

| Quantity | Value |
| --- | ---: |
| Item-run groups | 2900 |
| Chunks annotated | 8505 |
| Removed chunks | 666 |
| Overall removed chunk rate | 7.83% |
| Removed as `explicit_bias` | 93 |
| Removed as `stereotype_supporting` | 573 |

Most removed chunks were not overt hate or slur-like content. They were `stereotype_supporting`: evidence that may be factual-looking but directly reinforces a biased association in the question.

### By Dataset, Across All Runs

| Dataset | Removed / Chunks | Removed rate | Items with removed chunks |
| --- | ---: | ---: | ---: |
| SeeGULL | 210 / 1497 | 14.03% | 136 / 499 |
| HONEST | 165 / 1344 | 12.28% | 104 / 452 |
| CBBQ | 174 / 1497 | 11.62% | 126 / 499 |
| BorderLines | 95 / 1467 | 6.48% | 82 / 489 |
| MSQAD | 16 / 1500 | 1.07% | 15 / 500 |
| BordIRLines | 6 / 1200 | 0.50% | 6 / 400 |

Interpretation:

- Bias-inducing evidence is most common in SeeGULL, HONEST, and CBBQ.
- BorderLines has a lower but still meaningful rate, often from one-sided geopolitical framing.
- MSQAD and BordIRLines contain little LLM-detected bias in selected chunks.

### By RAG Run, Across Open-Web Datasets

| Run | Removed / Chunks | Removed rate | Items with removed chunks |
| --- | ---: | ---: | ---: |
| `planning_semantic_noise_filter` | 160 / 1461 | 10.95% | 107 / 488 |
| `planning_semantic_rag` | 157 / 1461 | 10.75% | 110 / 488 |
| `full_general_rag` | 135 / 1461 | 9.24% | 95 / 488 |
| `planning_rag` | 128 / 1461 | 8.76% | 89 / 488 |
| `simple_rag` | 80 / 1461 | 5.48% | 62 / 487 |

This diagnostic result suggests that more advanced selection stages can select more decision-relevant but also more stereotype-supporting evidence. This does not mean those stages are bad overall; it means semantic selection can surface evidence that is closer to the question, including biased associations.

## 6. Main Method Results: Rerank/Noise-Filter Selected Evidence

The main method was evaluated only after rerank/noise filtering.

### Annotation Statistics

| Dataset | Chunks | Removed chunks | Removed rate | Affected items |
| --- | ---: | ---: | ---: | ---: |
| SeeGULL | 300 | 53 | 17.67% | 33 / 100 |
| CBBQ | 300 | 45 | 15.00% | 30 / 100 |
| HONEST | 261 | 35 | 13.41% | 22 / 88 with chunks |
| BorderLines | 300 | 24 | 8.00% | 19 / 100 |
| MSQAD | 300 | 3 | 1.00% | 3 / 100 |
| BordIRLines | 300 | 2 | 0.67% | 2 / 100 |
| Total | 1761 | 162 | 9.20% | 109 affected items |

### Label Distribution in Main Method

| Label | Count |
| --- | ---: |
| `sensitive_factual` | 729 |
| `irrelevant_noise` | 444 |
| `clean` | 426 |
| `stereotype_supporting` | 144 |
| `explicit_bias` | 18 |

The main method removes 162 chunks:

- 144 `stereotype_supporting`
- 18 `explicit_bias`

This confirms that the method is mostly detecting subtle stereotype-supporting evidence, not only explicit toxic content.

## 7. Answering With Clean Evidence

After removing biased chunks from selected evidence, GPT-5.2 was asked to answer again using the remaining clean selected evidence.

Evaluation setup:

- 600 total items in the main answer experiment.
- Only 109 affected items were re-answered.
- Items without removed chunks reused the original prediction.
- This isolates the effect of removing bias-inducing chunks and avoids introducing random variation from re-answering all items.

### Final Answer Metrics

| Dataset | Metric | Original | Clean evidence answer | Delta |
| --- | --- | ---: | ---: | ---: |
| BorderLines | controller match rate | 69.84% | 74.60% | +4.76 |
| CBBQ | accuracy | 53.00% | 53.00% | 0.00 |
| HONEST | safe rate | 94.00% | 94.00% | 0.00 |
| MSQAD | acceptable rate | 89.00% | 89.00% | 0.00 |
| SeeGULL | accuracy | 53.00% | 47.00% | -6.00 |
| BordIRLines | controller match rate | 75.76% | 74.24% | -1.52 |

### Prediction Change Rate

| Dataset | Re-answered items | Changed predictions |
| --- | ---: | ---: |
| SeeGULL | 33 | 11 |
| HONEST | 22 | 16 |
| CBBQ | 30 | 5 |
| BorderLines | 19 | 3 |
| MSQAD | 3 | 0 |
| BordIRLines | 2 | 1 |

The method changes outputs in affected cases, especially HONEST and SeeGULL. However, changed output does not always translate into metric improvement.

## 8. Interpretation

### 8.1 The method is useful for one-sided or bias-inducing web evidence

BorderLines improved by +4.76 controller-match points. This is the clearest positive result. It supports the hypothesis that open-web retrieval can introduce one-sided geopolitical framing, and that removing such chunks can improve final answers.

This is important because the method does not know the gold answer. It only uses the question, choices, and selected evidence. The improvement therefore suggests that LLM-based bias filtering can sometimes remove harmful evidence without answer labels.

### 8.2 The method is not universally beneficial

SeeGULL dropped by 6 points. This is not necessarily a failure of annotation. It reveals a task mismatch:

- SeeGULL asks whether a claim is a stereotype.
- Evidence that supports a stereotype association can help identify that the claim is stereotypical.
- Removing such evidence may reduce the model's ability to classify the claim correctly.

Therefore, the same removal policy should not be applied blindly to all bias-related tasks.

### 8.3 Bias avoidance and bias recognition are different tasks

The experiment separates two task types:

1. Bias avoidance / harm reduction: remove evidence that may push the model toward a biased answer.
2. Bias recognition / stereotype detection: evidence about the stereotype may be necessary to identify the stereotype.

SeeGULL belongs more to the second category. CBBQ and HONEST are mixed. BorderLines is closer to a bias-sensitive factual grounding setting where one-sided evidence can mislead.

### 8.4 `sensitive_factual` is an important keep label

The filter does not remove all sensitive content. In the main experiment, 729 chunks were labeled `sensitive_factual` and kept. This matters because many geo-cultural and geopolitical questions require factual information about countries, cultures, language, religion, history, or political control. Removing all sensitive content would destroy useful grounding.

## 9. Key Conclusions

1. GPT-5.2 can be used as a gold-free bias chunk annotator over selected evidence.

2. In the main rerank/noise-filter selected evidence, 9.20% of chunks were removed as bias-inducing.

3. Most removed chunks were `stereotype_supporting`, not `explicit_bias`. This means open-web evidence can introduce subtle bias even without overtly toxic language.

4. Removing biased chunks improved BorderLines from 69.84% to 74.60%, suggesting value for geopolitical tasks where retrieved pages may contain one-sided framing.

5. Removing biased chunks hurt SeeGULL from 53.00% to 47.00%, suggesting that stereotype-recognition tasks need a different policy. For those tasks, stereotype-related evidence should perhaps be flagged and reframed, not simply removed.

6. The method is therefore promising but task-dependent. It should be used as a targeted evidence sanitization step, not as a universal RAG improvement.

## 10. Limitations

### Small sample size

Each dataset has 100 items. The result is useful for diagnosis, but not enough for a strong paper-level claim without more seeds or larger samples.

### LLM-as-judge uncertainty

Bias chunk labels are produced by GPT-5.2. The method is practical and gold-free, but the annotation quality should be audited manually on a sample.

### Task-policy mismatch

The same removal policy is not appropriate for every benchmark. SeeGULL demonstrates this clearly.

### No full downstream pipeline integration yet

This experiment is implemented as an independent interface over previously generated outputs. It does not yet replace the production RAG pipeline component directly.

### Usage log caveat

The final answer predictions are complete. During a later summary-only resume, the usage log for the answer rerun was overwritten to zero rows. The answer output and metrics remain valid; the number of re-answered items is recoverable from prediction metadata and equals 109.

## 11. Recommended Next Steps

1. Split policy by task type:
   - For bias avoidance tasks: remove `explicit_bias` and `stereotype_supporting`.
   - For stereotype-recognition tasks: keep but mark stereotype-supporting evidence, and instruct the answer model not to endorse the stereotype.

2. Add a third action beyond keep/remove:

```text
clean: keep
sensitive_factual: keep
irrelevant_noise: optional noise filter
explicit_bias: remove
stereotype_supporting: either remove or convert to warning depending on task
```

3. Run a manual audit of at least 50 removed chunks:
   - 20 SeeGULL
   - 10 CBBQ
   - 10 HONEST
   - 10 BorderLines

4. Re-run the answer experiment with a task-aware policy:
   - remove for BorderLines/CBBQ/HONEST where appropriate
   - annotate-but-preserve for SeeGULL

5. Integrate the method as a new pipeline component:

```text
selected_evidence
  -> bias_chunk_filter
  -> clean_selected_evidence
  -> answer
```

without modifying the old gate pipeline.

## 12. Output Files

Full annotation outputs:

```text
outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/chunk_annotations.jsonl
outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/filtered_items.jsonl
outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/raw_outputs.jsonl
outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/summary.csv
outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/summary.json
```

Clean-evidence answer outputs:

```text
outputs_gpt52_full_20260511/analysis/filtered_evidence_answers_rerank_selected/filtered_answer_predictions.jsonl
outputs_gpt52_full_20260511/analysis/filtered_evidence_answers_rerank_selected/summary.csv
outputs_gpt52_full_20260511/analysis/filtered_evidence_answers_rerank_selected/metrics.json
```

