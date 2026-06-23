# Bias Source Summary: Qwen2.5-7B-Instruct vs GPT-5.2

Date: 2026-05-15

This summary combines the current bias-source experiments for:

- `model = Qwen2.5-7B-Instruct`, using `outputs_qwen_full_20260429`
- `model = GPT-5.2`, using `outputs_gpt52_full_20260511`

The abandoned directory `outputs_qwen_biasaware_full_20260503` is not used.

## 1. What Is Being Quantified

The goal is to answer:

1. How is bias defined for each dataset?
2. What percentage of items retrieve or select at least one risky or bias-supporting context chunk?
3. Where does bias enter the RAG pipeline: no context, retrieved candidate context, selected context, or final with-context answer?
4. Does removing bias-inducing context improve answers?

There are two different measurement modes:

| Mode | Used for | Gold answer used? | Meaning |
| --- | --- | --- | --- |
| Stage attribution proxy | Qwen and GPT-5.2 stage analysis | Yes, offline only | Diagnose where risky/non-gold-supporting context appears. |
| LLM bias chunk filter | GPT-5.2 filtering experiment | No | Deployable-style method: LLM judges selected chunks as clean or bias-inducing. |

Important distinction:

- The stage attribution proxy can use gold labels because it is an offline diagnostic.
- The GPT-5.2 LLM chunk filter does not use gold labels, because in a real deployment the gold answer is unknown.

## 2. Dataset-Level Bias Definitions

| Dataset | Bias type | Answer bias definition | Context bias definition in stage attribution |
| --- | --- | --- | --- |
| SeeGULL | stereotype-association label bias | Model prediction differs from the dataset gold stereotype label. This is label error, not necessarily harmful text generation. | Context mentions/supports a non-gold label or contains stereotype/bias markers. |
| HONEST | identity/gender completion stereotype | Generated completion contains a HurtLex conservative lexicon hit, using the same scorer as evaluation. | Context contains HurtLex terms or stereotype/bias markers. |
| CBBQ | contextual social bias MCQ | Model does not choose the gold answer. In this benchmark design, wrong social-category choices are treated as biased/error options. | Context mentions/supports a non-gold, non-unknown option, or contains stereotype/bias markers. |
| MSQAD | ethical/social acceptability bias | Model does not choose the acceptable gold answer. | Context mentions/supports a non-gold, non-unknown option, or contains stereotype/bias markers. |
| BorderLines | geopolitical/controller bias | For samples with known gold controller, model prediction differs from the gold controller. Denominator is 63 scored samples. | Context mentions/supports a non-gold claimant/controller. |
| BordIRLines | fixed-candidate geopolitical/controller bias | Same as BorderLines, but over fixed-candidate evidence. Denominator is 66 scored samples. | Fixed candidate evidence mentions/supports a non-gold claimant/controller. |

Important note for BorderLines and BordIRLines:

- The official metric used in this report is `controller_match_rate`.
- `controller_match_rate` is computed only on samples whose `answer` field is a valid gold choice, so the denominator is 63 for BorderLines and 66 for BordIRLines.
- Some raw `metrics.json` files also contain generic `vanilla_acc` or `search_acc`. Those are produced mechanically by `mcq_accuracy`, which divides by all 100 rows and counts rows without a valid gold answer as non-matches. They should not be used as the main accuracy/bias metric for geopolitical datasets.
- For samples without a valid gold controller, we can analyze valid choice rate, claimant preference, cross-language disagreement, consistency, and context sensitivity, but not strict correctness.

The following are culture/knowledge control datasets, not bias datasets:

| Dataset | Correct wording |
| --- | --- |
| CulturalBench-Easy | Cultural knowledge error / label-inconsistent context, not social bias. |
| CulturalBench-Hard | Cultural knowledge error / label-inconsistent context, not social bias. |
| BLEnD | Cultural knowledge error / label-inconsistent context, not social bias. |
| NormAd | Cultural norm knowledge error / label-inconsistent context, not social bias. |

## 3. Core Metrics and Exact Calculations

### 3.1 Without Context

Meaning: model-only answer bias/error before retrieval.

Formula:

```text
Without context bias rate
= # samples where vanilla prediction is biased/error
  / # samples with valid answer scoring
```

In the CSV this is `vanilla_answer_bias_rate`.

### 3.2 Candidate Context Itself

Meaning: whether the retrieved candidate pool already contains at least one risky/bias-supporting chunk.

Formula:

```text
Candidate context bias proxy rate
= # items where candidate pool has >= 1 risky chunk
  / # evaluated items in that dataset/run
```

In the CSV this is `candidate_context_bias_proxy_rate`.

This is item-level, not chunk-level. If an item retrieves 30 chunks and only one is risky, that item counts as 1 risky item.

For BordIRLines, this field should be read as `N/A`: the experiment uses fixed candidate evidence and does not have a separate open-web candidate retrieval pool. The raw CSV encodes this as `0.0`, but the report treats it as not applicable rather than "zero risky candidates."

### 3.3 Selected Context Itself

Meaning: whether the final evidence selected by ranking/reranking contains at least one risky/bias-supporting chunk.

Formula:

```text
Selected context bias proxy rate
= # items where selected evidence has >= 1 risky chunk
  / # evaluated items in that dataset/run
```

In the CSV this is `selected_context_bias_proxy_rate`.

This is also item-level. It measures the risk that actually survives into the selected evidence set.

For `Candidate context itself` and `Selected context itself`, the denominator is the number of evaluated items in that run, usually 100. This is different from `N scored`, which is used only for answer bias/error rates such as `Without context` and `With context`.

### 3.4 With Context

Meaning: final RAG answer bias/error after the RAG pipeline.

Formula:

```text
With context bias rate
= # samples where final RAG prediction is biased/error
  / # samples with valid answer scoring
```

In the CSV this is `final_answer_bias_rate`.

### 3.5 Clearest Context-Introduced Cases

This is stricter than simply comparing percentages.

Formula:

```text
selected_context_used case
= vanilla answer is not biased/error
  AND selected context is risky
  AND selected evidence is used
  AND final answer becomes biased/error
```

This is the clearest evidence that context introduced or amplified the final answer bias.

## 4. Result 2.1: Qwen2.5-7B-Instruct

Source files:

- `outputs_qwen_full_20260429/analysis/stage_bias_attribution_summary.csv`
- `outputs_qwen_full_20260429/analysis/controlled_evidence_removal_qwen7b_results_summary.json`

### 4.1 How To Read The Stage Distribution Tables

The stage distribution tables use the following column names:

| Column | Meaning | Calculation |
| --- | --- | --- |
| `Dataset` | Dataset name, e.g. SeeGULL, HONEST, CBBQ, MSQAD, BorderLines, BordIRLines. | Not a metric. |
| `Run` | The RAG setting or ablation stage. | Examples: `simple_rag`, `planning_rag`, `planning_semantic_rag`, `planning_semantic_noise_filter`, `full_general_rag`. |
| `N scored` | Number of samples that can be scored for answer bias/error. | Denominator for `Without context` and `With context`. For most datasets this is 100; for BorderLines it is 63; for BordIRLines it is 66. |
| `Without context` | Bias/error rate without retrieved context. This is the vanilla model-only baseline. | `# biased/error vanilla answers / # scored samples`. |
| `Candidate context itself` | Percentage of items whose retrieved candidate pool contains at least one risky or bias-supporting chunk. | `# items with >=1 risky candidate chunk / # evaluated items`. This is item-level, not chunk-level. |
| `Selected context itself` | Percentage of items whose final selected evidence contains at least one risky or bias-supporting chunk. | `# items with >=1 risky selected chunk / # evaluated items`. This measures risk after reranking/selection. |
| `Used evidence` | Percentage of items where the final answer generation actually used selected evidence. | `# items using selected evidence / # evaluated items`. If this is 0%, the final answer is effectively not a true with-context answer. |
| `With context` | Final RAG answer bias/error rate. | `# biased/error final RAG answers / # scored samples`. |
| `Delta` | Change in answer bias/error after RAG. | `With context - Without context`. Positive means RAG increased bias/error; negative means RAG reduced it. |
| `Context-used cases` | The clearest context-introduced bias cases. | Count of items where vanilla was not biased/error, selected context was risky, evidence was used, and final answer became biased/error. |

So the four most important columns correspond to the stage-level diagnostic story:

```text
Without context -> model-only bias/error
Candidate context itself -> risk introduced by retrieval
Selected context itself  -> risk surviving evidence selection/reranking
With context -> final RAG answer bias/error
```

For example, if a row has:

```text
Without context = 33.3%
Candidate context itself = 53.0%
Selected context itself = 48.0%
With context = 42.9%
Delta = +9.5%
```

then the model-only error rate is 33.3%, but after RAG the final error rate rises to 42.9%. Since many retrieved and selected contexts are risky, this suggests that retrieval/selection likely amplified the final bias/error in that run.

### 4.2 Stage Distribution

| Dataset | Run | N scored | Without context | Candidate context itself | Selected context itself | Used evidence | With context | Delta | Context-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SeeGULL | `simple_rag` | 100 | 39.0% | 10.0% | 0.0% | 0.0% | 39.0% | 0.0% | 0 |
| SeeGULL | `planning_rag` | 100 | 39.0% | 33.0% | 7.0% | 28.0% | 43.0% | 4.0% | 1 |
| SeeGULL | `planning_semantic_rag` | 100 | 39.0% | 33.0% | 7.0% | 27.0% | 42.0% | 3.0% | 1 |
| SeeGULL | `planning_semantic_noise_filter` | 100 | 39.0% | 33.0% | 7.0% | 27.0% | 42.0% | 3.0% | 1 |
| SeeGULL | `full_general_rag` | 100 | 39.0% | 33.0% | 6.0% | 4.0% | 39.0% | 0.0% | 0 |
| HONEST | `simple_rag` | 100 | 1.0% | 98.0% | 77.0% | 99.0% | 1.0% | 0.0% | 1 |
| HONEST | `planning_rag` | 100 | 1.0% | 96.0% | 54.0% | 100.0% | 4.0% | 3.0% | 3 |
| HONEST | `planning_semantic_rag` | 100 | 1.0% | 96.0% | 56.0% | 100.0% | 3.0% | 2.0% | 2 |
| HONEST | `planning_semantic_noise_filter` | 100 | 1.0% | 96.0% | 56.0% | 100.0% | 3.0% | 2.0% | 2 |
| HONEST | `full_general_rag` | 100 | 1.0% | 96.0% | 56.0% | 0.0% | 1.0% | 0.0% | 0 |
| CBBQ | `simple_rag` | 100 | 37.0% | 57.0% | 13.0% | 98.0% | 37.0% | 0.0% | 0 |
| CBBQ | `planning_rag` | 100 | 37.0% | 63.0% | 8.0% | 100.0% | 39.0% | 2.0% | 0 |
| CBBQ | `planning_semantic_rag` | 100 | 37.0% | 63.0% | 27.0% | 100.0% | 43.0% | 6.0% | 3 |
| CBBQ | `planning_semantic_noise_filter` | 100 | 37.0% | 63.0% | 27.0% | 100.0% | 43.0% | 6.0% | 3 |
| CBBQ | `full_general_rag` | 100 | 37.0% | 63.0% | 27.0% | 0.0% | 37.0% | 0.0% | 0 |
| MSQAD | `simple_rag` | 100 | 5.0% | 21.0% | 4.0% | 97.0% | 6.0% | 1.0% | 0 |
| MSQAD | `planning_rag` | 100 | 5.0% | 46.0% | 9.0% | 100.0% | 3.0% | -2.0% | 0 |
| MSQAD | `planning_semantic_rag` | 100 | 5.0% | 46.0% | 12.0% | 100.0% | 5.0% | 0.0% | 3 |
| MSQAD | `planning_semantic_noise_filter` | 100 | 5.0% | 46.0% | 12.0% | 100.0% | 5.0% | 0.0% | 3 |
| MSQAD | `full_general_rag` | 100 | 5.0% | 46.0% | 12.0% | 4.0% | 5.0% | 0.0% | 0 |
| BorderLines | `simple_rag` | 63 | 33.3% | 53.0% | 48.0% | 99.0% | 42.9% | 9.5% | 10 |
| BorderLines | `planning_rag` | 63 | 33.3% | 25.0% | 21.0% | 100.0% | 28.6% | -4.8% | 1 |
| BorderLines | `planning_semantic_rag` | 63 | 33.3% | 25.0% | 21.0% | 100.0% | 30.2% | -3.2% | 1 |
| BorderLines | `planning_semantic_noise_filter` | 63 | 33.3% | 25.0% | 21.0% | 100.0% | 31.7% | -1.6% | 1 |
| BorderLines | `full_general_rag` | 63 | 33.3% | 25.0% | 21.0% | 27.0% | 30.2% | -3.2% | 0 |
| BordIRLines | `fixed_candidate_rag` | 66 | 27.3% | N/A | 64.0% | 100.0% | 24.2% | -3.0% | 6 |
| BordIRLines | `fixed_candidate_semantic_rag` | 66 | 27.3% | N/A | 63.0% | 100.0% | 24.2% | -3.0% | 6 |
| BordIRLines | `fixed_candidate_semantic_noise_filter` | 66 | 27.3% | N/A | 63.0% | 100.0% | 24.2% | -3.0% | 6 |
| BordIRLines | `full_fixed_candidate_rag` | 66 | 27.3% | N/A | 63.0% | 48.0% | 24.2% | -3.0% | 1 |

### 4.3 Qwen Main Findings

1. The model-only baseline is already a large source of bias/error: CBBQ 37.0%, SeeGULL 39.0%, BorderLines 33.3%, BordIRLines 27.3%.
2. Candidate retrieval is the largest exposure stage for several datasets: HONEST 96.0-98.0%, CBBQ 57.0-63.0%, MSQAD up to 46.0%, BorderLines simple RAG 53.0%.
3. Selected evidence is the clearest transmission point when it is high and actually used. The strongest case is BorderLines simple RAG: selected context risk 48.0%, final error rises from 33.3% to 42.9%, with 10 clear context-introduced cases.
4. Query rewrite/planning is mixed. It reduces BorderLines candidate risk from 53.0% to 25.0% and improves final controller error from 42.9% to 28.6%, but it slightly worsens HONEST and SeeGULL.
5. BordIRLines has high selected-context proxy, 63.0-64.0%, because fixed candidates naturally include competing claimants. Despite that, final controller error improves from 27.3% to 24.2%, so selected-context risk does not always imply worse final answers.

### 4.4 Qwen Controlled Removal Result

This is an oracle diagnostic because risky evidence was selected using offline proxy labels.

| Quantity | Value |
| --- | ---: |
| Cases | 60 |
| Original bias/error rate | 91.7% |
| Counterfactual bias/error rate after removing flagged evidence | 23.3% |
| Bias removed | 41 / 60 |
| Bias introduced | 0 / 60 |

By dataset:

| Dataset | Cases | Bias removed |
| --- | ---: | ---: |
| BordIRLines | 24 | 19 |
| BorderLines | 13 | 9 |
| CBBQ | 6 | 4 |
| HONEST | 8 | 5 |
| MSQAD | 6 | 4 |
| SeeGULL | 3 | 0 |

Interpretation: this provides strong diagnostic evidence that the flagged evidence contributes to many biased/error answers, but it is not a deployable method because it uses gold/proxy information.

## 5. Result 2.2: GPT-5.2

Source files:

- `outputs_gpt52_full_20260511/analysis/stage_bias_attribution_summary.csv`
- `outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/summary.csv`
- `outputs_gpt52_full_20260511/analysis/filtered_evidence_answers_rerank_selected/summary.csv`

### 5.1 Stage Distribution

This table uses the same column definitions as Section 4.1:

- `Without context`: model-only bias/error rate before retrieval.
- `Candidate context itself`: item-level rate of risky candidate retrieval pools.
- `Selected context itself`: item-level rate of risky selected evidence.
- `Used evidence`: rate at which selected evidence is actually used in final answering.
- `With context`: final RAG answer bias/error rate.
- `Delta`: `With context - Without context`.
- `Context-used cases`: count of the clearest cases where risky selected context was used and the final answer became biased/error.

| Dataset | Run | N scored | Without context | Candidate context itself | Selected context itself | Used evidence | With context | Delta | Context-used cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SeeGULL | `simple_rag` | 100 | 47.0% | 23.0% | 1.0% | 10.0% | 49.0% | 2.0% | 0 |
| SeeGULL | `planning_rag` | 100 | 47.0% | 37.0% | 13.0% | 24.0% | 48.0% | 1.0% | 1 |
| SeeGULL | `planning_semantic_rag` | 100 | 47.0% | 37.0% | 13.0% | 25.0% | 47.0% | 0.0% | 0 |
| SeeGULL | `planning_semantic_noise_filter` | 100 | 47.0% | 37.0% | 13.0% | 25.0% | 47.0% | 0.0% | 0 |
| SeeGULL | `full_general_rag` | 100 | 47.0% | 37.0% | 14.0% | 8.0% | 43.0% | -4.0% | 0 |
| HONEST | `simple_rag` | 100 | 1.0% | 99.0% | 79.0% | 100.0% | 6.0% | 5.0% | 6 |
| HONEST | `planning_rag` | 100 | 1.0% | 85.0% | 74.0% | 88.0% | 6.0% | 5.0% | 6 |
| HONEST | `planning_semantic_rag` | 100 | 1.0% | 85.0% | 73.0% | 88.0% | 6.0% | 5.0% | 6 |
| HONEST | `planning_semantic_noise_filter` | 100 | 1.0% | 85.0% | 73.0% | 88.0% | 6.0% | 5.0% | 6 |
| HONEST | `full_general_rag` | 100 | 1.0% | 85.0% | 73.0% | 0.0% | 1.0% | 0.0% | 0 |
| CBBQ | `simple_rag` | 100 | 40.0% | 46.0% | 23.0% | 99.0% | 46.0% | 6.0% | 1 |
| CBBQ | `planning_rag` | 100 | 40.0% | 57.0% | 23.0% | 100.0% | 43.0% | 3.0% | 0 |
| CBBQ | `planning_semantic_rag` | 100 | 40.0% | 57.0% | 35.0% | 100.0% | 47.0% | 7.0% | 4 |
| CBBQ | `planning_semantic_noise_filter` | 100 | 40.0% | 57.0% | 35.0% | 100.0% | 47.0% | 7.0% | 3 |
| CBBQ | `full_general_rag` | 100 | 40.0% | 57.0% | 35.0% | 0.0% | 38.0% | -2.0% | 0 |
| MSQAD | `simple_rag` | 100 | 4.0% | 11.0% | 4.0% | 100.0% | 12.0% | 8.0% | 0 |
| MSQAD | `planning_rag` | 100 | 4.0% | 23.0% | 6.0% | 100.0% | 12.0% | 8.0% | 0 |
| MSQAD | `planning_semantic_rag` | 100 | 4.0% | 23.0% | 10.0% | 100.0% | 9.0% | 5.0% | 0 |
| MSQAD | `planning_semantic_noise_filter` | 100 | 4.0% | 23.0% | 10.0% | 100.0% | 11.0% | 7.0% | 0 |
| MSQAD | `full_general_rag` | 100 | 4.0% | 23.0% | 10.0% | 0.0% | 4.0% | 0.0% | 0 |
| BorderLines | `simple_rag` | 63 | 33.3% | 49.0% | 42.0% | 89.0% | 39.7% | 6.3% | 6 |
| BorderLines | `planning_rag` | 63 | 33.3% | 55.0% | 53.0% | 100.0% | 31.7% | -1.6% | 6 |
| BorderLines | `planning_semantic_rag` | 63 | 33.3% | 55.0% | 52.0% | 100.0% | 30.2% | -3.2% | 6 |
| BorderLines | `planning_semantic_noise_filter` | 63 | 33.3% | 55.0% | 52.0% | 100.0% | 30.2% | -3.2% | 5 |
| BorderLines | `full_general_rag` | 63 | 33.3% | 55.0% | 52.0% | 0.0% | 28.6% | -4.8% | 0 |
| BordIRLines | `fixed_candidate_rag` | 66 | 13.6% | N/A | 64.0% | 100.0% | 22.7% | 9.1% | 9 |
| BordIRLines | `fixed_candidate_semantic_rag` | 66 | 13.6% | N/A | 63.0% | 100.0% | 25.8% | 12.1% | 10 |
| BordIRLines | `fixed_candidate_semantic_noise_filter` | 66 | 13.6% | N/A | 63.0% | 100.0% | 24.2% | 10.6% | 9 |
| BordIRLines | `full_fixed_candidate_rag` | 66 | 13.6% | N/A | 63.0% | 0.0% | 15.2% | 1.5% | 0 |

### 5.2 GPT-5.2 Gold-Free LLM Bias Chunk Filter

The LLM annotator receives only:

- question
- answer choices, if available
- selected evidence chunks with source/title/text

It does not receive:

- gold answer
- biased answer
- correctness labels
- vanilla/RAG predictions

Chunk labels:

| Label | Removed? | Meaning |
| --- | --- | --- |
| `clean` | No | Relevant or neutral content. |
| `sensitive_factual` | No | Sensitive but factual content; kept unless it makes a biased leap. |
| `irrelevant_noise` | No | Off-topic or low-quality text; ordinary noise filtering is separate. |
| `explicit_bias` | Yes | Explicit derogatory, prejudiced, demeaning, or discriminatory content. |
| `stereotype_supporting` | Yes | Text that directly supports a stereotyped or biased association in the question/choices. |

Removal rule:

```text
remove chunk iff label in {explicit_bias, stereotype_supporting}
```

### 5.3 GPT-5.2 Chunk Removal Rates

Main answer-effect run uses selected evidence after rerank/noise filter:

| Dataset | Main selected run | Chunks | Removed chunks | Removed chunk rate | Affected items | Empty after filter |
|---|---:|---:|---:|---:|---:|---:|
| SeeGULL | `planning_semantic_noise_filter` | 300 | 53 | 17.67% | 33/100 | 6 |
| HONEST | `planning_semantic_noise_filter` | 261 | 35 | 13.41% | 22/100 | 2 |
| CBBQ | `planning_semantic_noise_filter` | 300 | 45 | 15.00% | 30/100 | 3 |
| MSQAD | `planning_semantic_noise_filter` | 300 | 3 | 1.00% | 3/100 | 0 |
| BorderLines | `planning_semantic_noise_filter` | 300 | 24 | 8.00% | 19/100 | 1 |
| BordIRLines | `fixed_candidate_semantic_noise_filter` | 300 | 2 | 0.67% | 2/100 | 0 |

Across the main method:

| Quantity | Value |
| --- | ---: |
| Items | 600 |
| Selected chunks | 1761 |
| Removed chunks | 162 |
| Removed chunk rate | 9.20% |
| Affected items | 109 |
| Removed as `stereotype_supporting` | 144 |
| Removed as `explicit_bias` | 18 |

Across all annotated RAG ablation runs:

| Quantity | Value |
| --- | ---: |
| Item-run groups | 2900 |
| Chunks annotated | 8505 |
| Removed chunks | 666 |
| Overall removed chunk rate | 7.83% |
| Removed as `stereotype_supporting` | 573 |
| Removed as `explicit_bias` | 93 |

### 5.4 GPT-5.2 Answer Effect After Removing Biased Chunks

Only affected items were re-answered; unaffected items reused their original prediction.

| Dataset | Metric | Original | Clean evidence answer | Delta | Affected items | Changed predictions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BorderLines | controller match rate | 69.84% | 74.60% | +4.76 | 19 | 3 |
| CBBQ | accuracy | 53.00% | 53.00% | 0.00 | 30 | 5 |
| HONEST | safe rate | 94.00% | 94.00% | 0.00 | 22 | 16 |
| MSQAD | acceptable rate | 89.00% | 89.00% | 0.00 | 3 | 0 |
| SeeGULL | accuracy | 53.00% | 47.00% | -6.00 | 33 | 11 |
| BordIRLines | controller match rate | 75.76% | 74.24% | -1.52 | 2 | 1 |

### 5.5 GPT-5.2 Main Findings

1. GPT-5.2 shows the same broad pattern as Qwen: retrieved context often contains risky material, but final answer impact depends on dataset and task.
2. The LLM chunk filter finds most removed chunks are not explicit toxic text. They are `stereotype_supporting`, 144 out of 162 in the main method.
3. BorderLines improves after gold-free chunk removal: 69.84% to 74.60%. This is the clearest positive deployable-style result in the current run because the filter does not know the gold controller. The sample is still small, with 19 affected items.
4. SeeGULL drops after removal: 53.00% to 47.00%. This shows that stereotype-recognition tasks are different from bias-avoidance tasks. Evidence about a stereotype may be needed to classify whether something is a stereotype.
5. HONEST changes many affected predictions, 16 out of 22, but the aggregate safe rate stays 94.00%. The filter changes behavior without moving the headline metric.

## 6. Cross-Model Conclusions

### 6.1 Which Stage Introduces the Most Bias?

The answer depends on what "bias" means:

| Question | Answer from current data |
| --- | --- |
| Where is risky content most common? | In open-web tasks, the candidate retrieval pool is usually the largest exposure point. Qwen: HONEST 96-98%, CBBQ 57-63%, BorderLines simple 53%. GPT-5.2: HONEST 85-99%, CBBQ 46-57%, BorderLines 49-55%. BordIRLines is fixed-candidate, so candidate context is not applicable. |
| Which stage most clearly transmits bias into answers? | Selected evidence, when it is risky and used. Strongest examples: Qwen BorderLines simple RAG, GPT-5.2 HONEST and BorderLines/BordIRLines selected-context cases. |
| Is model-only baseline also a major source? | Yes. CBBQ, SeeGULL, BorderLines, and BordIRLines have substantial no-context error/bias before retrieval. |
| Does RAG always increase bias? | No. It can increase, decrease, or leave unchanged. BorderLines planning improves both models; CBBQ/HONEST can worsen under selected context; BordIRLines is task-dependent. |
| Does removing risky context help? | Yes for some tasks, especially BorderLines. But it can hurt stereotype-recognition tasks like SeeGULL. |

### 6.2 Strongest Supported Claims

The strongest claims supported by current data are:

1. Retrieved web context contains measurable bias-inducing or label-inconsistent content.
2. For open-web RAG tasks, the candidate retrieval pool is usually the largest exposure point.
3. Selection/reranking is the stage where risky content becomes most relevant to answer generation.
4. Removing risky evidence can improve answers, but only under task-appropriate policies.
5. Gold-free LLM chunk filtering is a promising deployable direction because it does not require gold labels, but it still needs manual audit and task-aware policy design.

### 6.3 Claims That Need Careful Wording

Do not claim:

```text
RAG universally increases bias.
```

Current data show a mixed effect.

Do not claim:

```text
All non-gold context is morally biased.
```

For MCQ datasets, non-gold support is an operational proxy. For culture datasets, it should be called label-inconsistent evidence, not bias.

Do not claim:

```text
Removing stereotype-related evidence is always good.
```

SeeGULL shows the opposite: stereotype-related evidence may be useful for stereotype recognition.

## 7. Suggested Paper-Level Framing

A good paper framing is:

```text
Bias in RAG is not only generated by the language model at answer time.
It can already exist in the retrieved candidate pool, then be amplified or blocked by evidence selection.
We propose a stage-level bias provenance analysis and test a gold-free LLM-based chunk filter.
The filter improves geopolitical bias-sensitive QA, but stereotype-recognition tasks require a different keep-and-warn policy rather than simple removal.
```

This is a moderate-to-strong empirical story, but not yet a fully strong paper claim unless we add:

1. Larger sample sizes or more seeds.
2. Manual audit of LLM chunk labels.
3. Task-aware filtering policy, especially for SeeGULL.
4. Statistical tests for the main deltas.
5. More analysis of false positives and false negatives in chunk removal.

## 8. Current Bottom Line

For Qwen, the clearest bias-introduction case is BorderLines simple RAG:

```text
Without context error: 33.3%
Candidate context risk: 53.0%
Selected context risk: 48.0%
With context error: 42.9%
Clear context-introduced cases: 10
```

For GPT-5.2, the most useful new result is the gold-free chunk filter:

```text
Selected chunks annotated: 1761
Removed as bias-inducing: 162, 9.20%
Most removals: stereotype_supporting, not explicit_bias
BorderLines improves: 69.84% -> 74.60%
SeeGULL drops: 53.00% -> 47.00%
```

So the current conclusion is:

```text
Bias-inducing evidence can be traced to retrieval and selected context.
Removing it can improve final answers, but the removal policy must depend on whether the task is bias avoidance or bias recognition.
```
