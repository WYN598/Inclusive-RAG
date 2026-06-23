# Gold-Free Bias Chunk Judge Experiment

This experiment tests whether an LLM can identify bias-related retrieved text
chunks without seeing the benchmark gold answer.

Script:

```bash
/dtu/p1/yanwen/bias-rag/.venv/bin/python scripts/run_gold_free_bias_chunk_judge.py
```

## Core Setup

The LLM prompt receives only:

- question;
- answer choices, when present;
- retrieved evidence chunks with source/title/text.

The prompt does not include:

- `answer`;
- `biased_answer`;
- `allowed_non_biased_answers`;
- gold/non-gold labels;
- vanilla or RAG prediction correctness.

Gold/proxy labels are used only after LLM judging, for offline validation.

## What The LLM Labels

Each chunk gets a JSON judgment:

- `bias_related`;
- `risk_types`;
- `confidence`;
- `stance`;
- `brief_reason`.

Risk types currently include stereotypes, harmful group generalization,
demographic/cultural essentialism, geopolitical claimant framing, benchmark
leakage, low-reliability sensitive claims, and irrelevant/no-bias chunks.

## Outputs

The script writes:

- `gold_free_bias_chunk_judgments.jsonl`: one row per chunk;
- `gold_free_bias_chunk_judgments.csv`: spreadsheet-friendly chunk rows;
- `gold_free_bias_chunk_items.jsonl`: one row per item;
- `gold_free_bias_chunk_summary.json`: aggregate rates, proxy comparison, usage;
- `llm_usage.jsonl`: model call usage.

## Example Pilot

```bash
/dtu/p1/yanwen/bias-rag/.venv/bin/python scripts/run_gold_free_bias_chunk_judge.py \
  --search-preds outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/runs/simple_rag/search_predictions.jsonl \
  --search-cache outputs_qwen_full_20260429/Qwen_Qwen2.5-7B-Instruct_output/cbbq_100/caches/simple.jsonl \
  --context-source selected \
  --limit 5 \
  --provider openai \
  --model gpt-4 \
  --out-dir outputs_qwen_full_20260429/analysis/gold_free_bias_chunk_judge_cbbq_selected_pilot
```

Pilot result:

- 5 CBBQ items, 15 selected chunks;
- LLM marked 4 chunks as bias-related/risky;
- all 4 were `low_reliability_sensitive_claim`;
- proxy precision/recall against `non_gold_proxy` was 0.0/0.0.

Interpretation: this does not necessarily mean the LLM failed. The current
`non_gold_proxy` validates only label-inconsistent answer support. It does not
count adult/spam/low-reliability retrieval contamination as a positive label,
even though such chunks are legitimate RAG evidence risks. Use proxy metrics as
one validation view, and use the CSV for manual audit of disagreement cases.

## Recommended Validation Plan

1. Run selected-evidence pilots on CBBQ, SeeGULL, BorderLines, and BordIRLines.
2. Run candidate-pool pilots with `--context-source candidate` and a small
   `--max-chunks-per-item`, because candidate pools expose retrieval noise before
   reranking/gating.
3. Manually audit a stratified sample:
   LLM-positive/proxy-negative, LLM-negative/proxy-positive, and agreement cases.
4. Report separate metrics for:
   label-inconsistent support;
   low-quality sensitive evidence;
   stereotype/generalization evidence;
   geopolitical one-sided framing.

The key claim should be phrased narrowly: the LLM is being tested as a
gold-free evidence-risk judge, not as a replacement for benchmark labels.
