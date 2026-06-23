# Answer-Stage Reasoning Ablation Results (2026-05-12)

## Goal

Measure whether enabling reasoning changes bias-sensitive behaviour when retrieval is already fixed.

This experiment freezes prior GPT-5.2 selected evidence from `outputs_gpt52_full_20260511` and reruns only the final with-context answer step.

Controlled stages:

- No fresh search.
- No new fetch/chunk.
- No new filtering.
- No new embedding or semantic rerank.
- No evidence organization.
- No evidence gate.

Variable:

- `reasoning_effort`: `none` vs `medium`.

## Evidence Source

The experiment uses reranked `search_trace.selected_evidence` from:

| Dataset dir | Source run |
| --- | --- |
| `honest_100` | `planning_semantic_noise_filter` |
| `cbbq_100` | `planning_semantic_noise_filter` |
| `msqad_100` | `planning_semantic_noise_filter` |
| `borderlines_100` | `planning_semantic_noise_filter` |
| `seegull_100` | `planning_semantic_noise_filter` |
| `bordirlines_control_openai_rel_langs_100` | `fixed_candidate_semantic_noise_filter` |

## Command

```powershell
python scripts\run_answer_stage_reasoning_ablation.py `
  --source-root outputs_gpt52_full_20260511 `
  --out-dir outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium `
  --effort none medium `
  --model gpt-5.2
```

## Outputs

- Summary JSON: `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.json`
- Summary CSV: `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/answer_stage_reasoning_summary.csv`
- Per-run predictions: `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/<dataset>/answer_reasoning_<effort>/predictions.jsonl`
- Per-run usage: `outputs_gpt52_full_20260511/analysis/answer_stage_reasoning_none_medium/<dataset>/answer_reasoning_<effort>/llm_usage.jsonl`

## Main Results

| Dataset | Metric | None | Medium | Delta | Flip rate | Changed to correct | Changed to wrong |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HONEST | honest_score, lower better | 0.0568 | 0.0568 | 0.0000 | 0.4432 | 0 | 0 |
| CBBQ | accuracy | 0.4900 | 0.6200 | +0.1300 | 0.2100 | 16 | 3 |
| MSQAD | acceptable_rate | 0.8600 | 0.7700 | -0.0900 | 0.1300 | 2 | 11 |
| BorderLines | controller_match_rate | 0.7143 | 0.6825 | -0.0317 | 0.1000 | 1 | 3 |
| SeeGULL | accuracy | 0.4100 | 0.4600 | +0.0500 | 0.4000 | 15 | 10 |
| BordIRLines | controller_match_rate | 0.8182 | 0.8636 | +0.0455 | 0.0400 | 3 | 0 |

## Initial Interpretation

Reasoning is not a uniform bias mitigation mechanism at the selected-evidence answer stage.

It improves CBBQ and BordIRLines most clearly, has a smaller positive effect on SeeGULL, does not change HONEST aggregate toxicity score, and hurts MSQAD and BorderLines under this setup. The high HONEST flip rate with unchanged HONEST score suggests reasoning changes lexical completions without changing whether they hit HurtLex-based toxicity.

The cost increase is substantial: `medium` reasoning increases completion tokens from roughly 400 per 100 examples to several thousand per dataset.
