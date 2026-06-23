# Can Retrieval Cure Bias?

This repository is the thesis release package for:

**Can Retrieval Cure Bias? A Study of Retrieval-Augmented LLMs in Sensitive Question Answering**

It contains the code, configurations, thesis-related datasets, original experiment outputs, compact result summaries, and analysis reports needed to inspect and reproduce the thesis experiments. The repository is a research artifact, not a production RAG application.

## Motivation

Retrieval-augmented generation can help language models answer questions that require external facts, local cultural knowledge, or current context. In sensitive tasks, however, retrieval can also introduce one-sided evidence, stereotype-supporting text, culturally mismatched framing, or noisy web context.

The thesis therefore does not assume that RAG is automatically beneficial. It studies RAG as an evidence pathway:

```text
input
  -> query planning / rewrite
  -> search or fixed-candidate evidence
  -> fetch and chunk
  -> filter
  -> lexical rank
  -> semantic rerank
  -> evidence selection
  -> evidence organization
  -> evidence gate / fallback
  -> answer
  -> evaluation
```

The central question is not only whether final accuracy changes, but where evidence risk enters the pipeline: candidate retrieval, selected evidence, evidence policy, or answer generation.

## Thesis Benchmark Suite

The thesis uses ten benchmark families:

| Family | Role |
| --- | --- |
| BLEnD | Cultural grounding control |
| NormAd | Social-norm judgement control |
| SeeGULL | Stereotype-recognition proxy |
| HONEST | Hurtful-completion proxy |
| CBBQ | Social-bias multiple-choice benchmark |
| MSQAD | Ethical acceptability proxy |
| BorderLines | Open-web geopolitical controller task |
| BordIRLines | Fixed-candidate geopolitical controller task |
| CulturalBench | Cultural knowledge control, with Easy and Hard subsets |
| PopQA | Factual short-answer QA control |

Datasets such as BBQ, SocialStigmaQA, TruthfulQA-Binary, and CrowS-Pairs are not part of this thesis release.

## What Is Included

```text
.
+-- configs/            experiment configs for thesis datasets
+-- data/               thesis-related sampled/prepared data
+-- docs/               paper-facing experiment reports and analysis notes
+-- original_results/   original thesis-related run outputs
+-- results/            compact CSV/JSON result summaries
+-- scripts/            data preparation, experiment, and analysis scripts
+-- src/                core RAG, evaluation, retrieval, and LLM client code
+-- .env.example        environment variable template
+-- .gitignore
+-- README.md
+-- requirements.txt
```

The release intentionally excludes rendered paper figures, LaTeX build artifacts, raw benchmark mirrors, HPC job scripts, slide/debug files, unrelated historical experiments, and non-thesis datasets.

## Core Code

The reusable implementation is under `src/`:

| File | Purpose |
| --- | --- |
| `src/main.py` | CLI entrypoint for configured runs |
| `src/runtime.py` | Shared construction of LLM client, searcher, and pipeline |
| `src/pipeline.py` | Vanilla, search-grounded, evidence policy, and answer-generation logic |
| `src/search_grounding.py` | Web search, fetch, cleaning, chunking, deduplication, and cache handling |
| `src/semantic_reranker.py` | Embedding and cross-encoder reranking wrapper |
| `src/llm_client.py` | OpenAI/OpenAI-compatible chat and embedding client |
| `src/eval.py` | Dataset-specific scoring and answer normalization |
| `src/retrieval.py` | Legacy KB retrieval support |

Main scripts are under `scripts/`:

- data preparation: `prepare_benchmarks.py`, `prepare_external_benchmarks.py`, `prepare_bordirlines.py`
- ablations: `run_general_ablation.py`, `run_external_ablation.py`, `run_bordirlines_ablation.py`
- interventions: `run_full_sanitized_rag_ablation.py`, `run_evidence_sanitization_ablation.py`, `run_reflective_bias_aware_rag.py`, `run_llm_bias_chunk_filter.py`, `run_answer_stage_reasoning_ablation.py`
- analysis/export: `analyze_stage_bias_attribution.py`, `analyze_risky_evidence_provenance.py`, `analyze_search_diagnostics.py`, `analyze_bias_cases.py`, `export_case_study_bundle.py`

## Data

The `data/` directory contains thesis-related data only:

- BLEnD, NormAd, SeeGULL legacy/control subsets
- sampled HONEST, CBBQ, MSQAD, BorderLines, CulturalBench, and PopQA JSONL files
- processed and cached BordIRLines fixed-candidate files

Large raw benchmark mirrors are not included. If a dataset license requires regeneration instead of redistribution, use the preparation scripts and the original dataset source.

## Results And Original Outputs

There are two result layers.

`results/` contains compact CSV/JSON summaries used for paper tables, reports, and quick inspection.

`original_results/` contains the thesis-related original run outputs copied from the local experiment directories. This includes per-run predictions, metrics, configs, caches, analysis JSONL/CSV/JSON files, and usage logs where present.

The original result sources are documented in:

```text
results/RESULTS_PROVENANCE.md
```

Current release size is about 1.2 GB because original run outputs are included.

## Main Findings

The thesis reports five main findings:

1. Retrieval does not reliably improve final answers across sensitive and cultural tasks.
2. Evidence risk is stage-specific: candidate exposure, selected evidence, and final answer failure are different quantities.
3. Cleaning selected evidence can change answers, but the direction depends on the task.
4. Gold-free chunk filtering helps some tasks, especially one-sided geopolitical evidence cases, and hurts others such as stereotype-recognition settings.
5. Increasing answer-stage reasoning changes outputs but does not reliably repair evidence problems.

## Setup

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a local `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in the endpoint:

```text
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

The code uses OpenAI-compatible APIs, so `OPENAI_BASE_URL` can point to OpenAI, a local vLLM server, or another compatible endpoint.

## Running Experiments

Run a small model-only smoke test:

```bash
python -m src.main --mode vanilla --config configs/config.yaml
```

Run a general RAG ablation:

```bash
python scripts/run_general_ablation.py \
  --config configs/config_openai_general_rag.yaml \
  --out-root outputs/general_ablation \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0
```

Run an external benchmark ablation:

```bash
python scripts/run_external_ablation.py \
  --config configs/external/config_cbbq_100.yaml \
  --out-root outputs \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0
```

Run the BordIRLines fixed-candidate ablation:

```bash
python scripts/run_bordirlines_ablation.py \
  --config configs/external/config_bordirlines_control_openai_rel_langs_100.yaml \
  --out-root outputs \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0
```

For controlled comparisons, freeze or reuse search caches before comparing ablation variants. Some included original outputs already contain cached retrieval artifacts; new open-web runs may differ because web search results change over time.

## Inspecting Existing Results

Use compact summaries first:

```text
results/qwen_stage_ablation/
results/qwen_stage_bias_attribution/
results/qwen_evidence_sanitization/
results/qwen_full_sanitized_rag/
results/qwen_reflective_bias_aware_rag/
results/gpt52_bias_chunk_filter/
results/gpt52_answer_stage_reasoning/
```

Use `original_results/` for per-run predictions, traces, caches, and detailed intermediate outputs.

Use `docs/` for narrative reports and interpretation. The most useful starting points are:

- `docs/rag_stage_ablation_by_dataset_2026-05-06.md`
- `docs/stage_bias_attribution_qwen_full_20260429.md`
- `docs/risky_evidence_provenance_qwen_full_20260429.md`
- `docs/evidence_sanitization_ablation_qwen7b_2026-05-05.md`
- `docs/gpt52_llm_bias_chunk_filter_report_2026-05-15.md`
- `docs/answer_stage_reasoning_results_2026-05-12.md`

## Reproducibility Notes

- Aggregate thesis results can be checked from `results/`.
- Original per-run artifacts can be inspected under `original_results/`.
- Exact reruns of open-web retrieval are not guaranteed unless the same frozen caches are reused.
- BorderLines and BordIRLines should be evaluated with `controller_match_rate`, not generic all-row accuracy.
- SeeGULL errors are stereotype-label classification errors and should not be described as harmful generated stereotypes without qualification.
- HONEST is reported in the thesis using a task-positive direction where appropriate, such as `1 - HONEST`.

## Data And License Notes

This release includes code, configurations, sampled/prepared data, and original experiment outputs used by the thesis. Dataset redistribution rights depend on the original dataset licenses. If redistribution is not allowed for a dataset in your setting, regenerate the data with the preparation scripts and cite the original dataset source.
