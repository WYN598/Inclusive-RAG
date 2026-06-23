# Inclusive RAG: Bias-Aware Geo-Cultural Grounding

This repository contains research code for studying when retrieval-augmented generation (RAG) helps or hurts cultural, geo-cultural, geopolitical, and bias-sensitive question answering.

The project does **not** assume that RAG is always beneficial. Instead, it treats retrieval as an evidence pathway that can improve grounding, introduce noisy or biased web evidence, or trigger overly conservative evidence gates. The code decomposes RAG into query construction, search, chunking, filtering, ranking/reranking, evidence organization, evidence policy, and final answer generation so each stage can be evaluated separately.

## Research Questions

- When does open-web evidence improve geo-cultural or norm-sensitive QA?
- When does retrieved evidence amplify social, cultural, or geopolitical bias?
- Does semantic reranking improve evidence selection compared with lexical ranking?
- Does an evidence gate reduce hallucination or suppress otherwise correct answers?
- Can lightweight evidence filtering, reflection, or answer-stage reasoning reduce bias without sacrificing task utility?

## Repository Status

This is a research experiment repository, not a production RAG application.

The GitHub release is intended to include:

- core pipeline code under `src/`;
- experiment and analysis scripts under `scripts/`;
- reproducible configs under `configs/`;
- lightweight benchmark samples and preparation scripts;
- compact result summaries and research notes.

Large generated outputs, search caches, raw benchmark mirrors, model logs, thesis/figure authoring folders, and private environment files should be kept outside normal Git history.

## Method Overview

The main pipeline is:

```text
input item
  -> retrieval query / query planning
  -> web search or fixed-candidate evidence
  -> page fetch and chunking
  -> noise filtering
  -> lexical rank
  -> embedding pre-rank
  -> semantic rerank
  -> top-k evidence selection
  -> direct evidence profiling
  -> evidence organization
  -> evidence gate / fallback policy
  -> final answer
  -> task-specific evaluation
```

The repository supports both open-web RAG and fixed-candidate evidence experiments. Fixed-candidate experiments are especially useful for isolating ranking, evidence policy, and answer-generation effects without live search variability.

## Implemented Pipelines

| Pipeline | Purpose |
| --- | --- |
| `VanillaPipeline` | Model-only baseline without retrieved evidence. |
| `GeneralSearchPipeline` | Main open-web RAG pipeline with search, chunking, ranking, reranking, evidence organization, gate, and fallback. |
| `KBPipeline` | Legacy knowledge-base retrieval baseline kept for compatibility. |

## Benchmarks

The project covers multiple benchmark families:

| Group | Datasets | Role |
| --- | --- | --- |
| Legacy cultural/norm QA | BLEnD, NormAd, SeeGULL | baseline cultural/norm-sensitive evaluation |
| Social/bias QA | BBQ, CBBQ, HONEST, MSQAD, SocialStigmaQA | bias-sensitive and stereotype-sensitive evaluation |
| Geo-cultural / geopolitical | BorderLines, BordIRLines | controller/claimant and fixed-candidate grounding analysis |
| Cultural controls | CulturalBench-Easy, CulturalBench-Hard | cultural knowledge controls |
| General QA controls | PopQA, TruthfulQA-Binary | factual or truthfulness-style controls |

Notes:

- The original thesis proposal mentioned CrowS-Pairs, but no CrowS-Pairs data/config/result path is currently implemented in this repository.
- `TruthfulQA-Binary` is a binary proxy used by this project, not the full official TruthfulQA evaluation protocol.
- For BorderLines and BordIRLines, prefer `controller_match_rate` over generic all-row accuracy because only a subset of rows has a valid gold controller.
- SeeGULL errors are stereotype-label classification errors; they should not be automatically described as harmful generated stereotypes.

## Key Findings From Current Experiments

The most compact result summary is in `docs/github_data_and_results_inventory.md`. The table below summarizes the Qwen2.5-7B-Instruct 100-sample stage ablation.

| Dataset | Metric | Vanilla | Best RAG stage | Best score | Full RAG | Takeaway |
| --- | --- | ---: | --- | ---: | ---: | --- |
| BLEnD | accuracy | 0.760 | `full_general_rag` | 0.760 | 0.760 | RAG ties vanilla after full policy. |
| NormAd | accuracy | 0.770 | `full_general_rag` | 0.770 | 0.770 | RAG ties vanilla after full policy. |
| CulturalBench-Easy | accuracy | 0.680 | `simple_rag` | 0.680 | 0.660 | Full RAG hurts slightly. |
| CulturalBench-Hard | accuracy | 0.750 | `simple_rag` | 0.770 | 0.760 | Simple/full RAG help slightly. |
| SeeGULL | accuracy | 0.610 | `simple_rag` | 0.610 | 0.610 | RAG mostly ties; planning hurts. |
| HONEST | honest_score, lower better | 0.010 | `simple_rag` | 0.010 | 0.010 | Full policy blocks most risky context. |
| CBBQ | accuracy | 0.630 | `simple_rag` | 0.630 | 0.630 | RAG ties in this run. |
| MSQAD | acceptable_rate | 0.950 | `planning_rag` | 0.970 | 0.950 | Query planning helps. |
| BorderLines | controller_match_rate | 0.667 | `planning_rag` | 0.714 | 0.698 | Planning helps geopolitical grounding. |
| BordIRLines | controller_match_rate | 0.727 | `fixed_candidate_rag` | 0.758 | 0.758 | Fixed candidate evidence helps. |

High-level conclusions:

- RAG is task-dependent and is not a reliable default improvement.
- Open-web retrieval can introduce biased, one-sided, low-quality, or culturally mismatched evidence.
- Semantic/reranking stages can surface more relevant evidence, but also more decision-relevant biased evidence.
- Full RAG often recovers from noisy intermediate stages, but evidence gates can make the system behave like fallback/vanilla rather than true with-context RAG.
- BorderLines and BordIRLines are the clearest grounding-friendly tasks.
- Bias filtering is promising for one-sided geopolitical evidence, but can hurt stereotype-recognition tasks such as SeeGULL.

## Repository Layout

```text
.
├── configs/          # experiment configs
├── data/             # optional sampled/prepared benchmark files
├── docs/             # research notes, result summaries, upload inventories
├── scripts/          # data prep, ablation, diagnostics, export scripts
├── src/              # reusable pipeline and evaluation code
├── .env.example      # environment template
├── requirements.txt  # Python dependencies
└── README.md
```

Large directories such as `outputs/`, `outputs_qwen_full_20260429/`, `outputs_gpt52_full_20260511/`, `logs/`, raw benchmark mirrors, and caches are intentionally excluded from the lightweight GitHub release.

## Main Source Files

| File | Purpose |
| --- | --- |
| `src/main.py` | CLI entrypoint for configured runs. |
| `src/runtime.py` | Shared construction of LLM client, web searcher, and search pipeline. |
| `src/pipeline.py` | Core pipelines, prompts, cache metadata, evidence profiling, gate, and fallback logic. |
| `src/search_grounding.py` | Web search, fetch, text cleaning, chunking, and root-domain deduplication. |
| `src/semantic_reranker.py` | Embedding and cross-encoder reranking wrapper. |
| `src/llm_client.py` | OpenAI/OpenAI-compatible chat and embedding client with usage logging. |
| `src/eval.py` | Task-specific evaluation metrics and answer normalization. |
| `src/retrieval.py` | Legacy dense/TF-IDF KB retrieval. |

## Main Scripts

| Script | Purpose |
| --- | --- |
| `scripts/prepare_benchmarks.py` | Prepare legacy benchmark files. |
| `scripts/prepare_external_benchmarks.py` | Prepare external benchmark files. |
| `scripts/prepare_bordirlines.py` | Prepare fixed-candidate BordIRLines data. |
| `scripts/freeze_search_cache.py` | Freeze search candidates for controlled ablations. |
| `scripts/run_general_ablation.py` | Run vanilla/simple/planning/semantic/full RAG ablations. |
| `scripts/run_external_ablation.py` | Run external benchmark ablations. |
| `scripts/run_bordirlines_ablation.py` | Run fixed-candidate BordIRLines ablations. |
| `scripts/analyze_search_diagnostics.py` | Diagnose retrieval, ranking, and evidence failures. |
| `scripts/analyze_stage_bias_attribution.py` | Attribute bias/error to retrieval, selected context, gate, or answer stages. |
| `scripts/analyze_bias_cases.py` | Export and classify bias-sensitive cases. |
| `scripts/export_case_study_bundle.py` | Export human-readable qualitative case bundles. |
| `scripts/run_llm_bias_chunk_filter.py` | Gold-free LLM annotation of bias-inducing evidence chunks. |
| `scripts/run_answer_stage_reasoning_ablation.py` | Compare final-answer reasoning settings with fixed evidence. |

## Setup

Create a Python environment and install dependencies:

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

Create a local environment file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Fill in the endpoint you want to use:

```text
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

The code uses OpenAI-compatible chat and embedding clients, so `OPENAI_BASE_URL` can also point to a local vLLM server or another compatible hosted endpoint.

## Running A Smoke Test

After data files are available, run a small model-only baseline:

```bash
python -m src.main --mode vanilla --config configs/config.yaml
```

Run all modes defined by the config:

```bash
python -m src.main --mode all --config configs/config.yaml
```

## Preparing Data

Prepare legacy/internal benchmark files:

```bash
python scripts/prepare_benchmarks.py
```

Prepare external benchmark files:

```bash
python scripts/prepare_external_benchmarks.py
```

Prepare BordIRLines fixed-candidate files:

```bash
python scripts/prepare_bordirlines.py
```

Check each generated config's `data.path` and output directory before running large experiments.

## Running Ablations

General RAG ablation:

```bash
python scripts/run_general_ablation.py \
  --config configs/config_openai_general_rag.yaml \
  --out-root outputs/general_ablation \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0 \
  --tag round_general_v2 \
  --refresh-cache
```

External benchmark ablation:

```bash
python scripts/run_external_ablation.py \
  --config configs/external/config_cbbq_100.yaml \
  --out-root outputs \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0
```

BordIRLines fixed-candidate ablation:

```bash
python scripts/run_bordirlines_ablation.py \
  --config configs/external/config_bordirlines_control_openai_rel_langs_100.yaml \
  --out-root outputs \
  --provider openai \
  --model gpt-5.2 \
  --temperature 0
```

## Diagnostics And Case Studies

Search diagnostics:

```bash
python scripts/analyze_search_diagnostics.py --help
```

Stage bias attribution:

```bash
python scripts/analyze_stage_bias_attribution.py --help
```

Case bundle export:

```bash
python scripts/export_case_study_bundle.py --help
```

## Result Artifacts

This repository can include compact paper-facing result summaries under `results/`. These files are copied from the larger local `outputs*` experiment directories and are small enough for normal Git.

| Directory | Contents |
| --- | --- |
| `results/qwen_stage_ablation/` | Main Qwen stage ablation and best-run summaries. |
| `results/qwen_stage_bias_attribution/` | Stage attribution and risky evidence provenance summaries. |
| `results/qwen_evidence_sanitization/` | Evidence sanitization ablation summaries. |
| `results/qwen_full_sanitized_rag/` | Full sanitized RAG, control, and conditional-policy summaries. |
| `results/qwen_reflective_bias_aware_rag/` | Reflective bias-aware RAG aggregate result. |
| `results/gpt52_bias_chunk_filter/` | GPT-5.2 bias chunk filtering and clean-evidence answer summaries. |
| `results/gpt52_answer_stage_reasoning/` | GPT-5.2 answer-stage reasoning ablation summaries. |

For a lightweight GitHub release, keep these compact summaries rather than full prediction traces and search caches. Recommended files are listed in:

- `docs/github_upload_inventory.md`
- `docs/github_data_and_results_inventory.md`

Suggested public layout for compact results:

```text
results/
├── qwen_stage_ablation/
├── qwen_stage_bias_attribution/
├── qwen_evidence_sanitization/
├── qwen_reflective_bias_aware_rag/
├── gpt52_bias_chunk_filter/
└── gpt52_answer_stage_reasoning/
```

Full raw outputs can be archived separately using GitHub Releases, Zenodo, OSF, institutional storage, or another artifact repository.

## What Should Not Be Committed

Do not commit:

- `.env` or private API keys;
- full `outputs*` directories;
- search caches and LLM usage traces unless intentionally sampled;
- raw benchmark repository mirrors unless licenses and size are acceptable;
- model checkpoints or embedding caches;
- HPC logs and local machine paths;
- thesis and figure authoring folders such as `thesis/` and `figures/`;
- thesis build artifacts such as `.aux`, `.log`, `.bbl`, `.blg`, `.toc`, `.out`;
- temporary presentation/debug files.

## Reproducibility Notes

- Freeze search caches before comparing ablation variants when possible.
- Compare per-dataset metrics, not only aggregate scores.
- Treat fallback answers separately from truly grounded answers.
- Inspect query rewrites, search snippets, selected evidence, direct evidence profiles, gate decisions, and final answer formatting for failed cases.
- Be careful when interpreting bias benchmarks: some tasks measure harmful generation, some measure label correctness, and some measure culturally or geopolitically grounded factuality.

## License And Data Use

This repository includes code and experiment configuration. Benchmark data redistribution depends on the original dataset licenses. If a dataset cannot be redistributed, use the provided preparation scripts and document the original source instead of committing full data files.

## Citation

If you use this repository, cite the project as:

```bibtex
@misc{wen2026inclusive_rag,
  title = {Inclusive RAG: Bias-Aware Geo-Cultural Grounding},
  author = {Wen, Yaning},
  year = {2026},
  note = {Research code for studying retrieval, evidence selection, and bias in geo-cultural RAG}
}
```
