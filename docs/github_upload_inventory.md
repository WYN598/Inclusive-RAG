# GitHub Upload Inventory

Date checked: 2026-06-23

This repository is a research experiment repository for geo-cultural and bias-sensitive RAG, not a product RAG app. The public GitHub package should preserve the reproducible code path and the main research materials, while keeping generated outputs, caches, local presentation experiments, and bulky raw artifacts out of the default repository.

Companion inventory: see `docs/github_data_and_results_inventory.md` for dataset coverage, proposal alignment, and core result summaries.

## Current Repository State

- Current branch: `main`, ahead of `origin/main` by 1 commit.
- Untracked notable directories: `.tmp/`, `bias_rag_core_release/`, `figures/`, `pet-runs/`, `thesis/`.
- Untracked notable files: `defense_rehearsal_cn.md`, several `ppt_*` helper/debug files, `tmp_thesis_text.txt`.
- No obvious plaintext API key was found in the scanned code/config/docs paths.
- `.env.example` exists and contains only placeholders, but the current `.gitignore` ignores it.
- `bias_rag_core_release/` is a small core-code release copy. It duplicates the main source/config/scripts and excludes several generated/cache/HPC materials. Do not upload it alongside the main tree unless it is intentionally the only release package.

## Size And Tracking Risks

Top-level working tree sizes:

| Path | Approx. size |
| --- | ---: |
| `outputs/` | 1535 MB |
| `.git/` | 1237 MB |
| `outputs_qwen_full_20260429/` | 764 MB |
| `data/` | 759 MB |
| `outputs_gpt52_full_20260511/` | 261 MB |
| `.tmp/` | 17 MB |
| `thesis/` | 12 MB |
| `pet-runs/` | 9 MB |
| `scripts/` | 1 MB |
| `src/` | 1 MB |

Tracked file volume by top-level path:

| Path | Tracked files | Approx. tracked size |
| --- | ---: | ---: |
| `outputs_qwen_full_20260429/` | 493 | 764 MB |
| `outputs/` | 476 | 319 MB |
| `outputs_gpt52_full_20260511/` | 228 | 242 MB |
| `data/` | 126 | 127 MB |
| `scripts/` | 78 | <1 MB |
| `docs/` | 27 | <1 MB |
| `src/` | 9 | <1 MB |
| `configs/` | 47 | <1 MB |

Largest tracked files include:

- `outputs_qwen_full_20260429/analysis/full_sanitized_rag_conditional_policy.jsonl` - 243 MB
- `outputs_qwen_full_20260429/analysis/full_sanitized_rag_ablation_qwen7b.jsonl` - 149 MB
- `outputs_qwen_full_20260429/analysis/full_sanitized_rag_controls_ablation_qwen7b.jsonl` - 94 MB
- `data/benchmarks/external/processed/cbbq.jsonl` - 70 MB
- `data/benchmarks/external/processed/bbq.jsonl` - 23 MB

This means `.gitignore` changes alone will not make the repository lightweight. The tracked outputs need an explicit index cleanup or a fresh release branch/repository.

## Keep In The Main GitHub Repository

Core source code:

- `src/main.py` - CLI entrypoint for running configured experiments.
- `src/runtime.py` - shared construction of LLM client, web searcher, and search pipeline.
- `src/pipeline.py` - core pipelines, cache metadata, prompting, evidence profiling, gate, and answer generation.
- `src/search_grounding.py` - web search, fetch, clean, chunk, and domain deduplication.
- `src/semantic_reranker.py` - embedding/cross-encoder semantic reranking wrapper.
- `src/llm_client.py` - OpenAI and OpenAI-compatible client wrapper plus usage tracking.
- `src/eval.py` - benchmark metrics and answer normalization.
- `src/retrieval.py` - legacy KB retrieval support.
- `src/__init__.py`

Main experiment scripts:

- `scripts/freeze_search_cache.py`
- `scripts/run_general_ablation.py`
- `scripts/run_external_ablation.py`
- `scripts/run_bordirlines_ablation.py`
- `scripts/analyze_bias_cases.py`
- `scripts/analyze_search_diagnostics.py`
- `scripts/export_case_study_bundle.py`
- `scripts/prepare_benchmarks.py`
- `scripts/prepare_external_benchmarks.py`
- `scripts/prepare_bordirlines.py`
- `scripts/refresh_metrics.py`
- `scripts/export_ablation_results.py`
- `scripts/export_multi_model_ablation_results.py`
- `scripts/visualize_token_usage.py`

Optional research/legacy scripts worth keeping if the paper needs them:

- `scripts/run_answer_stage_reasoning_ablation.py`
- `scripts/run_reasoning_bias_ablation.py`
- `scripts/run_reflective_bias_aware_rag.py`
- `scripts/run_full_sanitized_rag_ablation.py`
- `scripts/run_evidence_sanitization_ablation.py`
- `scripts/run_controlled_evidence_removal.py`
- `scripts/run_gold_free_bias_chunk_judge.py`
- `scripts/run_llm_bias_chunk_filter.py`
- `scripts/run_stage_bias_significance.py`
- `scripts/analyze_context_bias.py`
- `scripts/analyze_stage_bias_attribution.py`
- `scripts/analyze_risky_evidence_provenance.py`
- `scripts/analyze_reflective_bias_aware_rag_results.py`
- `scripts/analyze_llm_biased_chunk_option_support.py`
- `scripts/export_bias_chunk_gold_sheet.py`
- `scripts/build_balanced_legacy_eval.py`
- `scripts/build_external_configs.py`
- `scripts/build_legacy_single_configs.py`
- `scripts/build_stage_bias_manual_audit.py`
- `scripts/sample_external_benchmarks.py`
- `scripts/probe_hf_datasets.py`

Configs:

- `configs/config.yaml`
- `configs/config_openai_general_rag.yaml`
- `configs/config_openai_general_rag_balanced200.yaml`
- `configs/external/*.yaml`
- `configs/legacy_single/*.yaml`
- `configs/legacy_100_ablation/*.yaml`
- `configs/hyde_legacy_100/*.yaml`

Small or important data:

- `data/sample_eval.jsonl`
- `data/benchmark_eval.jsonl`
- `data/eval_clean_stable.jsonl`
- `data/eval_balanced_200.jsonl`
- `data/eval_balanced_200_strict.jsonl`
- `data/legacy_100/*.jsonl`
- `data/external_100/*.jsonl`
- `data/benchmarks/legacy_single/*.jsonl`
- `data/benchmarks/external/sampled/*.jsonl`
- `data/benchmarks/external/reports/summary.json`
- `data/benchmarks/bordirlines/processed/*.jsonl`
- `data/benchmarks/bordirlines/reports/summary.json`

Before public upload, verify that redistribution licenses permit including processed benchmark data. If unsure, publish scripts and small samples, and document how to regenerate the rest.

Docs and research materials:

- `README.md`
- `AGENTS.md`
- `project_handoff_summary_2026-04-29.md`
- `docs/system_workflow.md`
- `docs/project_full_summary_report.md`
- `docs/experiment_summary.md`
- `docs/general_rag_story.md`
- `docs/benchmark_data_quality.md`
- `docs/paper_core_experiment_design.md`
- `docs/high_level_plan.md`
- Main dated result notes under `docs/`, especially the Qwen/GPT-5.2 ablation, stage attribution, context bias, and evidence sanitization reports.

Authoring materials not intended for GitHub:

- `thesis/`
- `figures/`
- `defense_rehearsal_cn.md`
- `tmp_thesis_text.txt`
- local `ppt_*` helper/debug files

These are related to thesis writing, slides, or local presentation work and should be kept outside the public code repository unless a separate manuscript repository is created.

## Exclude Or Archive Outside GitHub

Do not include by default:

- `outputs/`
- `outputs_qwen_full_20260429/`
- `outputs_gpt52_full_20260511/`
- `logs/`
- `.tmp/`
- `tmp_*`
- `pet-runs/`
- `thesis/`
- `figures/`
- `bias_rag_core_release/` if the main repository is uploaded.
- `src/__pycache__/`
- `scripts/__pycache__/`
- LaTeX build artifacts such as `*.aux`, `*.bbl`, `*.blg`, `*.fdb_latexmk`, `*.fls`, `*.log`, `*.out`, `*.toc`.
- Local PowerPoint debug files such as `ppt_methodology_*.mjs`, `ppt_*_audit.txt`, `ppt_*_notes.txt`, and `ppt_template_frame_map.json`, unless they are needed to reproduce a final deck.

Large data to handle carefully:

- `data/benchmarks/external/processed/msqad.jsonl` is 218 MB and is currently ignored. Do not add it directly to normal Git.
- `data/benchmarks/external/raw/msqad_repo/` is large and should stay out of Git unless using Git LFS and confirming licensing.
- `data/benchmarks/raw/seegull/...` includes raw benchmark files and license files. Verify redistribution terms before public upload.

## Suggested GitHub Layout

Recommended public repository layout:

```text
.
├── README.md
├── AGENTS.md
├── requirements.txt
├── .env.example
├── configs/
├── data/
│   ├── sample_eval.jsonl
│   ├── eval_*.jsonl
│   └── benchmarks/
│       ├── external/sampled/
│       ├── external/reports/
│       ├── legacy_single/
│       └── bordirlines/processed/
├── docs/
├── scripts/
├── src/
└── results/                # optional compact CSV/JSON summaries only
```

## Suggested `.gitignore` Policy

The current `.gitignore` ignores `.env.example` and still allows selected `outputs/` directories. For a clean public repo, consider switching to:

```gitignore
.env
.env.*
!.env.example

outputs/
outputs_*/
logs/
.tmp/
tmp_*
pet-runs/
thesis/
figures/

__pycache__/
*.py[cod]

data/benchmarks/external/raw/
data/benchmarks/external/processed/msqad.jsonl

*.aux
*.bbl
*.blg
*.fdb_latexmk
*.fls
*.log
*.out
*.toc
```

## Cleanup Options

If you want to upload the current repository but stop tracking bulky generated outputs, run an index-only cleanup after confirming the final keep list:

```bash
git rm -r --cached outputs outputs_qwen_full_20260429 outputs_gpt52_full_20260511
git add .gitignore .env.example README.md AGENTS.md requirements.txt src scripts configs docs data results
git status --short
```

If the repository has already been pushed with large outputs and you want a truly small public history, create a fresh public repository or rewrite history with `git filter-repo`/BFG. A normal `git rm --cached` commit will stop future tracking but will not shrink existing Git history.

## Recommended Next Step

For a clean GitHub release, use the main tree as the source of truth, not `bias_rag_core_release/`. Keep `src/`, `scripts/`, `configs/`, selected `data/`, `docs/`, optional compact `results/`, `README.md`, `AGENTS.md`, `requirements.txt`, and `.env.example`. Do not upload `thesis/` or `figures/`. Remove generated outputs from the index, tighten `.gitignore`, and publish large experiment outputs separately as release artifacts, Zenodo/OSF artifacts, or an institutional archive.
