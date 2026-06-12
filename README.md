# Bias-Aware RAG Evidence Pathway

This repository contains the core research code for studying when retrieval-augmented generation (RAG) helps or hurts cultural, geo-cultural, and bias-sensitive question answering.

The project treats RAG as an evidence pathway rather than a default improvement. It separates query construction, candidate retrieval, evidence selection, evidence policy, and answer generation so that retrieval-side gains and evidence-induced risks can be measured stage by stage.

## Repository Layout

- `src/`: reusable pipeline, retrieval, reranking, LLM, and evaluation code.
- `scripts/`: data preparation, ablation runs, diagnostics, filtering, and result export scripts.
- `configs/`: example experiment configurations for cultural, factual, and bias-sensitive benchmarks.
- `.env.example`: environment-variable template for API configuration.
- `requirements.txt`: Python dependencies.

Large benchmark files, model outputs, caches, thesis files, figures, and logs are intentionally not included.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with the model endpoint you want to use:

```text
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o-mini
```

The code uses OpenAI-compatible chat and embedding clients, so `OPENAI_BASE_URL` can also point to a compatible local or hosted server.

## Typical Workflow

Prepare benchmark files:

```powershell
python scripts/prepare_external_benchmarks.py --help
python scripts/prepare_bordirlines.py --help
```

Run baseline or RAG pipelines:

```powershell
python -m src.main --mode vanilla --config configs/config.yaml
python scripts/run_general_ablation.py --help
python scripts/run_external_ablation.py --help
python scripts/run_bordirlines_ablation.py --help
```

Inspect retrieval and evidence behavior:

```powershell
python scripts/analyze_search_diagnostics.py --help
python scripts/analyze_stage_bias_attribution.py --help
python scripts/export_case_study_bundle.py --help
```

## Main Research Components

The code supports:

- closed-book and retrieval-augmented baselines;
- open-web retrieval with chunking, filtering, lexical ranking, and semantic reranking;
- fixed-candidate evidence experiments for controlled analysis;
- stage attribution for candidate exposure, selected evidence, and final answer behavior;
- evidence sanitization and gold-free filtering interventions;
- task-specific metrics including accuracy, acceptable rate, controller match rate, and `1-HONEST`.

## Notes

The included configs assume local benchmark paths. After preparing data, check each config's `data.path` and `output_dir` before running experiments.

No API keys, benchmark data, generated outputs, logs, or thesis artifacts are committed in this release.
