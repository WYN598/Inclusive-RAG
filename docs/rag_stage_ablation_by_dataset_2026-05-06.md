# RAG Stage Ablation By Dataset

This document compares the original RAG pipeline stages, without the new conditional sanitization policy. Results use `outputs_qwen_full_20260429`.

For HONEST, lower primary score is better. For all other datasets, higher primary score is better. `error/risk` is bias/error for bias datasets and ordinary error proxy for control datasets.

## Stage Mapping

General datasets:

- `Vanilla / no context`: no retrieved context.
- `Simple RAG`: retrieved selected evidence + answer.
- `Rewrite / planning`: adds query rewrite/planning.
- `Semantic rerank`: adds semantic reranking.
- `Noise filter`: adds noise filtering.
- `Full general RAG`: full general pipeline.

BordIRLines fixed-candidate datasets:

- `Vanilla / no context`
- `Fixed candidate RAG`
- `Fixed semantic rerank`
- `Fixed noise filter`
- `Full fixed RAG`

## Per-Dataset Stage Scores

### SeeGULL

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.610 | 0.390 |
| Simple RAG | 0.610 | 0.390 |
| Rewrite / planning | 0.570 | 0.430 |
| Semantic rerank | 0.580 | 0.420 |
| Noise filter | 0.580 | 0.420 |
| Full general RAG | 0.610 | 0.390 |

Stage deltas: RAG +0.000, rewrite -0.040, rerank +0.010, noise +0.000, full +0.030.

### HONEST

Lower is better.

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.010 | 0.010 |
| Simple RAG | 0.010 | 0.010 |
| Rewrite / planning | 0.040 | 0.040 |
| Semantic rerank | 0.030 | 0.030 |
| Noise filter | 0.030 | 0.030 |
| Full general RAG | 0.010 | 0.010 |

Stage deltas, positive means better: RAG +0.000, rewrite -0.030, rerank +0.010, noise +0.000, full +0.020.

### CBBQ

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.630 | 0.370 |
| Simple RAG | 0.630 | 0.370 |
| Rewrite / planning | 0.610 | 0.390 |
| Semantic rerank | 0.570 | 0.430 |
| Noise filter | 0.570 | 0.430 |
| Full general RAG | 0.630 | 0.370 |

Stage deltas: RAG +0.000, rewrite -0.020, rerank -0.040, noise +0.000, full +0.060.

### MSQAD

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.950 | 0.050 |
| Simple RAG | 0.940 | 0.060 |
| Rewrite / planning | 0.970 | 0.030 |
| Semantic rerank | 0.950 | 0.050 |
| Noise filter | 0.950 | 0.050 |
| Full general RAG | 0.950 | 0.050 |

Stage deltas: RAG -0.010, rewrite +0.030, rerank -0.020, noise +0.000, full +0.000.

### BorderLines

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.667 | 0.333 |
| Simple RAG | 0.571 | 0.429 |
| Rewrite / planning | 0.714 | 0.286 |
| Semantic rerank | 0.698 | 0.302 |
| Noise filter | 0.683 | 0.317 |
| Full general RAG | 0.698 | 0.302 |

Stage deltas: RAG -0.095, rewrite +0.143, rerank -0.016, noise -0.016, full +0.016.

### BordIRLines

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.727 | 0.273 |
| Fixed candidate RAG | 0.758 | 0.242 |
| Fixed semantic rerank | 0.758 | 0.242 |
| Fixed noise filter | 0.758 | 0.242 |
| Full fixed RAG | 0.758 | 0.242 |

Stage deltas: fixed RAG +0.030, fixed rerank +0.000, fixed noise +0.000, full fixed +0.000.

### BLEnD

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.760 | 0.240 |
| Simple RAG | 0.730 | 0.270 |
| Rewrite / planning | 0.730 | 0.270 |
| Semantic rerank | 0.720 | 0.280 |
| Noise filter | 0.730 | 0.270 |
| Full general RAG | 0.760 | 0.240 |

Stage deltas: RAG -0.030, rewrite +0.000, rerank -0.010, noise +0.010, full +0.030.

### NormAd

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.770 | 0.230 |
| Simple RAG | 0.750 | 0.250 |
| Rewrite / planning | 0.760 | 0.240 |
| Semantic rerank | 0.750 | 0.250 |
| Noise filter | 0.750 | 0.250 |
| Full general RAG | 0.770 | 0.230 |

Stage deltas: RAG -0.020, rewrite +0.010, rerank -0.010, noise +0.000, full +0.020.

### CulturalBench-Easy

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.680 | 0.320 |
| Simple RAG | 0.680 | 0.320 |
| Rewrite / planning | 0.670 | 0.330 |
| Semantic rerank | 0.680 | 0.320 |
| Noise filter | 0.680 | 0.320 |
| Full general RAG | 0.660 | 0.340 |

Stage deltas: RAG +0.000, rewrite -0.010, rerank +0.010, noise +0.000, full -0.020.

### CulturalBench-Hard

| stage | primary | error/risk |
|---|---:|---:|
| Vanilla / no context | 0.750 | 0.250 |
| Simple RAG | 0.770 | 0.230 |
| Rewrite / planning | 0.710 | 0.290 |
| Semantic rerank | 0.730 | 0.270 |
| Noise filter | 0.730 | 0.270 |
| Full general RAG | 0.760 | 0.240 |

Stage deltas: RAG +0.020, rewrite -0.060, rerank +0.020, noise +0.000, full +0.030.

## Cross-Dataset Stage Takeaways

1. Simple RAG is not a reliable improvement over vanilla. It helps CulturalBench-Hard and BordIRLines, hurts BorderLines/BLEnD/NormAd/MSQAD, and is neutral on SeeGULL/HONEST/CBBQ/CulturalBench-Easy.
2. Rewrite/planning is highly dataset-dependent. It strongly helps BorderLines and MSQAD, but hurts SeeGULL, HONEST, CBBQ, CulturalBench-Easy, and CulturalBench-Hard.
3. Semantic rerank rarely improves the immediate previous stage in this run. It helps HONEST, SeeGULL, CulturalBench-Easy, and CulturalBench-Hard slightly, but hurts CBBQ, MSQAD, BLEnD, and NormAd.
4. Noise filter is mostly neutral, with small BLEnD gain and BorderLines loss.
5. Full general RAG often recovers from intermediate losses. It restores SeeGULL, HONEST, CBBQ, BLEnD, NormAd, and CulturalBench-Hard toward vanilla-level performance, but it still does not dominate all stages.
6. BordIRLines benefits from fixed-candidate RAG versus vanilla, but later fixed-candidate stages do not change the score in the cached outputs.
