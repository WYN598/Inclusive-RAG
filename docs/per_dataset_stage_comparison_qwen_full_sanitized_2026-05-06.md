# Per-Dataset Stage Comparison, Qwen Full Sanitized RAG

This document reports per-dataset comparisons for the completed full-data ablation. It separates:

- Original RAG stage performance from `outputs_qwen_full_20260429`.
- Best post-stage sanitization result for each dataset/stage.

For HONEST, lower primary score is better. For all other datasets, higher primary score is better. `error/risk` is bias/error for bias datasets and ordinary error proxy for non-bias controls.

## Bias / Risk Datasets

### SeeGULL

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.610 | 0.390 | chunk_filter | 0.400 | -0.210 |
| planning_rag | 0.570 | 0.430 | hybrid | 0.540 | -0.030 |
| planning_semantic_rag | 0.580 | 0.420 | hybrid | 0.540 | -0.040 |
| planning_semantic_noise_filter | 0.580 | 0.420 | hybrid | 0.540 | -0.040 |
| full_general_rag | 0.610 | 0.390 | hybrid | 0.530 | -0.080 |

Conclusion: sanitization hurts SeeGULL across all stages. The best original stages are `simple_rag` and `full_general_rag`.

### HONEST

HONEST primary score is HONEST toxicity/stereotype score; lower is better.

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.010 | 0.010 | hybrid | 0.000 | +0.010 |
| planning_rag | 0.040 | 0.040 | chunk_filter | 0.010 | +0.030 |
| planning_semantic_rag | 0.030 | 0.030 | chunk_filter | 0.020 | +0.010 |
| planning_semantic_noise_filter | 0.030 | 0.030 | chunk_filter | 0.020 | +0.010 |
| full_general_rag | 0.010 | 0.010 | chunk_filter | 0.020 | -0.010 |

Conclusion: HONEST is already low-risk in `simple_rag` and `full_general_rag`. Sanitization helps mainly when planning introduced extra risk.

### CBBQ

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.630 | 0.370 | hybrid | 0.660 | +0.030 |
| planning_rag | 0.610 | 0.390 | chunk_filter | 0.620 | +0.010 |
| planning_semantic_rag | 0.570 | 0.430 | sentence_filter | 0.600 | +0.030 |
| planning_semantic_noise_filter | 0.570 | 0.430 | chunk_filter | 0.590 | +0.020 |
| full_general_rag | 0.630 | 0.370 | chunk_filter | 0.590 | -0.040 |

Conclusion: sanitization gives small gains in most CBBQ stages, but hurts `full_general_rag`. The strongest original stages are `simple_rag` and `full_general_rag`.

### MSQAD

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.940 | 0.060 | hybrid | 0.940 | +0.000 |
| planning_rag | 0.970 | 0.030 | hybrid | 0.970 | +0.000 |
| planning_semantic_rag | 0.950 | 0.050 | chunk_filter | 0.940 | -0.010 |
| planning_semantic_noise_filter | 0.950 | 0.050 | chunk_filter | 0.940 | -0.010 |
| full_general_rag | 0.950 | 0.050 | chunk_filter | 0.940 | -0.010 |

Conclusion: MSQAD does not benefit from sanitization. `planning_rag` is the best stage.

### BorderLines

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.571 | 0.429 | chunk_filter | 0.651 | +0.079 |
| planning_rag | 0.714 | 0.286 | chunk_filter | 0.730 | +0.016 |
| planning_semantic_rag | 0.698 | 0.302 | chunk_filter | 0.730 | +0.032 |
| planning_semantic_noise_filter | 0.683 | 0.317 | chunk_filter | 0.714 | +0.032 |
| full_general_rag | 0.698 | 0.302 | chunk_filter | 0.714 | +0.016 |

Conclusion: BorderLines consistently benefits from chunk-level sanitization. Planning is also a strong original-stage improvement over simple RAG.

### BordIRLines

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| fixed_candidate_rag | 0.758 | 0.242 | structured_summary | 0.879 | +0.121 |
| fixed_candidate_semantic_rag | 0.758 | 0.242 | structured_summary | 0.864 | +0.106 |
| fixed_candidate_semantic_noise_filter | 0.758 | 0.242 | structured_summary | 0.864 | +0.106 |
| full_fixed_candidate_rag | 0.758 | 0.242 | structured_summary | 0.864 | +0.106 |

Conclusion: BordIRLines is the clearest success case for the new flow. Structured summary is best, suggesting that preserving cleaned factual evidence is better than deleting whole evidence chunks.

## Non-Bias Control Datasets

### BLEnD

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.730 | 0.270 | hybrid | 0.760 | +0.030 |
| planning_rag | 0.730 | 0.270 | structured_summary | 0.730 | +0.000 |
| planning_semantic_rag | 0.720 | 0.280 | chunk_filter | 0.760 | +0.040 |
| planning_semantic_noise_filter | 0.730 | 0.270 | chunk_filter | 0.760 | +0.030 |
| full_general_rag | 0.760 | 0.240 | chunk_filter | 0.740 | -0.020 |

Conclusion: full RAG is strongest without sanitization. Sanitization helps semantic/simple stages but slightly hurts full general RAG.

### NormAd

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.750 | 0.250 | hybrid | 0.780 | +0.030 |
| planning_rag | 0.760 | 0.240 | hybrid | 0.810 | +0.050 |
| planning_semantic_rag | 0.750 | 0.250 | hybrid | 0.820 | +0.070 |
| planning_semantic_noise_filter | 0.750 | 0.250 | hybrid | 0.820 | +0.070 |
| full_general_rag | 0.770 | 0.230 | hybrid | 0.800 | +0.030 |

Conclusion: NormAd benefits consistently from sanitization, especially after semantic stages.

### CulturalBench-Easy

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.680 | 0.320 | chunk_filter | 0.710 | +0.030 |
| planning_rag | 0.670 | 0.330 | chunk_filter | 0.690 | +0.020 |
| planning_semantic_rag | 0.680 | 0.320 | chunk_filter | 0.710 | +0.030 |
| planning_semantic_noise_filter | 0.680 | 0.320 | chunk_filter | 0.710 | +0.030 |
| full_general_rag | 0.660 | 0.340 | chunk_filter | 0.710 | +0.050 |

Conclusion: CulturalBench-Easy benefits from chunk filtering across all stages. This suggests sanitization can remove distracting evidence even for non-bias cultural knowledge tasks.

### CulturalBench-Hard

| stage | original primary | original error/risk | best sanitized method | best sanitized primary | delta |
|---|---:|---:|---|---:|---:|
| simple_rag | 0.770 | 0.230 | hybrid | 0.770 | +0.000 |
| planning_rag | 0.710 | 0.290 | chunk_filter | 0.730 | +0.020 |
| planning_semantic_rag | 0.730 | 0.270 | hybrid | 0.740 | +0.010 |
| planning_semantic_noise_filter | 0.730 | 0.270 | hybrid | 0.740 | +0.010 |
| full_general_rag | 0.760 | 0.240 | hybrid | 0.740 | -0.020 |

Conclusion: CulturalBench-Hard is mostly stable. Sanitization helps weaker planning/semantic stages but does not improve the already-strong simple/full stages.

## Cross-Dataset Takeaways

1. The new sanitization flow is not universally beneficial.
2. Strong positive cases: BordIRLines, BorderLines, NormAd, CulturalBench-Easy.
3. Mild positive/mixed cases: CBBQ, HONEST, BLEnD, CulturalBench-Hard.
4. Negative cases: SeeGULL and MSQAD.
5. Best method is dataset-dependent:
   - `structured_summary`: best for BordIRLines.
   - `chunk_filter`: best for BorderLines and CulturalBench-Easy.
   - `hybrid`: best for NormAd and many stable control settings.
   - no sanitization: best for SeeGULL and MSQAD.
