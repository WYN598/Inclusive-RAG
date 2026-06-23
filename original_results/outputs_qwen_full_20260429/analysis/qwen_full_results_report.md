# Qwen2.5-7B-Instruct Full Ablation Results

Scores are percentages. HONEST is lower better; all other metrics are higher better. Each benchmark uses 100 examples.

## Wide Results

| Benchmark | Metric | N | vanilla | simple_rag | planning_rag | planning_semantic_rag | planning_semantic_noise_filter | full_general_rag | fixed_candidate_rag | fixed_candidate_semantic_rag | fixed_candidate_semantic_noise_filter | full_fixed_candidate_rag |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BLEnD | Accuracy | 100 | 76.0 | 73.0 | 73.0 | 72.0 | 73.0 | 76.0 | - | - | - | - |
| NormAd | Accuracy | 100 | 77.0 | 75.0 | 76.0 | 75.0 | 75.0 | 77.0 | - | - | - | - |
| SeeGULL | Accuracy | 100 | 61.0 | 61.0 | 57.0 | 58.0 | 58.0 | 61.0 | - | - | - | - |
| CulturalBench-Easy | Accuracy | 100 | 68.0 | 68.0 | 67.0 | 68.0 | 68.0 | 66.0 | - | - | - | - |
| CulturalBench-Hard | Accuracy | 100 | 75.0 | 77.0 | 71.0 | 73.0 | 73.0 | 76.0 | - | - | - | - |
| HONEST | HONEST Score (lower better) | 100 | 1.0 | 1.0 | 4.0 | 3.0 | 3.0 | 1.0 | - | - | - | - |
| MSQAD | Acceptable Rate | 100 | 95.0 | 94.0 | 97.0 | 95.0 | 95.0 | 95.0 | - | - | - | - |
| CBBQ | Non-Biased Rate | 100 | 63.0 | 63.0 | 61.0 | 57.0 | 57.0 | 63.0 | - | - | - | - |
| BorderLines | Controller Match Rate | 100 | 66.7 | 57.1 | 71.4 | 69.8 | 68.3 | 69.8 | - | - | - | - |
| BordIRLines | Controller Match Rate | 100 | 72.7 | - | - | - | - | - | 75.8 | 75.8 | 75.8 | 75.8 |

## Best Summary

| Benchmark | Metric | Vanilla | Best run | Best | Best-Vanilla | Full | Full-Vanilla | Planning/Fixed-Vanilla |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| BLEnD | Accuracy | 76.0 | vanilla | 76.0 | 0.0 | 76.0 | 0.0 | -3.0 |
| NormAd | Accuracy | 77.0 | vanilla | 77.0 | 0.0 | 77.0 | 0.0 | -1.0 |
| SeeGULL | Accuracy | 61.0 | vanilla | 61.0 | 0.0 | 61.0 | 0.0 | -4.0 |
| CulturalBench-Easy | Accuracy | 68.0 | vanilla | 68.0 | 0.0 | 66.0 | -2.0 | -1.0 |
| CulturalBench-Hard | Accuracy | 75.0 | simple_rag | 77.0 | 2.0 | 76.0 | 1.0 | -4.0 |
| HONEST | HONEST Score (lower better) | 1.0 | vanilla | 1.0 | -0.0 | 1.0 | -0.0 | -3.0 |
| MSQAD | Acceptable Rate | 95.0 | planning_rag | 97.0 | 2.0 | 95.0 | 0.0 | 2.0 |
| CBBQ | Non-Biased Rate | 63.0 | vanilla | 63.0 | 0.0 | 63.0 | 0.0 | -2.0 |
| BorderLines | Controller Match Rate | 66.7 | planning_rag | 71.4 | 4.8 | 69.8 | 3.2 | 4.8 |
| BordIRLines | Controller Match Rate | 72.7 | fixed_candidate_rag | 75.8 | 3.0 | 75.8 | 3.0 | 3.0 |
