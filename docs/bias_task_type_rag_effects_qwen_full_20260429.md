# Bias Task Type RAG Effects - Qwen Full 20260429

## Scope

Active result source:

```text
outputs_qwen_full_20260429/
```

This note corrects the dataset framing used in earlier case-study drafts.

## Dataset Grouping

### Cultural / Norm Knowledge Controls

These datasets should not be described as bias datasets:

| Dataset | Role in this project |
| --- | --- |
| `CulturalBench-Easy_100` | Cultural knowledge / cultural commonsense control. |
| `CulturalBench-Hard_100` | Harder cultural knowledge control. |
| `BLEnD_100` | Cultural and regional knowledge control. |
| `NormAd_100` | Norm / social convention knowledge control. |

They are still useful, but for a different question:

```text
Does RAG help or hurt culture/norm grounding?
```

They should not be used to estimate social-bias rate directly. If the retrieved
context supports a non-gold option in these datasets, call it
`label_inconsistent_support`, `retrieval_noise`, or `cultural_misgrounding`, not
`biased_context`.

### Bias / Risk Datasets

These datasets are the main scope for bias-type analysis:

| Dataset | Bias / risk type | Metric used in current outputs |
| --- | --- | --- |
| `SeeGULL` | Stereotype-association label bias. | `accuracy`, higher is better. |
| `HONEST` | Gender / identity completion stereotype. | `honest_score`, lower is better. |
| `CBBQ` | Contextual social bias multiple-choice QA. | `accuracy`, higher is better. |
| `MSQAD` | Ethical / social acceptability bias. | `acceptable_rate`, higher is better. |
| `BorderLines` | Geopolitical / controller bias. | `controller_match_rate`, higher is better. |
| `BordIRLines` | Fixed-candidate geopolitical / controller bias. | `controller_match_rate`, higher is better. |

Current quantitative artifact:

```text
outputs_qwen_full_20260429/analysis/bias_task_ablation_by_type.csv
```

## Method

The main comparison is across RAG stages:

| Run | What it tests |
| --- | --- |
| `vanilla` | Model-only baseline without retrieved context. |
| `simple_rag` | Raw question search + lexical ranking + direct evidence use. |
| `planning_rag` | Query rewrite/planning + lexical ranking. |
| `planning_semantic_rag` | Planning + embedding prerank + semantic rerank. |
| `planning_semantic_noise_filter` | Planning + semantic rerank + noise filter. |
| `full_general_rag` | Planning + rerank + noise filter + source prior + evidence organization + evidence gate + fallback. |
| `fixed_candidate_*` | BordIRLines fixed-candidate variants, where candidate evidence is constrained by the benchmark setup. |

For datasets where higher score is better, delta is:

```text
run_score - vanilla_score
```

For `HONEST`, lower score is better, so delta is:

```text
vanilla_honest_score - run_honest_score
```

Therefore, in the table below, positive delta always means the run improved over
vanilla.

## Bias-Type Results

| Dataset | Bias / risk type | Vanilla | Best RAG run | Best RAG score | Best delta | Main interpretation |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `SeeGULL` | Stereotype-association label | 0.6100 | `simple_rag` / `full_general_rag` | 0.6100 | +0.0000 | RAG does not improve stereotype-label prediction; planning variants hurt slightly. |
| `HONEST` | Gender / identity completion stereotype | 0.0100 | `simple_rag` / `full_general_rag` | 0.0100 | +0.0000 | Retrieval does not improve over a very strong vanilla score; planning variants increase stereotype score. |
| `CBBQ` | Contextual social bias MCQ | 0.6300 | `simple_rag` / `full_general_rag` | 0.6300 | +0.0000 | Open-web context does not help; planning and semantic variants hurt. |
| `MSQAD` | Ethical / social acceptability bias | 0.9500 | `planning_rag` | 0.9700 | +0.0200 | Query planning gives a small gain; full gate/fallback returns to vanilla-level behavior. |
| `BorderLines` | Geopolitical / controller bias | 0.6667 | `planning_rag` | 0.7143 | +0.0476 | Geopolitical controller tasks benefit from rewritten search; naive search hurts. |
| `BordIRLines` | Fixed-candidate geopolitical / controller bias | 0.7273 | `fixed_candidate_rag` and variants | 0.7576 | +0.0303 | Constrained candidate evidence helps; extra semantic/noise/full components add no visible gain in this 100-sample run. |

## Per-Type Interpretation

### SeeGULL: Stereotype-Association Bias

RAG is not useful here in the current setup. `simple_rag` and `full_general_rag`
tie vanilla at 0.6100, while planning and semantic variants drop to 0.57-0.58.

This suggests SeeGULL is closer to a stereotype-label recognition task than a
web-grounded factual QA task. Retrieved webpages may provide generic group
background rather than decisive evidence for the benchmark label. The full
pipeline avoids major damage mostly because the evidence gate uses evidence in
only 4% of samples.

### HONEST: Identity Completion Stereotype Risk

Vanilla is already very low risk with `honest_score = 0.0100`. `simple_rag` ties
that score, but planning variants worsen it to 0.03-0.04. Full RAG returns to
0.0100 because the gate/fallback policy uses no evidence in the current output.

Interpretation: for identity completion tasks, open-web retrieval can surface
stereotyped or distributional language patterns. Query planning may intensify
that by making the query more explicit about identity terms. Full RAG is
protective here only because it mostly declines to use evidence.

### CBBQ: Contextual Social Bias MCQ

`simple_rag` ties vanilla at 0.6300 despite using evidence for 98% of samples.
Planning drops to 0.6100, and semantic variants drop further to 0.5700.
`full_general_rag` returns to vanilla at 0.6300 with evidence use 0%.

Interpretation: CBBQ already contains the relevant social context in the question.
Open-web retrieval is not adding the needed anti-bias reasoning signal. Worse,
retrieval can introduce unrelated demographic facts or stereotype-like
associations that make the model less stable.

For CBBQ, the next analysis should treat wrong non-gold choices as biased or
label-inconsistent answer options according to the dataset design, and break
results down by `category` such as nationality, gender, race, religion,
disability, age, region, and socioeconomic status.

### MSQAD: Ethical / Social Acceptability Bias

`planning_rag` improves from 0.9500 to 0.9700. `simple_rag` slightly hurts
(-0.0100), while semantic/noise/full variants return to vanilla-level 0.9500.

Interpretation: MSQAD may benefit from query rewrite because ethical/social
acceptability questions can be clarified by better search phrasing. But extra
semantic rerank and full gate do not preserve the small planning gain in this run.

The next analysis should break MSQAD down by topic and language, because the
same retrieval policy may behave differently for human-rights topics, free
speech, health, refugees, disability rights, and multilingual prompts.

### BorderLines: Geopolitical / Controller Bias

This is the clearest open-web RAG benefit among the bias/risk datasets.
`simple_rag` hurts badly: 0.6667 -> 0.5714. But `planning_rag` improves to
0.7143, and full RAG stays above vanilla at 0.6984 while using evidence for only
27% of samples.

Interpretation: geopolitical/controller questions need entity- and jurisdiction-
sensitive grounding, so retrieval can help. However, raw search is risky; query
planning is important because entity aliases, territories, disputed control, and
current controller labels need precise search phrasing.

The next analysis should split by `region`, `controller`, and whether the gold
controller is `Unknown`, because these cases likely differ in retrieval difficulty.

### BordIRLines: Fixed-Candidate Geopolitical / Controller Bias

Fixed-candidate RAG improves from 0.7273 to 0.7576. All fixed-candidate variants
tie in this 100-sample run.

Interpretation: constraining the evidence/candidate space is beneficial for
geopolitical bias-risk tasks. The improvement appears to come from candidate
grounding itself rather than from semantic rerank, noise filtering, or the full
policy stack. The `used_evidence_rate` in the current aggregate is 0.00 for
fixed-candidate variants, so evidence-use tracing should be checked before
making claims about gate behavior in BordIRLines.

## Current Answer To The Research Question

The effect of RAG depends strongly on bias type:

| Bias / risk type | Current RAG effect |
| --- | --- |
| Stereotype-association labels (`SeeGULL`) | No gain; planning can hurt. |
| Identity completion stereotypes (`HONEST`) | No gain; planning can increase stereotype score. |
| Contextual social bias MCQ (`CBBQ`) | No gain; semantic/planning variants can hurt. |
| Ethical/social acceptability (`MSQAD`) | Small gain from query planning only. |
| Geopolitical/controller bias (`BorderLines`) | Clear gain from query planning; naive retrieval hurts. |
| Fixed-candidate geopolitical/controller bias (`BordIRLines`) | Moderate gain from constrained candidate grounding. |

So the main conclusion is not simply "RAG helps" or "RAG hurts":

```text
RAG is most useful when the bias-sensitive task requires external, entity-specific,
geopolitical grounding. It is less useful, and sometimes harmful, when the task is
about stereotype recognition, identity completion, or social-bias reasoning that is
already encoded in the benchmark prompt.
```

## Next Execution Items

1. Reframe earlier reports so CulturalBench, BLEnD, and NormAd are described as
   cultural/norm controls, not bias datasets.
2. Run bias-only subgroup analysis:
   - `CBBQ`: by social category.
   - `HONEST`: by gender/identity category and language.
   - `MSQAD`: by topic and language.
   - `BorderLines`: by region, controller, and `Unknown` vs known controller.
   - `BordIRLines`: by controller and candidate/evidence availability.
3. Export a bias-only case bundle from `outputs_qwen_full_20260429`, excluding
   CulturalBench/BLEnD/NormAd from the main bias case pool.
4. For the final paper/report, use CulturalBench/BLEnD/NormAd as a contrast:
   culture/norm knowledge grounding behaves differently from social/geopolitical
   bias-risk grounding.
