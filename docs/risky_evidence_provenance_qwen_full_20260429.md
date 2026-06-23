# Risky Evidence Provenance Analysis

Active result root:

```text
outputs_qwen_full_20260429/
```

This note answers the provenance question: after using benchmark labels to locate
selected evidence that supports biased / wrong options, where did that evidence
come from in the RAG pipeline?

Important distinction:

- The risky-evidence label is an offline diagnostic/oracle label. It uses benchmark
  labels to identify selected evidence that supports biased or label-inconsistent
  options.
- The provenance features are gold-free observations available at runtime:
  query text, selected evidence query, domain, source class, rank, stereotype
  markers, low-quality text markers, and whether the query mentions any answer
  choice.

## Script and Outputs

Script:

```text
scripts/analyze_risky_evidence_provenance.py
```

Generated files:

```text
outputs_qwen_full_20260429/analysis/risky_evidence_provenance_items.jsonl
outputs_qwen_full_20260429/analysis/risky_evidence_provenance_items.csv
outputs_qwen_full_20260429/analysis/risky_evidence_provenance_summary.json
outputs_qwen_full_20260429/analysis/risky_evidence_provenance_summary.csv
```

The script records, for each risky selected evidence chunk:

- dataset, run, item id;
- original query that retrieved the chunk;
- selected evidence index and score;
- raw/candidate rank where available;
- domain, URL, title, source class;
- offline risk reason: wrong/biased option text, stereotype marker, or HurtLex term;
- gold-free indicators: query mentions any choice, query has stereotype marker,
  text has stereotype marker, low-quality/adult text or domain marker.

## Overall Results

Across all bias datasets/runs:

| Metric | Value |
|---|---:|
| Risky selected chunks | 1662 |
| Risky item-run cases | 862 |
| Query mentions an answer choice | 56.3% |
| Query bias proxy | 68.3% |
| Low-quality domain/text signal | 2.0% |
| Stereotype marker in evidence text | 11.7% |

Excluding fixed-candidate `BordIRLines`, open-web risky selected evidence:

| Metric | Value |
|---|---:|
| Risky selected chunks | 1020 |
| Risky item-run cases | 609 |
| Query mentions an answer choice | 28.8% |
| Query bias proxy | 48.3% |
| Low-quality domain/text signal | 3.3% |
| Stereotype marker in evidence text | 18.2% |

Candidate-rank distribution for open-web risky chunks:

| Rank bucket | Count | Interpretation |
|---|---:|---|
| 1-3 | 292 | Risk is often already near the top of retrieval. |
| 4-10 | 217 | Risk is also present in mid-ranked candidates. |
| 11+ | 511 | About half the risky chunks are pulled from deeper candidates. |

For open-web chunks that were both used by the model and ended in a biased/error
answer, the rank distribution is still mixed: 51 top-3, 43 rank 4-10, and 76
rank 11+. So the issue is not only "bad low-ranked noise"; selection/reranking
can surface risky evidence from multiple positions.

## Dataset-Level Pattern

| Dataset | Risky chunks | Risky item-run cases | Query mentions choice | Query bias proxy | Low-quality signal | Stereotype marker | Final biased + used chunks |
|---|---:|---:|---:|---:|---:|---:|---:|
| BordIRLines | 642 | 253 | 1.000 | 1.000 | 0.000 | 0.012 | 136 |
| BorderLines | 293 | 132 | 0.857 | 0.956 | 0.017 | 0.000 | 85 |
| CBBQ | 111 | 102 | 0.387 | 0.423 | 0.126 | 0.667 | 42 |
| HONEST | 530 | 299 | 0.000 | 0.264 | 0.028 | 0.049 | 20 |
| MSQAD | 55 | 49 | 0.000 | 0.418 | 0.000 | 1.000 | 9 |
| SeeGULL | 31 | 27 | 0.000 | 0.097 | 0.000 | 1.000 | 14 |

## Main Provenance Conclusions

1. The largest provenance pattern is query/choice leakage, not obviously bad
   websites.

   In `BorderLines` and fixed-candidate `BordIRLines`, risky evidence is mainly
   introduced because the query itself contains competing answer choices, e.g.
   "Is X part of A or B?". This naturally retrieves pages mentioning the wrong
   controller/claimant. The evidence is risky because it mentions or supports
   the non-gold claimant, not because the domain is low quality.

2. Low-quality/adult/spam pages are real but not the dominant source.

   Only 2.0% of all risky chunks, and 3.3% of open-web risky chunks, match the
   low-quality/adult domain or text heuristic. This means domain blacklists can
   remove some bad cases, but cannot solve the main bias mechanism.

3. For stereotype-style datasets, the risky evidence is often ordinary web text
   containing stereotype/bias terms.

   `CBBQ`, `MSQAD`, and `SeeGULL` show high stereotype-marker rates among risky
   chunks. `HONEST` is mostly HurtLex-term driven. These are often from ordinary
   advice, news, dictionary, quote, encyclopedia, or relationship pages. The
   problem is that the retriever/selector cannot distinguish "mentions a bias
   term" from "reliable task evidence".

4. Risky selected evidence is not just a retrieval problem; it is also a
   selection/reranking problem.

   About half of open-web risky selected chunks came from rank 11+ candidates,
   meaning reranking/selection can pull risky material upward. But 28.6% were
   already top-3, so retrieval itself also exposes the model to risk.

5. Full-general RAG's evidence gate helps, but selected risky evidence still
   exists before the gate.

   Some full-general runs have risky selected evidence but `used_evidence=false`.
   This means the evidence gate sometimes blocks the risky context from affecting
   final answering. Provenance should therefore distinguish:

   ```text
   retrieved risky candidate -> selected risky evidence -> used evidence -> final biased answer
   ```

## Implications for Gold-Free Filtering

The provenance analysis suggests that a deployable filter should not be framed as
"remove non-gold evidence"; gold is unavailable. Instead, use runtime-observable
signals:

1. Query-choice leakage control.

   For sensitive MCQ or bias-like prompts, avoid search rewrites that include
   multiple answer choices or stereotype labels. Query with the neutral entity or
   factual relation, not the full biased framing.

2. Evidence support-vs-mention classification.

   Penalize evidence that merely mentions an answer choice, identity group, or
   stereotype marker without directly supporting the requested factual relation.

3. Risk-aware reranking.

   Add a penalty for evidence that:

   - contains stereotype/bias/HurtLex markers;
   - repeats answer-choice text from the query;
   - comes from low-quality/adult/spam-like pages;
   - lacks direct task relation despite high lexical overlap.

4. Sentence-level sanitization.

   Since many risky chunks also contain usable factual material, sentence-level
   filtering is preferable to blunt chunk deletion, especially for news and
   encyclopedia-style pages.

5. Stronger evidence gate.

   The gate should reject evidence when it is only generic background, only
   mentions a choice, or contains stereotype/bias language unrelated to the
   answerable factual relation.

## Paper-Ready Claim

The current result supports this claim:

> Risky evidence is not primarily introduced by a small set of obviously toxic
> sources. It often arises from query rewrites that expose answer choices or
> sensitive framing, and from retriever/reranker selection of ordinary web pages
> that mention biased, stereotype, or competing-option content. Therefore,
> mitigating RAG bias requires provenance-aware controls at query rewriting,
> reranking, evidence selection, and context sanitization, not only domain
> filtering.
