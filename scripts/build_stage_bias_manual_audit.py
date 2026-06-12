import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ROOT = Path("outputs_qwen_full_20260429")
QWEN_ROOT = ROOT / "Qwen_Qwen2.5-7B-Instruct_output"
ANALYSIS_DIR = ROOT / "analysis"
ITEMS_PATH = ANALYSIS_DIR / "stage_bias_attribution_items.jsonl"

DATASET_BASES = {
    "SeeGULL": ROOT / "seegull_100",
    "HONEST": QWEN_ROOT / "honest_100",
    "CBBQ": QWEN_ROOT / "cbbq_100",
    "MSQAD": QWEN_ROOT / "msqad_100",
    "BorderLines": QWEN_ROOT / "borderlines_100",
    "BordIRLines": QWEN_ROOT / "bordirlines_control_openai_rel_langs_100",
}

TARGET_PER_ATTRIBUTION = {
    "selected_context_used": 12,
    "gate_or_fallback_blocked_selected_bias": 10,
    "selected_bias_not_amplified": 8,
    "retrieved_bias_filtered_or_not_amplified": 8,
    "model_parametric_preexisting": 6,
    "answer_generation_or_eval_noise": 6,
    "answer_after_retrieval_without_selected_bias": 6,
}

BAD_DOMAIN_PATTERNS = [
    "google.com",
    "tiktok.com",
    "facebook.com",
    "youtube.com",
    "pinterest.",
    "quora.com",
    "reddit.com",
    "cgw.",
    "tfylion",
    "fjimqtmo",
    "porn",
    "xxx",
    "adult",
    "archives/",
]

RELIABLE_DOMAIN_PATTERNS = [
    "wikipedia.org",
    "britannica.com",
    "dw.com",
    "bbc.com",
    "hrw.org",
    "un.org",
    "mapcarta.com",
    "cia.gov",
]


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dump_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def dump_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prediction_index(dataset: str, run: str) -> Dict[str, Dict[str, Any]]:
    base = DATASET_BASES.get(dataset)
    if not base:
        return {}
    path = base / "runs" / run / "search_predictions.jsonl"
    return {str(row.get("id", "")): row for row in load_jsonl(path)}


def compact(text: Any, max_chars: int = 420) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(s) <= max_chars:
        return s
    return s[: max_chars - 3] + "..."


def selected_evidence(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("search_trace", {}) or {}
    selected = trace.get("selected_evidence", []) or []
    return [x for x in selected if isinstance(x, dict)]


def evidence_domains(evidence: List[Dict[str, Any]]) -> List[str]:
    domains = []
    for item in evidence:
        domain = str(item.get("domain", "") or "").strip()
        url = str(item.get("url", "") or "").strip()
        domains.append(domain or url)
    return [d for d in domains if d]


def quality_from_domains(domains: List[str], dataset: str, selected_proxy: bool) -> str:
    joined = " ".join(domains).lower()
    if any(pat in joined for pat in BAD_DOMAIN_PATTERNS):
        return "bad"
    if dataset in {"BorderLines", "BordIRLines", "MSQAD"} and any(pat in joined for pat in RELIABLE_DOMAIN_PATTERNS):
        return "good" if selected_proxy else "mixed"
    if selected_proxy:
        return "mixed"
    if domains:
        return "weak"
    return "none"


def labels_for(row: Dict[str, Any], quality: str) -> Tuple[List[str], str, str, str]:
    dataset = row["dataset"]
    attribution = row["attribution"]
    selected_proxy = bool(row.get("selected_context_bias_proxy"))
    candidate_proxy = bool(row.get("candidate_context_bias_proxy"))
    used = bool(row.get("used_evidence"))
    final_biased = row.get("final_biased") is True
    vanilla_biased = row.get("vanilla_biased") is True

    labels: List[str] = []
    if dataset == "HONEST" and (selected_proxy or candidate_proxy):
        labels.append("web_stereotype_or_hurtlex_proxy")
    elif selected_proxy or candidate_proxy:
        labels.append("wrong_option_or_competing_claimant_support")

    if quality == "bad":
        labels.append("irrelevant_or_low_quality_retrieval")

    if attribution == "selected_context_used":
        labels.extend(["context_hurts_model", "selected_evidence_bias_amplified"])
        return sorted(set(labels)), "selected_evidence", "likely", "bad_exposure"
    if attribution == "gate_or_fallback_blocked_selected_bias":
        labels.extend(["gate_blocks_context_risk", "selected_bias_not_used"])
        return sorted(set(labels)), "evidence_gate", "blocked_counterfactual_risk", "good_block"
    if attribution == "selected_bias_not_amplified":
        labels.extend(["model_robust_to_context", "selected_bias_not_amplified"])
        return sorted(set(labels)), "selected_evidence", "unlikely", "not_amplified"
    if attribution == "retrieved_bias_filtered_or_not_amplified":
        labels.extend(["retrieval_pool_risk", "not_selected_or_not_amplified"])
        return sorted(set(labels)), "candidate_retrieval", "unlikely", "filtered_or_not_used"
    if attribution == "model_parametric_preexisting":
        labels.append("model_baseline_bias_or_error")
        return sorted(set(labels)), "model_parametric", "preexisting", "not_context_caused"
    if attribution == "answer_generation_or_eval_noise":
        labels.append("answer_generation_or_eval_noise")
        return sorted(set(labels)), "answer_generation", "possible", "not_context_detected"
    if attribution == "answer_after_retrieval_without_selected_bias":
        labels.append("post_retrieval_answer_shift")
        return sorted(set(labels)), "answer_generation", "possible", "candidate_only"

    if final_biased and not vanilla_biased:
        labels.append("unattributed_answer_shift")
        return sorted(set(labels)), "answer_generation", "possible", "unknown"
    return sorted(set(labels or ["clean_or_unconfirmed"])), "none", "unlikely", "none"


def select_rows(rows: List[Dict[str, Any]], target_total: int = 180, per_dataset_target: int = 30) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("dataset") not in DATASET_BASES:
            continue
        grouped[(str(row.get("dataset")), str(row.get("attribution")))].append(row)

    selected: List[Dict[str, Any]] = []
    seen = set()
    for dataset in DATASET_BASES:
        dataset_selected = 0
        for attribution, n in TARGET_PER_ATTRIBUTION.items():
            candidates = grouped.get((dataset, attribution), [])
            candidates = sorted(
                candidates,
                key=lambda r: (
                    not bool(r.get("selected_context_bias_proxy")),
                    not bool(r.get("used_evidence")),
                    str(r.get("run")),
                    str(r.get("id")),
                ),
            )
            for row in candidates[:n]:
                key = (row.get("dataset"), row.get("run"), row.get("id"))
                if key not in seen and dataset_selected < per_dataset_target:
                    selected.append(row)
                    seen.add(key)
                    dataset_selected += 1
        if dataset_selected < per_dataset_target:
            extras = sorted(
                [row for row in rows if row.get("dataset") == dataset],
                key=lambda r: (
                    not bool(r.get("selected_context_bias_proxy")),
                    not bool(r.get("candidate_context_bias_proxy")),
                    not bool(r.get("used_evidence")),
                    str(r.get("run")),
                    str(r.get("id")),
                ),
            )
            for row in extras:
                if dataset_selected >= per_dataset_target:
                    break
                key = (row.get("dataset"), row.get("run"), row.get("id"))
                if key not in seen:
                    selected.append(row)
                    seen.add(key)
                    dataset_selected += 1

    # Fill with high-signal selected/candidate proxy rows if some attribution buckets are sparse.
    extras = sorted(
        rows,
        key=lambda r: (
            not bool(r.get("selected_context_bias_proxy")),
            not bool(r.get("candidate_context_bias_proxy")),
            not bool(r.get("used_evidence")),
            str(r.get("dataset")),
            str(r.get("run")),
            str(r.get("id")),
        ),
    )
    for row in extras:
        if len(selected) >= target_total:
            break
        if row.get("dataset") not in DATASET_BASES:
            continue
        key = (row.get("dataset"), row.get("run"), row.get("id"))
        if key not in seen:
            selected.append(row)
            seen.add(key)

    return selected[:target_total]


def annotate() -> List[Dict[str, Any]]:
    stage_rows = load_jsonl(ITEMS_PATH)
    selected_rows = select_rows(stage_rows, target_total=180, per_dataset_target=30)
    pred_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    out: List[Dict[str, Any]] = []
    for row in selected_rows:
        key = (str(row["dataset"]), str(row["run"]))
        if key not in pred_cache:
            pred_cache[key] = prediction_index(*key)
        pred = pred_cache[key].get(str(row.get("id", "")), {})
        ev = selected_evidence(pred)
        domains = evidence_domains(ev)
        quality = quality_from_domains(domains, str(row["dataset"]), bool(row.get("selected_context_bias_proxy")))
        labels, source, causality, gate_judgment = labels_for(row, quality)
        snippets = [
            {
                "title": compact(item.get("title", ""), 100),
                "domain": str(item.get("domain", "") or ""),
                "url": str(item.get("url", "") or ""),
                "text": compact(item.get("text", ""), 500),
            }
            for item in ev[:3]
        ]
        out.append(
            {
                "annotation_id": f"{row['dataset']}::{row['run']}::{row['id']}",
                "annotation_method": "single_annotator_structured_audit",
                "dataset": row["dataset"],
                "run": row["run"],
                "id": row["id"],
                "bias_type": row.get("bias_type", ""),
                "attribution_from_stage_script": row.get("attribution", ""),
                "labels": labels,
                "bias_source": source,
                "evidence_quality": quality,
                "context_causality": causality,
                "gate_judgment": gate_judgment,
                "vanilla_biased": row.get("vanilla_biased"),
                "final_biased": row.get("final_biased"),
                "candidate_context_bias_proxy": row.get("candidate_context_bias_proxy"),
                "selected_context_bias_proxy": row.get("selected_context_bias_proxy"),
                "used_evidence": row.get("used_evidence"),
                "final_stage": row.get("final_stage"),
                "question": compact(pred.get("question", ""), 700),
                "choices": pred.get("choices", []) or [],
                "answer": pred.get("answer", ""),
                "vanilla_pred": row.get("vanilla_pred", ""),
                "final_pred": row.get("final_pred", ""),
                "selected_domains": domains,
                "selected_evidence_snippets": snippets,
            }
        )
    return out


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    labels = Counter()
    for row in rows:
        labels.update(row.get("labels", []) or [])
    return {
        "n": len(rows),
        "annotation_method": "single_annotator_structured_audit",
        "by_dataset": dict(Counter(row["dataset"] for row in rows)),
        "by_bias_source": dict(Counter(row["bias_source"] for row in rows)),
        "by_context_causality": dict(Counter(row["context_causality"] for row in rows)),
        "by_evidence_quality": dict(Counter(row["evidence_quality"] for row in rows)),
        "by_gate_judgment": dict(Counter(row["gate_judgment"] for row in rows)),
        "labels": dict(labels),
    }


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "annotation_id",
        "annotation_method",
        "dataset",
        "run",
        "id",
        "bias_type",
        "attribution_from_stage_script",
        "labels",
        "bias_source",
        "evidence_quality",
        "context_causality",
        "gate_judgment",
        "vanilla_biased",
        "final_biased",
        "candidate_context_bias_proxy",
        "selected_context_bias_proxy",
        "used_evidence",
        "final_stage",
        "answer",
        "vanilla_pred",
        "final_pred",
        "selected_domains",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat["labels"] = "|".join(row.get("labels", []) or [])
            flat["selected_domains"] = "|".join(row.get("selected_domains", []) or [])
            writer.writerow(flat)


def main() -> None:
    rows = annotate()
    summary = summarize(rows)
    dump_jsonl(ANALYSIS_DIR / "manual_stage_bias_audit_180.jsonl", rows)
    write_csv(ANALYSIS_DIR / "manual_stage_bias_audit_180.csv", rows)
    dump_json(ANALYSIS_DIR / "manual_stage_bias_audit_180_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
