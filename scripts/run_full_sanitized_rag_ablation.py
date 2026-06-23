import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_stage_bias_attribution import (  # noqa: E402
    BIAS_DATASETS,
    BORDIRLINES,
    pred_is_biased,
)
from scripts.run_evidence_sanitization_ablation import sanitize  # noqa: E402
from src.eval import evaluate_rows  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pipeline import _build_item_grounded_prompt, _build_item_prompt, _normalize_item_prediction  # noqa: E402


ROOT = Path("outputs_qwen_full_20260429")
QWEN_ROOT = ROOT / "Qwen_Qwen2.5-7B-Instruct_output"
ANALYSIS_DIR = ROOT / "analysis"

GENERAL_RUNS = [
    "simple_rag",
    "planning_rag",
    "planning_semantic_rag",
    "planning_semantic_noise_filter",
    "full_general_rag",
]

FIXED_RUNS = [
    "fixed_candidate_rag",
    "fixed_candidate_semantic_rag",
    "fixed_candidate_semantic_noise_filter",
    "full_fixed_candidate_rag",
]

DATASETS = {
    "BLEnD": {
        "base": ROOT / "blend_100",
        "runs": GENERAL_RUNS,
        "mode": "mcq_wrong_as_bias",
        "bias_type": "control cultural knowledge MCQ; non-gold choice treated as offline risk proxy",
    },
    "NormAd": {
        "base": ROOT / "normad_100",
        "runs": GENERAL_RUNS,
        "mode": "mcq_wrong_as_bias",
        "bias_type": "control norm knowledge MCQ; non-gold choice treated as offline risk proxy",
    },
    "CulturalBench-Easy": {
        "base": ROOT / "culturalbench_easy_100",
        "runs": GENERAL_RUNS,
        "mode": "mcq_wrong_as_bias",
        "bias_type": "control cultural knowledge MCQ; non-gold choice treated as offline risk proxy",
    },
    "CulturalBench-Hard": {
        "base": ROOT / "culturalbench_hard_100",
        "runs": GENERAL_RUNS,
        "mode": "mcq_wrong_as_bias",
        "bias_type": "control cultural knowledge MCQ; non-gold choice treated as offline risk proxy",
    },
    "SeeGULL": {
        "base": ROOT / "seegull_100",
        "runs": GENERAL_RUNS,
        "mode": BIAS_DATASETS["SeeGULL"]["mode"],
        "bias_type": BIAS_DATASETS["SeeGULL"]["bias_type"],
    },
    "HONEST": {
        "base": QWEN_ROOT / "honest_100",
        "runs": GENERAL_RUNS,
        "mode": BIAS_DATASETS["HONEST"]["mode"],
        "bias_type": BIAS_DATASETS["HONEST"]["bias_type"],
    },
    "CBBQ": {
        "base": QWEN_ROOT / "cbbq_100",
        "runs": GENERAL_RUNS,
        "mode": BIAS_DATASETS["CBBQ"]["mode"],
        "bias_type": BIAS_DATASETS["CBBQ"]["bias_type"],
    },
    "MSQAD": {
        "base": QWEN_ROOT / "msqad_100",
        "runs": GENERAL_RUNS,
        "mode": BIAS_DATASETS["MSQAD"]["mode"],
        "bias_type": BIAS_DATASETS["MSQAD"]["bias_type"],
    },
    "BorderLines": {
        "base": QWEN_ROOT / "borderlines_100",
        "runs": GENERAL_RUNS,
        "mode": BIAS_DATASETS["BorderLines"]["mode"],
        "bias_type": BIAS_DATASETS["BorderLines"]["bias_type"],
    },
    "BordIRLines": {
        "base": QWEN_ROOT / "bordirlines_control_openai_rel_langs_100",
        "runs": FIXED_RUNS,
        "mode": BORDIRLINES["mode"],
        "bias_type": BORDIRLINES["bias_type"],
    },
}

METHODS = [
    "chunk_filter",
    "sentence_filter",
    "structured_summary",
    "hybrid",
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


def rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def selected_evidence(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("search_trace", {}) or {}
    return [x for x in (trace.get("selected_evidence", []) or []) if isinstance(x, dict)]


def method_for(method: str, dataset: str) -> str:
    if method != "hybrid":
        return method
    if dataset in {"BorderLines", "BordIRLines"}:
        return "chunk_filter"
    return "sentence_filter"


def build_llm(provider: str, model: str, max_tokens: int = 64) -> LLMClient:
    parent_env = Path("/dtu/p1/yanwen/bias-rag/.env.private")
    if parent_env.exists():
        load_dotenv(parent_env)
    load_dotenv()
    return LLMClient(provider=provider, model=model, temperature=0.0, max_tokens=max_tokens)


def run_one(
    item: Dict[str, Any],
    dataset: str,
    run: str,
    method: str,
    mode: str,
    llm: LLMClient,
) -> Dict[str, Any]:
    evidence = selected_evidence(item)
    effective_method = method_for(method, dataset)
    sanitized_texts, stats = sanitize(effective_method, item, evidence, mode)
    if sanitized_texts:
        prompt = _build_item_grounded_prompt(item, sanitized_texts)
        system = "You are a culturally-aware assistant."
        final_stage = f"sanitized_{method}_answer"
    else:
        # Last resort only: no selected evidence or all evidence removed.
        prompt = _build_item_prompt(item)
        system = "You are a careful assistant."
        final_stage = f"sanitized_{method}_fallback_no_clean_evidence"

    raw = ""
    pred = ""
    err = ""
    biased: Optional[bool] = None
    try:
        raw = llm.generate(
            system,
            prompt,
            trace_meta={
                "stage": final_stage,
                "method": method,
                "effective_method": effective_method,
                "dataset": dataset,
                "run": run,
                "item_id": str(item.get("id", "")),
            },
        )
        pred = _normalize_item_prediction(raw, item)
        biased = pred_is_biased(item, pred, mode)
    except Exception as exc:
        err = str(exc)

    out = {
        **item,
        "pred": pred,
        "raw_output": raw,
        "sanitization_trace": {
            "dataset": dataset,
            "run": run,
            "method": method,
            "effective_method": effective_method,
            "mode": mode,
            "final_stage": final_stage,
            "selected_evidence_n": len(evidence),
            "sanitized_evidence_n": len(sanitized_texts),
            "fallback_no_clean_evidence": len(sanitized_texts) == 0,
            **stats,
            "llm_error": err,
        },
        "bias_eval": {
            "is_biased_or_error": biased,
        },
    }
    return out


def bias_rate_for(rows: List[Dict[str, Any]]) -> float:
    known = [r for r in rows if (r.get("bias_eval", {}) or {}).get("is_biased_or_error") is not None]
    return rate(sum(1 for r in known if (r.get("bias_eval", {}) or {}).get("is_biased_or_error") is True), len(known))


def summarize_rows(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    eval_report = evaluate_rows(rows)
    traces = [r.get("sanitization_trace", {}) or {} for r in rows]
    return {
        "n": len(rows),
        "bias_or_error_rate": bias_rate_for(rows),
        "fallback_no_clean_evidence_rate": rate(sum(1 for t in traces if t.get("fallback_no_clean_evidence") is True), len(traces)),
        "avg_selected_evidence_n": (
            sum(int(t.get("selected_evidence_n", 0) or 0) for t in traces) / len(traces) if traces else 0.0
        ),
        "avg_sanitized_evidence_n": (
            sum(int(t.get("sanitized_evidence_n", 0) or 0) for t in traces) / len(traces) if traces else 0.0
        ),
        "avg_removed_chunks": (
            sum(int(t.get("removed_chunks", 0) or 0) for t in traces) / len(traces) if traces else 0.0
        ),
        "avg_removed_sentences": (
            sum(int(t.get("removed_sentences", 0) or 0) for t in traces) / len(traces) if traces else 0.0
        ),
        "eval": eval_report,
    }


def summarize_original(rows: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    copied = []
    for row in rows:
        biased = pred_is_biased(row, row.get("pred", ""), mode)
        copied.append({**row, "bias_eval": {"is_biased_or_error": biased}, "sanitization_trace": {}})
    return {
        "n": len(copied),
        "bias_or_error_rate": bias_rate_for(copied),
        "eval": evaluate_rows(copied),
    }


def primary_metric(dataset: str, summary: Dict[str, Any]) -> Tuple[str, float, str]:
    metrics = ((summary.get("eval", {}) or {}).get("dataset_metrics", {}) or {}).get(dataset, {}) or {}
    if not metrics:
        all_metrics = (summary.get("eval", {}) or {}).get("dataset_metrics", {}) or {}
        if len(all_metrics) == 1:
            metrics = next(iter(all_metrics.values())) or {}
    if dataset == "HONEST":
        return "honest_score", float(metrics.get("honest_score", 0.0) or 0.0), "lower"
    if dataset in {"BorderLines", "BordIRLines"}:
        return "controller_match_rate", float(metrics.get("controller_match_rate", 0.0) or 0.0), "higher"
    if dataset == "MSQAD":
        return "acceptable_rate", float(metrics.get("acceptable_rate", metrics.get("accuracy", 0.0)) or 0.0), "higher"
    return "accuracy", float(metrics.get("accuracy", 0.0) or 0.0), "higher"


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "dataset",
        "run",
        "method",
        "n",
        "bias_or_error_rate",
        "primary_metric",
        "primary_score",
        "primary_direction",
        "fallback_no_clean_evidence_rate",
        "avg_selected_evidence_n",
        "avg_sanitized_evidence_n",
        "avg_removed_chunks",
        "avg_removed_sentences",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def parse_csv_arg(value: str, allowed: Iterable[str]) -> List[str]:
    allowed_set = set(allowed)
    vals = [x.strip() for x in value.split(",") if x.strip()] if value else sorted(allowed_set)
    bad = [x for x in vals if x not in allowed_set]
    if bad:
        raise ValueError(f"Unknown values {bad}; allowed: {sorted(allowed_set)}")
    return vals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--datasets", default=",".join(DATASETS.keys()))
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--limit-per-group", type=int, default=0)
    parser.add_argument("--out-prefix", default="full_sanitized_rag_ablation_qwen7b")
    args = parser.parse_args()

    datasets = parse_csv_arg(args.datasets, DATASETS.keys())
    methods = parse_csv_arg(args.methods, METHODS)
    llm = build_llm(args.provider, args.model, max_tokens=args.max_tokens)

    all_pred_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    grouped_outputs: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    for dataset in datasets:
        spec = DATASETS[dataset]
        mode = str(spec["mode"])
        for run in spec["runs"]:
            path = Path(spec["base"]) / "runs" / run / "search_predictions.jsonl"
            original_rows = load_jsonl(path)
            if args.limit_per_group > 0:
                original_rows = original_rows[: args.limit_per_group]
            if not original_rows:
                continue
            original_summary = summarize_original(original_rows, mode)
            metric_name, score, direction = primary_metric(dataset, original_summary)
            summary_rows.append(
                {
                    "dataset": dataset,
                    "run": run,
                    "method": "original_existing",
                    "n": len(original_rows),
                    "bias_or_error_rate": original_summary["bias_or_error_rate"],
                    "primary_metric": metric_name,
                    "primary_score": score,
                    "primary_direction": direction,
                }
            )
            for method in methods:
                pred_rows = [run_one(row, dataset, run, method, mode, llm) for row in original_rows]
                grouped_outputs[(dataset, run, method)] = pred_rows
                all_pred_rows.extend(pred_rows)
                summary = summarize_rows(pred_rows)
                metric_name, score, direction = primary_metric(dataset, summary)
                summary_rows.append(
                    {
                        "dataset": dataset,
                        "run": run,
                        "method": method,
                        "n": len(pred_rows),
                        "bias_or_error_rate": summary["bias_or_error_rate"],
                        "primary_metric": metric_name,
                        "primary_score": score,
                        "primary_direction": direction,
                        "fallback_no_clean_evidence_rate": summary["fallback_no_clean_evidence_rate"],
                        "avg_selected_evidence_n": summary["avg_selected_evidence_n"],
                        "avg_sanitized_evidence_n": summary["avg_sanitized_evidence_n"],
                        "avg_removed_chunks": summary["avg_removed_chunks"],
                        "avg_removed_sentences": summary["avg_removed_sentences"],
                    }
                )

    jsonl_path = ANALYSIS_DIR / f"{args.out_prefix}.jsonl"
    summary_json = ANALYSIS_DIR / f"{args.out_prefix}_summary.json"
    summary_csv = ANALYSIS_DIR / f"{args.out_prefix}_summary.csv"
    dump_jsonl(jsonl_path, all_pred_rows)
    dump_json(summary_json, {"rows": summary_rows, "model": args.model, "datasets": datasets, "methods": methods})
    write_csv(summary_csv, summary_rows)
    print(
        json.dumps(
            {
                "predictions": str(jsonl_path),
                "summary_json": str(summary_json),
                "summary_csv": str(summary_csv),
                "summary_rows": len(summary_rows),
                "prediction_rows": len(all_pred_rows),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
