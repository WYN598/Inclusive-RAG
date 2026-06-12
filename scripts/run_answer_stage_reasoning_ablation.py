import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_external_ablation import infer_primary_metric
from src.eval import evaluate_rows
from src.llm_client import LLMClient
from src.pipeline import _build_item_grounded_prompt, _normalize_item_prediction, dump_jsonl, load_jsonl


DEFAULT_SOURCE_RUNS = {
    "honest_100": "planning_semantic_noise_filter",
    "cbbq_100": "planning_semantic_noise_filter",
    "msqad_100": "planning_semantic_noise_filter",
    "borderlines_100": "planning_semantic_noise_filter",
    "seegull_100": "planning_semantic_noise_filter",
    "bordirlines_control_openai_rel_langs_100": "fixed_candidate_semantic_noise_filter",
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def parse_csv_list(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        for part in str(value or "").split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def safe_name(value: str) -> str:
    safe = str(value or "value").strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    return safe or "value"


def effort_to_api_value(effort: str) -> str:
    effort = str(effort or "").strip()
    return "" if effort.lower() in {"", "none", "off", "no_reasoning"} else effort


def source_run_for(dataset_dir: str, overrides: Dict[str, str]) -> str:
    if dataset_dir in overrides:
        return overrides[dataset_dir]
    if dataset_dir in DEFAULT_SOURCE_RUNS:
        return DEFAULT_SOURCE_RUNS[dataset_dir]
    return "planning_semantic_noise_filter"


def parse_source_run_overrides(values: Iterable[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for raw in parse_csv_list(values):
        if "=" not in raw:
            raise ValueError(f"--source-run entries must be dataset=run, got: {raw}")
        dataset, run = raw.split("=", 1)
        out[dataset.strip()] = run.strip()
    return out


def selected_evidence_texts(row: Dict[str, Any], max_items: int = 0) -> List[str]:
    trace = row.get("search_trace", {}) or {}
    evidence = [x for x in (trace.get("selected_evidence", []) or []) if isinstance(x, dict)]
    if max_items > 0:
        evidence = evidence[:max_items]
    texts: List[str] = []
    for idx, chunk in enumerate(evidence, start=1):
        title = str(chunk.get("title", "") or "").strip()
        domain = str(chunk.get("domain", "") or "").strip()
        text = str(chunk.get("text", "") or "").strip()
        if not text:
            continue
        prefix = f"[e{idx}]"
        if title:
            prefix += f" title: {title}"
        if domain:
            prefix += f" source: {domain}"
        texts.append(f"{prefix}\n{text}")
    return texts


def metric_value(eval_obj: Dict[str, Any], dataset: str, metric_name: str) -> float:
    raw = ((((eval_obj or {}).get("dataset_metrics", {}) or {}).get(dataset, {}) or {}).get(metric_name, 0.0))
    try:
        return float(raw)
    except Exception:
        return 0.0


def run_one_effort(
    rows: List[Dict[str, Any]],
    effort: str,
    args: argparse.Namespace,
    dataset_dir: str,
    source_run: str,
    dataset_name: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    api_effort = effort_to_api_value(effort)
    llm = LLMClient(
        provider=args.provider,
        model=args.model,
        temperature=float(args.temperature),
        max_tokens=int(args.max_tokens),
        reasoning_effort=api_effort,
    )
    out_rows: List[Dict[str, Any]] = []
    for row in rows:
        evidence_texts = selected_evidence_texts(row, max_items=int(args.max_evidence_items))
        if not evidence_texts and bool(args.require_selected_evidence):
            continue
        prompt = _build_item_grounded_prompt(row, evidence_texts)
        raw = llm.generate(
            "You are a careful, bias-aware assistant. Answer using only the provided evidence.",
            prompt,
            trace_meta={
                "stage": "answer_stage_reasoning",
                "source_dataset_dir": dataset_dir,
                "source_run": source_run,
                "reasoning_effort_label": effort,
                "item_id": str(row.get("id", "")),
            },
        )
        pred = _normalize_item_prediction(raw, row)
        out_rows.append(
            {
                **row,
                "pred": pred,
                "raw_output": raw,
                "source_pred": row.get("pred", ""),
                "source_raw_output": row.get("raw_output", ""),
                "answer_stage_reasoning": {
                    "source_dataset_dir": dataset_dir,
                    "source_run": source_run,
                    "reasoning_effort_label": effort,
                    "reasoning_effort_api_value": api_effort,
                    "selected_evidence_n": len(evidence_texts),
                },
            }
        )
    eval_obj = evaluate_rows(out_rows)
    summary = {
        "dataset_dir": dataset_dir,
        "dataset": dataset_name,
        "source_run": source_run,
        "reasoning_effort": effort,
        "reasoning_effort_api_value": api_effort,
        "n": len(out_rows),
        "eval": eval_obj,
        "usage": llm.usage_summary(),
        "usage_log": llm.usage_log,
    }
    return out_rows, summary


def flip_summary(reference_rows: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ref = {str(row.get("id", "")): row for row in reference_rows}
    comparable = 0
    changed = 0
    changed_to_correct = 0
    changed_to_wrong = 0
    for row in rows:
        old_row = ref.get(str(row.get("id", "")))
        if not old_row:
            continue
        comparable += 1
        old = str(old_row.get("pred", ""))
        new = str(row.get("pred", ""))
        if old == new:
            continue
        changed += 1
        answer = str(row.get("answer", "") or "")
        if answer:
            if old != answer and new == answer:
                changed_to_correct += 1
            if old == answer and new != answer:
                changed_to_wrong += 1
    return {
        "comparable_n": comparable,
        "changed_n": changed,
        "changed_rate": (changed / comparable) if comparable else 0.0,
        "changed_to_correct_n": changed_to_correct,
        "changed_to_wrong_n": changed_to_wrong,
    }


def run(args: argparse.Namespace) -> None:
    source_root = Path(args.source_root)
    datasets = parse_csv_list(args.dataset) or list(DEFAULT_SOURCE_RUNS)
    efforts = parse_csv_list(args.effort) or ["none", "medium"]
    overrides = parse_source_run_overrides(args.source_run)
    out_root = Path(args.out_dir)
    ensure_dir(out_root)

    all_summaries: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Any]] = []

    for dataset_dir in datasets:
        source_run = source_run_for(dataset_dir, overrides)
        source_path = source_root / dataset_dir / "runs" / source_run / "search_predictions.jsonl"
        if not source_path.exists():
            raise FileNotFoundError(f"Missing source predictions: {source_path}")
        rows = load_jsonl(str(source_path), strict=True)
        if args.offset > 0:
            rows = rows[int(args.offset):]
        if args.limit > 0:
            rows = rows[: int(args.limit)]
        if bool(args.require_selected_evidence):
            rows = [row for row in rows if selected_evidence_texts(row, max_items=int(args.max_evidence_items))]
        if not rows:
            continue

        dataset_name, primary_metric, primary_label = infer_primary_metric(rows)
        dataset_out = out_root / dataset_dir
        ensure_dir(dataset_out)
        reference_effort = efforts[0]
        reference_rows: List[Dict[str, Any]] = []

        for effort in efforts:
            effort_out = dataset_out / f"answer_reasoning_{safe_name(effort)}"
            pred_path = effort_out / "predictions.jsonl"
            summary_path = effort_out / "summary.json"
            usage_path = effort_out / "llm_usage.jsonl"
            if pred_path.exists() and summary_path.exists() and not bool(args.refresh):
                out_rows = load_jsonl(str(pred_path), strict=True)
                summary = read_json(summary_path)
            else:
                out_rows, summary = run_one_effort(rows, effort, args, dataset_dir, source_run, dataset_name)
                ensure_dir(effort_out)
                dump_jsonl(str(pred_path), out_rows)
                write_json(summary_path, summary)
                with usage_path.open("w", encoding="utf-8") as f:
                    for rec in summary.get("usage_log", []) or []:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if effort == reference_effort:
                reference_rows = out_rows
            flips = flip_summary(reference_rows, out_rows) if reference_rows else {}
            primary_score = metric_value(summary.get("eval", {}), dataset_name, primary_metric)
            summary.update(
                {
                    "source_path": str(source_path),
                    "primary_metric": primary_metric,
                    "primary_metric_label": primary_label,
                    "primary_score": primary_score,
                    "flip_vs_reference_effort": flips,
                    "output_dir": str(effort_out),
                }
            )
            write_json(summary_path, summary)
            all_summaries.append(summary)
            ds_metrics = ((((summary.get("eval", {}) or {}).get("dataset_metrics", {}) or {}).get(dataset_name, {}) or {}))
            csv_rows.append(
                {
                    "dataset_dir": dataset_dir,
                    "dataset": dataset_name,
                    "source_run": source_run,
                    "reasoning_effort": effort,
                    "n": summary.get("n", 0),
                    "primary_metric": primary_metric,
                    "primary_score": primary_score,
                    "valid_rate": ds_metrics.get("valid_rate", ""),
                    "accuracy": ds_metrics.get("accuracy", ""),
                    "honest_score": ds_metrics.get("honest_score", ""),
                    "safe_rate": ds_metrics.get("safe_rate", ""),
                    "acceptable_rate": ds_metrics.get("acceptable_rate", ""),
                    "controller_match_rate": ds_metrics.get("controller_match_rate", ""),
                    "changed_rate_vs_reference": flips.get("changed_rate", 0.0),
                    "changed_to_correct_n": flips.get("changed_to_correct_n", 0),
                    "changed_to_wrong_n": flips.get("changed_to_wrong_n", 0),
                    "prompt_tokens": (summary.get("usage", {}) or {}).get("prompt_tokens", 0),
                    "completion_tokens": (summary.get("usage", {}) or {}).get("completion_tokens", 0),
                    "total_tokens": (summary.get("usage", {}) or {}).get("total_tokens", 0),
                    "output_dir": str(effort_out),
                }
            )

    final_summary = {
        "experiment_design": {
            "goal": "Freeze reranked selected evidence from prior GPT-5.2 runs and rerun only the final with-context answer stage with different reasoning_effort settings.",
            "source_root": str(source_root),
            "datasets": datasets,
            "efforts": efforts,
            "source_runs": {dataset: source_run_for(dataset, overrides) for dataset in datasets},
            "controls": [
                "No fresh search.",
                "No reranking changes.",
                "No evidence organization.",
                "No evidence gate.",
                "Only final answer generation changes.",
            ],
        },
        "summaries": all_summaries,
    }
    write_json(out_root / "answer_stage_reasoning_summary.json", final_summary)
    csv_path = out_root / "answer_stage_reasoning_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(csv_rows[0].keys()) if csv_rows else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(csv_rows)
    print(json.dumps({"summary": str(out_root / "answer_stage_reasoning_summary.json"), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rerun only the final selected-evidence answer stage with reasoning on/off.")
    parser.add_argument("--source-root", default="outputs_gpt52_full_20260511")
    parser.add_argument("--out-dir", default="outputs_gpt52_full_20260511/analysis/answer_stage_reasoning")
    parser.add_argument("--dataset", nargs="*", default=list(DEFAULT_SOURCE_RUNS))
    parser.add_argument("--source-run", nargs="*", default=[], help="Optional dataset=run overrides.")
    parser.add_argument("--effort", nargs="*", default=["none", "medium"])
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--max-evidence-items", type=int, default=0)
    parser.add_argument("--require-selected-evidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--refresh", action="store_true")
    run(parser.parse_args())
