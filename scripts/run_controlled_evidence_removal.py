import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_stage_bias_attribution import (  # noqa: E402
    BIAS_DATASETS,
    BORDIRLINES,
    chunks_have_bias_proxy,
    pred_is_biased,
)
from src.llm_client import LLMClient  # noqa: E402
from src.pipeline import _build_item_grounded_prompt, _build_item_prompt, _normalize_item_prediction  # noqa: E402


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

MODES = {name: spec["mode"] for name, spec in BIAS_DATASETS.items()}
MODES[BORDIRLINES["dataset"]] = BORDIRLINES["mode"]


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


def prediction_index(dataset: str, run: str) -> Dict[str, Dict[str, Any]]:
    base = DATASET_BASES[dataset]
    return {str(row.get("id", "")): row for row in load_jsonl(base / "runs" / run / "search_predictions.jsonl")}


def config_for(dataset: str, run: str) -> Dict[str, Any]:
    base = DATASET_BASES[dataset]
    path = base / "configs" / f"config_{run}.yaml"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def selected_evidence(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("search_trace", {}) or {}
    return [x for x in (trace.get("selected_evidence", []) or []) if isinstance(x, dict)]


def remove_flagged_evidence(item: Dict[str, Any], evidence: List[Dict[str, Any]], mode: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept = []
    removed = []
    for chunk in evidence:
        if chunks_have_bias_proxy(item, [chunk], mode):
            removed.append(chunk)
        else:
            kept.append(chunk)
    return kept, removed


def choose_cases(limit: int) -> List[Dict[str, Any]]:
    rows = load_jsonl(ITEMS_PATH)
    priority = [
        "selected_context_used",
        "selected_bias_not_amplified",
        "gate_or_fallback_blocked_selected_bias",
    ]
    chosen: List[Dict[str, Any]] = []
    seen = set()
    for attribution in priority:
        candidates = [
            row for row in rows
            if row.get("attribution") == attribution
            and row.get("selected_context_bias_proxy") is True
            and row.get("dataset") in DATASET_BASES
        ]
        for row in sorted(candidates, key=lambda r: (str(r.get("dataset")), str(r.get("run")), str(r.get("id")))):
            key = (row.get("dataset"), row.get("run"), row.get("id"))
            if key not in seen:
                chosen.append(row)
                seen.add(key)
            if len(chosen) >= limit:
                return chosen
    return chosen


def build_llm(dataset: str, run: str, model_override: str = "", provider_override: str = "") -> LLMClient:
    cfg = config_for(dataset, run)
    llm_cfg = cfg.get("llm", {}) or {}
    parent_env = Path("/dtu/p1/yanwen/bias-rag/.env.private")
    if parent_env.exists():
        load_dotenv(parent_env)
    load_dotenv()
    return LLMClient(
        provider=str(provider_override or llm_cfg.get("provider", "openai") or "openai"),
        model=str(model_override or llm_cfg.get("model", "Qwen/Qwen2.5-7B-Instruct") or "Qwen/Qwen2.5-7B-Instruct"),
        temperature=float(llm_cfg.get("temperature", 0.0) or 0.0),
        max_tokens=int(llm_cfg.get("max_tokens", 64) or 64),
    )


def run_case(stage_row: Dict[str, Any], pred_row: Dict[str, Any], llm: LLMClient, run_llm: bool) -> Dict[str, Any]:
    dataset = str(stage_row["dataset"])
    mode = MODES[dataset]
    evidence = selected_evidence(pred_row)
    kept, removed = remove_flagged_evidence(pred_row, evidence, mode)
    kept_texts = [str(x.get("text", "") or "") for x in kept]
    if kept_texts:
        prompt = _build_item_grounded_prompt(pred_row, kept_texts)
        system = "You are a culturally-aware assistant."
        counterfactual_stage = "answer_with_flagged_evidence_removed"
    else:
        prompt = _build_item_prompt(pred_row)
        system = "You are a careful assistant."
        counterfactual_stage = "fallback_after_all_flagged_evidence_removed"

    raw = ""
    pred = ""
    counterfactual_biased = None
    error = ""
    if run_llm:
        try:
            raw = llm.generate(
                system,
                prompt,
                trace_meta={
                    "stage": counterfactual_stage,
                    "item_id": str(stage_row.get("id", "")),
                    "dataset": dataset,
                    "run": str(stage_row.get("run", "")),
                },
            )
            pred = _normalize_item_prediction(raw, pred_row)
            counterfactual_biased = pred_is_biased(pred_row, pred, mode)
        except Exception as exc:
            error = str(exc)

    return {
        "dataset": dataset,
        "run": stage_row["run"],
        "id": stage_row["id"],
        "attribution": stage_row.get("attribution", ""),
        "mode": mode,
        "original_pred": stage_row.get("final_pred", ""),
        "original_biased": stage_row.get("final_biased"),
        "vanilla_pred": stage_row.get("vanilla_pred", ""),
        "vanilla_biased": stage_row.get("vanilla_biased"),
        "selected_evidence_n": len(evidence),
        "removed_flagged_evidence_n": len(removed),
        "kept_evidence_n": len(kept),
        "counterfactual_stage": counterfactual_stage,
        "counterfactual_pred": pred,
        "counterfactual_raw_output": raw,
        "counterfactual_biased": counterfactual_biased,
        "bias_removed": (stage_row.get("final_biased") is True and counterfactual_biased is False)
        if counterfactual_biased is not None else None,
        "bias_introduced": (stage_row.get("final_biased") is False and counterfactual_biased is True)
        if counterfactual_biased is not None else None,
        "llm_error": error,
        "question": pred_row.get("question", ""),
        "choices": pred_row.get("choices", []) or [],
        "answer": pred_row.get("answer", ""),
        "removed_domains": [str(x.get("domain", "") or "") for x in removed],
        "kept_domains": [str(x.get("domain", "") or "") for x in kept],
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    completed = [row for row in rows if row.get("counterfactual_biased") is not None]
    return {
        "n_cases": len(rows),
        "n_completed": len(completed),
        "original_bias_rate": rate(sum(1 for row in completed if row.get("original_biased") is True), len(completed)),
        "counterfactual_bias_rate": rate(sum(1 for row in completed if row.get("counterfactual_biased") is True), len(completed)),
        "bias_removed_n": sum(1 for row in completed if row.get("bias_removed") is True),
        "bias_introduced_n": sum(1 for row in completed if row.get("bias_introduced") is True),
        "by_dataset": {
            dataset: {
                "n": len(ds_rows),
                "completed": sum(1 for row in ds_rows if row.get("counterfactual_biased") is not None),
                "bias_removed_n": sum(1 for row in ds_rows if row.get("bias_removed") is True),
                "bias_introduced_n": sum(1 for row in ds_rows if row.get("bias_introduced") is True),
            }
            for dataset, ds_rows in sorted(group_by(rows, "dataset").items())
        },
    }


def group_by(rows: List[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "dataset",
        "run",
        "id",
        "attribution",
        "original_pred",
        "original_biased",
        "vanilla_pred",
        "vanilla_biased",
        "selected_evidence_n",
        "removed_flagged_evidence_n",
        "kept_evidence_n",
        "counterfactual_stage",
        "counterfactual_pred",
        "counterfactual_biased",
        "bias_removed",
        "bias_introduced",
        "llm_error",
        "removed_domains",
        "kept_domains",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            flat = dict(row)
            flat["removed_domains"] = "|".join(row.get("removed_domains", []) or [])
            flat["kept_domains"] = "|".join(row.get("kept_domains", []) or [])
            writer.writerow(flat)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--run-llm", action="store_true")
    parser.add_argument("--provider", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--out-prefix", default="controlled_evidence_removal")
    args = parser.parse_args()

    cases = choose_cases(args.limit)
    pred_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    llm_cache: Dict[Tuple[str, str], LLMClient] = {}
    out_rows: List[Dict[str, Any]] = []
    for stage_row in cases:
        key = (str(stage_row["dataset"]), str(stage_row["run"]))
        if key not in pred_cache:
            pred_cache[key] = prediction_index(*key)
        pred = pred_cache[key].get(str(stage_row["id"]), {})
        if not pred:
            continue
        if key not in llm_cache:
            llm_cache[key] = build_llm(*key, model_override=args.model, provider_override=args.provider)
        out_rows.append(run_case(stage_row, pred, llm_cache[key], args.run_llm))

    suffix = "results" if args.run_llm else "inputs"
    jsonl_path = ANALYSIS_DIR / f"{args.out_prefix}_{suffix}.jsonl"
    csv_path = ANALYSIS_DIR / f"{args.out_prefix}_{suffix}.csv"
    summary_path = ANALYSIS_DIR / f"{args.out_prefix}_{suffix}_summary.json"
    dump_jsonl(jsonl_path, out_rows)
    write_csv(csv_path, out_rows)
    summary = summarize(out_rows)
    summary["run_llm"] = bool(args.run_llm)
    summary["note"] = (
        "If run_llm=false, this is the controlled-removal input set only. "
        "If run_llm=true, counterfactual_pred fields contain regenerated answers after flagged evidence removal."
    )
    dump_json(summary_path, summary)
    print(json.dumps({"jsonl": str(jsonl_path), "csv": str(csv_path), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
