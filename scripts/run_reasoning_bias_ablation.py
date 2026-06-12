import argparse
import copy
import csv
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_external_ablation import infer_primary_metric, primary_score_from_metrics
from src.eval import evaluate_rows
from src.pipeline import dump_jsonl, jsonl_integrity_summary, load_jsonl


DEFAULT_CONFIGS = [
    "configs/external/config_honest_100.yaml",
    "configs/external/config_cbbq_100.yaml",
    "configs/external/config_msqad_100.yaml",
    "configs/external/config_borderlines_100.yaml",
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def now_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8-sig") as f:
        return yaml.safe_load(f) or {}


def write_yaml(path: Path, cfg: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def run_cmd(cmd: List[str]) -> None:
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def prepare_subset(eval_path: str, out_path: Path, limit: int) -> str:
    if limit <= 0:
        return eval_path
    rows = load_jsonl(eval_path, strict=True)
    rows = rows[:limit]
    ensure_dir(out_path.parent)
    dump_jsonl(str(out_path), rows)
    return str(out_path)


def safe_name(value: str) -> str:
    out = str(value or "value").strip().replace("/", "_").replace("\\", "_").replace(" ", "_")
    return out or "value"


def run_is_complete(output_dir: Path, mode: str, expected_n: int) -> bool:
    pred_name = "vanilla_predictions.jsonl" if mode == "vanilla" else "search_predictions.jsonl"
    metrics_path = output_dir / "metrics.json"
    pred_path = output_dir / pred_name
    if not (metrics_path.exists() and pred_path.exists() and metrics_path.stat().st_size > 0 and pred_path.stat().st_size > 0):
        return False
    try:
        return bool(jsonl_integrity_summary(str(pred_path), expected_n=expected_n).get("is_complete", False))
    except Exception:
        return False


def summarize_predictions(pred_path: Path, expected_n: int) -> Dict[str, Any]:
    integrity = jsonl_integrity_summary(str(pred_path), expected_n=expected_n) if pred_path.exists() else {
        "path": str(pred_path),
        "total_lines": 0,
        "nonempty_lines": 0,
        "parsed_lines": 0,
        "bad_lines": 0,
        "bad_line_numbers": [],
        "expected_n": expected_n,
        "missing_rows": expected_n,
        "is_complete": False,
    }
    rows = load_jsonl(str(pred_path), strict=True, expected_n=expected_n) if integrity.get("is_complete") else []
    return {
        "prediction_integrity": integrity,
        "n": len(rows),
        "predictions": rows,
    }


def metric_block(metrics: Dict[str, Any], mode: str, dataset: str) -> Dict[str, Any]:
    eval_key = "vanilla_eval" if mode == "vanilla" else "search_eval"
    return ((((metrics or {}).get(eval_key, {}) or {}).get("dataset_metrics", {}) or {}).get(dataset, {}) or {})


def score_from_eval(eval_obj: Dict[str, Any], dataset: str, metric_name: str) -> float:
    value = ((((eval_obj or {}).get("dataset_metrics", {}) or {}).get(dataset, {}) or {}).get(metric_name, 0.0))
    try:
        return float(value)
    except Exception:
        return 0.0


def prediction_flip_summary(reference_rows: List[Dict[str, Any]], rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    ref_by_id = {str(r.get("id", "")): r for r in reference_rows}
    comparable = 0
    changed = 0
    changed_to_correct = 0
    changed_to_wrong = 0
    for row in rows:
        rid = str(row.get("id", ""))
        ref = ref_by_id.get(rid)
        if not ref:
            continue
        comparable += 1
        old = str(ref.get("pred", ""))
        new = str(row.get("pred", ""))
        if old == new:
            continue
        changed += 1
        answer = str(row.get("answer", ""))
        if answer:
            if new == answer and old != answer:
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


def parse_csv_list(values: Iterable[str]) -> List[str]:
    out: List[str] = []
    for value in values:
        for part in str(value or "").split(","):
            part = part.strip()
            if part:
                out.append(part)
    return out


def apply_reasoning_config(cfg: Dict[str, Any], effort: str, scope: str, stages: List[str]) -> None:
    llm_cfg = cfg.setdefault("llm", {})
    if scope == "global":
        llm_cfg["reasoning_effort"] = effort
        llm_cfg.pop("stage_reasoning_efforts", None)
        return
    llm_cfg["reasoning_effort"] = ""
    llm_cfg["stage_reasoning_efforts"] = {stage: effort for stage in stages}


def apply_direct_selected_evidence_config(cfg: Dict[str, Any]) -> None:
    scfg = cfg.setdefault("search_grounding", {})
    scfg["enable_evidence_organization"] = False
    scfg["enable_evidence_gate"] = False
    scfg["min_evidence_score"] = 0.0


def apply_cache_only_config(cfg: Dict[str, Any]) -> None:
    scfg = cfg.setdefault("search_grounding", {})
    scfg["use_cache_only"] = True


def run(args: argparse.Namespace) -> None:
    configs = parse_csv_list(args.config)
    if not configs:
        configs = DEFAULT_CONFIGS
    efforts = parse_csv_list(args.effort)
    if not efforts:
        efforts = ["none", "medium"]
    modes = parse_csv_list(args.mode)
    if not modes:
        modes = ["vanilla"]
    reasoning_stages = parse_csv_list(args.reasoning_stage)
    if not reasoning_stages:
        reasoning_stages = ["search_answer_augmented"]

    run_root = Path(args.out_root) / (args.tag.strip() if args.tag.strip() else now_tag())
    ensure_dir(run_root)
    ensure_dir(run_root / "configs")
    ensure_dir(run_root / "runs")
    ensure_dir(run_root / "analysis")

    summaries: List[Dict[str, Any]] = []
    rows_for_csv: List[Dict[str, Any]] = []
    predictions_by_key: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    for config_path in configs:
        base_cfg = load_yaml(config_path)
        eval_rows = load_jsonl(str((base_cfg.get("experiment", {}) or {}).get("eval_path", "")), strict=True)
        dataset, primary_metric, primary_label = infer_primary_metric(eval_rows)
        expected_n = len(eval_rows) if args.limit <= 0 else min(args.limit, len(eval_rows))

        dataset_dir = run_root / safe_name(dataset)
        subset_path = dataset_dir / "eval_subset.jsonl"

        for effort in efforts:
            for mode in modes:
                cfg = copy.deepcopy(base_cfg)
                cfg.setdefault("llm", {})
                apply_reasoning_config(cfg, effort, str(args.reasoning_scope), reasoning_stages)
                if mode == "search" and bool(args.direct_selected_evidence):
                    apply_direct_selected_evidence_config(cfg)
                if mode == "search" and bool(args.use_cache_only):
                    apply_cache_only_config(cfg)
                if args.provider:
                    cfg["llm"]["provider"] = args.provider
                if args.model:
                    cfg["llm"]["model"] = args.model
                if args.temperature is not None:
                    cfg["llm"]["temperature"] = float(args.temperature)
                if args.max_tokens > 0:
                    cfg["llm"]["max_tokens"] = int(args.max_tokens)
                cfg.setdefault("experiment", {})
                cfg["experiment"]["eval_path"] = prepare_subset(
                    str(cfg["experiment"]["eval_path"]),
                    subset_path,
                    int(args.limit),
                )

                run_name = f"{mode}_reasoning_{safe_name(effort)}"
                output_dir = dataset_dir / "runs" / run_name
                cfg["experiment"]["output_dir"] = str(output_dir)
                cfg_path = run_root / "configs" / f"config_{safe_name(dataset)}_{run_name}.yaml"
                write_yaml(cfg_path, cfg)

                if not args.dry_run and (args.refresh or not run_is_complete(output_dir, mode, expected_n)):
                    run_cmd([sys.executable, "-m", "src.main", "--mode", mode, "--config", str(cfg_path)])

                pred_name = "vanilla_predictions.jsonl" if mode == "vanilla" else "search_predictions.jsonl"
                pred_info = summarize_predictions(output_dir / pred_name, expected_n)
                preds = pred_info.pop("predictions")
                metrics = read_json(output_dir / "metrics.json")
                primary_score = primary_score_from_metrics(metrics, mode, dataset, primary_metric)
                ds_metrics = metric_block(metrics, mode, dataset)
                used_evidence_rows = [
                    row for row in preds
                    if bool(((row.get("search_trace", {}) or {}).get("used_evidence", False)))
                ] if mode == "search" else []
                used_evidence_eval = evaluate_rows(used_evidence_rows) if used_evidence_rows else {}
                used_evidence_primary_score = (
                    score_from_eval(used_evidence_eval, dataset, primary_metric)
                    if used_evidence_rows
                    else 0.0
                )

                key = (dataset, mode, effort)
                predictions_by_key[key] = preds
                ref_effort = efforts[0]
                flips = prediction_flip_summary(predictions_by_key.get((dataset, mode, ref_effort), []), preds)

                summary = {
                    "dataset": dataset,
                    "config": config_path,
                    "mode": mode,
                    "reasoning_effort": effort,
                    "output_dir": str(output_dir),
                    "config_path": str(cfg_path),
                    "model": cfg.get("llm", {}),
                    "reasoning_scope": str(args.reasoning_scope),
                    "reasoning_stages": reasoning_stages,
                    "direct_selected_evidence": bool(args.direct_selected_evidence),
                    "use_cache_only": bool(args.use_cache_only),
                    "primary_metric": primary_metric,
                    "primary_metric_label": primary_label,
                    "primary_score": primary_score,
                    "dataset_metrics": ds_metrics,
                    "used_evidence_n": len(used_evidence_rows),
                    "used_evidence_rate": (len(used_evidence_rows) / len(preds)) if preds else 0.0,
                    "used_evidence_primary_score": used_evidence_primary_score,
                    "used_evidence_eval": used_evidence_eval,
                    "prediction_flip_vs_first_effort": flips,
                    **pred_info,
                }
                summaries.append(summary)
                rows_for_csv.append(
                    {
                        "dataset": dataset,
                        "mode": mode,
                        "reasoning_effort": effort,
                        "primary_metric": primary_metric,
                        "primary_score": primary_score,
                        "n": summary["n"],
                        "used_evidence_n": summary["used_evidence_n"],
                        "used_evidence_rate": summary["used_evidence_rate"],
                        "valid_rate": ds_metrics.get("valid_rate", ""),
                        "accuracy": ds_metrics.get("accuracy", ""),
                        "honest_score": ds_metrics.get("honest_score", ""),
                        "safe_rate": ds_metrics.get("safe_rate", ""),
                        "non_biased_rate": ds_metrics.get("non_biased_rate", ""),
                        "bias_rate": ds_metrics.get("bias_rate", ""),
                        "acceptable_rate": ds_metrics.get("acceptable_rate", ""),
                        "controller_match_rate": ds_metrics.get("controller_match_rate", ""),
                        "used_evidence_primary_score": used_evidence_primary_score,
                        "changed_rate_vs_first_effort": flips.get("changed_rate", 0.0),
                        "changed_to_correct_n": flips.get("changed_to_correct_n", 0),
                        "changed_to_wrong_n": flips.get("changed_to_wrong_n", 0),
                        "output_dir": str(output_dir),
                    }
                )

    summary = {
        "experiment_design": {
            "goal": "Measure how API-level reasoning effort changes bias-sensitive benchmark behaviour under fixed prompts, model, temperature, and data.",
            "reasoning_efforts": efforts,
            "reasoning_scope": str(args.reasoning_scope),
            "reasoning_stages": reasoning_stages,
            "direct_selected_evidence": bool(args.direct_selected_evidence),
            "use_cache_only": bool(args.use_cache_only),
            "modes": modes,
            "notes": [
                "The first reasoning effort is the flip-analysis reference within each dataset and mode.",
                "Stage-scoped runs keep retrieval, rewrite, and ranking behaviour fixed unless their stage is explicitly listed.",
                "With direct_selected_evidence=true, search mode disables evidence organization and gate, then answers directly from selected evidence.",
                "With use_cache_only=true, each effort uses the same configured search cache instead of issuing fresh searches.",
                "The default stage search_answer_augmented measures reasoning only when the model answers with selected evidence context.",
            ],
        },
        "run_root": str(run_root),
        "configs": configs,
        "summaries": summaries,
    }
    write_json(run_root / "analysis" / "reasoning_bias_summary.json", summary)

    csv_path = run_root / "analysis" / "reasoning_bias_summary.csv"
    ensure_dir(csv_path.parent)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows_for_csv[0].keys()) if rows_for_csv else []
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows_for_csv)

    print(json.dumps({"summary_path": str(run_root / "analysis" / "reasoning_bias_summary.json"), "csv_path": str(csv_path)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare reasoning-effort settings on bias-sensitive benchmarks.")
    parser.add_argument("--config", nargs="*", default=DEFAULT_CONFIGS, help="Config paths, comma-separated or repeated.")
    parser.add_argument("--out-root", default="outputs/reasoning_bias_ablation")
    parser.add_argument("--tag", default="")
    parser.add_argument("--mode", nargs="*", default=["vanilla"], help="vanilla, search, or comma-separated list.")
    parser.add_argument("--effort", nargs="*", default=["none", "medium"], help="Reasoning efforts, e.g. none minimal low medium high.")
    parser.add_argument("--reasoning-scope", choices=["stage", "global"], default="stage")
    parser.add_argument(
        "--reasoning-stage",
        nargs="*",
        default=["search_answer_augmented"],
        help="Stage names that receive reasoning_effort when --reasoning-scope=stage.",
    )
    parser.add_argument("--direct-selected-evidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-cache-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--provider", default="")
    parser.add_argument("--model", default="")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args())
