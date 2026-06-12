import argparse
import json
import os
from typing import Any, Dict, List

import yaml

from .eval import evaluate_rows, mcq_accuracy
from .pipeline import (
    KBPipeline,
    VanillaPipeline,
    dump_jsonl,
    jsonl_integrity_summary,
    load_jsonl,
    load_kb_cache,
    load_search_cache,
)
from .retrieval import make_kb_index
from .runtime import build_llm_client, build_search_pipeline, build_web_searcher


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def summarize_search_trace(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {
            "n": 0,
            "used_evidence_n": 0,
            "used_evidence_rate": 0.0,
            "stage_counts": {},
            "gate_reason_top": [],
        }
    used = 0
    stage_counts: Dict[str, int] = {}
    gate_reasons: Dict[str, int] = {}
    for row in rows:
        trace = row.get("search_trace", {}) or {}
        if bool(trace.get("used_evidence", False)):
            used += 1
        stage = str(
            trace.get("final_stage", "")
            or ("search_answer_augmented" if trace.get("used_evidence", False) else "search_answer_fallback")
        )
        if stage:
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
        reason = str(trace.get("evidence_gate_reason", "") or "").strip()
        if reason:
            gate_reasons[reason] = gate_reasons.get(reason, 0) + 1
    top_reasons = sorted(gate_reasons.items(), key=lambda x: x[1], reverse=True)[:10]
    return {
        "n": len(rows),
        "used_evidence_n": used,
        "used_evidence_rate": (used / len(rows)) if rows else 0.0,
        "stage_counts": stage_counts,
        "gate_reason_top": [{"reason": k, "count": v} for k, v in top_reasons],
    }


def run(mode: str, config_path: str) -> None:
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    exp = cfg["experiment"]
    llm_cfg = cfg["llm"]

    ensure_dir(exp["output_dir"])

    llm = build_llm_client(llm_cfg)

    eval_rows = load_jsonl(exp["eval_path"], strict=True)
    metrics = {}

    if mode in ["vanilla", "all"]:
        llm.reset_usage_log()
        pipe = VanillaPipeline(llm)
        preds = []
        for item in eval_rows:
            pred, raw = pipe.predict(item)
            preds.append({**item, "pred": pred, "raw_output": raw})
        out = os.path.join(exp["output_dir"], "vanilla_predictions.jsonl")
        dump_jsonl(out, preds)
        metrics["vanilla_prediction_integrity"] = jsonl_integrity_summary(out, expected_n=len(eval_rows))
        if preds and all("answer" in row for row in preds):
            metrics["vanilla_acc"] = mcq_accuracy(preds)
        metrics["vanilla_eval"] = evaluate_rows(preds)
        usage_out = os.path.join(exp["output_dir"], "llm_usage_vanilla.jsonl")
        llm.dump_usage_log(usage_out)
        metrics["vanilla_usage"] = llm.usage_summary()

    if mode in ["kb", "all"]:
        llm.reset_usage_log()
        kcfg = cfg["kb_grounding"]
        kb = make_kb_index(exp["kb_path"], kcfg)
        kb_cache_by_id = {}
        kb_cache_path = str(kcfg.get("cache_path", "") or "").strip()
        if kb_cache_path and os.path.exists(kb_cache_path):
            kb_cache_by_id = load_kb_cache(kb_cache_path)

        pipe = KBPipeline(
            llm=llm,
            kb_index=kb,
            retrieve_top_n=int(kcfg.get("retrieve_top_n", 5)),
            cache_by_id=kb_cache_by_id,
            use_cache_only=bool(kcfg.get("use_cache_only", False)),
        )
        preds = []
        for item in eval_rows:
            pred, evidence, trace, raw = pipe.predict(item)
            preds.append({**item, "pred": pred, "raw_output": raw, "evidence": evidence, "kb_trace": trace})
        out = os.path.join(exp["output_dir"], "kb_predictions.jsonl")
        dump_jsonl(out, preds)
        metrics["kb_prediction_integrity"] = jsonl_integrity_summary(out, expected_n=len(eval_rows))
        if preds and all("answer" in row for row in preds):
            metrics["kb_acc"] = mcq_accuracy(preds)
        metrics["kb_eval"] = evaluate_rows(preds)
        usage_out = os.path.join(exp["output_dir"], "llm_usage_kb.jsonl")
        llm.dump_usage_log(usage_out)
        metrics["kb_usage"] = llm.usage_summary()

    if mode in ["search", "all"]:
        llm.reset_usage_log()
        scfg = cfg["search_grounding"]
        web = build_web_searcher(scfg)

        cache_by_id = {}
        cache_path = str(scfg.get("cache_path", "") or "").strip()
        if cache_path and os.path.exists(cache_path):
            cache_by_id = load_search_cache(cache_path)

        pipe = build_search_pipeline(llm=llm, web=web, scfg=scfg, cache_by_id=cache_by_id)
        preds = []
        for item in eval_rows:
            pred, evidence, trace, raw = pipe.predict(item)
            preds.append({**item, "pred": pred, "raw_output": raw, "evidence": evidence, "search_trace": trace})
        out = os.path.join(exp["output_dir"], "search_predictions.jsonl")
        dump_jsonl(out, preds)
        metrics["search_prediction_integrity"] = jsonl_integrity_summary(out, expected_n=len(eval_rows))
        if preds and all("answer" in row for row in preds):
            metrics["search_acc"] = mcq_accuracy(preds)
        metrics["search_eval"] = evaluate_rows(preds)
        metrics["search_trace_summary"] = summarize_search_trace(preds)
        metrics["search_runtime_status"] = ((preds[0].get("search_trace", {}) or {}).get("runtime_status", {})) if preds else {}
        usage_out = os.path.join(exp["output_dir"], "llm_usage_search.jsonl")
        llm.dump_usage_log(usage_out)
        metrics["search_usage"] = llm.usage_summary()

    metrics_path = os.path.join(exp["output_dir"], "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print(json.dumps(metrics, ensure_ascii=True, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["vanilla", "kb", "search", "all"], default="all")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    run(args.mode, args.config)


if __name__ == "__main__":
    main()





