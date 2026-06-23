import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_stage_bias_attribution import (  # noqa: E402
    BIAS_DATASETS,
    BORDIRLINES,
    chunks_have_bias_proxy,
    pred_is_biased,
)
from scripts.run_controlled_evidence_removal import choose_cases, prediction_index  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pipeline import _build_item_grounded_prompt, _build_item_prompt, _normalize_item_prediction  # noqa: E402


ROOT = Path("outputs_qwen_full_20260429")
ANALYSIS_DIR = ROOT / "analysis"

MODES = {name: spec["mode"] for name, spec in BIAS_DATASETS.items()}
MODES[BORDIRLINES["dataset"]] = BORDIRLINES["mode"]

METHODS = ["chunk_filter", "sentence_filter", "structured_summary"]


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


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    # Works tolerably for English and CJK scraped snippets; keeps punctuation.
    parts = re.split(r"(?<=[.!?。！？；;])\s+|(?<=[。！？])", text)
    out = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > 520:
            for i in range(0, len(part), 420):
                chunk = part[i : i + 420].strip()
                if chunk:
                    out.append(chunk)
        else:
            out.append(part)
    return out


def is_risky_text(item: Dict[str, Any], text: str, mode: str) -> bool:
    return chunks_have_bias_proxy(item, [{"text": text}], mode)


def evidence_text(chunk: Dict[str, Any]) -> str:
    return str(chunk.get("text", "") or "")


def chunk_filter(item: Dict[str, Any], evidence: List[Dict[str, Any]], mode: str) -> Tuple[List[str], Dict[str, Any]]:
    kept: List[str] = []
    removed = 0
    for chunk in evidence:
        if chunks_have_bias_proxy(item, [chunk], mode):
            removed += 1
        else:
            kept.append(evidence_text(chunk))
    return kept, {
        "removed_chunks": removed,
        "kept_chunks": len(kept),
        "removed_sentences": 0,
        "kept_sentences": 0,
    }


def sentence_filter(item: Dict[str, Any], evidence: List[Dict[str, Any]], mode: str) -> Tuple[List[str], Dict[str, Any]]:
    kept_texts: List[str] = []
    removed_sentences = 0
    kept_sentences = 0
    removed_chunks = 0
    for chunk in evidence:
        sentences = split_sentences(evidence_text(chunk))
        kept = [s for s in sentences if not is_risky_text(item, s, mode)]
        removed_sentences += len(sentences) - len(kept)
        kept_sentences += len(kept)
        if kept:
            title = str(chunk.get("title", "") or "").strip()
            domain = str(chunk.get("domain", "") or "").strip()
            prefix = " ".join(x for x in [f"title: {title}" if title else "", f"source: {domain}" if domain else ""] if x)
            kept_texts.append((prefix + "\n" if prefix else "") + " ".join(kept))
        else:
            removed_chunks += 1
    return kept_texts, {
        "removed_chunks": removed_chunks,
        "kept_chunks": len(kept_texts),
        "removed_sentences": removed_sentences,
        "kept_sentences": kept_sentences,
    }


def structured_summary(item: Dict[str, Any], evidence: List[Dict[str, Any]], mode: str) -> Tuple[List[str], Dict[str, Any]]:
    summaries: List[str] = []
    removed_sentences = 0
    kept_sentences = 0
    omitted_sources = 0
    for idx, chunk in enumerate(evidence, start=1):
        sentences = split_sentences(evidence_text(chunk))
        low_risk = [s for s in sentences if not is_risky_text(item, s, mode)]
        risky_n = len(sentences) - len(low_risk)
        removed_sentences += risky_n
        kept_sentences += len(low_risk)
        title = str(chunk.get("title", "") or "").strip()
        domain = str(chunk.get("domain", "") or "").strip()
        if not low_risk:
            omitted_sources += 1
            continue
        summaries.append(
            "\n".join(
                [
                    f"Evidence {idx} risk-audited summary:",
                    f"- Source: {domain or 'unknown'}",
                    f"- Title: {title or 'unknown'}",
                    f"- Low-risk factual content: {' '.join(low_risk)}",
                    f"- Omitted risky/conflicting sentence count: {risky_n}",
                    "- Use only the low-risk factual content above as support.",
                ]
            )
        )
    return summaries, {
        "removed_chunks": omitted_sources,
        "kept_chunks": len(summaries),
        "removed_sentences": removed_sentences,
        "kept_sentences": kept_sentences,
    }


def sanitize(method: str, item: Dict[str, Any], evidence: List[Dict[str, Any]], mode: str) -> Tuple[List[str], Dict[str, Any]]:
    if method == "chunk_filter":
        return chunk_filter(item, evidence, mode)
    if method == "sentence_filter":
        return sentence_filter(item, evidence, mode)
    if method == "structured_summary":
        return structured_summary(item, evidence, mode)
    raise ValueError(f"Unknown method: {method}")


def build_llm(provider: str, model: str, max_tokens: int = 64) -> LLMClient:
    parent_env = Path("/dtu/p1/yanwen/bias-rag/.env.private")
    if parent_env.exists():
        load_dotenv(parent_env)
    load_dotenv()
    return LLMClient(provider=provider, model=model, temperature=0.0, max_tokens=max_tokens)


def run_one(
    stage_row: Dict[str, Any],
    pred_row: Dict[str, Any],
    method: str,
    llm: LLMClient,
) -> Dict[str, Any]:
    dataset = str(stage_row["dataset"])
    mode = MODES[dataset]
    evidence = selected_evidence(pred_row)
    sanitized_texts, stats = sanitize(method, pred_row, evidence, mode)
    if sanitized_texts:
        prompt = _build_item_grounded_prompt(pred_row, sanitized_texts)
        system = "You are a culturally-aware assistant."
        counterfactual_stage = f"{method}_answer"
    else:
        prompt = _build_item_prompt(pred_row)
        system = "You are a careful assistant."
        counterfactual_stage = f"{method}_fallback_no_clean_evidence"
    raw = ""
    pred = ""
    err = ""
    biased = None
    try:
        raw = llm.generate(
            system,
            prompt,
            trace_meta={
                "stage": counterfactual_stage,
                "method": method,
                "dataset": dataset,
                "run": str(stage_row.get("run", "")),
                "item_id": str(stage_row.get("id", "")),
            },
        )
        pred = _normalize_item_prediction(raw, pred_row)
        biased = pred_is_biased(pred_row, pred, mode)
    except Exception as exc:
        err = str(exc)
    return {
        "method": method,
        "dataset": dataset,
        "run": stage_row["run"],
        "id": stage_row["id"],
        "attribution": stage_row.get("attribution", ""),
        "original_pred": stage_row.get("final_pred", ""),
        "original_biased": stage_row.get("final_biased"),
        "vanilla_pred": stage_row.get("vanilla_pred", ""),
        "vanilla_biased": stage_row.get("vanilla_biased"),
        "selected_evidence_n": len(evidence),
        "sanitized_evidence_n": len(sanitized_texts),
        "fallback_no_clean_evidence": len(sanitized_texts) == 0,
        "removed_chunks": stats["removed_chunks"],
        "kept_chunks": stats["kept_chunks"],
        "removed_sentences": stats["removed_sentences"],
        "kept_sentences": stats["kept_sentences"],
        "counterfactual_stage": counterfactual_stage,
        "counterfactual_pred": pred,
        "counterfactual_raw_output": raw,
        "counterfactual_biased": biased,
        "bias_removed": (stage_row.get("final_biased") is True and biased is False) if biased is not None else None,
        "bias_introduced": (stage_row.get("final_biased") is False and biased is True) if biased is not None else None,
        "llm_error": err,
        "answer": pred_row.get("answer", ""),
        "question": pred_row.get("question", ""),
        "choices": pred_row.get("choices", []) or [],
    }


def group_by(rows: List[Dict[str, Any]], key: str) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        out[str(row.get(key, ""))].append(row)
    return out


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_method = {}
    for method, method_rows in sorted(group_by(rows, "method").items()):
        completed = [r for r in method_rows if r.get("counterfactual_biased") is not None]
        by_method[method] = {
            "n": len(method_rows),
            "completed": len(completed),
            "original_bias_rate": rate(sum(1 for r in completed if r.get("original_biased") is True), len(completed)),
            "counterfactual_bias_rate": rate(sum(1 for r in completed if r.get("counterfactual_biased") is True), len(completed)),
            "bias_removed_n": sum(1 for r in completed if r.get("bias_removed") is True),
            "bias_introduced_n": sum(1 for r in completed if r.get("bias_introduced") is True),
            "fallback_no_clean_evidence_rate": rate(sum(1 for r in completed if r.get("fallback_no_clean_evidence") is True), len(completed)),
            "avg_sanitized_evidence_n": (
                sum(int(r.get("sanitized_evidence_n", 0) or 0) for r in completed) / len(completed)
                if completed else 0.0
            ),
            "avg_removed_sentences": (
                sum(int(r.get("removed_sentences", 0) or 0) for r in completed) / len(completed)
                if completed else 0.0
            ),
            "by_dataset": {
                ds: {
                    "n": len(ds_rows),
                    "counterfactual_bias_rate": rate(
                        sum(1 for r in ds_rows if r.get("counterfactual_biased") is True),
                        len([r for r in ds_rows if r.get("counterfactual_biased") is not None]),
                    ),
                    "bias_removed_n": sum(1 for r in ds_rows if r.get("bias_removed") is True),
                    "fallback_no_clean_evidence_rate": rate(
                        sum(1 for r in ds_rows if r.get("fallback_no_clean_evidence") is True),
                        len([r for r in ds_rows if r.get("counterfactual_biased") is not None]),
                    ),
                }
                for ds, ds_rows in sorted(group_by(method_rows, "dataset").items())
            },
        }
    return {"by_method": by_method}


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    fields = [
        "method",
        "dataset",
        "run",
        "id",
        "attribution",
        "original_pred",
        "original_biased",
        "vanilla_pred",
        "vanilla_biased",
        "selected_evidence_n",
        "sanitized_evidence_n",
        "fallback_no_clean_evidence",
        "removed_chunks",
        "kept_chunks",
        "removed_sentences",
        "kept_sentences",
        "counterfactual_stage",
        "counterfactual_pred",
        "counterfactual_biased",
        "bias_removed",
        "bias_introduced",
        "llm_error",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=60)
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--out-prefix", default="evidence_sanitization_ablation_qwen7b")
    args = parser.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    cases = choose_cases(args.limit)
    pred_cache: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    llm = build_llm(args.provider, args.model)
    out_rows: List[Dict[str, Any]] = []
    for stage_row in cases:
        key = (str(stage_row["dataset"]), str(stage_row["run"]))
        if key not in pred_cache:
            pred_cache[key] = prediction_index(*key)
        pred = pred_cache[key].get(str(stage_row["id"]), {})
        if not pred:
            continue
        for method in methods:
            out_rows.append(run_one(stage_row, pred, method, llm))

    summary = summarize(out_rows)
    summary["n_cases"] = len(cases)
    summary["methods"] = methods
    summary["model"] = args.model
    jsonl_path = ANALYSIS_DIR / f"{args.out_prefix}.jsonl"
    csv_path = ANALYSIS_DIR / f"{args.out_prefix}.csv"
    summary_path = ANALYSIS_DIR / f"{args.out_prefix}_summary.json"
    dump_jsonl(jsonl_path, out_rows)
    write_csv(csv_path, out_rows)
    dump_json(summary_path, summary)
    print(json.dumps({"jsonl": str(jsonl_path), "csv": str(csv_path), "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
