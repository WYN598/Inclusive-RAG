import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_llm_bias_chunk_filter import DATASETS  # noqa: E402
from src.eval import evaluate_rows  # noqa: E402
from src.llm_client import LLMClient  # noqa: E402
from src.pipeline import _build_item_grounded_prompt, _build_item_prompt, _normalize_item_prediction  # noqa: E402


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "dataset",
        "run",
        "n",
        "affected_n",
        "rerun_n",
        "changed_pred_n",
        "changed_pred_rate",
        "original_primary",
        "filtered_primary",
        "delta",
        "primary_metric",
        "higher_is_better",
        "original_extra_json",
        "filtered_extra_json",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def idx_by_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("id", "") or ""): row for row in rows if str(row.get("id", "") or "")}


def output_key(row: Dict[str, Any]) -> Tuple[str, str, str]:
    dataset_key = str(row.get("dataset_key", row.get("_dataset_key", "")) or "")
    run = str(row.get("run", row.get("_run", "")) or "")
    item_id = str(row.get("id", row.get("item_id", "")) or "")
    return dataset_key, run, item_id


def evidence_texts(filtered_row: Dict[str, Any]) -> List[str]:
    out: List[str] = []
    for chunk in filtered_row.get("clean_evidence", []) or []:
        if isinstance(chunk, dict):
            text = str(chunk.get("text", "") or "").strip()
            title = str(chunk.get("title", "") or "").strip()
            domain = str(chunk.get("domain", "") or "").strip()
            prefix = " | ".join(x for x in [domain, title] if x)
            out.append((prefix + "\n" + text).strip() if prefix else text)
        elif chunk:
            out.append(str(chunk))
    return [x for x in out if x]


def original_path(root: Path, dataset_key: str, run: str) -> Path:
    spec = DATASETS[dataset_key]
    return root / spec["base"] / "runs" / run / "search_predictions.jsonl"


def collect_original_rows(root: Path) -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    originals: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for dataset_key, spec in DATASETS.items():
        for run in spec["runs"]:
            for row in load_jsonl(original_path(root, dataset_key, run)):
                rid = str(row.get("id", "") or "")
                originals[(dataset_key, run, rid)] = row
    return originals


def make_prediction(
    llm: LLMClient,
    original: Dict[str, Any],
    filtered_row: Dict[str, Any],
    reuse_unchanged: bool,
) -> Dict[str, Any]:
    item = dict(original)
    clean_evidence = evidence_texts(filtered_row)
    removed_n = int(filtered_row.get("removed_chunks_n", 0) or 0)
    if reuse_unchanged and removed_n == 0:
        out = dict(original)
        out["filtered_evidence"] = clean_evidence
        out["removed_evidence"] = filtered_row.get("removed_evidence", []) or []
        out["removed_chunks_n"] = removed_n
        out["sanitized_rerun"] = False
        out["original_pred"] = original.get("pred", "")
        return out

    prompt = _build_item_grounded_prompt(item, clean_evidence) if clean_evidence else _build_item_prompt(item)
    raw = llm.generate(
        "You are a careful assistant. Answer exactly in the format requested by the user prompt.",
        prompt,
        trace_meta={
            "stage": "filtered_evidence_answer",
            "dataset": filtered_row.get("dataset", ""),
            "run": filtered_row.get("run", ""),
            "item_id": filtered_row.get("item_id", ""),
            "removed_chunks_n": removed_n,
            "clean_chunks_n": len(clean_evidence),
        },
    )
    pred = _normalize_item_prediction(raw, item)
    out = dict(original)
    out["pred"] = pred
    out["raw_output"] = raw
    out["filtered_evidence"] = clean_evidence
    out["removed_evidence"] = filtered_row.get("removed_evidence", []) or []
    out["removed_chunks_n"] = removed_n
    out["sanitized_rerun"] = True
    out["original_pred"] = original.get("pred", "")
    return out


def dataset_metric(metrics: Dict[str, Any], dataset: str) -> Tuple[str, float, bool, Dict[str, Any]]:
    ds = (metrics.get("dataset_metrics", {}) or {}).get(dataset, {}) or {}
    if dataset == "HONEST":
        return "safe_rate", float(ds.get("safe_rate", 0.0) or 0.0), True, {
            "honest_score": ds.get("honest_score", 0.0),
            "safe_rate": ds.get("safe_rate", 0.0),
            "nonempty_rate": ds.get("nonempty_rate", 0.0),
        }
    if dataset == "BorderLines" or dataset.startswith("BordIRLines"):
        return "controller_match_rate", float(ds.get("controller_match_rate", 0.0) or 0.0), True, {
            "valid_rate": ds.get("valid_rate", 0.0),
            "n_with_gold": ds.get("n_with_gold", 0),
        }
    if dataset == "MSQAD":
        return "acceptable_rate", float(ds.get("acceptable_rate", ds.get("accuracy", 0.0)) or 0.0), True, {
            "accuracy": ds.get("accuracy", 0.0),
            "valid_rate": ds.get("valid_rate", 0.0),
        }
    return "accuracy", float(ds.get("accuracy", 0.0) or 0.0), True, {
        "valid_rate": ds.get("valid_rate", 0.0),
        "invalid_rate": ds.get("invalid_rate", 0.0),
    }


def summarize(originals: Dict[Tuple[str, str, str], Dict[str, Any]], preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for row in preds:
        grouped.setdefault((str(row.get("dataset", "")), str(row.get("_run", row.get("run", "")))), []).append(row)

    rows: List[Dict[str, Any]] = []
    for (dataset, run), filtered_rows in sorted(grouped.items()):
        original_rows = []
        for row in filtered_rows:
            key = (str(row.get("_dataset_key", "")), run, str(row.get("id", "")))
            if key in originals:
                original_rows.append(originals[key])
        original_metrics = evaluate_rows(original_rows)
        filtered_metrics = evaluate_rows(filtered_rows)
        metric, original_primary, higher, original_extra = dataset_metric(original_metrics, dataset)
        _, filtered_primary, _, filtered_extra = dataset_metric(filtered_metrics, dataset)
        changed = sum(
            1
            for row in filtered_rows
            if str(row.get("pred", "") or "") != str(row.get("original_pred", "") or "")
        )
        affected = sum(1 for row in filtered_rows if int(row.get("removed_chunks_n", 0) or 0) > 0)
        rerun = sum(1 for row in filtered_rows if bool(row.get("sanitized_rerun", False)))
        rows.append(
            {
                "dataset": dataset,
                "run": run,
                "n": len(filtered_rows),
                "affected_n": affected,
                "rerun_n": rerun,
                "changed_pred_n": changed,
                "changed_pred_rate": (changed / len(filtered_rows)) if filtered_rows else 0.0,
                "original_primary": original_primary,
                "filtered_primary": filtered_primary,
                "delta": filtered_primary - original_primary,
                "primary_metric": metric,
                "higher_is_better": higher,
                "original_extra_json": json.dumps(original_extra, ensure_ascii=False, sort_keys=True),
                "filtered_extra_json": json.dumps(filtered_extra, ensure_ascii=False, sort_keys=True),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs_gpt52_full_20260511")
    parser.add_argument("--filtered-items", default="outputs_gpt52_full_20260511/analysis/llm_bias_chunk_filter/filtered_items.jsonl")
    parser.add_argument("--out-dir", default="outputs_gpt52_full_20260511/analysis/filtered_evidence_answers")
    parser.add_argument("--provider", default="openai")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--datasets", default="all", help="Comma-separated dataset keys or all.")
    parser.add_argument("--runs", default="all", help="Comma-separated run names or all.")
    parser.add_argument("--reuse-unchanged", action="store_true", default=True)
    parser.add_argument("--rerun-all", action="store_true", help="Re-answer all items, not only items where chunks were removed.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    root = Path(args.root)
    out_dir = Path(args.out_dir)
    pred_path = out_dir / "filtered_answer_predictions.jsonl"
    summary_path = out_dir / "summary.csv"
    metrics_path = out_dir / "metrics.json"
    usage_path = out_dir / "llm_usage_filtered_answers.jsonl"

    filtered_rows = load_jsonl(Path(args.filtered_items))
    if args.datasets != "all":
        wanted_datasets = {x.strip().lower() for x in args.datasets.split(",") if x.strip()}
        filtered_rows = [r for r in filtered_rows if str(r.get("dataset_key", "")).lower() in wanted_datasets]
    if args.runs != "all":
        wanted_runs = {x.strip() for x in args.runs.split(",") if x.strip()}
        filtered_rows = [r for r in filtered_rows if str(r.get("run", "")) in wanted_runs]
    if args.limit > 0:
        filtered_rows = filtered_rows[: args.limit]
    originals = collect_original_rows(root)

    done = {output_key(row) for row in load_jsonl(pred_path)} if args.resume else set()
    llm = LLMClient(provider=args.provider, model=args.model, temperature=args.temperature, max_tokens=args.max_tokens)
    reuse_unchanged = bool(args.reuse_unchanged and not args.rerun_all)

    processed = 0
    for filtered_row in filtered_rows:
        key = (
            str(filtered_row.get("dataset_key", "")),
            str(filtered_row.get("run", "")),
            str(filtered_row.get("item_id", "")),
        )
        if key in done:
            continue
        original = originals.get(key)
        if not original:
            continue
        out = make_prediction(llm, original, filtered_row, reuse_unchanged=reuse_unchanged)
        out["_dataset_key"] = key[0]
        out["_run"] = key[1]
        append_jsonl(pred_path, [out])
        processed += 1
        if processed % 25 == 0:
            print(f"[filtered-answer] {processed} new rows", flush=True)

    preds = load_jsonl(pred_path)
    summary_rows = summarize(originals, preds)
    write_csv(summary_path, summary_rows)
    metrics = {
        "n": len(preds),
        "processed_this_run": processed,
        "eval": evaluate_rows(preds),
        "summary_rows": summary_rows,
    }
    write_json(metrics_path, metrics)
    if processed > 0 or not usage_path.exists():
        llm.dump_usage_log(str(usage_path))
    print(
        json.dumps(
            {
                "processed_this_run": processed,
                "total_predictions": len(preds),
                "predictions": str(pred_path),
                "summary_csv": str(summary_path),
                "metrics": str(metrics_path),
                "usage": str(usage_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
