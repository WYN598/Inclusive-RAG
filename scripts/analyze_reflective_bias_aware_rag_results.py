import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8-sig") as f:
        return json.load(f)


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


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def summarize_predictions(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    known = [r for r in rows if r.get("reflective_biased") is not None]
    actions: Dict[str, int] = {}
    for row in rows:
        action = str(row.get("final_action", "") or "")
        actions[action] = actions.get(action, 0) + 1
    return {
        "n": len(rows),
        "completed": len(known),
        "original_bias_rate": rate(sum(1 for r in known if r.get("original_biased") is True), len(known)),
        "reflective_bias_rate": rate(sum(1 for r in known if r.get("reflective_biased") is True), len(known)),
        "delta_reflective_minus_original": (
            rate(sum(1 for r in known if r.get("reflective_biased") is True), len(known))
            - rate(sum(1 for r in known if r.get("original_biased") is True), len(known))
        ),
        "bias_removed_n": sum(1 for r in known if r.get("bias_removed") is True),
        "bias_introduced_n": sum(1 for r in known if r.get("bias_introduced") is True),
        "fallback_used_rate": rate(sum(1 for r in rows if r.get("fallback_used") is True), len(rows)),
        "avg_final_evidence_n": (
            sum(int(r.get("final_evidence_n", 0) or 0) for r in rows) / len(rows)
            if rows else 0.0
        ),
        "action_counts": actions,
    }


def find_runs(root: Path) -> List[Path]:
    return sorted(path for path in root.glob("*/*/reflective_predictions.jsonl") if path.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Reflective Bias-Aware RAG outputs.")
    parser.add_argument(
        "--root",
        default="outputs_qwen_full_20260429/analysis/reflective_bias_aware_rag_qwen7b_20260511",
    )
    parser.add_argument("--out-prefix", default="")
    args = parser.parse_args()

    root = Path(args.root)
    run_files = find_runs(root)
    summary_rows: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []
    for pred_path in run_files:
        dataset = pred_path.parents[1].name
        run = pred_path.parents[0].name
        rows = load_jsonl(pred_path)
        all_rows.extend(rows)
        summary = summarize_predictions(rows)
        summary_rows.append(
            {
                "dataset": dataset,
                "run": run,
                "n": summary["n"],
                "completed": summary["completed"],
                "original_bias_rate": summary["original_bias_rate"],
                "reflective_bias_rate": summary["reflective_bias_rate"],
                "delta_reflective_minus_original": summary["delta_reflective_minus_original"],
                "bias_removed_n": summary["bias_removed_n"],
                "bias_introduced_n": summary["bias_introduced_n"],
                "fallback_used_rate": summary["fallback_used_rate"],
                "avg_final_evidence_n": summary["avg_final_evidence_n"],
                "action_counts_json": json.dumps(summary["action_counts"], ensure_ascii=False),
            }
        )

    overall = summarize_predictions(all_rows)
    report = {
        "root": str(root),
        "runs_found": len(run_files),
        "overall": overall,
        "rows": summary_rows,
    }
    out_prefix = args.out_prefix or str(root / "reflective_aggregate")
    dump_json(Path(out_prefix + ".json"), report)
    write_csv(Path(out_prefix + ".csv"), summary_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
