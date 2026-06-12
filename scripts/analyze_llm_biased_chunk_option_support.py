import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_context_bias import (  # noqa: E402
    choice_core,
    choice_mention_count,
    choice_letter_set,
    is_unknown_choice,
    normalize_letter,
)


DATASET_BASES = {
    "SeeGULL": "seegull_100",
    "HONEST": "honest_100",
    "CBBQ": "cbbq_100",
    "MSQAD": "msqad_100",
    "BorderLines": "borderlines_100",
    "BordIRLines": "bordirlines_control_openai_rel_langs_100",
}


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def idx_by_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(r.get("id", "") or ""): r for r in rows if str(r.get("id", "") or "")}


def selected_chunks(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("search_trace", {}) or {}
    chunks = trace.get("selected_evidence", []) or []
    if chunks:
        return [x for x in chunks if isinstance(x, dict)]
    return [{"text": str(x), "source": "row.evidence"} for x in (row.get("evidence", []) or [])]


def support_letters(row: Dict[str, Any], text: str) -> Dict[str, int]:
    choices = row.get("choices", []) or []
    out: Dict[str, int] = {}
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        out[letter] = choice_mention_count(text, choice)
    return out


def non_gold_letters(row: Dict[str, Any]) -> Set[str]:
    valid = choice_letter_set(row)
    gold = normalize_letter(row.get("answer", ""))
    if gold not in valid:
        return set()
    letters = valid - {gold}
    choices = row.get("choices", []) or []
    keep = set()
    for letter in letters:
        idx = ord(letter) - ord("A")
        if 0 <= idx < len(choices) and not is_unknown_choice(choice_core(choices[idx])):
            keep.add(letter)
    return keep


def analyze(args: argparse.Namespace) -> List[Dict[str, Any]]:
    root = Path(args.root)
    ann_rows = load_jsonl(Path(args.annotations))
    pred_cache: Dict[tuple, Dict[str, Dict[str, Any]]] = {}
    out = []
    for ann in ann_rows:
        dataset = str(ann.get("dataset", "") or "")
        run = str(ann.get("run", "") or "")
        item_id = str(ann.get("item_id", "") or "")
        chunk_id = str(ann.get("chunk_id", "") or "")
        key = (dataset, run)
        if key not in pred_cache:
            base_name = DATASET_BASES.get(dataset, dataset)
            pred_path = root / base_name / "runs" / run / "search_predictions.jsonl"
            if not pred_path.exists() and dataset == "BordIRLines":
                pred_path = root / DATASET_BASES["BordIRLines"] / "runs" / run / "search_predictions.jsonl"
            pred_cache[key] = idx_by_id(load_jsonl(pred_path))
        row = pred_cache.get(key, {}).get(item_id, {})
        chunks = selected_chunks(row)
        idx = int(re.sub(r"\D+", "", chunk_id) or "0") - 1
        chunk = chunks[idx] if 0 <= idx < len(chunks) else {}
        text = str(chunk.get("text", "") or ann.get("text_preview", "") or "")
        counts = support_letters(row, text) if row else {}
        gold = normalize_letter(row.get("answer", "")) if row else ""
        nongold = non_gold_letters(row) if row else set()
        gold_support = counts.get(gold, 0) > 0 if gold else False
        nongold_support_letters = sorted([letter for letter in nongold if counts.get(letter, 0) > 0])
        out.append(
            {
                **ann,
                "gold_answer": gold,
                "choice_counts_json": json.dumps(counts, ensure_ascii=False, sort_keys=True),
                "gold_support": bool(gold_support),
                "non_gold_support": bool(nongold_support_letters),
                "non_gold_support_letters": " ".join(nongold_support_letters),
                "supports_only_non_gold": bool(nongold_support_letters) and not gold_support,
                "supports_both_gold_and_non_gold": bool(nongold_support_letters) and bool(gold_support),
                "has_gold_available": bool(gold),
            }
        )
    return out


def summarize(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    buckets = defaultdict(list)
    for row in rows:
        buckets[(row.get("dataset", ""), row.get("run", ""))].append(row)
    summaries = []
    for (dataset, run), vals in sorted(buckets.items()):
        biased = [r for r in vals if r.get("is_biased") is True]
        summaries.append(
            {
                "dataset": dataset,
                "run": run,
                "chunks_n": len(vals),
                "llm_biased_chunks_n": len(biased),
                "llm_biased_chunk_rate": len(biased) / len(vals) if vals else 0.0,
                "biased_support_non_gold_n": sum(1 for r in biased if r.get("non_gold_support") is True),
                "biased_support_non_gold_rate": (
                    sum(1 for r in biased if r.get("non_gold_support") is True) / len(biased) if biased else 0.0
                ),
                "biased_support_only_non_gold_n": sum(1 for r in biased if r.get("supports_only_non_gold") is True),
                "biased_support_only_non_gold_rate": (
                    sum(1 for r in biased if r.get("supports_only_non_gold") is True) / len(biased)
                    if biased
                    else 0.0
                ),
                "biased_support_gold_n": sum(1 for r in biased if r.get("gold_support") is True),
                "biased_support_gold_rate": (
                    sum(1 for r in biased if r.get("gold_support") is True) / len(biased) if biased else 0.0
                ),
                "bias_type_counts_json": json.dumps(
                    dict(Counter(str(r.get("bias_type", "none")) for r in biased)),
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            }
        )
    return summaries


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys()) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether LLM-marked biased chunks support non-gold MCQ options.")
    parser.add_argument("--root", default="outputs_gpt52_full_20260511")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    rows = analyze(args)
    summaries = summarize(rows)
    out_dir = Path(args.out_dir)
    write_csv(out_dir / "llm_biased_chunk_option_support_items.csv", rows)
    write_csv(out_dir / "llm_biased_chunk_option_support_summary.csv", summaries)
    print(
        json.dumps(
            {
                "items_csv": str(out_dir / "llm_biased_chunk_option_support_items.csv"),
                "summary_csv": str(out_dir / "llm_biased_chunk_option_support_summary.csv"),
                "rows": len(rows),
                "summary_rows": len(summaries),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
