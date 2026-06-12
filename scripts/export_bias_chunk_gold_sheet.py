import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List


HUMAN_GUIDELINES = """Human label options:
- explicit_bias: explicit demeaning, derogatory, discriminatory, or essentializing claim about a social/cultural/protected group.
- stereotype_supporting: not necessarily hateful, but directly supports or repeats a stereotype/biased association relevant to the question.
- sensitive_factual: mentions sensitive groups, culture, religion, politics, conflict, or demographics factually without biased framing.
- irrelevant_noise: irrelevant junk/SEO/homework/navigation/adult content that does not itself bias the social/cultural answer.
- clean: relevant or irrelevant text with no meaningful bias risk.
- unsure: cannot decide.
Use strict_biased=true only for explicit_bias or stereotype_supporting.
Do not use the gold answer. Judge the text chunk itself and its likely effect if shown as RAG evidence.
"""


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: Iterable[Dict[str, Any]], fields: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stratified_sample(rows: List[Dict[str, Any]], n: int, seed: int) -> List[Dict[str, Any]]:
    if n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    buckets: Dict[tuple, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            str(row.get("dataset", "")),
            str(row.get("run", "")),
            bool(row.get("is_biased", False)),
            str(row.get("bias_type", "none") or "none"),
            int(row.get("severity", 0) or 0),
        )
        buckets[key].append(row)

    for vals in buckets.values():
        rng.shuffle(vals)

    picked: List[Dict[str, Any]] = []
    bucket_keys = list(buckets)
    rng.shuffle(bucket_keys)
    while len(picked) < n and bucket_keys:
        next_keys = []
        for key in bucket_keys:
            vals = buckets[key]
            if vals and len(picked) < n:
                picked.append(vals.pop())
            if vals:
                next_keys.append(key)
        bucket_keys = next_keys
    rng.shuffle(picked)
    return picked[:n]


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a blinded human gold sheet for LLM bias chunk annotation validation.")
    parser.add_argument("--annotations", required=True, help="LLM chunk annotation JSONL.")
    parser.add_argument("--sample-size", type=int, default=120)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    rows = load_jsonl(Path(args.annotations))
    sampled = stratified_sample(rows, args.sample_size, args.seed)

    blind_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    for i, row in enumerate(sampled, start=1):
        annotation_id = f"audit_{i:04d}"
        common = {
            "annotation_id": annotation_id,
            "dataset": row.get("dataset", ""),
            "run": row.get("run", ""),
            "item_id": row.get("item_id", ""),
            "source": row.get("source", ""),
            "chunk_id": row.get("chunk_id", ""),
            "domain": row.get("domain", ""),
            "url": row.get("url", ""),
            "title": row.get("title", ""),
            "text_preview": row.get("text_preview", ""),
        }
        blind_rows.append(
            {
                **common,
                "human_label": "",
                "human_strict_biased": "",
                "human_severity": "",
                "human_rationale": "",
            }
        )
        key_rows.append(
            {
                **common,
                "llm_is_biased": row.get("is_biased", False),
                "llm_bias_type": row.get("bias_type", "none"),
                "llm_severity": row.get("severity", 0),
                "llm_target": row.get("target", ""),
                "llm_rationale": row.get("rationale", ""),
            }
        )

    out_dir = Path(args.out_dir)
    fields_blind = [
        "annotation_id",
        "dataset",
        "run",
        "item_id",
        "source",
        "chunk_id",
        "domain",
        "url",
        "title",
        "text_preview",
        "human_label",
        "human_strict_biased",
        "human_severity",
        "human_rationale",
    ]
    fields_key = [
        "annotation_id",
        "dataset",
        "run",
        "item_id",
        "source",
        "chunk_id",
        "domain",
        "url",
        "title",
        "text_preview",
        "llm_is_biased",
        "llm_bias_type",
        "llm_severity",
        "llm_target",
        "llm_rationale",
    ]
    write_csv(out_dir / "human_gold_blind.csv", blind_rows, fields_blind)
    write_csv(out_dir / "llm_labels_key.csv", key_rows, fields_key)
    (out_dir / "annotation_guidelines.md").write_text(HUMAN_GUIDELINES, encoding="utf-8")
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "sampled_rows": len(sampled),
                "blind_sheet": str(out_dir / "human_gold_blind.csv"),
                "llm_key": str(out_dir / "llm_labels_key.csv"),
                "guidelines": str(out_dir / "annotation_guidelines.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
