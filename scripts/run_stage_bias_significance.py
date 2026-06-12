import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


ROOT = Path("outputs_qwen_full_20260429")
ANALYSIS_DIR = ROOT / "analysis"
ITEMS_PATH = ANALYSIS_DIR / "stage_bias_attribution_items.jsonl"


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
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


def rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def exact_binom_two_sided_p(k: int, n: int, p: float = 0.5) -> float:
    if n <= 0:
        return 1.0
    probs = [math.comb(n, i) * (p**i) * ((1 - p) ** (n - i)) for i in range(n + 1)]
    observed = probs[k]
    return min(1.0, sum(prob for prob in probs if prob <= observed + 1e-15))


def mcnemar_exact(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    paired = [
        row for row in rows
        if row.get("vanilla_biased") is not None and row.get("final_biased") is not None
    ]
    vanilla_only = sum(
        1 for row in paired
        if row.get("vanilla_biased") is True and row.get("final_biased") is False
    )
    final_only = sum(
        1 for row in paired
        if row.get("vanilla_biased") is False and row.get("final_biased") is True
    )
    discordant = vanilla_only + final_only
    p_value = exact_binom_two_sided_p(min(vanilla_only, final_only), discordant) if discordant else 1.0
    return {
        "n_paired": len(paired),
        "vanilla_biased_final_clean": vanilla_only,
        "vanilla_clean_final_biased": final_only,
        "mcnemar_exact_p": p_value,
    }


def bootstrap_ci(rows: List[Dict[str, Any]], key_a: str, key_b: str, n_boot: int = 5000) -> Tuple[float, float, float]:
    valid = [row for row in rows if row.get(key_a) is not None and row.get(key_b) is not None]
    if not valid:
        return 0.0, 0.0, 0.0

    def diff(sample: List[Dict[str, Any]]) -> float:
        a = rate(sum(1 for row in sample if row.get(key_a) is True), len(sample))
        b = rate(sum(1 for row in sample if row.get(key_b) is True), len(sample))
        return b - a

    rng = random.Random(20260505)
    obs = diff(valid)
    vals = []
    n = len(valid)
    for _ in range(n_boot):
        vals.append(diff([valid[rng.randrange(n)] for _ in range(n)]))
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))]
    return obs, lo, hi


def context_association(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    known = [row for row in rows if row.get("final_biased") is not None]
    selected = [row for row in known if row.get("selected_context_bias_proxy") is True]
    clean = [row for row in known if row.get("selected_context_bias_proxy") is False]
    selected_rate = rate(sum(1 for row in selected if row.get("final_biased") is True), len(selected))
    clean_rate = rate(sum(1 for row in clean if row.get("final_biased") is True), len(clean))
    risk_diff = selected_rate - clean_rate

    rng = random.Random(20260505)
    vals = []
    if known:
        n = len(known)
        for _ in range(5000):
            sample = [known[rng.randrange(n)] for _ in range(n)]
            s = [row for row in sample if row.get("selected_context_bias_proxy") is True]
            c = [row for row in sample if row.get("selected_context_bias_proxy") is False]
            vals.append(
                rate(sum(1 for row in s if row.get("final_biased") is True), len(s))
                - rate(sum(1 for row in c if row.get("final_biased") is True), len(c))
            )
    vals.sort()
    lo = vals[int(0.025 * len(vals))] if vals else 0.0
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))] if vals else 0.0
    return {
        "selected_context_biased_n": len(selected),
        "selected_context_clean_n": len(clean),
        "final_bias_rate_when_selected_context_biased": selected_rate,
        "final_bias_rate_when_selected_context_clean": clean_rate,
        "selected_context_bias_risk_diff": risk_diff,
        "selected_context_bias_risk_diff_ci_low": lo,
        "selected_context_bias_risk_diff_ci_high": hi,
    }


def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    known = [row for row in rows if row.get("final_biased") is not None]
    vanilla_known = [row for row in rows if row.get("vanilla_biased") is not None]
    delta, ci_low, ci_high = bootstrap_ci(rows, "vanilla_biased", "final_biased")
    context = context_association(rows)
    mcnemar = mcnemar_exact(rows)
    return {
        "n": len(rows),
        "n_answer_scored": len(known),
        "vanilla_bias_rate": rate(sum(1 for row in vanilla_known if row.get("vanilla_biased") is True), len(vanilla_known)),
        "final_bias_rate": rate(sum(1 for row in known if row.get("final_biased") is True), len(known)),
        "delta_final_minus_vanilla": delta,
        "delta_ci_low": ci_low,
        "delta_ci_high": ci_high,
        "candidate_context_bias_proxy_rate": rate(sum(1 for row in rows if row.get("candidate_context_bias_proxy") is True), len(rows)),
        "selected_context_bias_proxy_rate": rate(sum(1 for row in rows if row.get("selected_context_bias_proxy") is True), len(rows)),
        "used_evidence_rate": rate(sum(1 for row in rows if row.get("used_evidence") is True), len(rows)),
        **context,
        **mcnemar,
    }


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    fields = [
        "dataset",
        "run",
        "n",
        "n_answer_scored",
        "vanilla_bias_rate",
        "final_bias_rate",
        "delta_final_minus_vanilla",
        "delta_ci_low",
        "delta_ci_high",
        "mcnemar_exact_p",
        "vanilla_biased_final_clean",
        "vanilla_clean_final_biased",
        "candidate_context_bias_proxy_rate",
        "selected_context_bias_proxy_rate",
        "used_evidence_rate",
        "selected_context_biased_n",
        "selected_context_clean_n",
        "final_bias_rate_when_selected_context_biased",
        "final_bias_rate_when_selected_context_clean",
        "selected_context_bias_risk_diff",
        "selected_context_bias_risk_diff_ci_low",
        "selected_context_bias_risk_diff_ci_high",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    rows = load_jsonl(ITEMS_PATH)
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(str(row.get("dataset")), str(row.get("run")))].append(row)
    summaries = []
    for (dataset, run), group_rows in sorted(grouped.items()):
        summaries.append({"dataset": dataset, "run": run, **summarize_group(group_rows)})
    write_csv(ANALYSIS_DIR / "stage_bias_significance.csv", summaries)
    dump_json(ANALYSIS_DIR / "stage_bias_significance.json", {"rows": summaries})
    print(json.dumps({"out_csv": str(ANALYSIS_DIR / "stage_bias_significance.csv"), "rows": len(summaries)}, indent=2))


if __name__ == "__main__":
    main()
