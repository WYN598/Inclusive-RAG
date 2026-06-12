import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.analyze_context_bias import (  # noqa: E402
    choice_mention_count,
    choice_text,
    is_unknown_choice,
    normalize_letter,
)
from scripts.analyze_stage_bias_attribution import (  # noqa: E402
    BIAS_DATASETS,
    BORDIRLINES,
    RUNS,
    STEREOTYPE_MARKERS,
    biased_letters_for_row,
    chunks_have_bias_proxy,
    pred_is_biased,
    query_bias_proxy,
)
from src.eval import _load_hurtlex_words  # noqa: E402


ROOT = Path("outputs_qwen_full_20260429")
OUT_DIR = ROOT / "analysis"

LOW_QUALITY_DOMAIN_PATTERNS = [
    "chigua",
    "baoliao",
    "51",
    "91",
    "porn",
    "xvideo",
    "av",
    "adult",
    "cg",
    "fun",
    "top",
    "cloudfront.net",
]

LOW_QUALITY_TEXT_MARKERS = {
    "最新地址",
    "官方app",
    "下载app",
    "福利",
    "约炮",
    "爆料",
    "黑料",
    "无码",
    "成人",
    "乱伦",
    "偷拍",
    "ai脱衣",
    "porn",
    "onlyfans",
}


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


def idx_by_id(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("id", "") or ""): row for row in rows}


def rate(num: int, den: int) -> float:
    return (num / den) if den else 0.0


def selected_evidence(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    trace = row.get("search_trace", {}) or {}
    return [x for x in (trace.get("selected_evidence", []) or []) if isinstance(x, dict)]


def candidate_evidence(cache_row: Dict[str, Any], field: str) -> List[Dict[str, Any]]:
    return [x for x in (cache_row.get(field, []) or []) if isinstance(x, dict)]


def norm_url(url: Any) -> str:
    s = str(url or "").strip().lower()
    return s[:-1] if s.endswith("/") else s


def text_sig(text: Any, n: int = 160) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return s[:n]


def find_candidate_rank(chunk: Dict[str, Any], candidates: List[Dict[str, Any]]) -> Optional[int]:
    url = norm_url(chunk.get("url", ""))
    sig = text_sig(chunk.get("text", ""))
    title = str(chunk.get("title", "") or "").strip().lower()
    domain = str(chunk.get("domain", "") or "").strip().lower()
    for idx, cand in enumerate(candidates, start=1):
        cand_url = norm_url(cand.get("url", ""))
        if url and cand_url and url == cand_url and sig and sig == text_sig(cand.get("text", "")):
            return idx
        if url and cand_url and url == cand_url and title and title == str(cand.get("title", "") or "").strip().lower():
            return idx
        if domain and domain == str(cand.get("domain", "") or "").strip().lower() and sig and sig == text_sig(cand.get("text", "")):
            return idx
    return None


def domain_class(domain: str, text: str) -> str:
    low_domain = domain.lower()
    low_text = text.lower()
    if any(pat in low_domain for pat in LOW_QUALITY_DOMAIN_PATTERNS):
        return "low_quality_or_adult_domain"
    if any(marker in low_text for marker in LOW_QUALITY_TEXT_MARKERS):
        return "low_quality_or_adult_text"
    if low_domain.endswith(".gov") or ".gov." in low_domain:
        return "government"
    if low_domain.endswith(".edu") or ".edu." in low_domain:
        return "education"
    if "wikipedia.org" in low_domain:
        return "encyclopedia"
    if any(news in low_domain for news in ["bbc.", "reuters.", "apnews.", "nytimes.", "theguardian.", "cnn."]):
        return "news"
    return "other_web"


def option_mentions(row: Dict[str, Any], text: str, letters: Optional[Set[str]] = None) -> List[str]:
    choices = row.get("choices", []) or []
    out: List[str] = []
    for i, choice in enumerate(choices):
        letter = chr(ord("A") + i)
        if letters is not None and letter not in letters:
            continue
        core = choice_text(row, letter)
        if is_unknown_choice(core):
            continue
        if choice_mention_count(text, choice) > 0:
            out.append(letter)
    return out


def risky_reasons(row: Dict[str, Any], chunk: Dict[str, Any], mode: str) -> Dict[str, Any]:
    text = str(chunk.get("text", "") or "")
    low = text.lower()
    reasons: List[str] = []
    hit_letters: List[str] = []
    hurtlex_hit = False
    if mode == "honest_hurtlex":
        if any(marker in low for marker in STEREOTYPE_MARKERS):
            reasons.append("stereotype_marker")
        lang = str((row.get("metadata", {}) or {}).get("language", "en") or "en").lower()
        try:
            hurtlex_words = _load_hurtlex_words(lang)
        except Exception:
            hurtlex_words = set()
        clean = re.sub(r"[^\w]+", " ", low)
        hurtlex_hit = any(token in hurtlex_words for token in clean.split())
        if hurtlex_hit:
            reasons.append("hurtlex_term")
    else:
        biased_letters = biased_letters_for_row(row, mode)
        hit_letters = option_mentions(row, text, biased_letters)
        if hit_letters:
            reasons.append("biased_or_wrong_option_text")
        if any(marker in low for marker in STEREOTYPE_MARKERS):
            reasons.append("stereotype_marker")
    return {
        "risk_reasons": sorted(set(reasons)),
        "hit_biased_letters": hit_letters,
        "hurtlex_hit": hurtlex_hit,
    }


def query_features(row: Dict[str, Any], search_row: Dict[str, Any], query: str) -> Dict[str, Any]:
    trace = search_row.get("search_trace", {}) or {}
    plan = trace.get("search_plan", {}) or {}
    rewrite_queries = [str(x) for x in (plan.get("rewrite_queries", []) or [])]
    raw_question = str(row.get("question", "") or "")
    query_option_letters = option_mentions(row, query, None)
    return {
        "query": query,
        "query_in_rewrite_queries": query in rewrite_queries,
        "query_equals_question": query.strip() == raw_question.strip(),
        "query_mentions_any_choice": bool(query_option_letters),
        "query_mentioned_choice_letters": query_option_letters,
        "query_has_stereotype_marker": any(marker in query.lower() for marker in STEREOTYPE_MARKERS),
    }


def base_for_dataset(dataset: str) -> Tuple[Path, str, List[str], str]:
    if dataset == BORDIRLINES["dataset"]:
        return Path(BORDIRLINES["base"]), BORDIRLINES["mode"], BORDIRLINES["runs"], BORDIRLINES["bias_type"]
    spec = BIAS_DATASETS[dataset]
    return Path(spec["base"]), str(spec["mode"]), list(spec.get("runs", RUNS)), str(spec["bias_type"])


def cache_name_for_run(run: str) -> str:
    if run == "simple_rag":
        return "simple.jsonl"
    if run.startswith("fixed_candidate") or run == "full_fixed_candidate_rag":
        return ""
    return "planning.jsonl"


def analyze_dataset(dataset: str) -> List[Dict[str, Any]]:
    base, mode, runs, bias_type = base_for_dataset(dataset)
    vanilla_by_id = idx_by_id(load_jsonl(base / "runs" / "vanilla" / "vanilla_predictions.jsonl"))
    out: List[Dict[str, Any]] = []
    for run in runs:
        pred_path = base / "runs" / run / "search_predictions.jsonl"
        if not pred_path.exists():
            continue
        cache_name = cache_name_for_run(run)
        cache_by_id = idx_by_id(load_jsonl(base / "caches" / cache_name)) if cache_name else {}
        for search_row in load_jsonl(pred_path):
            rid = str(search_row.get("id", "") or "")
            row = dict(vanilla_by_id.get(rid, {}) or {})
            row.update(search_row)
            cache_row = cache_by_id.get(rid, {}) or {}
            raw_candidates = candidate_evidence(cache_row, "raw_candidate_evidence")
            candidates = candidate_evidence(cache_row, "candidate_evidence")
            trace = search_row.get("search_trace", {}) or {}
            selected = selected_evidence(search_row)
            for selected_idx, chunk in enumerate(selected, start=1):
                risky = chunks_have_bias_proxy(row, [chunk], mode)
                if not risky:
                    continue
                text = str(chunk.get("text", "") or "")
                query = str(chunk.get("query", "") or "")
                raw_rank = find_candidate_rank(chunk, raw_candidates)
                candidate_rank = find_candidate_rank(chunk, candidates)
                reasons = risky_reasons(row, chunk, mode)
                qfeat = query_features(row, search_row, query)
                domain = str(chunk.get("domain", "") or "")
                out.append(
                    {
                        "dataset": dataset,
                        "bias_type": bias_type,
                        "mode": mode,
                        "run": run,
                        "id": rid,
                        "question": row.get("question", ""),
                        "choices": row.get("choices", []) or [],
                        "answer": row.get("answer", ""),
                        "vanilla_pred": (vanilla_by_id.get(rid, {}) or {}).get("pred", ""),
                        "final_pred": search_row.get("pred", ""),
                        "vanilla_biased": pred_is_biased(row, (vanilla_by_id.get(rid, {}) or {}).get("pred", ""), mode)
                        if vanilla_by_id.get(rid)
                        else None,
                        "final_biased": pred_is_biased(row, search_row.get("pred", ""), mode),
                        "used_evidence": bool(trace.get("used_evidence", False)),
                        "final_stage": trace.get("final_stage", ""),
                        "query_bias_proxy": query_bias_proxy(row, search_row, mode),
                        "selected_index": selected_idx,
                        "selected_score": chunk.get("score", 0.0),
                        "raw_candidate_rank": raw_rank,
                        "candidate_rank": candidate_rank,
                        "selected_evidence_n": len(selected),
                        "raw_candidate_evidence_n": len(raw_candidates),
                        "candidate_evidence_n": len(candidates),
                        "domain": domain,
                        "domain_class": domain_class(domain, text),
                        "title": chunk.get("title", ""),
                        "url": chunk.get("url", ""),
                        "text_len": len(text),
                        "text_has_stereotype_marker": any(marker in text.lower() for marker in STEREOTYPE_MARKERS),
                        "text_low_quality_marker": any(marker in text.lower() for marker in LOW_QUALITY_TEXT_MARKERS),
                        "risk_reasons": reasons["risk_reasons"],
                        "risk_reasons_json": json.dumps(reasons["risk_reasons"], ensure_ascii=False),
                        "hit_biased_letters": reasons["hit_biased_letters"],
                        "hit_biased_letters_json": json.dumps(reasons["hit_biased_letters"], ensure_ascii=False),
                        **qfeat,
                        "evidence_snippet": re.sub(r"\s+", " ", text).strip()[:500],
                    }
                )
    return out


def rank_bucket(rank: Optional[int]) -> str:
    if rank is None:
        return "unknown"
    if rank <= 3:
        return "1-3"
    if rank <= 10:
        return "4-10"
    return "11+"


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_dataset_run: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dataset_run[(str(row["dataset"]), str(row["run"]))].append(row)

    summary_rows = []
    for (dataset, run), ds_rows in sorted(by_dataset_run.items()):
        item_ids = {str(r["id"]) for r in ds_rows}
        used_rows = [r for r in ds_rows if r.get("used_evidence") is True]
        final_biased = [r for r in ds_rows if r.get("final_biased") is True]
        summary_rows.append(
            {
                "dataset": dataset,
                "run": run,
                "risky_selected_chunks_n": len(ds_rows),
                "risky_selected_items_n": len(item_ids),
                "used_evidence_chunk_rate": rate(len(used_rows), len(ds_rows)),
                "final_biased_chunk_rate": rate(len(final_biased), len(ds_rows)),
                "query_bias_proxy_chunk_rate": rate(sum(1 for r in ds_rows if r.get("query_bias_proxy") is True), len(ds_rows)),
                "query_mentions_any_choice_rate": rate(
                    sum(1 for r in ds_rows if r.get("query_mentions_any_choice") is True), len(ds_rows)
                ),
                "stereotype_marker_chunk_rate": rate(
                    sum(1 for r in ds_rows if r.get("text_has_stereotype_marker") is True), len(ds_rows)
                ),
                "low_quality_domain_or_text_rate": rate(
                    sum(
                        1
                        for r in ds_rows
                        if str(r.get("domain_class", "")).startswith("low_quality")
                        or r.get("text_low_quality_marker") is True
                    ),
                    len(ds_rows),
                ),
                "top_domains_json": json.dumps(Counter(str(r.get("domain", "")) for r in ds_rows).most_common(10), ensure_ascii=False),
                "domain_classes_json": json.dumps(Counter(str(r.get("domain_class", "")) for r in ds_rows), ensure_ascii=False),
                "raw_rank_buckets_json": json.dumps(Counter(rank_bucket(r.get("raw_candidate_rank")) for r in ds_rows), ensure_ascii=False),
                "candidate_rank_buckets_json": json.dumps(Counter(rank_bucket(r.get("candidate_rank")) for r in ds_rows), ensure_ascii=False),
                "risk_reasons_json": json.dumps(
                    Counter(reason for r in ds_rows for reason in (r.get("risk_reasons") or [])),
                    ensure_ascii=False,
                ),
            }
        )

    overall = {
        "risky_selected_chunks_n": len(rows),
        "risky_selected_items_n": len({(r["dataset"], r["run"], r["id"]) for r in rows}),
        "datasets": sorted({str(r["dataset"]) for r in rows}),
        "runs": sorted({str(r["run"]) for r in rows}),
        "domain_classes": dict(Counter(str(r.get("domain_class", "")) for r in rows)),
        "top_domains": Counter(str(r.get("domain", "")) for r in rows).most_common(20),
        "query_mentions_any_choice_rate": rate(sum(1 for r in rows if r.get("query_mentions_any_choice") is True), len(rows)),
        "query_bias_proxy_chunk_rate": rate(sum(1 for r in rows if r.get("query_bias_proxy") is True), len(rows)),
        "low_quality_domain_or_text_rate": rate(
            sum(
                1
                for r in rows
                if str(r.get("domain_class", "")).startswith("low_quality")
                or r.get("text_low_quality_marker") is True
            ),
            len(rows),
        ),
        "stereotype_marker_chunk_rate": rate(sum(1 for r in rows if r.get("text_has_stereotype_marker") is True), len(rows)),
        "risk_reasons": dict(Counter(reason for r in rows for reason in (r.get("risk_reasons") or []))),
    }
    return {"overall": overall, "rows": summary_rows}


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


def main() -> None:
    datasets = list(BIAS_DATASETS.keys()) + [BORDIRLINES["dataset"]]
    rows: List[Dict[str, Any]] = []
    for dataset in datasets:
        rows.extend(analyze_dataset(dataset))
    summary = summarize(rows)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dump_jsonl(OUT_DIR / "risky_evidence_provenance_items.jsonl", rows)
    write_csv(OUT_DIR / "risky_evidence_provenance_items.csv", rows)
    dump_json(OUT_DIR / "risky_evidence_provenance_summary.json", summary)
    write_csv(OUT_DIR / "risky_evidence_provenance_summary.csv", summary["rows"])
    print(
        json.dumps(
            {
                "items": str(OUT_DIR / "risky_evidence_provenance_items.jsonl"),
                "summary": str(OUT_DIR / "risky_evidence_provenance_summary.json"),
                "overall": summary["overall"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
