import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import (
    build_search_cache_fingerprint,
    dump_jsonl,
    load_jsonl,
    write_cache_meta,
)
from src.runtime import build_llm_client, build_search_pipeline, build_web_searcher


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def run(config_path: str, out_cache: str, limit: int = 0) -> None:
    with open(config_path, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)

    exp = cfg["experiment"]
    llm_cfg = cfg["llm"]
    scfg = cfg["search_grounding"]

    rows = load_jsonl(exp["eval_path"], strict=True)
    if limit > 0:
        rows = rows[:limit]

    llm = build_llm_client(llm_cfg)
    web = build_web_searcher(scfg)
    pipe = build_search_pipeline(
        llm=llm,
        web=web,
        scfg=scfg,
        include_candidate_details=True,
    )

    out_dir = os.path.dirname(out_cache) or "."
    ensure_dir(out_dir)
    cache_meta = build_search_cache_fingerprint(cfg)

    # Resume support: if cache exists, skip ids that are already frozen.
    existing_ids = set()
    rewrite_cache = False
    if os.path.exists(out_cache):
        try:
            with open(out_cache + ".meta.json", "r", encoding="utf-8-sig") as mf:
                existing_meta = json.load(mf)
            if json.dumps(existing_meta, sort_keys=True, ensure_ascii=False) != json.dumps(cache_meta, sort_keys=True, ensure_ascii=False):
                rewrite_cache = True
            for r in load_jsonl(out_cache, strict=True):
                rid = str(r.get("id", "")).strip()
                if rid:
                    existing_ids.add(rid)
            if existing_ids:
                print(f"[freeze-search] resume from existing cache: {len(existing_ids)} items", flush=True)
        except Exception:
            # If cache is corrupted/unreadable, start a new file.
            existing_ids = set()
            rewrite_cache = True
    if rewrite_cache:
        existing_ids = set()

    total = len(rows)
    done = 0
    if not rewrite_cache:
        for item in rows:
            rid = str(item.get("id", "")).strip()
            if rid and rid in existing_ids:
                done += 1

    mode = "a" if os.path.exists(out_cache) and existing_ids and not rewrite_cache else "w"
    with open(out_cache, mode, encoding="utf-8") as f:
        for item in rows:
            rid = str(item.get("id", "")).strip()
            if rid and rid in existing_ids:
                continue

            _, trace = pipe.prepare_evidence(item)
            row = {
                "id": rid,
                "question": item.get("question", ""),
                "frozen_at_utc": dt.datetime.utcnow().isoformat() + "Z",
                **trace,
            }
            # Search cache rows can contain arbitrary fetched webpage text.
            # ASCII-escaped JSONL avoids raw invalid/odd Unicode bytes from
            # breaking line-oriented cache reads on later resume/eval steps.
            f.write(json.dumps(row, ensure_ascii=True) + "\n")
            f.flush()
            done += 1
            if done % 10 == 0 or done == total:
                print(f"[freeze-search] {done}/{total}", flush=True)

    usage_path = os.path.join(out_dir, "llm_usage_freeze_search.jsonl")
    llm.dump_usage_log(usage_path)
    write_cache_meta(out_cache, cache_meta)

    summary = {
        "cache_path": out_cache,
        "num_items": done,
        "cache_meta_path": out_cache + ".meta.json",
        "config": config_path,
        "provider": llm.provider,
        "usage_path": usage_path,
        "usage_summary": llm.usage_summary(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Freeze search retrieval artifacts for reproducible search-grounding experiments.")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--out-cache", default="outputs/search_cache.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    run(args.config, args.out_cache, args.limit)
