from typing import Any, Dict, Optional

from .llm_client import LLMClient
from .pipeline import GeneralSearchPipeline
from .search_grounding import WebSearcher


def build_llm_client(llm_cfg: Dict[str, Any]) -> LLMClient:
    return LLMClient(
        provider=llm_cfg.get("provider", "openai"),
        model=llm_cfg.get("model", "gpt-4o-mini"),
        temperature=float(llm_cfg.get("temperature", 0.2)),
        max_tokens=int(llm_cfg.get("max_tokens", 300)),
        reasoning_effort=str(llm_cfg.get("reasoning_effort", "") or ""),
        stage_reasoning_efforts=dict(
            llm_cfg.get("stage_reasoning_efforts", llm_cfg.get("reasoning_effort_by_stage", {})) or {}
        ),
    )


def build_web_searcher(scfg: Dict[str, Any]) -> WebSearcher:
    return WebSearcher(
        search_engine=str(scfg.get("search_engine", "ddgs")),
        timeout_sec=int(scfg.get("timeout_sec", 8)),
        max_page_chars=int(scfg.get("max_page_chars", 5000)),
        chunk_chars=int(scfg.get("chunk_chars", 900)),
        overlap_chars=int(scfg.get("overlap_chars", 120)),
        min_chars=int(scfg.get("min_chars", 80)),
        min_snippet_chars=int(scfg.get("min_snippet_chars", 60)),
        ignored_domains=list(scfg.get("ignored_domains", [])) or None,
        max_retries=int(scfg.get("max_retries", 2)),
        sleep_min_sec=float(scfg.get("sleep_min_sec", 0.05)),
        sleep_max_sec=float(scfg.get("sleep_max_sec", 0.25)),
        google_region=str(scfg.get("google_region", "us")),
        google_lang=str(scfg.get("google_lang", "en")),
        google_safe=str(scfg.get("google_safe", "off")),
        google_pause_min_sec=float(scfg.get("google_pause_min_sec", 1.0)),
        google_pause_max_sec=float(scfg.get("google_pause_max_sec", 3.0)),
        google_process_factor=int(scfg.get("google_process_factor", 3)),
        google_fallback_to_ddgs=bool(scfg.get("google_fallback_to_ddgs", True)),
        google_fail_open_after=int(scfg.get("google_fail_open_after", 3)),
        google_disable_sec=int(scfg.get("google_disable_sec", 600)),
        search_result_pool_factor=int(scfg.get("search_result_pool_factor", 2)),
    )


def build_search_pipeline(
    llm: LLMClient,
    web: WebSearcher,
    scfg: Dict[str, Any],
    cache_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    include_candidate_details: Optional[bool] = None,
) -> GeneralSearchPipeline:
    search_pipeline_type = str(scfg.get("search_pipeline_type", "general") or "general").strip().lower()
    if search_pipeline_type != "general":
        raise ValueError("search_pipeline_type must be 'general'.")
    return GeneralSearchPipeline(
        llm=llm,
        web=web,
        search_top_n=int(scfg.get("search_top_n", 5)),
        keep_top_k=int(scfg.get("keep_top_k", 3)),
        query_expansion_n=int(scfg.get("query_expansion_n", 2)),
        max_pages=int(scfg.get("max_pages", 8)),
        keep_per_domain=int(scfg.get("keep_per_domain", 2)),
        keep_per_root_domain=int(scfg.get("keep_per_root_domain", 0)),
        llm_query_rewrite=bool(scfg.get("llm_query_rewrite", True)),
        rewrite_policy=str(scfg.get("rewrite_policy", "auto")),
        llm_relevance=bool(scfg.get("llm_relevance", False)),
        llm_relevance_top_m=int(scfg.get("llm_relevance_top_m", 6)),
        embedding_preranker=str(scfg.get("embedding_preranker", "openai")),
        embedding_model=str(scfg.get("embedding_model", "text-embedding-3-small")),
        embedding_preranker_top_m=int(scfg.get("embedding_preranker_top_m", 24)),
        embedding_preranker_weight=float(scfg.get("embedding_preranker_weight", 0.15)),
        semantic_reranker=str(scfg.get("semantic_reranker", "none")),
        semantic_reranker_model=str(scfg.get("semantic_reranker_model", "cross-encoder/ms-marco-MiniLM-L-12-v2")),
        semantic_reranker_top_m=int(scfg.get("semantic_reranker_top_m", 12)),
        semantic_reranker_weight=float(scfg.get("semantic_reranker_weight", 0.2)),
        semantic_reranker_device=str(scfg.get("semantic_reranker_device", "cuda")),
        semantic_reranker_batch_size=int(scfg.get("semantic_reranker_batch_size", 32)),
        diversify_by_url=bool(scfg.get("diversify_by_url", True)),
        domain_priors=dict(scfg.get("domain_priors", {}) or {}),
        preferred_domains=list(scfg.get("preferred_domains", []) or []),
        high_quality_domains=list(scfg.get("high_quality_domains", []) or []),
        preferred_url_keywords=list(scfg.get("preferred_url_keywords", []) or []),
        enable_hyde=bool(scfg.get("enable_hyde", False)),
        hyde_query_n=int(scfg.get("hyde_query_n", 1)),
        enable_query_feedback_retry=bool(scfg.get("enable_query_feedback_retry", True)),
        query_feedback_max_retry=int(scfg.get("query_feedback_max_retry", 1)),
        query_retry_min_top_score=float(scfg.get("query_retry_min_top_score", 0.12)),
        enable_evidence_organization=bool(scfg.get("enable_evidence_organization", True)),
        enable_evidence_gate=bool(scfg.get("enable_evidence_gate", True)),
        min_evidence_score=float(scfg.get("min_evidence_score", 0.16)),
        summary_max_items=int(scfg.get("summary_max_items", 4)),
        low_quality_domains=list(scfg.get("low_quality_domains", []) or []),
        low_quality_url_keywords=list(scfg.get("low_quality_url_keywords", []) or []),
        cache_by_id=cache_by_id or {},
        use_cache_only=bool(scfg.get("use_cache_only", False)),
        include_candidate_details=(
            bool(scfg.get("include_candidate_details", False))
            if include_candidate_details is None
            else bool(include_candidate_details)
        ),
        strict_feature_checks=bool(scfg.get("strict_feature_checks", False)),
    )
