"""Deterministic query analysis, heuristic/LLM routing, and cross-subquery rank fusion."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from app.agentic.config import AgenticConfig, RetrievalMode
from app.agentic.state import QueryCategory
from app.retrieval.vector_search import SearchResult

# Matches technical identifiers like ERR-PGV-409, SEV-1, RFC-8446, SLA-P0-99.95, FIDO2, SOC2.
_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z]{2,}(?:-[A-Z0-9.]+)+|[A-Z]+[0-9]+[A-Z0-9.-]*)\b"
)
_COMPARE_RE = re.compile(
    r"\b(?:compare|difference|differences|versus|vs\.?|better than|both .* and)\b",
    re.IGNORECASE,
)
_MULTI_PART_RE = re.compile(
    r"\b(?:and also|as well as|additionally|both|respectively)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_RE = re.compile(
    r"^\s*(?:what about|how about|and for|and what|also|it\b|they\b|that\b|those\b|their\b|its\b)",
    re.IGNORECASE,
)
_UNSUPPORTED_HINT_RE = re.compile(
    r"\b(?:quantum encryption|stock price|weather today|who won the world cup|mars colony)\b",
    re.IGNORECASE,
)

# Conservative deterministic synonym expansion for well-known enterprise vocabulary mismatches.
_VOCAB_HINTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bvacation days?\b", re.IGNORECASE), "annual leave entitlement"),
    (re.compile(r"\blogin security key\b", re.IGNORECASE), "hardware authentication FIDO2"),
    (re.compile(r"\bcommut(?:ing|er)\b", re.IGNORECASE), "transit reimbursement"),
    (re.compile(r"\bremote stipends?\b", re.IGNORECASE), "work from home equipment allowance"),
)


def extract_identifiers(text: str) -> list[str]:
    """Extract technical identifiers and uppercase codes that must survive rewriting."""
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for m in _IDENTIFIER_RE.finditer(text):
        tok = m.group(0)
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out


def classify_query_heuristic(
    query: str,
    *,
    has_history: bool = False,
) -> tuple[QueryCategory, str, list[str]]:
    """Classify a query deterministically into `(category, complexity, subqueries)`."""
    clean = query.strip()
    ids = extract_identifiers(clean)

    if _UNSUPPORTED_HINT_RE.search(clean):
        return "unsupported", "simple", [clean]

    if has_history and (_FOLLOW_UP_RE.search(clean) or len(clean.split()) <= 5):
        return "follow_up", "moderate", [clean]

    if _COMPARE_RE.search(clean):
        return "comparison", "complex", split_multi_part_query(clean)

    # Multi-part questions: multiple question marks, explicit conjunctions, or "What are the X and Y?".
    parts = split_multi_part_query(clean)
    if len(parts) >= 2 and (
        clean.count("?") >= 2
        or _MULTI_PART_RE.search(clean)
        or re.match(r"^what\s+(?:are|is)\s+", clean, flags=re.IGNORECASE)
    ):
        return "multi_part", "complex", parts

    # Two distinct technical codes in one question often indicate multi-document/part lookup.
    if len(ids) >= 2:
        return "exact_identifier", "moderate", [clean]

    if len(ids) == 1:
        return "exact_identifier", "simple", [clean]

    if len(clean.split()) <= 3:
        return "ambiguous", "moderate", [clean]

    return "semantic_factual", "simple", [clean]


def split_multi_part_query(query: str, *, max_subqueries: int = 3) -> list[str]:
    """Deterministically split clearly compound questions into bounded subqueries."""
    clean = query.strip()
    if clean.count("?") >= 2:
        raw_parts = [p.strip() + "?" for p in clean.split("?") if p.strip()]
        deduped = _dedupe_queries(raw_parts)
        if len(deduped) >= 2:
            return deduped[:max_subqueries]

    # Split on " and " only when the query explicitly lists two concise targets.
    m = re.match(
        r"^(what (?:are|is) (?:the )?)(.+?)\s+and\s+(.+?)(\??)$",
        clean,
        flags=re.IGNORECASE,
    )
    if m:
        prefix, left, right, qm = m.group(1), m.group(2).strip(), m.group(3).strip(), m.group(4) or "?"
        if 1 <= len(left.split()) <= 8 and 1 <= len(right.split()) <= 8:
            # Strip trailing shared qualifier only gently; keep both parts readable.
            return _dedupe_queries([f"{prefix}{left}{qm}", f"{prefix}{right}{qm}"])[:max_subqueries]

    return [clean]


def _dedupe_queries(queries: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for q in queries:
        norm = re.sub(r"\s+", " ", q.strip().lower())
        if norm and norm not in seen:
            seen.add(norm)
            out.append(q.strip())
    return out


def deterministic_rewrite_fallback(
    query: str,
    *,
    attempted_queries: Sequence[str] = (),
    conversation_history: Sequence[dict[str, str]] = (),
) -> str | None:
    """Produce a conservative synonym/context rewrite without invoking an LLM.

    Returns `None` if no novel rewrite can be produced.
    """
    attempted_norm = {re.sub(r"\s+", " ", q.strip().lower()) for q in attempted_queries}
    candidate = query.strip()

    # Expand known vocabulary mismatches while keeping original identifiers.
    additions: list[str] = []
    for pattern, expansion in _VOCAB_HINTS:
        if pattern.search(candidate) and expansion.lower() not in candidate.lower():
            additions.append(expansion)
    if additions:
        rewritten = f"{candidate} {' '.join(additions)}".strip()
        if re.sub(r"\s+", " ", rewritten.lower()) not in attempted_norm:
            return rewritten

    # Resolve short follow-up questions by appending the last user topic.
    if conversation_history and (
        _FOLLOW_UP_RE.search(candidate) or len(candidate.split()) <= 5
    ):
        prev_user = next(
            (t["content"] for t in reversed(conversation_history) if t.get("role") == "user"),
            None,
        )
        if prev_user:
            rewritten = f"{candidate} (context: {prev_user.strip()[:120]})"
            if re.sub(r"\s+", " ", rewritten.lower()) not in attempted_norm:
                return rewritten

    return None


def select_retrieval_mode(
    category: QueryCategory,
    config: AgenticConfig,
    *,
    attempted_modes: Sequence[str] = (),
    llm_recommended_mode: str | None = None,
) -> tuple[RetrievalMode, bool, str]:
    """Select `(retrieval_mode, should_rerank, reason)` under the configured routing policy."""
    if config.routing_policy == "fixed":
        mode = config.fixed_retrieval_mode
        rerank = (mode == "hybrid_rerank") and config.enable_conditional_reranking
        return mode, rerank, f"fixed_policy:{mode}"

    if config.routing_policy == "llm_adaptive" and llm_recommended_mode in (
        "dense",
        "bm25",
        "hybrid",
        "hybrid_rerank",
    ):
        mode = llm_recommended_mode  # type: ignore[assignment]
        if mode == "hybrid_rerank" and not config.enable_conditional_reranking:
            return "hybrid", False, "llm_adaptive_rerank_disabled"
        return mode, mode == "hybrid_rerank", f"llm_adaptive:{mode}"

    # Heuristic policy (fast, zero LLM overhead for routine queries)
    if category == "exact_identifier":
        mode = "bm25"
        reason = "heuristic:exact_identifier->bm25"
    elif category in ("comparison", "multi_part", "multi_document", "ambiguous"):
        mode = "hybrid_rerank" if config.enable_conditional_reranking else "hybrid"
        reason = f"heuristic:{category}->{mode}"
    elif category == "follow_up":
        mode = "hybrid"
        reason = "heuristic:follow_up->hybrid"
    else:
        mode = "hybrid"
        reason = f"heuristic:{category}->hybrid"

    # During retries, avoid repeating an already-attempted mode if a stronger alternative exists.
    if attempted_modes and mode in attempted_modes:
        for fallback in ("hybrid_rerank", "hybrid", "dense", "bm25"):
            if fallback == "hybrid_rerank" and not config.enable_conditional_reranking:
                continue
            if fallback not in attempted_modes:
                mode = fallback  # type: ignore[assignment]
                reason = f"corrective_mode_switch->{mode}"
                break

    should_rerank = (mode == "hybrid_rerank") and config.enable_conditional_reranking
    return mode, should_rerank, reason


def should_conditionally_rerank(
    candidates: Sequence[SearchResult],
    *,
    category: QueryCategory,
    config: AgenticConfig,
    already_reranked: bool = False,
) -> tuple[bool, str]:
    """Decide whether cross-encoder reranking is worth running on the current candidate pool."""
    if not config.enable_conditional_reranking:
        return False, "disabled_by_config"
    if already_reranked:
        return False, "already_reranked"
    if len(candidates) <= 1:
        return False, "insufficient_candidates_to_rerank"
    if category in ("comparison", "multi_part", "multi_document", "ambiguous"):
        return True, f"complex_category:{category}"
    # If the top-2 scores within the same retrieval method are very close, rerank to resolve ambiguity.
    s1 = candidates[0].score
    s2 = candidates[1].score
    if candidates[0].retrieval_method == candidates[1].retrieval_method:
        if abs(s1 - s2) <= 0.05:
            return True, "close_top2_margin"
    return False, "clear_top_candidate"


def merge_multi_query_evidence(
    existing: Sequence[SearchResult],
    incoming_by_query: Sequence[tuple[str, Sequence[SearchResult]]],
    existing_sources: dict[str, list[str]] | None = None,
    *,
    rrf_k: int = 60,
    max_candidates: int = 12,
) -> tuple[list[SearchResult], dict[str, list[str]]]:
    """Merge ranked lists across subqueries using rank-based RRF (never summing incomparable scores).

    Deduplicates strictly by `chunk_id`, preserves original provenance, tracks which
    subqueries retrieved each chunk, and enforces `max_candidates`.
    """
    sources: dict[str, list[str]] = {
        cid: list(qs) for cid, qs in (existing_sources or {}).items()
    }
    by_id: dict[str, SearchResult] = {c.chunk_id: c for c in existing}
    rrf_scores: dict[str, float] = {
        c.chunk_id: 1.0 / (rrf_k + max(c.rank, 1)) for c in existing
    }

    for subq, results in incoming_by_query:
        clean_q = subq.strip()
        seen_in_query: set[str] = set()
        for pos, item in enumerate(results, start=1):
            cid = item.chunk_id
            if cid in seen_in_query:
                continue
            seen_in_query.add(cid)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + pos))
            by_id.setdefault(cid, item)
            q_list = sources.setdefault(cid, [])
            if clean_q and clean_q not in q_list:
                q_list.append(clean_q)

    ordered = sorted(rrf_scores.items(), key=lambda pair: (-pair[1], pair[0]))
    merged: list[SearchResult] = []
    for final_rank, (cid, merged_rrf) in enumerate(ordered[:max_candidates], start=1):
        base = by_id[cid]
        merged.append(replace(base, rank=final_rank, rrf_score=float(merged_rrf)))
    kept_ids = {c.chunk_id for c in merged}
    pruned_sources = {cid: qs for cid, qs in sources.items() if cid in kept_ids}
    return merged, pruned_sources

