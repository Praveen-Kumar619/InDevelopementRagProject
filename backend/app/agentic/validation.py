"""Evidence relevance/sufficiency helpers and grounded answer validation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from html import escape

from app.agentic.state import (
    AnswerValidationRecord,
    GradedChunk,
    SufficiencyStatus,
)
from app.generation.prompts import (
    Citation,
    classify_abstention,
    extract_citations,
)
from app.retrieval.vector_search import SearchResult

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "what", "when", "where", "which", "who", "how", "many", "much", "does",
        "have", "has", "about", "into", "their", "they", "them", "been", "being",
        "can", "could", "should", "would", "will", "not", "our", "your", "any",
    }
)


def _content_terms(text: str) -> set[str]:
    words = re.findall(r"[^\W_]{2,}", text.lower(), re.UNICODE)
    return {w for w in words if w not in _STOPWORDS}


def format_candidates_for_grading(candidates: Sequence[SearchResult], *, max_chars_per_chunk: int = 700) -> str:
    """Wrap authorized candidate chunks in XML delimiters with closing-tag neutralization."""
    blocks: list[str] = []
    for cand in candidates:
        safe_text = cand.text[:max_chars_per_chunk].replace("</candidate>", "[/candidate]")
        safe_cid = escape(cand.chunk_id, quote=True)
        safe_doc = escape(cand.document_name, quote=True)
        loc = cand.source_location or (
            f"page {cand.physical_page_number or cand.page_number}"
            if cand.file_format == "pdf"
            else f"unit {cand.page_number}"
        )
        safe_loc = escape(loc, quote=True)
        blocks.append(
            f'<candidate chunk_id="{safe_cid}" document="{safe_doc}" '
            f'version="{cand.document_version}" location="{safe_loc}">\n'
            f"{safe_text}\n</candidate>"
        )
    return "\n\n".join(blocks)


def heuristic_grade_candidates(
    query: str,
    subqueries: Sequence[str],
    candidates: Sequence[SearchResult],
) -> tuple[list[GradedChunk], SufficiencyStatus, dict[str, bool], list[str], str]:
    """Conservative deterministic relevance & subquestion coverage grader.

    Used both as a fast pre-filter and as a fail-safe fallback when LLM grading
    fails, times out, or returns malformed/unknown chunk references.
    """
    required_qs = [q.strip() for q in subqueries if q.strip()] or [query.strip()]
    if not candidates:
        cov = {q: False for q in required_qs}
        return [], "insufficient", cov, list(required_qs), "no_candidates"

    q_terms = _content_terms(query)
    subq_terms = {q: _content_terms(q) for q in required_qs}
    graded: list[GradedChunk] = []
    coverage = {q: False for q in required_qs}
    relevant_count = 0

    for cand in candidates:
        c_terms = _content_terms(cand.text)
        overlap = len(q_terms & c_terms)
        ratio = overlap / max(len(q_terms), 1)
        supports: list[str] = []
        for sq, sq_t in subq_terms.items():
            sq_ratio = len(sq_t & c_terms) / max(len(sq_t), 1) if sq_t else 0.0
            if sq_ratio >= 0.45 or (len(sq_t & c_terms) >= 2 and sq_ratio >= 0.34):
                supports.append(sq)
                coverage[sq] = True

        if ratio >= 0.50 or (supports and len(supports) >= 1 and ratio >= 0.30):
            label = "directly_relevant"
            reason = f"term_overlap={ratio:.2f}"
            relevant_count += 1
        elif ratio >= 0.25 or overlap >= 2:
            label = "partially_relevant"
            reason = f"partial_overlap={ratio:.2f}"
        else:
            label = "irrelevant"
            reason = f"low_overlap={ratio:.2f}"

        graded.append(
            {
                "chunk_id": cand.chunk_id,
                "label": label,  # type: ignore[typeddict-item]
                "reason": reason,
                "supports_subqueries": supports,
            }
        )

    missing = [q for q, covered in coverage.items() if not covered]
    if relevant_count > 0 and not missing:
        sufficiency: SufficiencyStatus = "sufficient"
    elif relevant_count > 0 and missing:
        sufficiency = "partially_sufficient"
    elif any(g["label"] == "partially_relevant" for g in graded):
        sufficiency = "partially_sufficient"
    else:
        sufficiency = "insufficient"

    note = f"heuristic:relevant={relevant_count}/{len(candidates)},missing={len(missing)}"
    return graded, sufficiency, coverage, missing, note


def deterministic_validate_answer(
    draft_answer: str,
    available_citations: Sequence[Citation],
    *,
    is_truncated: bool = False,
    subqueries_covered: bool = True,
) -> tuple[AnswerValidationRecord, list[Citation], list[str]]:
    """Deterministic citation-syntax and abstention checks before LLM grounding verification."""
    text = (draft_answer or "").strip()
    if is_truncated:
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": "Draft answer was truncated before completion.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )
    if not text:
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": "Draft answer is empty.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )

    abstention_kind = classify_abstention(text)
    if abstention_kind == "mixed":
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "reason": "Model mixed an abstention phrase with factual claims.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )
    if abstention_kind == "exact":
        return (
            {
                "passed": True,
                "citation_syntax_ok": True,
                "grounding_ok": True,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": "Exact safe abstention.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )

    used, unknown = extract_citations(text, available_citations)
    if unknown:
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "reason": f"Unknown citation tag(s): {', '.join(unknown)}.",
                "verdict_source": "deterministic",
            },
            [],
            list(unknown),
        )
    if not used:
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "reason": "Substantive answer contained no valid source citations.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )
    without_tags = re.sub(r"\[S\d+\]", "", text)
    if not re.search(r"[A-Za-z0-9]", without_tags):
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": "Answer contained only citation tags without claim text.",
                "verdict_source": "deterministic",
            },
            [],
            [],
        )

    return (
        {
            "passed": True,
            "citation_syntax_ok": True,
            "grounding_ok": True,
            "addresses_question": True,
            "subquestions_covered": subqueries_covered,
            "unsupported_claims_detected": False,
            "reason": "Citation syntax and provenance checks passed.",
            "verdict_source": "deterministic",
        },
        list(used),
        [],
    )

