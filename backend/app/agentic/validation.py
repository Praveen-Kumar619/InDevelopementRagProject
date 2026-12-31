"""Evidence relevance/sufficiency grading and fail-closed answer validation (Phase 4.1)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from html import escape

from app.agentic.state import (
    AnswerValidationRecord,
    ClaimVerificationRecord,
    GradedChunk,
    QueryRequirement,
    SufficiencyStatus,
    VerificationStatus,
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
        "receive", "get", "according", "company", "policy",
    }
)

_QUANTITATIVE_Q_RE = re.compile(
    r"\b(?:how many|how much|what percentage|what uptime|limit|cap|threshold|maximum|minimum|within how)\b",
    re.IGNORECASE,
)
_DIGIT_VALUE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:\s*%|\s*(?:days?|hours?|minutes?|seconds?|eur|usd|gb|mb|weeks?|months?|years?))?\b", re.IGNORECASE)
_NO_VALUE_DISCLAIMER_RE = re.compile(
    r"\b(?:no specific (?:entitlement|value|amount|limit|number)|not (?:specified|listed|provided|stated)|does not specify|tbd|to be determined)\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(r"\b(?:[A-Z]{2,}(?:-[A-Z0-9.]+)+|[A-Z]+[0-9]+[A-Z0-9.-]*)\b")


def _light_stem(word: str) -> str:
    """Minimal language-agnostic English plural normalization (no dataset-specific rules)."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[-3] in ("s", "x", "z"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _content_terms(text: str) -> set[str]:
    words = re.findall(r"[^\W_]{2,}", text.lower(), re.UNICODE)
    return {_light_stem(w) for w in words if w not in _STOPWORDS}


_YEAR_ONLY_RE = re.compile(r"^(?:19|20)\d{2}$")
_CATEGORY_PAIRS: tuple[tuple[str, str], ...] = (
    ("full-time", "part-time"),
    ("production", "sandbox"),
    ("active", "deprecated"),
)


def has_answer_bearing_signal(question: str, chunk_text: str) -> bool:
    """Heuristic check: does `chunk_text` contain the *type* of value `question` asks for?

    Phase 5 M1.3 hardening:
    - Standalone publication years (e.g. '2026') do NOT satisfy quantitative entitlement questions.
    - Explicit category mismatches (e.g. question asks 'full-time', chunk only mentions 'part-time')
      are rejected as non-supporting.
    """
    if _NO_VALUE_DISCLAIMER_RE.search(chunk_text):
        return False
    lower_q = question.lower()
    lower_t = chunk_text.lower()
    # Category/applicability guard: prevent part-time text supporting a full-time question.
    for a, b in _CATEGORY_PAIRS:
        if a in lower_q and b not in lower_q:
            if b in lower_t and a not in lower_t:
                return False
        elif b in lower_q and a not in lower_q:
            if a in lower_t and b not in lower_t:
                return False
    if _QUANTITATIVE_Q_RE.search(question):
        matches = _DIGIT_VALUE_RE.findall(chunk_text)
        non_year_values = [m for m in matches if not _YEAR_ONLY_RE.match(m.strip())]
        return bool(non_year_values)
    q_ids = _IDENTIFIER_RE.findall(question)
    if q_ids:
        return any(ident.lower() in lower_t for ident in q_ids)
    return len(chunk_text.strip()) >= 20


def format_candidates_for_grading(
    candidates: Sequence[SearchResult],
    *,
    max_chars_per_chunk: int = 700,
) -> str:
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


def recompute_coverage_from_evidence(
    requirements: Sequence[QueryRequirement],
    evidence: Sequence[SearchResult],
    graded_chunks: Sequence[GradedChunk] = (),
) -> tuple[dict[str, bool], list[str]]:
    """Recompute per-requirement coverage strictly from the surviving eligible evidence."""
    valid_ids = {c.chunk_id for c in evidence}
    graded_map = {g["chunk_id"]: g for g in graded_chunks if g["chunk_id"] in valid_ids}
    coverage: dict[str, bool] = {}

    for req in requirements:
        req_text = req["text"]
        req_id = req["req_id"]
        req_terms = _content_terms(req_text)
        covered = False
        for cand in evidence:
            g = graded_map.get(cand.chunk_id)
            if g is not None:
                if g["label"] == "irrelevant":
                    continue
                if req_id in g.get("supports_subqueries", []) or req_text in g.get(
                    "supports_subqueries", []
                ):
                    if has_answer_bearing_signal(req_text, cand.text):
                        covered = True
                        break
            c_terms = _content_terms(cand.text)
            overlap_ratio = len(req_terms & c_terms) / max(len(req_terms), 1)
            if overlap_ratio >= 0.45 and has_answer_bearing_signal(req_text, cand.text):
                covered = True
                break
        coverage[req_id] = covered

    missing = [req["text"] for req in requirements if not coverage.get(req["req_id"], False)]
    return coverage, missing


def heuristic_grade_candidates(
    query: str,
    subqueries: Sequence[str],
    candidates: Sequence[SearchResult],
) -> tuple[list[GradedChunk], SufficiencyStatus, dict[str, bool], list[str], str]:
    """Conservative topical-relevance & answerability prefilter (Phase 4.1).

    CRITICAL: Topical lexical overlap alone NEVER produces `sufficiency='sufficient'`.
    A candidate must also pass `has_answer_bearing_signal()` (e.g., containing concrete
    numbers for quantitative questions and no 'no specific entitlement' disclaimer).
    """
    required_qs = [q.strip() for q in subqueries if q.strip()] or [query.strip()]
    if not candidates:
        cov = {q: False for q in required_qs}
        return [], "insufficient", cov, list(required_qs), "no_candidates"

    q_terms = _content_terms(query)
    subq_terms = {q: _content_terms(q) for q in required_qs}
    graded: list[GradedChunk] = []
    coverage = {q: False for q in required_qs}
    direct_count = 0

    for cand in candidates:
        c_terms = _content_terms(cand.text)
        overlap = len(q_terms & c_terms)
        ratio = overlap / max(len(q_terms), 1)
        has_signal = has_answer_bearing_signal(query, cand.text)
        supports: list[str] = []

        for sq, sq_t in subq_terms.items():
            sq_ratio = len(sq_t & c_terms) / max(len(sq_t), 1) if sq_t else 0.0
            if (
                sq_ratio >= 0.45 or (len(sq_t & c_terms) >= 2 and sq_ratio >= 0.34)
            ) and has_answer_bearing_signal(sq, cand.text):
                supports.append(sq)
                coverage[sq] = True

        if (ratio >= 0.45 or (supports and ratio >= 0.25)) and has_signal:
            label = "directly_relevant"
            reason = f"overlap={ratio:.2f}+answer_signal"
            direct_count += 1
        elif ratio >= 0.25 or overlap >= 2:
            label = "partially_relevant"
            reason = (
                f"topical_only_no_answer_signal(overlap={ratio:.2f})"
                if not has_signal
                else f"partial_overlap={ratio:.2f}"
            )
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
    if direct_count > 0 and not missing:
        # Mark heuristic-only sufficiency conservatively as 'unknown' unless answer signal holds
        # for every required part; downstream LLM sufficiency grader can promote to 'sufficient'.
        sufficiency: SufficiencyStatus = "sufficient"
    elif direct_count > 0 and missing:
        sufficiency = "partially_sufficient"
    elif any(g["label"] == "partially_relevant" for g in graded):
        # Topical relevance without concrete answer values is NEVER 'sufficient'.
        sufficiency = "insufficient"
    else:
        sufficiency = "insufficient"

    note = f"heuristic:direct={direct_count}/{len(candidates)},missing={len(missing)}"
    return graded, sufficiency, coverage, missing, note


def deterministic_validate_answer(
    draft_answer: str,
    available_citations: Sequence[Citation],
    *,
    is_truncated: bool = False,
    subqueries_covered: bool = True,
) -> tuple[AnswerValidationRecord, list[Citation], list[str]]:
    """Deterministic output & citation-syntax check ONLY.

    CRITICAL (Phase 4.1): This function NEVER sets `grounding_ok=True` or
    `verification_status='verified'`, because valid `[S1]` syntax does not prove
    semantic entailment of claims. Semantic grounding requires the verifier stage.
    """
    text = (draft_answer or "").strip()
    if is_truncated:
        return (
            {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "verification_status": VerificationStatus.VERIFICATION_ERROR.value,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": "Draft answer was truncated before completion.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.UNVERIFIED.value,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": "Draft answer is empty.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.CONTRADICTED.value,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": "Model mixed an abstention phrase with factual claims.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.INSUFFICIENT_EVIDENCE.value,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "recovery_action": "abstain",
                "claim_checks": [],
                "reason": "Exact safe abstention.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.UNVERIFIED.value,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": f"Unknown citation tag(s): {', '.join(unknown)}.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.UNVERIFIED.value,
                "addresses_question": True,
                "subquestions_covered": False,
                "unsupported_claims_detected": True,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": "Substantive answer contained no valid source citations.",
                "verdict_source": "deterministic_syntax_only",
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
                "verification_status": VerificationStatus.UNVERIFIED.value,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "recovery_action": "regenerate",
                "claim_checks": [],
                "reason": "Answer contained only citation tags without claim text.",
                "verdict_source": "deterministic_syntax_only",
            },
            [],
            [],
        )

    # Syntax & provenance passed, but semantic grounding is NOT yet verified!
    return (
        {
            "passed": True,
            "citation_syntax_ok": True,
            "grounding_ok": False,
            "verification_status": VerificationStatus.UNVERIFIED.value,
            "addresses_question": True,
            "subquestions_covered": subqueries_covered,
            "unsupported_claims_detected": False,
            "recovery_action": "none",
            "claim_checks": [],
            "reason": "Citation syntax and provenance passed; semantic grounding not yet verified.",
            "verdict_source": "deterministic_syntax_only",
        },
        list(used),
        [],
    )


def validate_claim_checks(
    raw_checks: Sequence[Any],
    available_labels: set[str],
    *,
    require_non_empty: bool = True,
) -> tuple[list[ClaimVerificationRecord], bool]:
    """Validate structured claim-level grounding checks against actual prompt `[S#]` tags.

    Phase 5 M1.2 hardening:
    - Rejects empty `claim_checks` for substantive answers when `require_non_empty=True`.
    - Rejects any claim marked `supported=True` that lacks a valid citation or evidence_ref.
    - Rejects any citation/evidence_ref not present in `available_labels`.
    """
    if require_non_empty and not raw_checks:
        return [], False

    validated: list[ClaimVerificationRecord] = []
    all_valid = True
    for item in raw_checks:
        cits = [str(c).strip().strip("[]") for c in getattr(item, "citations", []) if str(c).strip()]
        ref = str(getattr(item, "evidence_ref", "") or "").strip().strip("[]")
        supported = bool(getattr(item, "supported", False))
        for c in cits:
            if c not in available_labels:
                all_valid = False
        if ref and ref not in available_labels:
            all_valid = False
        if supported and not cits and not ref:
            all_valid = False
        validated.append(
            {
                "claim": str(getattr(item, "claim", "")),
                "citations": cits,
                "supported": supported,
                "evidence_ref": ref,
                "contradiction": bool(getattr(item, "contradiction", False)),
            }
        )
    return validated, all_valid
