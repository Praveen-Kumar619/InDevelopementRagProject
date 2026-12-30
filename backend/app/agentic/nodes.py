"""Modular LangGraph node implementations for Phase 4 Stateful Agentic RAG."""

from __future__ import annotations

import time
from typing import Any

from app.agentic.config import AgenticConfig
from app.agentic.prompts import (
    EVIDENCE_GRADING_PROMPT,
    GROUNDING_VALIDATION_PROMPT,
    QUERY_ANALYSIS_PROMPT,
    QUERY_REWRITE_PROMPT,
    EvidenceGradingOutput,
    GroundingValidationOutput,
    QueryAnalysisOutput,
    QueryRewriteOutput,
)
from app.agentic.routing import (
    classify_query_heuristic,
    deterministic_rewrite_fallback,
    extract_identifiers,
    merge_multi_query_evidence,
    select_retrieval_mode,
    should_conditionally_rerank,
)
from app.agentic.state import AgenticRAGState, GradedChunk, TraceEvent, WorkflowStatus
from app.agentic.validation import (
    deterministic_validate_answer,
    format_candidates_for_grading,
    heuristic_grade_candidates,
)
from app.generation.langchain_ollama import LocalOllamaChatModel, invoke_structured_prompt
from app.generation.ollama_client import OllamaError
from app.generation.prompts import (
    INSUFFICIENT_EVIDENCE_REPLY,
    build_context_and_citations,
    build_messages,
    classify_abstention,
)
from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.scope import validate_candidate_scope
from app.retrieval.vector_search import SearchResult


def _record_trace(
    state: AgenticRAGState,
    *,
    node: str,
    started: float,
    decision: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    trace = list(state.get("trace") or [])
    event: TraceEvent = {
        "node": node,
        "duration_ms": round(elapsed_ms, 2),
        "decision": decision,
        "details": details or {},
    }
    trace.append(event)
    timings = dict(state.get("node_timings_ms") or {})
    timings[node] = round(timings.get(node, 0.0) + elapsed_ms, 2)
    return {"trace": trace, "node_timings_ms": timings}


def _budget_exceeded(state: AgenticRAGState, config: AgenticConfig) -> str | None:
    started = state.get("start_time_monotonic")
    if started is not None and (time.monotonic() - started) >= config.max_wall_clock_seconds:
        return "wall_clock_timeout"
    if state.get("model_calls", 0) > config.max_model_calls:
        return "max_model_calls_exceeded"
    return None


def _format_history(state: AgenticRAGState, max_turns: int) -> str:
    history = (state.get("conversation_history") or [])[-max_turns:] if max_turns > 0 else []
    if not history:
        return "(none)"
    lines = []
    for turn in history:
        role = str(turn.get("role", "user")).upper()
        content = str(turn.get("content", ""))[:240]
        lines.append(f"{role}: {content}")
    return "\n".join(lines)


class AgenticNodes:
    """Encapsulates all 11 graph nodes sharing reusable retrieval and LLM services."""

    def __init__(
        self,
        retriever: HybridRetriever,
        chat_model: LocalOllamaChatModel,
        config: AgenticConfig,
    ) -> None:
        self.retriever = retriever
        self.chat_model = chat_model
        self.config = config

    def _can_call_llm(self, state: AgenticRAGState) -> bool:
        if state.get("model_calls", 0) >= self.config.max_model_calls:
            return False
        started = state.get("start_time_monotonic")
        if started is not None and (time.monotonic() - started) >= self.config.max_wall_clock_seconds:
            return False
        return True

    # 1. Query Analysis
    def analyze_query(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        orig = state["original_query"].strip()[: self.config.max_query_chars]
        has_history = bool(state.get("conversation_history"))
        category, complexity, subqueries = classify_query_heuristic(orig, has_history=has_history)
        llm_mode: str | None = None
        model_calls = state.get("model_calls", 0)
        plan = f"heuristic:{category}"

        if self.config.routing_policy == "llm_adaptive" and self._can_call_llm(state):
            try:
                model_calls += 1
                analysis, _ = invoke_structured_prompt(
                    self.chat_model,
                    QUERY_ANALYSIS_PROMPT,
                    {
                        "query": orig,
                        "history": _format_history(state, self.config.max_history_turns),
                    },
                    QueryAnalysisOutput,
                    num_predict=256,
                )
                category = analysis.category
                complexity = analysis.complexity
                llm_mode = analysis.recommended_mode
                if (
                    self.config.enable_query_decomposition
                    and analysis.needs_decomposition
                    and analysis.subqueries
                ):
                    subqueries = [
                        s.strip()[: self.config.max_query_chars]
                        for s in analysis.subqueries[: self.config.max_subqueries]
                        if s.strip()
                    ] or [orig]
                plan = f"llm_adaptive:{analysis.rationale or category}"
            except Exception as err:
                plan = f"heuristic_fallback:{type(err).__name__}"

        if not self.config.enable_query_decomposition or not subqueries:
            subqueries = [orig]
        else:
            subqueries = subqueries[: self.config.max_subqueries]

        updates: dict[str, Any] = {
            "original_query": orig,
            "current_query": orig,
            "query_category": category,
            "query_complexity": complexity,
            "query_plan": plan,
            "subqueries": subqueries,
            "model_calls": model_calls,
            "routing_reason": llm_mode or "",
        }
        updates.update(
            _record_trace(
                state,
                node="analyze_query",
                started=t0,
                decision=f"{category}/{complexity}",
                details={"subqueries": len(subqueries), "plan": plan[:120]},
            )
        )
        return updates

    # 2. Query Rewriting / Decomposition
    def rewrite_query(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        orig = state["original_query"]
        current = state.get("current_query", orig)
        attempted = list(state.get("attempted_queries") or [])
        rewrite_attempts = state.get("rewrite_attempts", 0)
        model_calls = state.get("model_calls", 0)
        missing = list(state.get("missing_subqueries") or [])
        category = state.get("query_category", "semantic_factual")

        if not self.config.enable_query_rewriting or rewrite_attempts >= self.config.max_query_rewrites:
            u = _record_trace(
                state,
                node="rewrite_query",
                started=t0,
                decision="skip_rewrite",
                details={"rewrite_attempts": rewrite_attempts},
            )
            return u

        should_rewrite = (
            state.get("retrieval_attempts", 0) > 0
            or category in ("ambiguous", "follow_up")
        )
        if not should_rewrite:
            u = _record_trace(
                state,
                node="rewrite_query",
                started=t0,
                decision="not_needed",
            )
            return u

        rewritten: str | None = None
        source = "none"

        # Fast deterministic vocabulary/follow-up expansion first.
        det = deterministic_rewrite_fallback(
            current,
            attempted_queries=attempted + [current],
            conversation_history=state.get("conversation_history") or [],
        )
        if det is not None:
            rewritten = det
            source = "deterministic"
        elif self._can_call_llm(state):
            try:
                model_calls += 1
                rw, _ = invoke_structured_prompt(
                    self.chat_model,
                    QUERY_REWRITE_PROMPT,
                    {
                        "query": orig,
                        "history": _format_history(state, self.config.max_history_turns),
                        "attempted": ", ".join(attempted[-4:]) or "(none)",
                        "missing": ", ".join(missing) or "(none)",
                    },
                    QueryRewriteOutput,
                    num_predict=200,
                )
                candidate = rw.rewritten_query.strip()[: self.config.max_query_chars]
                # Ensure all exact technical identifiers from original query survive rewriting.
                orig_ids = extract_identifiers(orig)
                missing_ids = [i for i in orig_ids if i.lower() not in candidate.lower()]
                if missing_ids:
                    candidate = f"{candidate} {' '.join(missing_ids)}"
                attempted_norm = {q.strip().lower() for q in attempted}
                if candidate and candidate.lower() not in attempted_norm:
                    rewritten = candidate
                    source = "llm"
            except Exception:
                rewritten = None

        updates: dict[str, Any] = {
            "model_calls": model_calls,
            "rewrite_attempts": rewrite_attempts + (1 if rewritten else 0),
        }
        if rewritten:
            updates["current_query"] = rewritten
            # Keep subqueries aligned for single-query flows.
            if len(state.get("subqueries") or []) <= 1:
                updates["subqueries"] = [rewritten]
            decision = f"rewritten:{source}"
        else:
            decision = "fallback_original"

        updates.update(
            _record_trace(
                state,
                node="rewrite_query",
                started=t0,
                decision=decision,
                details={"rewrite_attempts": updates["rewrite_attempts"]},
            )
        )
        return updates

    # 3. Retrieval Strategy Routing
    def route_retrieval(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        category = state.get("query_category", "semantic_factual")
        attempted_modes = list(state.get("attempted_modes") or [])
        llm_hint = state.get("routing_reason") or None
        if llm_hint not in ("dense", "bm25", "hybrid", "hybrid_rerank"):
            llm_hint = None

        mode, should_rerank, reason = select_retrieval_mode(
            category,
            self.config,
            attempted_modes=attempted_modes,
            llm_recommended_mode=llm_hint,
        )
        updates: dict[str, Any] = {
            "selected_mode": mode,
            "should_rerank": should_rerank,
            "routing_reason": reason,
        }
        updates.update(
            _record_trace(
                state,
                node="route_retrieval",
                started=t0,
                decision=mode,
                details={"reason": reason, "should_rerank": should_rerank},
            )
        )
        return updates

    # 4. Evidence Retrieval (revision-aware & scope-validated)
    def retrieve_evidence(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        mode = state.get("selected_mode", "hybrid")
        # Run non-reranked retrieval here if conditional reranking node will decide separately.
        exec_mode = "hybrid" if mode == "hybrid_rerank" else mode
        depth = max(1, int(state.get("retrieval_depth_multiplier", 1)))
        subqueries = list(state.get("missing_subqueries") or []) or list(
            state.get("subqueries") or [state["current_query"]]
        )
        subqueries = subqueries[: self.config.max_subqueries]

        # Track corpus revision coherence across retries (never mix incompatible revisions).
        accumulated: list[SearchResult] = list(state.get("accumulated_evidence") or [])
        sources_map: dict[str, list[str]] = dict(state.get("evidence_sources_by_chunk") or {})
        prev_rev = state.get("corpus_revision")
        rev_retries = state.get("corpus_revision_retries", 0)
        cache_hits = list(state.get("cache_hits") or [])
        incoming_by_q: list[tuple[str, list[SearchResult]]] = []
        observed_rev = prev_rev
        error: str | None = None

        try:
            for sq in subqueries:
                cfg = HybridRetrievalConfig(
                    mode=exec_mode,  # type: ignore[arg-type]
                    top_k=min(self.config.top_k * depth, self.config.max_candidates_retained),
                    bm25_k=self.config.bm25_k * depth,
                    dense_k=self.config.dense_k * depth,
                    fused_k=self.config.fused_k * depth,
                    rrf_k=self.config.rrf_k,
                    retrieval_profile=profile,
                    include_incomplete=self.config.include_incomplete,
                    strict_profile=self.config.strict_profile,
                )
                out = self.retriever.retrieve(sq, tenant_id=tenant_id, config=cfg)
                validated = validate_candidate_scope(
                    out.results,
                    tenant_id=tenant_id,
                    retrieval_profile=profile,
                    stage="agentic_retrieve",
                )
                if out.diagnostics.cache_hit is not None:
                    cache_hits.append(out.diagnostics.cache_hit)
                if out.diagnostics.corpus_revision is not None:
                    if prev_rev is not None and out.diagnostics.corpus_revision != prev_rev:
                        # Corpus mutated during multi-step agent execution: reset stale accumulated evidence.
                        accumulated = []
                        sources_map = {}
                        rev_retries += 1
                    observed_rev = out.diagnostics.corpus_revision
                incoming_by_q.append((sq, validated))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        merged, updated_sources = merge_multi_query_evidence(
            accumulated,
            incoming_by_q,
            sources_map,
            rrf_k=self.config.rrf_k,
            max_candidates=self.config.max_candidates_retained,
        )
        # Re-validate merged evidence before storing in graph state.
        merged = validate_candidate_scope(
            merged,
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="agentic_evidence_accumulation",
        )

        attempted_q = list(state.get("attempted_queries") or [])
        for sq in subqueries:
            if sq not in attempted_q:
                attempted_q.append(sq)
        attempted_m = list(state.get("attempted_modes") or [])
        if mode not in attempted_m:
            attempted_m.append(mode)

        updates: dict[str, Any] = {
            "current_candidates": merged,
            "accumulated_evidence": merged,
            "evidence_sources_by_chunk": updated_sources,
            "corpus_revision": observed_rev,
            "corpus_revision_retries": rev_retries,
            "cache_hits": cache_hits,
            "attempted_queries": attempted_q,
            "attempted_modes": attempted_m,
            "retrieval_attempts": state.get("retrieval_attempts", 0) + 1,
            "error": error,
        }
        updates.update(
            _record_trace(
                state,
                node="retrieve_evidence",
                started=t0,
                decision=f"retrieved:{len(merged)}" if not error else "retrieval_error",
                details={
                    "exec_mode": exec_mode,
                    "subqueries": len(subqueries),
                    "corpus_revision": observed_rev,
                    "attempt": updates["retrieval_attempts"],
                    "depth": depth,
                },
            )
        )
        return updates

    # 5. Conditional Reranking
    def conditional_rerank(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        candidates = list(state.get("current_candidates") or [])
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        already_reranked = state.get("reranker_invocations", 0) > 0 and state.get("selected_mode") == "hybrid_rerank"

        want_rerank = bool(state.get("should_rerank"))
        reason = "routing_requested_rerank" if want_rerank else "not_requested"
        if not want_rerank:
            want_rerank, reason = should_conditionally_rerank(
                candidates,
                category=state.get("query_category", "semantic_factual"),
                config=self.config,
                already_reranked=already_reranked,
            )

        if not want_rerank or len(candidates) <= 1:
            u = _record_trace(
                state,
                node="conditional_rerank",
                started=t0,
                decision="skipped",
                details={"reason": reason, "candidates": len(candidates)},
            )
            return u

        validated_in = validate_candidate_scope(
            candidates,
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="before_rerank",
        )
        reranker = self.retriever.get_reranker()
        out = reranker.rerank(
            state["original_query"],
            validated_in,
            top_k=min(self.config.top_k, len(validated_in)),
        )
        reranked = validate_candidate_scope(
            out.results,
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="after_rerank",
        )
        updates: dict[str, Any] = {
            "current_candidates": reranked,
            "reranker_invocations": state.get("reranker_invocations", 0) + 1,
            "reranker_fallback_used": bool(out.fallback_used or state.get("reranker_fallback_used")),
        }
        updates.update(
            _record_trace(
                state,
                node="conditional_rerank",
                started=t0,
                decision="reranked" if not out.fallback_used else "fallback_rrf",
                details={"candidates": len(reranked), "reason": reason, "init_ms": round(out.init_ms, 1)},
            )
        )
        return updates

    # 6. Evidence Relevance Grading
    def grade_evidence(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        candidates = validate_candidate_scope(
            state.get("current_candidates") or [],
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="evidence_grading",
        )
        subqueries = list(state.get("subqueries") or [state["original_query"]])
        graded, sufficiency, coverage, missing, note = heuristic_grade_candidates(
            state["original_query"], subqueries, candidates
        )
        model_calls = state.get("model_calls", 0)

        # Optionally refine grading with a single batched LLM call when candidates exist.
        if (
            self.config.enable_evidence_grading
            and candidates
            and self.config.routing_policy == "llm_adaptive"
            and self._can_call_llm(state)
        ):
            try:
                model_calls += 1
                out, _ = invoke_structured_prompt(
                    self.chat_model,
                    EVIDENCE_GRADING_PROMPT,
                    {
                        "query": state["original_query"],
                        "subqueries": "; ".join(subqueries),
                        "candidates_xml": format_candidates_for_grading(candidates[:6]),
                    },
                    EvidenceGradingOutput,
                    num_predict=320,
                )
                valid_ids = {c.chunk_id for c in candidates}
                llm_graded: list[GradedChunk] = []
                for dec in out.decisions:
                    if dec.chunk_id in valid_ids:
                        llm_graded.append(
                            {
                                "chunk_id": dec.chunk_id,
                                "label": dec.label,
                                "reason": dec.reason,
                                "supports_subqueries": list(dec.supports_subqueries),
                            }
                        )
                if llm_graded:
                    graded = llm_graded
                    sufficiency = out.sufficiency
                    note = f"llm_batched:{out.summary[:100]}"
            except Exception as exc:
                # Fail conservatively: keep heuristic result and record fallback.
                note = f"{note}|llm_grade_fallback:{type(exc).__name__}"

        relevant_ids = {
            g["chunk_id"]
            for g in graded
            if g["label"] in ("directly_relevant", "partially_relevant", "contradictory")
        }
        relevant = [c for c in candidates if c.chunk_id in relevant_ids]
        if not relevant and candidates and sufficiency != "insufficient":
            relevant = candidates[: self.config.top_k]

        updates: dict[str, Any] = {
            "graded_chunks": graded,
            "relevant_evidence": relevant[: self.config.top_k],
            "sufficiency_status": sufficiency,
            "subquery_coverage": coverage,
            "missing_subqueries": missing,
            "grading_notes": note,
            "model_calls": model_calls,
        }
        updates.update(
            _record_trace(
                state,
                node="grade_evidence",
                started=t0,
                decision=sufficiency,
                details={
                    "candidates": len(candidates),
                    "relevant": len(updates["relevant_evidence"]),
                    "missing_subqueries": len(missing),
                },
            )
        )
        return updates

    # 7. Evidence Sufficiency Check
    def check_sufficiency(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        sufficiency = state.get("sufficiency_status", "insufficient")
        attempts = state.get("retrieval_attempts", 0)
        can_retry = (
            self.config.enable_corrective_retrieval
            and attempts < self.config.max_retrieval_rounds
            and _budget_exceeded(state, self.config) is None
        )
        needs_retry = (
            sufficiency in ("insufficient", "partially_sufficient")
            and state.get("query_category") != "unsupported"
            and can_retry
        )
        # On unsupported queries with zero directly relevant chunks, abstain immediately without wasting retries.
        if state.get("query_category") == "unsupported" and sufficiency == "insufficient":
            needs_retry = False

        updates: dict[str, Any] = {
            "needs_corrective_retrieval": needs_retry,
        }
        updates.update(
            _record_trace(
                state,
                node="check_sufficiency",
                started=t0,
                decision="retry_retrieval" if needs_retry else f"proceed:{sufficiency}",
                details={"attempts": attempts, "max_rounds": self.config.max_retrieval_rounds},
            )
        )
        return updates

    # 8. Corrective Retrieval Planning
    def plan_corrective_retrieval(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        depth = min(3, int(state.get("retrieval_depth_multiplier", 1)) + 1)
        action = f"expand_depth_{depth}"
        if state.get("missing_subqueries"):
            action = f"target_missing_subqueries_{len(state['missing_subqueries'])}"
        updates: dict[str, Any] = {
            "retrieval_depth_multiplier": depth,
            "corrective_action": action,
            "should_rerank": self.config.enable_conditional_reranking,
        }
        updates.update(
            _record_trace(
                state,
                node="plan_corrective_retrieval",
                started=t0,
                decision=action,
                details={"depth": depth},
            )
        )
        return updates

    # 9. Grounded Answer Generation
    def generate_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        evidence = validate_candidate_scope(
            state.get("relevant_evidence") or [],
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="generation",
        )
        gen_attempts = state.get("generation_attempts", 0) + 1
        model_calls = state.get("model_calls", 0)

        if not evidence:
            updates: dict[str, Any] = {
                "draft_answer": INSUFFICIENT_EVIDENCE_REPLY,
                "generation_attempts": gen_attempts,
                "citations": [],
                "unknown_citations": [],
                "workflow_status": WorkflowStatus.INSUFFICIENT_EVIDENCE.value,
            }
            updates.update(
                _record_trace(
                    state,
                    node="generate_answer",
                    started=t0,
                    decision="abstain_no_evidence",
                )
            )
            return updates

        budget_err = _budget_exceeded(state, self.config)
        if budget_err:
            updates = {
                "generation_attempts": gen_attempts,
                "error": budget_err,
                "workflow_status": WorkflowStatus.BUDGET_EXHAUSTED.value,
            }
            updates.update(
                _record_trace(
                    state,
                    node="generate_answer",
                    started=t0,
                    decision=f"budget_exhausted:{budget_err}",
                )
            )
            return updates

        context, available_citations = build_context_and_citations(
            evidence, max_context_chars=self.config.max_context_chars
        )
        messages = build_messages(state["original_query"], context)
        if gen_attempts > 1:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Previous draft failed validation. Cite ONLY valid [S#] source IDs "
                        "present in the <source> blocks, and explicitly state if evidence is partial."
                    ),
                }
            )

        try:
            model_calls += 1
            resp = self.chat_model.client.chat(
                messages,
                temperature=self.config.temperature,
                num_predict=self.config.num_predict,
            )
            draft = resp.text.strip()
            truncated = (not resp.done) or (resp.done_reason == "length")
            error = None
        except OllamaError as exc:
            draft = ""
            truncated = False
            error = str(exc)

        updates = {
            "draft_answer": draft,
            "generation_attempts": gen_attempts,
            "model_calls": model_calls,
            "citations": list(available_citations),
            "error": error,
            "workflow_status": (
                WorkflowStatus.LLM_ERROR.value
                if error
                else ("truncated" if truncated else "draft_ready")
            ),
        }
        updates.update(
            _record_trace(
                state,
                node="generate_answer",
                started=t0,
                decision="llm_error" if error else ("truncated" if truncated else "generated"),
                details={"attempt": gen_attempts, "sources": len(available_citations)},
            )
        )
        return updates

    # 10. Citation & Grounding Validation
    def validate_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        val_attempts = state.get("validation_attempts", 0) + 1
        draft = state.get("draft_answer", "")
        wf_status = state.get("workflow_status", "")
        available = list(state.get("citations") or [])
        missing_subq = list(state.get("missing_subqueries") or [])
        model_calls = state.get("model_calls", 0)

        if wf_status == WorkflowStatus.LLM_ERROR.value:
            record = {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": state.get("error") or "LLM infrastructure error.",
                "verdict_source": "deterministic",
            }
            updates: dict[str, Any] = {
                "answer_validation": record,
                "validation_attempts": val_attempts,
                "needs_regeneration": False,
            }
            updates.update(
                _record_trace(state, node="validate_answer", started=t0, decision="llm_error")
            )
            return updates

        if wf_status == WorkflowStatus.BUDGET_EXHAUSTED.value:
            record = {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "reason": state.get("error") or "Execution budget exhausted.",
                "verdict_source": "deterministic",
            }
            updates = {
                "answer_validation": record,
                "validation_attempts": val_attempts,
                "needs_regeneration": False,
            }
            updates.update(
                _record_trace(state, node="validate_answer", started=t0, decision="budget_exhausted")
            )
            return updates

        is_trunc = wf_status == "truncated"
        record, used_citations, unknown = deterministic_validate_answer(
            draft,
            available,
            is_truncated=is_trunc,
            subqueries_covered=(len(missing_subq) == 0),
        )

        # Optional local LLM grounding verification for non-abstained drafts that pass syntax checks.
        if (
            record["passed"]
            and classify_abstention(draft) != "exact"
            and self.config.enable_llm_grounding_check
            and self._can_call_llm(state)
        ):
            try:
                model_calls += 1
                evidence = list(state.get("relevant_evidence") or [])
                context, _ = build_context_and_citations(
                    evidence, max_context_chars=self.config.max_context_chars
                )
                g_out, _ = invoke_structured_prompt(
                    self.chat_model,
                    GROUNDING_VALIDATION_PROMPT,
                    {
                        "query": state["original_query"],
                        "subqueries": "; ".join(state.get("subqueries") or [state["original_query"]]),
                        "context": context,
                        "draft_answer": draft,
                    },
                    GroundingValidationOutput,
                    num_predict=220,
                )
                passed = (
                    g_out.supported
                    and g_out.addresses_question
                    and not g_out.unsupported_claims
                )
                record = {
                    "passed": passed,
                    "citation_syntax_ok": True,
                    "grounding_ok": g_out.supported and not g_out.unsupported_claims,
                    "addresses_question": g_out.addresses_question,
                    "subquestions_covered": g_out.subquestions_covered,
                    "unsupported_claims_detected": g_out.unsupported_claims,
                    "reason": g_out.reason or ("Supported by sources." if passed else "Grounding check failed."),
                    "verdict_source": "deterministic+llm",
                }
            except Exception as exc:
                # Explicitly record fallback; do not pretend LLM verified grounding.
                record["verdict_source"] = f"llm_fallback:{type(exc).__name__}"

        can_regen = (
            not record["passed"]
            and state.get("generation_attempts", 0) < self.config.max_generation_attempts
            and val_attempts < self.config.max_validation_rounds
            and _budget_exceeded(state, self.config) is None
        )
        updates = {
            "answer_validation": record,
            "citations": used_citations,
            "unknown_citations": unknown,
            "validation_attempts": val_attempts,
            "model_calls": model_calls,
            "needs_regeneration": can_regen,
        }
        updates.update(
            _record_trace(
                state,
                node="validate_answer",
                started=t0,
                decision="passed" if record["passed"] else ("regenerate" if can_regen else "failed"),
                details={"source": record["verdict_source"], "reason": record["reason"][:100]},
            )
        )
        return updates

    # 11. Finalization / Safe Abstention
    def finalize(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        wf_status = state.get("workflow_status", "")
        val = state.get("answer_validation") or {}
        draft = (state.get("draft_answer") or "").strip()
        sufficiency = state.get("sufficiency_status", "insufficient")

        if wf_status == WorkflowStatus.LLM_ERROR.value:
            final_status = WorkflowStatus.LLM_ERROR.value
            final_answer = ""
            citations: list[Any] = []
        elif wf_status == WorkflowStatus.BUDGET_EXHAUSTED.value:
            final_status = WorkflowStatus.BUDGET_EXHAUSTED.value
            final_answer = ""
            citations = []
        elif val.get("passed") and classify_abstention(draft) == "exact":
            final_status = WorkflowStatus.INSUFFICIENT_EVIDENCE.value
            final_answer = INSUFFICIENT_EVIDENCE_REPLY
            citations = []
        elif val.get("passed") and draft:
            if sufficiency == "partially_sufficient" or state.get("missing_subqueries"):
                final_status = WorkflowStatus.PARTIAL_ANSWER.value
            else:
                final_status = WorkflowStatus.ANSWERED.value
            final_answer = draft
            citations = list(state.get("citations") or [])
        else:
            final_status = WorkflowStatus.INVALID_OUTPUT.value
            final_answer = ""
            citations = []

        updates: dict[str, Any] = {
            "final_answer": final_answer,
            "workflow_status": final_status,
            "citations": citations,
        }
        updates.update(
            _record_trace(
                state,
                node="finalize",
                started=t0,
                decision=final_status,
                details={"citations": len(citations)},
            )
        )
        return updates

