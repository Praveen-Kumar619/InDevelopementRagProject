"""Modular LangGraph node implementations for Phase 4.1 Stateful Agentic RAG."""

from __future__ import annotations

import re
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
from app.agentic.state import (
    AgenticRAGState,
    GradedChunk,
    QueryRequirement,
    RetrievalRoundRecord,
    TraceEvent,
    VerificationStatus,
    WorkflowStatus,
)
from app.agentic.validation import (
    deterministic_validate_answer,
    format_candidates_for_grading,
    heuristic_grade_candidates,
    recompute_coverage_from_evidence,
    validate_claim_checks,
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

_NUM_OR_DATE_RE = re.compile(r"\b\d+(?:\.\d+)?(?:[-/]\d+)?\b")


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


def _remaining_seconds(state: AgenticRAGState, config: AgenticConfig) -> float:
    started = state.get("start_time_monotonic")
    if started is None:
        return config.max_wall_clock_seconds
    return max(0.0, config.max_wall_clock_seconds - (time.monotonic() - started))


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


def _preserve_critical_tokens(original: str, rewritten: str) -> str:
    """Ensure technical identifiers, numbers, and dates survive query rewriting."""
    additions: list[str] = []
    lower_rw = rewritten.lower()
    for ident in extract_identifiers(original):
        if ident.lower() not in lower_rw:
            additions.append(ident)
    for num in _NUM_OR_DATE_RE.findall(original):
        if num not in rewritten and num not in additions:
            additions.append(num)
    if additions:
        return f"{rewritten.strip()} {' '.join(additions)}".strip()
    return rewritten.strip()


def _select_diverse_evidence(
    candidates: list[SearchResult],
    requirements: list[QueryRequirement],
    graded_chunks: list[GradedChunk],
    *,
    top_k: int,
) -> list[SearchResult]:
    """Ensure multi-part questions keep at least one supporting chunk per requirement."""
    if len(candidates) <= top_k or len(requirements) <= 1:
        return candidates[:top_k]
    by_id = {c.chunk_id: c for c in candidates}
    graded_map = {g["chunk_id"]: g for g in graded_chunks}
    chosen: list[SearchResult] = []
    chosen_ids: set[str] = set()

    # First pass: pick one top chunk covering each distinct requirement.
    for req in requirements:
        for cand in candidates:
            if cand.chunk_id in chosen_ids:
                continue
            g = graded_map.get(cand.chunk_id)
            if g and (
                req["req_id"] in g.get("supports_subqueries", [])
                or req["text"] in g.get("supports_subqueries", [])
            ):
                chosen.append(cand)
                chosen_ids.add(cand.chunk_id)
                break
        if len(chosen) >= top_k:
            return chosen

    # Second pass: fill remaining slots in ranked order.
    for cand in candidates:
        if cand.chunk_id not in chosen_ids:
            chosen.append(by_id[cand.chunk_id])
            chosen_ids.add(cand.chunk_id)
        if len(chosen) >= top_k:
            break
    return chosen


class AgenticNodes:
    """Encapsulates all 11 graph nodes sharing reusable retrieval and LLM services."""

    def __init__(
        self,
        retriever: HybridRetriever,
        chat_model: LocalOllamaChatModel,
        config: AgenticConfig,
        *,
        candidate_authorizer: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.chat_model = chat_model
        self.config = config
        self._candidate_authorizer = candidate_authorizer

    def _authorize_candidates(
        self, candidates: list[SearchResult], tenant_id: str, stage: str
    ) -> list[SearchResult]:
        if self._candidate_authorizer is None or not candidates:
            return list(candidates)
        return list(self._candidate_authorizer(list(candidates), tenant_id, stage))

    def _can_call_llm(
        self,
        state: AgenticRAGState,
        current_calls: int,
        *,
        reserve_for_verification: int = 0,
    ) -> tuple[bool, str | None]:
        """Centralized budget & deadline check before initiating any LLM call."""
        rem = _remaining_seconds(state, self.config)
        if rem <= 0.0:
            return False, "wall_clock_timeout"
        effective_limit = self.config.max_model_calls - reserve_for_verification
        if current_calls >= effective_limit:
            return False, "max_model_calls_exceeded"
        return True, None

    def _chat_with_deadline(
        self,
        state: AgenticRAGState,
        messages: list[dict[str, str]],
        *,
        temperature: float,
        num_predict: int,
    ):
        """Invoke Ollama client passing remaining deadline WITHOUT mutating shared client state."""
        import inspect

        client = self.chat_model.client
        rem = _remaining_seconds(state, self.config)
        if rem <= 0.0:
            raise OllamaError("Wall-clock deadline reached before LLM call.")
        kwargs: dict[str, Any] = {
            "temperature": temperature,
            "num_predict": num_predict,
        }
        sig = inspect.signature(client.chat)
        if "timeout_seconds" in sig.parameters:
            kwargs["timeout_seconds"] = max(0.1, rem)
        return client.chat(messages, **kwargs)

    # 1. Query Analysis
    def analyze_query(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        orig = state["original_query"].strip()[: self.config.max_query_chars]
        has_history = bool(state.get("conversation_history"))
        category, complexity, subqueries = classify_query_heuristic(orig, has_history=has_history)
        llm_mode: str | None = None
        needs_rewrite = category in ("ambiguous", "follow_up")
        model_calls = int(state.get("model_calls", 0))
        plan = f"heuristic:{category}"

        if self.config.routing_policy == "llm_adaptive":
            reserve = 2 if self.config.enable_llm_grounding_check else 1
            ok, _ = self._can_call_llm(state, model_calls, reserve_for_verification=reserve)
            if ok:
                model_calls += 1  # Count attempted calls even on failure!
                try:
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
                    needs_rewrite = bool(analysis.needs_rewrite or needs_rewrite)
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

        requirements: list[QueryRequirement] = [
            {"req_id": f"R{i}", "text": sq, "is_original": True}
            for i, sq in enumerate(subqueries, start=1)
        ]

        updates: dict[str, Any] = {
            "original_query": orig,
            "current_query": orig,
            "query_category": category,
            "query_complexity": complexity,
            "query_plan": plan,
            "requirements": requirements,
            "subqueries": subqueries,
            "needs_rewrite_flag": needs_rewrite,
            "rewrite_applied": False,
            "model_calls": model_calls,
            "routing_reason": llm_mode or "",
        }
        updates.update(
            _record_trace(
                state,
                node="analyze_query",
                started=t0,
                decision=f"{category}/{complexity}",
                details={"subqueries": len(subqueries), "needs_rewrite": needs_rewrite},
            )
        )
        return updates

    # 2. Query Rewriting / Decomposition
    def rewrite_query(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        orig = state["original_query"]
        current = state.get("current_query", orig)
        attempted = list(state.get("attempted_queries") or [])
        rewrite_attempts = int(state.get("rewrite_attempts", 0))
        model_calls = int(state.get("model_calls", 0))
        missing = list(state.get("missing_subqueries") or [])
        category = state.get("query_category", "semantic_factual")

        if not self.config.enable_query_rewriting or rewrite_attempts >= self.config.max_query_rewrites:
            updates: dict[str, Any] = {"rewrite_applied": False}
            updates.update(
                _record_trace(
                    state,
                    node="rewrite_query",
                    started=t0,
                    decision="skip_rewrite",
                    details={"rewrite_attempts": rewrite_attempts},
                )
            )
            return updates

        should_rewrite = (
            int(state.get("retrieval_attempts", 0)) > 0
            or bool(state.get("needs_rewrite_flag"))
            or category in ("ambiguous", "follow_up")
        )
        if not should_rewrite:
            updates = {"rewrite_applied": False}
            updates.update(
                _record_trace(state, node="rewrite_query", started=t0, decision="not_needed")
            )
            return updates

        rewritten: str | None = None
        source = "none"

        det = deterministic_rewrite_fallback(
            current,
            attempted_queries=attempted + [current],
            conversation_history=state.get("conversation_history") or [],
        )
        if det is not None:
            rewritten = _preserve_critical_tokens(orig, det)
            source = "deterministic"
        else:
            reserve = 2 if self.config.enable_llm_grounding_check else 1
            ok, _ = self._can_call_llm(state, model_calls, reserve_for_verification=reserve)
            if ok:
                model_calls += 1  # Count attempted calls even on failure!
                try:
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
                    candidate = _preserve_critical_tokens(
                        orig, rw.rewritten_query.strip()[: self.config.max_query_chars]
                    )
                    attempted_norm = {q.strip().lower() for q in attempted}
                    if candidate and candidate.lower() not in attempted_norm:
                        rewritten = candidate
                        source = "llm"
                except Exception:
                    rewritten = None

        updates = {
            "model_calls": model_calls,
            "rewrite_attempts": rewrite_attempts + (1 if rewritten else 0),
            "rewrite_applied": bool(rewritten),
        }
        if rewritten:
            updates["current_query"] = rewritten
            decision = f"rewritten:{source}"
        else:
            decision = "fallback_original"

        updates.update(
            _record_trace(
                state,
                node="rewrite_query",
                started=t0,
                decision=decision,
                details={"rewrite_attempts": updates["rewrite_attempts"], "source": source},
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

    # 4. Evidence Retrieval (revision-coherent, uses rewritten queries, scope-validated)
    def retrieve_evidence(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        mode = state.get("selected_mode", "hybrid")
        exec_mode = "hybrid" if mode == "hybrid_rerank" else mode
        depth = max(1, int(state.get("retrieval_depth_multiplier", 1)))
        requirements = list(state.get("requirements") or [])
        if not requirements:
            requirements = [{"req_id": "R1", "text": state["original_query"], "is_original": True}]

        # Prioritize rewritten query when a rewrite was just applied!
        queries_to_run: list[tuple[str, str]] = []
        if state.get("rewrite_applied") and state.get("current_query"):
            queries_to_run.append(("R_rw", state["current_query"]))
        else:
            missing_set = set(state.get("missing_subqueries") or [])
            if missing_set:
                for req in requirements:
                    if req["text"] in missing_set:
                        queries_to_run.append((req["req_id"], req["text"]))
            if not queries_to_run:
                for req in requirements[: self.config.max_subqueries]:
                    queries_to_run.append((req["req_id"], req["text"]))

        attempted_combos = set(state.get("attempted_combinations") or [])
        accumulated: list[SearchResult] = list(state.get("accumulated_evidence") or [])
        sources_map: dict[str, list[str]] = dict(state.get("evidence_sources_by_chunk") or {})
        prev_rev = state.get("corpus_revision")
        rev_retries = int(state.get("corpus_revision_retries", 0))
        rev_conflict = False
        cache_hits = list(state.get("cache_hits") or [])
        rounds = list(state.get("retrieval_rounds") or [])
        attempt_num = int(state.get("retrieval_attempts", 0)) + 1
        observed_rev = prev_rev
        incoming_by_q: list[tuple[str, list[SearchResult]]] = []
        error: str | None = None

        try:
            for req_id, sq in queries_to_run[: self.config.max_subqueries]:
                combo = f"{req_id}|{sq.strip().lower()}|{exec_mode}|{depth}"
                if combo in attempted_combos and len(queries_to_run) > 1:
                    continue
                attempted_combos.add(combo)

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
                cur_rev = out.diagnostics.corpus_revision

                # Enforce corpus revision coherence across subqueries AND across rounds.
                if cur_rev is not None:
                    if observed_rev is not None and cur_rev != observed_rev:
                        rev_retries += 1
                        accumulated = []
                        sources_map = {}
                        incoming_by_q = []
                        if rev_retries > self.config.max_corpus_revision_retries:
                            rev_conflict = True
                            error = (
                                f"Corpus revision changed repeatedly ({observed_rev} -> {cur_rev}); "
                                f"exceeded max_corpus_revision_retries={self.config.max_corpus_revision_retries}."
                            )
                            break
                    observed_rev = cur_rev

                rounds.append(
                    {
                        "attempt": attempt_num,
                        "req_id": req_id,
                        "query": sq,
                        "mode": exec_mode,
                        "corpus_revision": cur_rev,
                        "chunk_ids": [r.chunk_id for r in validated],
                        "document_names": [r.document_name for r in validated],
                        "depth": depth,
                    }
                )
                incoming_by_q.append((sq, validated))
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"

        if rev_conflict:
            merged: list[SearchResult] = []
            updated_sources: dict[str, list[str]] = {}
        else:
            merged, updated_sources = merge_multi_query_evidence(
                accumulated,
                incoming_by_q,
                sources_map,
                rrf_k=self.config.rrf_k,
                max_candidates=self.config.max_candidates_retained,
            )
            merged = validate_candidate_scope(
                merged,
                tenant_id=tenant_id,
                retrieval_profile=profile,
                stage="agentic_evidence_accumulation",
            )

        attempted_q = list(state.get("attempted_queries") or [])
        for _, sq in queries_to_run:
            if sq not in attempted_q:
                attempted_q.append(sq)
        attempted_m = list(state.get("attempted_modes") or [])
        if mode not in attempted_m:
            attempted_m.append(mode)

        updates: dict[str, Any] = {
            "current_candidates": merged,
            "accumulated_evidence": merged,
            "evidence_sources_by_chunk": updated_sources,
            "retrieval_rounds": rounds,
            "corpus_revision": observed_rev,
            "corpus_revision_retries": rev_retries,
            "corpus_revision_conflict": rev_conflict,
            "cache_hits": cache_hits,
            "attempted_queries": attempted_q,
            "attempted_combinations": sorted(attempted_combos),
            "attempted_modes": attempted_m,
            "retrieval_attempts": attempt_num,
            "rewrite_applied": False,
            "error": error,
        }
        if rev_conflict:
            updates["workflow_status"] = WorkflowStatus.BUDGET_EXHAUSTED.value
            updates["subquery_coverage"] = {r["req_id"]: False for r in requirements}
            updates["missing_subqueries"] = [r["text"] for r in requirements]
            updates["relevant_evidence"] = []

        updates.update(
            _record_trace(
                state,
                node="retrieve_evidence",
                started=t0,
                decision="corpus_conflict" if rev_conflict else (f"retrieved:{len(merged)}" if not error else "retrieval_error"),
                details={
                    "exec_mode": exec_mode,
                    "queries_run": len(queries_to_run),
                    "corpus_revision": observed_rev,
                    "rev_retries": rev_retries,
                    "attempt": attempt_num,
                },
            )
        )
        return updates

    # 5. Conditional Reranking
    def conditional_rerank(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if state.get("corpus_revision_conflict"):
            u = _record_trace(state, node="conditional_rerank", started=t0, decision="skipped_conflict")
            return u

        candidates = list(state.get("current_candidates") or [])
        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        already_reranked = (
            int(state.get("reranker_invocations", 0)) > 0
            and state.get("selected_mode") == "hybrid_rerank"
        )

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
        validated_in = self._authorize_candidates(validated_in, tenant_id, "before_rerank")
        if len(validated_in) <= 1:
            return _record_trace(
                state,
                node="conditional_rerank",
                started=t0,
                decision="skipped_after_authz",
                details={"candidates": len(validated_in)},
            )
        reranker = self.retriever.get_reranker()
        out = reranker.rerank(
            state["original_query"],
            validated_in,
            top_k=min(self.config.max_candidates_retained, len(validated_in)),
        )
        reranked = validate_candidate_scope(
            out.results,
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="after_rerank",
        )
        updates: dict[str, Any] = {
            "current_candidates": reranked,
            "reranked_evidence": reranked,
            "reranker_invocations": int(state.get("reranker_invocations", 0)) + 1,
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

    # 6. Evidence Relevance & Sufficiency Grading (decoupled from routing_policy!)
    def grade_evidence(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if state.get("corpus_revision_conflict"):
            u: dict[str, Any] = {
                "graded_chunks": [],
                "relevant_evidence": [],
                "sufficiency_status": "insufficient",
            }
            u.update(_record_trace(state, node="grade_evidence", started=t0, decision="skipped_conflict"))
            return u

        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        candidates = validate_candidate_scope(
            state.get("current_candidates") or [],
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="evidence_grading",
        )
        candidates = self._authorize_candidates(candidates, tenant_id, "evidence_grading")
        requirements = list(state.get("requirements") or [])
        if not requirements:
            requirements = [{"req_id": "R1", "text": state["original_query"], "is_original": True}]
        subqueries = [r["text"] for r in requirements]

        graded, sufficiency, _, _, note = heuristic_grade_candidates(
            state["original_query"], subqueries, candidates
        )
        model_calls = int(state.get("model_calls", 0))

        # Decoupled from routing_policy: run batched LLM grading when enabled & budget allows!
        if self.config.enable_evidence_grading and self.config.enable_llm_evidence_grading and candidates:
            reserve = 2 if self.config.enable_llm_grounding_check else 1
            ok, _ = self._can_call_llm(state, model_calls, reserve_for_verification=reserve)
            if ok:
                model_calls += 1  # Count attempted calls even on failure!
                try:
                    out, _ = invoke_structured_prompt(
                        self.chat_model,
                        EVIDENCE_GRADING_PROMPT,
                        {
                            "query": state["original_query"],
                            "subqueries": "; ".join(f"{r['req_id']}: {r['text']}" for r in requirements),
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
                    else:
                        # Malformed/fabricated chunk IDs -> conservative fallback!
                        sufficiency = "unknown"
                        note = f"{note}|llm_grade_invalid_ids"
                except Exception as exc:
                    # Conservative fallback: never falsely claim 'sufficient' after grader failure.
                    if sufficiency == "sufficient":
                        sufficiency = "unknown"
                    note = f"{note}|llm_grade_fallback:{type(exc).__name__}"

        relevant_ids = {
            g["chunk_id"]
            for g in graded
            if g["label"] in ("directly_relevant", "partially_relevant", "contradictory")
        }
        filtered = [c for c in candidates if c.chunk_id in relevant_ids]
        # Preserve multi-requirement diversity before capping at top_k.
        relevant = _select_diverse_evidence(filtered, requirements, graded, top_k=self.config.top_k)

        # Recompute coverage strictly from the surviving `relevant` evidence!
        coverage, missing = recompute_coverage_from_evidence(requirements, relevant, graded)
        if missing and sufficiency == "sufficient":
            sufficiency = "partially_sufficient" if any(coverage.values()) else "insufficient"

        updates: dict[str, Any] = {
            "graded_chunks": graded,
            "relevant_evidence": relevant,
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
                    "relevant": len(relevant),
                    "missing": len(missing),
                    "note": note[:80],
                },
            )
        )
        return updates

    # 7. Evidence Sufficiency Check
    def check_sufficiency(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if state.get("corpus_revision_conflict"):
            u: dict[str, Any] = {"needs_corrective_retrieval": False}
            u.update(_record_trace(state, node="check_sufficiency", started=t0, decision="abort_conflict"))
            return u

        sufficiency = state.get("sufficiency_status", "insufficient")
        attempts = int(state.get("retrieval_attempts", 0))
        rem = _remaining_seconds(state, self.config)
        can_retry = (
            self.config.enable_corrective_retrieval
            and attempts < self.config.max_retrieval_rounds
            and rem > 0.0
        )
        needs_retry = (
            sufficiency in ("insufficient", "partially_sufficient", "unknown")
            and state.get("query_category") != "unsupported"
            and can_retry
        )
        if state.get("query_category") == "unsupported" and sufficiency == "insufficient":
            needs_retry = False

        updates: dict[str, Any] = {"needs_corrective_retrieval": needs_retry}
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
            action = f"target_missing_{len(state['missing_subqueries'])}"
        updates: dict[str, Any] = {
            "retrieval_depth_multiplier": depth,
            "corrective_action": action,
            "should_rerank": self.config.enable_conditional_reranking,
            "needs_rewrite_flag": True,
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

    # 9. Grounded Answer Generation (tracks exact generation context evidence!)
    def generate_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if state.get("corpus_revision_conflict"):
            u: dict[str, Any] = {
                "generation_attempts": int(state.get("generation_attempts", 0)),
                "generation_context_evidence": [],
                "workflow_status": WorkflowStatus.BUDGET_EXHAUSTED.value,
            }
            u.update(_record_trace(state, node="generate_answer", started=t0, decision="abort_conflict"))
            return u

        tenant_id = state["tenant_id"]
        profile = state["retrieval_profile"]
        # Phase 5 M1.6: Revalidate corpus revision immediately before generation.
        store = getattr(self.retriever, "store", None)
        prev_rev = state.get("corpus_revision")
        if prev_rev is not None and store is not None and hasattr(store, "get_corpus_revision"):
            latest_rev = int(
                store.get_corpus_revision(tenant_id=tenant_id, retrieval_profile=profile)
            )
            if latest_rev != prev_rev:
                u = {
                    "generation_attempts": int(state.get("generation_attempts", 0)),
                    "generation_context_evidence": [],
                    "corpus_revision_conflict": True,
                    "corpus_revision": latest_rev,
                    "error": f"Corpus revision changed before generation ({prev_rev} -> {latest_rev}).",
                    "workflow_status": WorkflowStatus.BUDGET_EXHAUSTED.value,
                }
                u.update(_record_trace(state, node="generate_answer", started=t0, decision="corpus_changed_pre_gen"))
                return u

        evidence = validate_candidate_scope(
            state.get("relevant_evidence") or [],
            tenant_id=tenant_id,
            retrieval_profile=profile,
            stage="generation",
        )
        evidence = self._authorize_candidates(evidence, tenant_id, "generation")
        gen_attempts = int(state.get("generation_attempts", 0)) + 1
        model_calls = int(state.get("model_calls", 0))

        if not evidence:
            updates: dict[str, Any] = {
                "draft_answer": INSUFFICIENT_EVIDENCE_REPLY,
                "generation_attempts": gen_attempts,
                "generation_context_evidence": [],
                "citations": [],
                "unknown_citations": [],
                "workflow_status": WorkflowStatus.INSUFFICIENT_EVIDENCE.value,
            }
            updates.update(
                _record_trace(state, node="generate_answer", started=t0, decision="abstain_no_evidence")
            )
            return updates

        reserve = 1 if self.config.enable_llm_grounding_check else 0
        ok, budget_err = self._can_call_llm(state, model_calls, reserve_for_verification=reserve)
        if not ok:
            updates = {
                "generation_attempts": gen_attempts,
                "error": budget_err,
                "workflow_status": WorkflowStatus.BUDGET_EXHAUSTED.value,
            }
            updates.update(
                _record_trace(state, node="generate_answer", started=t0, decision=f"budget:{budget_err}")
            )
            return updates

        context, available_citations = build_context_and_citations(
            evidence, max_context_chars=self.config.max_context_chars
        )
        # Track ONLY the chunks that actually fit into the generation prompt!
        included_ids = {c.chunk_id for c in available_citations}
        gen_ctx_evidence = [c for c in evidence if c.chunk_id in included_ids]

        # Recompute coverage strictly against the actual generation context!
        requirements = list(state.get("requirements") or [])
        coverage, missing = recompute_coverage_from_evidence(
            requirements, gen_ctx_evidence, state.get("graded_chunks") or []
        )

        messages = build_messages(state["original_query"], context)
        if gen_attempts > 1:
            prev_reason = (state.get("answer_validation") or {}).get("reason", "validation failure")
            messages.append(
                {
                    "role": "system",
                    "content": (
                        f"Previous draft was rejected ({prev_reason}). "
                        "Use ONLY facts explicitly stated in <source> blocks, cite exact [S#] tags, "
                        "remove any unsupported numbers or claims, and explicitly note missing information."
                    ),
                }
            )

        model_calls += 1  # Count attempted call BEFORE calling!
        try:
            resp = self._chat_with_deadline(
                state,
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
            "generation_context_evidence": gen_ctx_evidence,
            "subquery_coverage": coverage,
            "missing_subqueries": missing,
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
                details={"attempt": gen_attempts, "ctx_sources": len(gen_ctx_evidence)},
            )
        )
        return updates

    # 10. Fail-Closed Citation & Semantic Grounding Validation
    def validate_answer(self, state: AgenticRAGState) -> dict[str, Any]:
        t0 = time.perf_counter()
        val_attempts = int(state.get("validation_attempts", 0)) + 1
        draft = state.get("draft_answer", "")
        wf_status = state.get("workflow_status", "")
        available = list(state.get("citations") or [])
        missing_subq = list(state.get("missing_subqueries") or [])
        model_calls = int(state.get("model_calls", 0))
        available_labels = {c.label for c in available}

        if wf_status in (WorkflowStatus.LLM_ERROR.value, WorkflowStatus.BUDGET_EXHAUSTED.value):
            ver_status = (
                VerificationStatus.VERIFICATION_ERROR.value
                if wf_status == WorkflowStatus.LLM_ERROR.value
                else VerificationStatus.UNVERIFIED.value
            )
            record = {
                "passed": False,
                "citation_syntax_ok": False,
                "grounding_ok": False,
                "verification_status": ver_status,
                "addresses_question": False,
                "subquestions_covered": False,
                "unsupported_claims_detected": False,
                "recovery_action": "error",
                "claim_checks": [],
                "reason": state.get("error") or wf_status,
                "verdict_source": "deterministic_syntax_only",
            }
            updates: dict[str, Any] = {
                "answer_validation": record,
                "validation_attempts": val_attempts,
                "needs_regeneration": False,
                "recovery_route": "finalize",
            }
            updates.update(_record_trace(state, node="validate_answer", started=t0, decision=wf_status))
            return updates

        record, used_citations, unknown = deterministic_validate_answer(
            draft,
            available,
            is_truncated=(wf_status == "truncated"),
            subqueries_covered=(len(missing_subq) == 0),
        )
        cited_chunk_ids = [c.chunk_id for c in used_citations]

        # Exact abstention needs no LLM grounding check.
        if record["passed"] and classify_abstention(draft) == "exact":
            updates = {
                "answer_validation": record,
                "citations": [],
                "cited_chunk_ids": [],
                "unknown_citations": [],
                "validation_attempts": val_attempts,
                "needs_regeneration": False,
                "recovery_route": "finalize",
            }
            updates.update(_record_trace(state, node="validate_answer", started=t0, decision="exact_abstention"))
            return updates

        # If citation syntax passed, handle semantic grounding verification explicitly!
        if record["passed"]:
            if not self.config.enable_llm_grounding_check:
                # Explicitly label as DISABLED (never claim semantic grounding passed!).
                record["verification_status"] = VerificationStatus.DISABLED.value
                record["verdict_source"] = "disabled"
                record["reason"] = "Citation syntax passed; semantic grounding verification disabled by config."
            else:
                ok, budget_err = self._can_call_llm(state, model_calls, reserve_for_verification=0)
                if not ok:
                    # FAIL CLOSED: cannot verify -> NEVER return as verified ANSWERED!
                    record["passed"] = False
                    record["grounding_ok"] = False
                    record["verification_status"] = VerificationStatus.UNVERIFIED.value
                    record["recovery_action"] = "error"
                    record["reason"] = f"Semantic grounding verification skipped ({budget_err})."
                    record["verdict_source"] = "llm_error"
                else:
                    # Phase 7 M0: Revalidate generation context ACLs immediately before grounding verification!
                    gen_ctx_check = list(state.get("generation_context_evidence") or [])
                    authorized_gen_ctx = self._authorize_candidates(
                        gen_ctx_check, state["tenant_id"], "verification"
                    )
                    if gen_ctx_check and len(authorized_gen_ctx) < len(gen_ctx_check):
                        record = {
                            "passed": False,
                            "citation_syntax_ok": True,
                            "grounding_ok": False,
                            "verification_status": VerificationStatus.UNVERIFIED.value,
                            "addresses_question": False,
                            "subquestions_covered": False,
                            "unsupported_claims_detected": False,
                            "recovery_action": "error",
                            "claim_checks": [],
                            "reason": "Evidence authorization revoked before grounding verification.",
                            "verdict_source": "authz_revoked",
                        }
                    else:
                        model_calls += 1  # Count attempted calls even on failure!
                        try:
                            gen_ctx = authorized_gen_ctx
                            context, _ = build_context_and_citations(
                                gen_ctx, max_context_chars=self.config.max_context_chars
                            )
                            g_out, _ = invoke_structured_prompt(
                                self.chat_model,
                                GROUNDING_VALIDATION_PROMPT,
                                {
                                    "query": state["original_query"],
                                    "subqueries": "; ".join(
                                        r["text"] for r in (state.get("requirements") or [])
                                    ) or state["original_query"],
                                    "context": context,
                                    "draft_answer": draft,
                                },
                                GroundingValidationOutput,
                                num_predict=320,
                            )
                            claim_checks, refs_valid = validate_claim_checks(
                                g_out.claim_checks,
                                available_labels,
                                require_non_empty=True,
                            )
                            if not refs_valid:
                                raise ValueError(
                                    "Verifier returned empty claim_checks, unsupported claim without citation, or unknown citation label."
                                )
                            any_claim_contradicted = any(c["contradiction"] for c in claim_checks)
                            any_claim_unsupported = any(not c["supported"] for c in claim_checks)
                            contradicted = bool(g_out.contradicted or any_claim_contradicted)
                            unsupported = bool(g_out.unsupported_claims or any_claim_unsupported)

                            passed = (
                                g_out.supported
                                and g_out.addresses_question
                                and not unsupported
                                and not contradicted
                            )
                            if passed:
                                v_status = VerificationStatus.VERIFIED.value
                                recovery = "none"
                            elif contradicted:
                                v_status = VerificationStatus.CONTRADICTED.value
                                recovery = "regenerate"
                            else:
                                v_status = VerificationStatus.UNVERIFIED.value
                                recovery = "regenerate"

                            record = {
                                "passed": passed,
                                "citation_syntax_ok": True,
                                "grounding_ok": passed,
                                "verification_status": v_status,
                                "addresses_question": g_out.addresses_question,
                                "subquestions_covered": g_out.subquestions_covered and len(missing_subq) == 0,
                                "unsupported_claims_detected": unsupported,
                                "recovery_action": recovery,
                                "claim_checks": claim_checks,
                                "reason": g_out.reason or ("Claims verified against sources." if passed else "Grounding failed."),
                                "verdict_source": "deterministic+llm",
                            }
                        except Exception as exc:
                            # FAIL CLOSED on malformed output, timeout, truncation, or unknown refs!
                            record = {
                                "passed": False,
                                "citation_syntax_ok": True,
                                "grounding_ok": False,
                                "verification_status": VerificationStatus.VERIFICATION_ERROR.value,
                                "addresses_question": False,
                                "subquestions_covered": False,
                                "unsupported_claims_detected": False,
                                "recovery_action": "error",
                                "claim_checks": [],
                                "reason": f"Grounding verification failed ({type(exc).__name__}: {exc}).",
                                "verdict_source": "llm_error",
                            }

        # Differentiated recovery routing
        recovery_route = "finalize"
        can_regen = (
            not record["passed"]
            and record["recovery_action"] == "regenerate"
            and int(state.get("generation_attempts", 0)) < self.config.max_generation_attempts
            and val_attempts < self.config.max_validation_rounds
            and _remaining_seconds(state, self.config) > 0.0
        )
        can_retrieve_more = (
            not record["passed"]
            and record["recovery_action"] == "retrieve_more"
            and self.config.enable_corrective_retrieval
            and int(state.get("retrieval_attempts", 0)) < self.config.max_retrieval_rounds
            and _remaining_seconds(state, self.config) > 0.0
        )
        if can_retrieve_more:
            recovery_route = "plan_corrective_retrieval"
        elif can_regen:
            recovery_route = "generate_answer"

        updates = {
            "answer_validation": record,
            "citations": used_citations,
            "cited_chunk_ids": cited_chunk_ids,
            "unknown_citations": unknown,
            "validation_attempts": val_attempts,
            "model_calls": model_calls,
            "needs_regeneration": recovery_route == "generate_answer",
            "recovery_route": recovery_route,
        }
        updates.update(
            _record_trace(
                state,
                node="validate_answer",
                started=t0,
                decision=f"{record['verification_status']}:{recovery_route}",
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
        ver_status = str(val.get("verification_status") or VerificationStatus.UNVERIFIED.value)

        if wf_status == WorkflowStatus.LLM_ERROR.value:
            final_status = WorkflowStatus.LLM_ERROR.value
            final_answer = ""
            citations: list[Any] = []
            cited_ids: list[str] = []
        elif wf_status == WorkflowStatus.BUDGET_EXHAUSTED.value:
            final_status = WorkflowStatus.BUDGET_EXHAUSTED.value
            final_answer = ""
            citations = []
            cited_ids = []
        elif val.get("passed") and classify_abstention(draft) == "exact":
            final_status = WorkflowStatus.INSUFFICIENT_EVIDENCE.value
            final_answer = INSUFFICIENT_EVIDENCE_REPLY
            citations = []
            cited_ids = []
        elif val.get("passed") and draft:
            if (
                sufficiency == "partially_sufficient"
                or bool(state.get("missing_subqueries"))
                or not bool(val.get("subquestions_covered", True))
            ):
                final_status = WorkflowStatus.PARTIAL_ANSWER.value
            else:
                final_status = WorkflowStatus.ANSWERED.value
            final_answer = draft
            citations = list(state.get("citations") or [])
            cited_ids = list(state.get("cited_chunk_ids") or [])
        elif ver_status in (
            VerificationStatus.UNVERIFIED.value,
            VerificationStatus.VERIFICATION_ERROR.value,
        ) and val.get("citation_syntax_ok"):
            # Explicit unverified/verification-error status: never return unverified draft as ANSWERED!
            final_status = WorkflowStatus.UNVERIFIED.value
            final_answer = ""
            citations = []
            cited_ids = []
        else:
            final_status = WorkflowStatus.INVALID_OUTPUT.value
            final_answer = ""
            citations = []
            cited_ids = []

        updates: dict[str, Any] = {
            "final_answer": final_answer,
            "workflow_status": final_status,
            "citations": citations,
            "cited_chunk_ids": cited_ids,
        }
        updates.update(
            _record_trace(
                state,
                node="finalize",
                started=t0,
                decision=f"{final_status}/{ver_status}",
                details={"citations": len(citations)},
            )
        )
        return updates
