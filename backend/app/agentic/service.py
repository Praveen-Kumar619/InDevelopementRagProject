"""Reusable AgenticRAGService with tenant-scoped checkpointing, traces, and CLI."""

from __future__ import annotations

import argparse
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from langgraph.errors import GraphRecursionError

from app.agentic.config import AgenticConfig
from app.agentic.graph import build_agentic_rag_graph
from app.agentic.state import (
    AgenticRAGResult,
    AgenticRAGState,
    ConversationTurn,
    WorkflowStatus,
)
from app.embeddings.embedder import DEFAULT_MODEL_NAME, LocalEmbedder
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.generation.ollama_client import DEFAULT_OLLAMA_MODEL, OllamaClient
from app.retrieval.hybrid_retriever import HybridRetriever
from app.storage.pgvector_store import (
    PgVectorStore,
    TenantIsolationError,
    connect_pgvector,
    get_database_url,
    require_tenant_id,
)


class AgenticRAGService:
    """High-level entry point managing tenant-scoped conversations and LangGraph execution.

    Security notes:
    - Each `thread_id` is bound to `(tenant_id, retrieval_profile)` in `_thread_owners`.
      Attempting to resume or inspect a thread belonging to a different tenant or profile
      fails closed with `TenantIsolationError`.
    - Historical assistant messages are stored only as bounded reference context for
      follow-up resolution; every new turn retrieves fresh authorized evidence.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        chat_model: LocalOllamaChatModel,
        config: AgenticConfig | None = None,
        *,
        checkpointer: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.chat_model = chat_model
        self.config = config or AgenticConfig()
        self.graph, self.checkpointer = build_agentic_rag_graph(
            retriever, chat_model, self.config, checkpointer=checkpointer
        )
        self._lock = threading.Lock()
        self._thread_owners: dict[str, tuple[str, str]] = {}
        self._conversations: dict[str, list[ConversationTurn]] = {}

    def _claim_or_verify_thread(
        self, thread_id: str, tenant_id: str, retrieval_profile: str
    ) -> None:
        with self._lock:
            owner = self._thread_owners.get(thread_id)
            if owner is None:
                self._thread_owners[thread_id] = (tenant_id, retrieval_profile)
            elif owner != (tenant_id, retrieval_profile):
                raise TenantIsolationError(
                    "Checkpoint thread ownership mismatch: cross-tenant or cross-profile access blocked."
                )

    def ask(
        self,
        query: str,
        *,
        tenant_id: str,
        retrieval_profile: str | None = None,
        thread_id: str | None = None,
    ) -> AgenticRAGResult:
        """Execute one stateful Agentic RAG turn within a trusted tenant/profile scope."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        tenant = require_tenant_id(tenant_id)
        profile = (
            retrieval_profile.strip()
            if isinstance(retrieval_profile, str) and retrieval_profile.strip()
            else self.config.retrieval_profile
        )
        tid = thread_id.strip() if thread_id and thread_id.strip() else f"thread-{uuid.uuid4().hex[:12]}"
        exec_id = f"exec-{uuid.uuid4().hex[:12]}"
        self._claim_or_verify_thread(tid, tenant, profile)

        with self._lock:
            history = list(self._conversations.get(tid, []))
        if self.config.max_history_turns > 0:
            history = history[-self.config.max_history_turns :]
        else:
            history = []

        initial_state: AgenticRAGState = {
            "execution_id": exec_id,
            "thread_id": tid,
            "tenant_id": tenant,
            "retrieval_profile": profile,
            "start_time_monotonic": time.monotonic(),
            "original_query": query.strip()[: self.config.max_query_chars],
            "current_query": query.strip()[: self.config.max_query_chars],
            "conversation_history": history,
            "attempted_queries": [],
            "attempted_modes": [],
            "accumulated_evidence": [],
            "evidence_sources_by_chunk": {},
            "current_candidates": [],
            "relevant_evidence": [],
            "cache_hits": [],
            "reranker_invocations": 0,
            "reranker_fallback_used": False,
            "retrieval_attempts": 0,
            "rewrite_attempts": 0,
            "generation_attempts": 0,
            "validation_attempts": 0,
            "model_calls": 0,
            "retrieval_depth_multiplier": 1,
            "corpus_revision_retries": 0,
            "citations": [],
            "unknown_citations": [],
            "trace": [],
            "node_timings_ms": {},
            "error": None,
        }

        invoke_cfg: dict[str, Any] = {"recursion_limit": self.config.max_graph_steps}
        if self.checkpointer is not None:
            invoke_cfg["configurable"] = {"thread_id": f"{tenant}:{profile}:{tid}"}

        t0 = time.perf_counter()
        try:
            final_state = self.graph.invoke(initial_state, config=invoke_cfg)
        except GraphRecursionError:
            total_ms = (time.perf_counter() - t0) * 1000.0
            return AgenticRAGResult(
                execution_id=exec_id,
                thread_id=tid,
                tenant_id=tenant,
                retrieval_profile=profile,
                query=query.strip(),
                answer="",
                status=WorkflowStatus.BUDGET_EXHAUSTED,
                abstained=False,
                citations=(),
                unknown_citations=(),
                query_category="unknown",
                subqueries=(query.strip(),),
                selected_mode="unknown",
                sufficiency_status="insufficient",
                subquery_coverage={},
                retrieval_attempts=0,
                rewrite_attempts=0,
                generation_attempts=0,
                validation_attempts=0,
                model_calls=0,
                reranker_invocations=0,
                corpus_revision=None,
                total_ms=round(total_ms, 2),
                error="LangGraph recursion_limit reached before termination.",
            )

        total_ms = (time.perf_counter() - t0) * 1000.0
        raw_status = str(final_state.get("workflow_status") or WorkflowStatus.INVALID_OUTPUT.value)
        try:
            status = WorkflowStatus(raw_status)
        except ValueError:
            status = WorkflowStatus.INVALID_OUTPUT

        answer = str(final_state.get("final_answer") or "")
        # Update bounded conversation history only on clean turns.
        if self.config.max_history_turns > 0:
            with self._lock:
                turns = list(self._conversations.get(tid, []))
                turns.append({"role": "user", "content": query.strip()[:300]})
                if answer:
                    turns.append({"role": "assistant", "content": answer[:300]})
                self._conversations[tid] = turns[-self.config.max_history_turns :]

        val = final_state.get("answer_validation") or {}
        return AgenticRAGResult(
            execution_id=exec_id,
            thread_id=tid,
            tenant_id=tenant,
            retrieval_profile=profile,
            query=query.strip(),
            answer=answer,
            status=status,
            abstained=(status == WorkflowStatus.INSUFFICIENT_EVIDENCE),
            citations=tuple(final_state.get("citations") or ()),
            unknown_citations=tuple(final_state.get("unknown_citations") or ()),
            query_category=str(final_state.get("query_category") or "semantic_factual"),
            subqueries=tuple(final_state.get("subqueries") or ()),
            selected_mode=str(final_state.get("selected_mode") or "hybrid"),
            sufficiency_status=str(final_state.get("sufficiency_status") or "insufficient"),
            subquery_coverage=dict(final_state.get("subquery_coverage") or {}),
            retrieval_attempts=int(final_state.get("retrieval_attempts") or 0),
            rewrite_attempts=int(final_state.get("rewrite_attempts") or 0),
            generation_attempts=int(final_state.get("generation_attempts") or 0),
            validation_attempts=int(final_state.get("validation_attempts") or 0),
            model_calls=int(final_state.get("model_calls") or 0),
            reranker_invocations=int(final_state.get("reranker_invocations") or 0),
            corpus_revision=final_state.get("corpus_revision"),
            total_ms=round(total_ms, 2),
            node_timings_ms=dict(final_state.get("node_timings_ms") or {}),
            trace=tuple(final_state.get("trace") or ()),
            error=final_state.get("error"),
            validation_reason=val.get("reason"),
        )


def format_agentic_result(result: AgenticRAGResult, *, show_trace: bool = False) -> str:
    """Format an `AgenticRAGResult` and optional node trace for CLI output."""
    lines = [
        f"Query: {result.query}",
        f"Status: {result.status.value.upper()} | Category: {result.query_category} | Mode: {result.selected_mode}",
        (
            f"Attempts: retrieve={result.retrieval_attempts} rewrite={result.rewrite_attempts} "
            f"gen={result.generation_attempts} val={result.validation_attempts} "
            f"llm_calls={result.model_calls} rerank={result.reranker_invocations} "
            f"| Total: {result.total_ms:.1f} ms"
        ),
    ]
    if result.error:
        lines.append(f"Error: {result.error}")
    if result.validation_reason and result.status not in (WorkflowStatus.ANSWERED, WorkflowStatus.PARTIAL_ANSWER):
        lines.append(f"Reason: {result.validation_reason}")
    if result.answer:
        lines.append(f"Answer:\n  {result.answer}")
    if result.citations:
        lines.append("Citations:")
        for c in result.citations:
            loc = c.source_location or (
                f"page {c.physical_page_number or c.page_number}"
                if c.file_format == "pdf"
                else f"unit {c.page_number}"
            )
            lines.append(
                f"  [{c.label}] {c.document_name} — {loc} "
                f"(doc={c.document_id} v{c.document_version}, chunk={c.chunk_id})"
            )
    if show_trace and result.trace:
        lines.append("Execution Trace:")
        for ev in result.trace:
            lines.append(f"  - {ev['node']} ({ev['duration_ms']:.1f} ms): {ev['decision']} {ev['details']}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 4 Stateful Agentic RAG (LangChain + LangGraph).")
    parser.add_argument("--tenant-id", required=True)
    parser.add_argument("--retrieval-profile", default="default")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--query", action="append", help="Query to run (pass multiple times for conversation).")
    parser.add_argument("--routing-policy", choices=["fixed", "heuristic", "llm_adaptive"], default="heuristic")
    parser.add_argument("--fixed-mode", choices=["dense", "bm25", "hybrid", "hybrid_rerank"], default="hybrid_rerank")
    parser.add_argument("--thread-id", default=None)
    parser.add_argument("--trace", action="store_true", help="Print structured node execution trace.")
    parser.add_argument("--no-llm-grounding", action="store_true")
    parser.add_argument("--max-retrieval-rounds", type=int, default=3)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--llm-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-url", default=None)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    if not args.query:
        raise SystemExit("Provide at least one --query \"...\".")

    conn = connect_pgvector(get_database_url(args.database_url))
    try:
        store = PgVectorStore(conn)
        embedder = LocalEmbedder(model_name=args.embedding_model, offline_mode=args.offline or None)
        retriever = HybridRetriever(store, embedder)
        ollama = OllamaClient(
            model=args.llm_model,
            base_url=args.ollama_url,
            num_gpu=0 if args.cpu else None,
        )
        chat_model = LocalOllamaChatModel(client=ollama)
        cfg = AgenticConfig(
            routing_policy=args.routing_policy,  # type: ignore[arg-type]
            fixed_retrieval_mode=args.fixed_mode,  # type: ignore[arg-type]
            retrieval_profile=args.retrieval_profile,
            enable_llm_grounding_check=not args.no_llm_grounding,
            max_retrieval_rounds=args.max_retrieval_rounds,
        )
        service = AgenticRAGService(retriever, chat_model, cfg)
        tid = args.thread_id or f"cli-{uuid.uuid4().hex[:8]}"
        for q in args.query:
            res = service.ask(q, tenant_id=args.tenant_id, retrieval_profile=args.retrieval_profile, thread_id=tid)
            print("=" * 72)
            print(format_agentic_result(res, show_trace=args.trace))
    finally:
        conn.close()


if __name__ == "__main__":
    main()

