"""Genuine LangGraph StateGraph assembly with differentiated recovery (Phase 4.1)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agentic.config import AgenticConfig
from app.agentic.nodes import AgenticNodes
from app.agentic.state import AgenticRAGState
from app.generation.langchain_ollama import LocalOllamaChatModel
from app.retrieval.hybrid_retriever import HybridRetriever


def _route_after_sufficiency(state: AgenticRAGState) -> str:
    if state.get("needs_corrective_retrieval"):
        return "plan_corrective_retrieval"
    return "generate_answer"


def _route_after_validation(state: AgenticRAGState) -> str:
    route = state.get("recovery_route")
    if route == "plan_corrective_retrieval":
        return "plan_corrective_retrieval"
    if route == "generate_answer" or state.get("needs_regeneration"):
        return "generate_answer"
    return "finalize"


def build_agentic_rag_graph(
    retriever: HybridRetriever,
    chat_model: LocalOllamaChatModel,
    config: AgenticConfig | None = None,
    *,
    checkpointer: Any | None = None,
    candidate_authorizer: Any | None = None,
) -> tuple[Any, Any | None]:
    """Compile the Phase 4.1 LangGraph `StateGraph` and return `(compiled_graph, checkpointer)`."""
    cfg = config or AgenticConfig()
    nodes = AgenticNodes(
        retriever,
        chat_model,
        cfg,
        candidate_authorizer=candidate_authorizer,
    )

    workflow = StateGraph(AgenticRAGState)
    workflow.add_node("analyze_query", nodes.analyze_query)
    workflow.add_node("rewrite_query", nodes.rewrite_query)
    workflow.add_node("route_retrieval", nodes.route_retrieval)
    workflow.add_node("retrieve_evidence", nodes.retrieve_evidence)
    workflow.add_node("conditional_rerank", nodes.conditional_rerank)
    workflow.add_node("grade_evidence", nodes.grade_evidence)
    workflow.add_node("check_sufficiency", nodes.check_sufficiency)
    workflow.add_node("plan_corrective_retrieval", nodes.plan_corrective_retrieval)
    workflow.add_node("generate_answer", nodes.generate_answer)
    workflow.add_node("validate_answer", nodes.validate_answer)
    workflow.add_node("finalize", nodes.finalize)

    workflow.add_edge(START, "analyze_query")
    workflow.add_edge("analyze_query", "rewrite_query")
    workflow.add_edge("rewrite_query", "route_retrieval")
    workflow.add_edge("route_retrieval", "retrieve_evidence")
    workflow.add_edge("retrieve_evidence", "conditional_rerank")
    workflow.add_edge("conditional_rerank", "grade_evidence")
    workflow.add_edge("grade_evidence", "check_sufficiency")
    workflow.add_conditional_edges(
        "check_sufficiency",
        _route_after_sufficiency,
        {
            "plan_corrective_retrieval": "plan_corrective_retrieval",
            "generate_answer": "generate_answer",
        },
    )
    workflow.add_edge("plan_corrective_retrieval", "rewrite_query")
    workflow.add_edge("generate_answer", "validate_answer")
    workflow.add_conditional_edges(
        "validate_answer",
        _route_after_validation,
        {
            "plan_corrective_retrieval": "plan_corrective_retrieval",
            "generate_answer": "generate_answer",
            "finalize": "finalize",
        },
    )
    workflow.add_edge("finalize", END)

    active_checkpointer = (
        checkpointer
        if checkpointer is not None
        else (InMemorySaver() if cfg.enable_checkpointing else None)
    )
    compiled = workflow.compile(checkpointer=active_checkpointer)
    return compiled, active_checkpointer
