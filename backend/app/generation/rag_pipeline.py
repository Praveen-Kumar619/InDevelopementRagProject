"""End-to-end basic local RAG pipeline with tenant guards and strict citation validation."""

import argparse
import inspect
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol

from app.embeddings.embedder import DEFAULT_MODEL_NAME, LocalEmbedder
from app.generation.ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaClient,
    OllamaError,
    OllamaResponse,
)
from app.generation.prompts import (
    DEFAULT_MAX_CONTEXT_CHARS,
    INSUFFICIENT_EVIDENCE_REPLY,
    Citation,
    build_context_and_citations,
    build_messages,
    classify_abstention,
    extract_citations,
)
from app.retrieval.vector_search import DEMO_QUERIES, SearchResult
from app.storage.pgvector_store import (
    PgVectorStore,
    TenantIsolationError,
    connect_pgvector,
    get_database_url,
    require_tenant_id,
)


class AnswerStatus(str, Enum):
    """Explicit outcome separating grounded answers, abstentions, invalid output, and infra errors."""

    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    INVALID_OUTPUT = "invalid_output"
    LLM_ERROR = "llm_error"


class ChatModel(Protocol):
    """Minimal chat interface satisfied by `OllamaClient` and unit-test fakes."""

    model: str

    def chat(
        self,
        messages: Sequence[dict[str, str]],
        *,
        temperature: float = 0.0,
        num_predict: int = 512,
    ) -> OllamaResponse: ...


@dataclass(frozen=True)
class RAGAnswer:
    """Validated RAG response with explicit status, citations, and timing metadata."""

    query: str
    answer: str
    status: AnswerStatus
    abstained: bool
    citations: tuple[Citation, ...]
    unknown_citations: tuple[str, ...]
    retrieved: tuple[SearchResult, ...]
    model: str
    retrieval_ms: float
    generation_ms: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None
    truncated: bool = False
    validation_reason: str | None = None
    error: str | None = None


def _validate_retrieved_tenants(results: Sequence[SearchResult], tenant_id: str) -> str:
    """Defense-in-depth check ensuring every retrieved chunk belongs to `tenant_id`."""
    expected = require_tenant_id(tenant_id)
    for res in results:
        actual = res.tenant_id.strip() if isinstance(res.tenant_id, str) else ""
        if not actual or actual != expected:
            raise TenantIsolationError(
                "Generation boundary blocked unauthorized or mismatched tenant data."
            )
    return expected


def answer_from_results(
    query: str,
    results: Sequence[SearchResult],
    llm_client: ChatModel,
    *,
    tenant_id: str,
    retrieval_ms: float = 0.0,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Validate tenant scope, construct bounded context, generate, and validate citations.

    Validation rules:
    - Any chunk missing `tenant_id` or belonging to another tenant raises `TenantIsolationError`
      before context construction or LLM invocation.
    - Empty context abstains immediately (`INSUFFICIENT_EVIDENCE`) without calling the LLM.
    - Empty/whitespace responses, truncated responses (`done_reason == "length"` or `done=False`),
      mixed abstentions, unknown citation tags, and uncited substantive answers are rejected
      as `INVALID_OUTPUT`.
    - `OllamaError` is caught and returned as `LLM_ERROR` (never masked as abstention).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    _validate_retrieved_tenants(results, tenant_id)

    clean_query = query.strip()
    context, available_citations = build_context_and_citations(
        results, max_context_chars=max_context_chars
    )
    if not available_citations:
        return RAGAnswer(
            query=clean_query,
            answer=INSUFFICIENT_EVIDENCE_REPLY,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            abstained=True,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=llm_client.model,
            retrieval_ms=retrieval_ms,
            generation_ms=0.0,
        )

    messages = build_messages(clean_query, context)
    try:
        response = llm_client.chat(
            messages, temperature=temperature, num_predict=num_predict
        )
    except OllamaError as error:
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.LLM_ERROR,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=llm_client.model,
            retrieval_ms=retrieval_ms,
            generation_ms=0.0,
            error=str(error),
        )

    raw_text = response.text.strip()
    is_truncated = (not response.done) or (response.done_reason == "length")
    if is_truncated:
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            truncated=True,
            validation_reason="Model output was truncated before completion.",
        )

    if not raw_text:
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            validation_reason="Model returned an empty response.",
        )

    abstention_kind = classify_abstention(raw_text)
    if abstention_kind == "exact":
        return RAGAnswer(
            query=clean_query,
            answer=INSUFFICIENT_EVIDENCE_REPLY,
            status=AnswerStatus.INSUFFICIENT_EVIDENCE,
            abstained=True,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
        )
    if abstention_kind == "mixed":
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            validation_reason="Model mixed an abstention phrase with additional claims or citations.",
        )

    used_citations, unknown_citations = extract_citations(raw_text, available_citations)
    if unknown_citations:
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=tuple(unknown_citations),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            validation_reason=f"Response referenced unknown citation tag(s): {', '.join(unknown_citations)}.",
        )
    if not used_citations:
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            validation_reason="Substantive answer contained no valid source citations.",
        )

    # Reject citation-only replies such as "[S1]" or "[S1] [S2]." with no claim text.
    text_without_tags = re.sub(r"\[S\d+\]", "", raw_text)
    if not re.search(r"[A-Za-z0-9]", text_without_tags):
        return RAGAnswer(
            query=clean_query,
            answer="",
            status=AnswerStatus.INVALID_OUTPUT,
            abstained=False,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=response.model,
            retrieval_ms=retrieval_ms,
            generation_ms=response.total_duration_ms,
            prompt_tokens=response.prompt_eval_count,
            output_tokens=response.eval_count,
            validation_reason="Model output contained only citation tags without an answer.",
        )

    return RAGAnswer(
        query=clean_query,
        answer=raw_text,
        status=AnswerStatus.ANSWERED,
        abstained=False,
        citations=tuple(used_citations),
        unknown_citations=(),
        retrieved=tuple(results),
        model=response.model,
        retrieval_ms=retrieval_ms,
        generation_ms=response.total_duration_ms,
        prompt_tokens=response.prompt_eval_count,
        output_tokens=response.eval_count,
    )


def run_pgvector_rag(
    query: str,
    *,
    tenant_id: str,
    embedder: LocalEmbedder,
    store: PgVectorStore,
    llm_client: ChatModel,
    top_k: int = 3,
    retrieval_profile: str | None = "default",
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Retrieve tenant-scoped chunks from pgvector and generate a validated answer."""
    tenant = require_tenant_id(tenant_id)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    t0 = time.perf_counter()
    query_vector = embedder.embed_query(query)
    search_kwargs: dict[str, object] = {
        "tenant_id": tenant,
        "model_name": embedder.model_name,
        "model_revision": embedder.model_revision,
        "top_k": top_k,
    }
    if "retrieval_profile" in inspect.signature(store.search_similar).parameters:
        search_kwargs["retrieval_profile"] = retrieval_profile
    results = store.search_similar(query_vector, **search_kwargs)
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    # Independent generation-boundary tenant check inside answer_from_results.
    return answer_from_results(
        query,
        results,
        llm_client,
        tenant_id=tenant,
        retrieval_ms=retrieval_ms,
        max_context_chars=max_context_chars,
        temperature=temperature,
        num_predict=num_predict,
    )


def format_rag_answer(result: RAGAnswer) -> str:
    """Format a RAG answer, explicit status, citations, or errors for CLI output."""
    status_labels = {
        AnswerStatus.ANSWERED: "ANSWERED",
        AnswerStatus.INSUFFICIENT_EVIDENCE: "ABSTAINED (insufficient evidence)",
        AnswerStatus.INVALID_OUTPUT: "INVALID_OUTPUT (rejected)",
        AnswerStatus.LLM_ERROR: "LLM_ERROR (infrastructure failure)",
    }
    lines = [
        f"Query: {result.query}",
        f"Status: {status_labels[result.status]}",
        f"Model: {result.model} | Retrieval: {result.retrieval_ms:.1f} ms | Generation: {result.generation_ms:.1f} ms",
    ]
    if result.status == AnswerStatus.LLM_ERROR:
        lines.append(f"Error: {result.error}")
        return "\n".join(lines)
    if result.status == AnswerStatus.INVALID_OUTPUT:
        lines.append(f"Reason: {result.validation_reason}")
        return "\n".join(lines)

    lines.append(f"Answer:\n  {result.answer}")
    if result.citations:
        lines.append("Citations (reference validity verified; factual grounding not yet automated):")
        for c in result.citations:
            if c.source_location:
                loc_str = f"— {c.source_location}"
            elif c.file_format == "pdf":
                loc_str = f"— page {c.physical_page_number or c.page_number}"
            else:
                loc_str = f"— unit {c.page_number}"
            lines.append(
                f"  [{c.label}] {c.document_name} {loc_str} "
                f"(score={c.score:.4f}, doc={c.document_id} v{c.document_version}, chunk={c.chunk_id})"
            )
    return "\n".join(lines)


def main() -> None:
    """Run basic local RAG over tenant-scoped pgvector storage with Ollama."""
    parser = argparse.ArgumentParser(
        description="End-to-end basic local RAG using PostgreSQL/pgvector + Ollama."
    )
    parser.add_argument("--tenant-id", required=True, help="Required tenant identifier.")
    parser.add_argument("--database-url", help="PostgreSQL URL (defaults to DATABASE_URL).")
    parser.add_argument("--ingest", type=Path, help="Optional folder of PDFs to ingest idempotently first.")
    parser.add_argument("--query", help="Single user question to answer.")
    parser.add_argument("--demo", action="store_true", help="Run the 7 standard demo questions.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--embedding-model", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--llm-model", default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--ollama-url", default=None, help=f"Ollama endpoint (defaults to OLLAMA_BASE_URL or {DEFAULT_OLLAMA_BASE_URL}).")
    parser.add_argument("--allow-remote", action="store_true", help="Explicitly allow non-loopback Ollama URLs (may send document excerpts off-host).")
    parser.add_argument("--offline", action="store_true", help="Load embedding model from local cache only.")
    parser.add_argument("--cpu", action="store_true", help="Force Ollama CPU inference (num_gpu=0).")
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    if not args.query and not args.demo:
        raise SystemExit("Provide either --query \"...\" or --demo.")

    tenant = require_tenant_id(args.tenant_id)
    conn = connect_pgvector(get_database_url(args.database_url))
    try:
        store = PgVectorStore(conn)
        embedder = LocalEmbedder(
            model_name=args.embedding_model,
            offline_mode=args.offline or None,
        )
        llm_client = OllamaClient(
            model=args.llm_model,
            base_url=args.ollama_url,
            num_gpu=0 if args.cpu else None,
            allow_remote=True if args.allow_remote else None,
        )

        if args.ingest:
            pdf_paths = sorted(args.ingest.glob("*.pdf"))
            if not pdf_paths:
                raise SystemExit(f"No PDF files found in {args.ingest}")
            for pdf_path in pdf_paths:
                res = store.ingest_pdf(pdf_path, embedder, tenant_id=tenant)
                print(
                    f"  [{res.status.upper()}] {res.document_name} "
                    f"| chunks={res.chunk_count} {f'({res.reason})' if res.reason else ''}"
                )

        queries = [args.query] if args.query else list(DEMO_QUERIES)
        for query in queries:
            rag_answer = run_pgvector_rag(
                query,
                tenant_id=tenant,
                embedder=embedder,
                store=store,
                llm_client=llm_client,
                top_k=args.top_k,
                temperature=args.temperature,
            )
            print("=" * 72)
            print(format_rag_answer(rag_answer))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
