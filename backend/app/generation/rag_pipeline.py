"""End-to-end basic local RAG pipeline: retrieve -> prompt -> Ollama -> citations."""

import argparse
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from app.embeddings.embedder import DEFAULT_MODEL_NAME, LocalEmbedder
from app.generation.ollama_client import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaClient,
    OllamaResponse,
)
from app.generation.prompts import (
    DEFAULT_MAX_CONTEXT_CHARS,
    INSUFFICIENT_EVIDENCE_REPLY,
    Citation,
    build_context_and_citations,
    build_messages,
    extract_citations,
    is_abstention,
)
from app.retrieval.vector_search import DEMO_QUERIES, SearchResult
from app.storage.pgvector_store import (
    PgVectorStore,
    connect_pgvector,
    get_database_url,
    require_tenant_id,
)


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
    """Grounded answer paired with verified citations, abstention status, and timings."""

    query: str
    answer: str
    abstained: bool
    citations: tuple[Citation, ...]
    unknown_citations: tuple[str, ...]
    retrieved: tuple[SearchResult, ...]
    model: str
    retrieval_ms: float
    generation_ms: float
    prompt_tokens: int | None = None
    output_tokens: int | None = None


def answer_from_results(
    query: str,
    results: Sequence[SearchResult],
    llm_client: ChatModel,
    *,
    retrieval_ms: float = 0.0,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Generate a grounded, cited answer from pre-retrieved chunks.

    Abstains immediately without calling the LLM if no context fits in the prompt.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    context, available_citations = build_context_and_citations(
        results, max_context_chars=max_context_chars
    )
    if not available_citations:
        return RAGAnswer(
            query=query.strip(),
            answer=INSUFFICIENT_EVIDENCE_REPLY,
            abstained=True,
            citations=(),
            unknown_citations=(),
            retrieved=tuple(results),
            model=llm_client.model,
            retrieval_ms=retrieval_ms,
            generation_ms=0.0,
        )

    messages = build_messages(query, context)
    response = llm_client.chat(
        messages, temperature=temperature, num_predict=num_predict
    )
    used_citations, unknown_citations = extract_citations(
        response.text, available_citations
    )
    abstained = is_abstention(response.text)

    # Clear citations if the model explicitly abstained to avoid citing unrelated pages.
    final_citations = () if abstained else tuple(used_citations)
    return RAGAnswer(
        query=query.strip(),
        answer=response.text,
        abstained=abstained,
        citations=final_citations,
        unknown_citations=tuple(unknown_citations),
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
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Retrieve tenant-scoped chunks from pgvector and generate a grounded answer."""
    tenant = require_tenant_id(tenant_id)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    t0 = time.perf_counter()
    query_vector = embedder.embed_query(query)
    results = store.search_similar(
        query_vector,
        tenant_id=tenant,
        model_name=embedder.model_name,
        model_revision=embedder.model_revision,
        top_k=top_k,
    )
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    return answer_from_results(
        query,
        results,
        llm_client,
        retrieval_ms=retrieval_ms,
        max_context_chars=max_context_chars,
        temperature=temperature,
        num_predict=num_predict,
    )


def format_rag_answer(result: RAGAnswer) -> str:
    """Format a RAG answer, citations, warnings, and timing for CLI output."""
    lines = [
        f"Query: {result.query}",
        f"Status: {'ABSTAINED (insufficient evidence)' if result.abstained else 'ANSWERED'}",
        f"Model: {result.model} | Retrieval: {result.retrieval_ms:.1f} ms | Generation: {result.generation_ms:.1f} ms",
        f"Answer:\n  {result.answer}",
    ]
    if result.citations:
        lines.append("Citations:")
        for c in result.citations:
            lines.append(
                f"  [{c.label}] {c.document_name} p{c.page_number} "
                f"(score={c.score:.4f}, chunk={c.chunk_id})"
            )
    if result.unknown_citations:
        lines.append(
            f"Warning: model referenced unknown citation tag(s): {', '.join(result.unknown_citations)}"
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
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_BASE_URL)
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

