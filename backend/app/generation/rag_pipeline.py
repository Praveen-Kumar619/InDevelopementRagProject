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
    retrieval_diagnostics: object | None = None
    # `None` means legacy caller did not supply context metadata; `()` means explicitly empty.
    generation_context: tuple[SearchResult, ...] | None = None


def _validate_retrieved_tenants(
    results: Sequence[SearchResult],
    tenant_id: str,
    *,
    retrieval_profile: str | None = None,
) -> str:
    """Defense-in-depth check ensuring every retrieved chunk matches tenant (and optional profile)."""
    expected = require_tenant_id(tenant_id)
    expected_profile = (
        retrieval_profile.strip()
        if isinstance(retrieval_profile, str) and retrieval_profile.strip()
        else None
    )
    for res in results:
        actual = res.tenant_id.strip() if isinstance(res.tenant_id, str) else ""
        if not actual or actual != expected:
            raise TenantIsolationError(
                "Generation boundary blocked unauthorized or mismatched tenant data."
            )
        if expected_profile is not None:
            actual_profile = (
                res.retrieval_profile.strip()
                if isinstance(res.retrieval_profile, str)
                else ""
            )
            if actual_profile != expected_profile:
                raise TenantIsolationError(
                    "Generation boundary blocked mismatched retrieval_profile data."
                )
    return expected


def answer_from_results(
    query: str,
    results: Sequence[SearchResult],
    llm_client: ChatModel,
    *,
    tenant_id: str,
    retrieval_profile: str | None = None,
    retrieval_ms: float = 0.0,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Validate tenant/profile scope, construct bounded context, generate, and validate citations.

    Validation rules:
    - Any chunk missing `tenant_id` or belonging to another tenant (or mismatched
      `retrieval_profile` when specified) raises `TenantIsolationError` before
      context construction or LLM invocation.
    - Empty context abstains immediately (`INSUFFICIENT_EVIDENCE`) without calling the LLM.
    - Empty/whitespace responses, truncated responses (`done_reason == "length"` or `done=False`),
      mixed abstentions, unknown citation tags, and uncited substantive answers are rejected
      as `INVALID_OUTPUT`.
    - `OllamaError` is caught and returned as `LLM_ERROR` (never masked as abstention).
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")
    _validate_retrieved_tenants(
        results, tenant_id, retrieval_profile=retrieval_profile
    )

    clean_query = query.strip()
    context, available_citations = build_context_and_citations(
        results, max_context_chars=max_context_chars
    )
    included_ids = {c.chunk_id for c in available_citations}
    gen_ctx = tuple(r for r in results if r.chunk_id in included_ids)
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
            generation_context=(),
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
        generation_context=gen_ctx,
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
    retrieval_mode: str = "dense",
    hybrid_retriever: object | None = None,
    bm25_k: int = 20,
    dense_k: int = 20,
    fused_k: int = 20,
    rrf_k: int = 60,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
    temperature: float = 0.0,
    num_predict: int = 512,
) -> RAGAnswer:
    """Retrieve tenant-scoped chunks (dense, BM25, hybrid, or hybrid_rerank) and generate."""
    tenant = require_tenant_id(tenant_id)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    diagnostics = None
    t0 = time.perf_counter()
    if retrieval_mode == "dense" and hybrid_retriever is None:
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
    else:
        from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever

        active_retriever = (
            hybrid_retriever
            if hybrid_retriever is not None
            else HybridRetriever(store, embedder)
        )
        cfg = HybridRetrievalConfig(
            mode=retrieval_mode,  # type: ignore[arg-type]
            top_k=top_k,
            bm25_k=bm25_k,
            dense_k=dense_k,
            fused_k=fused_k,
            rrf_k=rrf_k,
            retrieval_profile=retrieval_profile or "default",
        )
        out = active_retriever.retrieve(query, tenant_id=tenant, config=cfg)
        results = list(out.results)
        diagnostics = out.diagnostics
    retrieval_ms = (time.perf_counter() - t0) * 1000.0

    # Independent generation-boundary tenant + profile check inside answer_from_results.
    ans = answer_from_results(
        query,
        results,
        llm_client,
        tenant_id=tenant,
        retrieval_profile=retrieval_profile,
        retrieval_ms=retrieval_ms,
        max_context_chars=max_context_chars,
        temperature=temperature,
        num_predict=num_predict,
    )
    if diagnostics is not None:
        from dataclasses import replace

        return replace(ans, retrieval_diagnostics=diagnostics)
    return ans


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
    parser.add_argument("--ingest", type=Path, help="Optional file or folder to ingest idempotently first.")
    parser.add_argument("--query", help="Single user question to answer.")
    parser.add_argument("--demo", action="store_true", help="Run the 7 standard demo questions.")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--retrieval-profile",
        "--profile",
        dest="retrieval_profile",
        default="default",
        help="Retrieval profile identifier (default: 'default').",
    )
    parser.add_argument(
        "--chunking-strategy",
        default="token",
        choices=["fixed", "token", "recursive", "semantic"],
        help="Chunking strategy for --ingest (default: 'token').",
    )
    parser.add_argument("--max-tokens", type=int, default=180)
    parser.add_argument("--token-overlap", type=int, default=24)
    parser.add_argument("--recursive", action="store_true", help="Traverse subdirectories during --ingest.")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR fallback during --ingest.")
    parser.add_argument("--no-tables", action="store_true", help="Disable structured PDF table extraction.")
    parser.add_argument("--ocr-lang", default="eng", help="Tesseract OCR language code.")
    parser.add_argument(
        "--retrieval-mode",
        default="dense",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
        help="Retrieval mode (default: 'dense').",
    )
    parser.add_argument("--rrf-k", type=int, default=60)
    parser.add_argument("--bm25-k", type=int, default=20)
    parser.add_argument("--dense-k", type=int, default=20)
    parser.add_argument("--fused-k", type=int, default=20)
    parser.add_argument("--diagnostics", action="store_true", help="Print retrieval stage diagnostics.")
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
            from app.ingestion.batch_service import ingest_directory
            from app.ingestion.chunkers import ChunkerConfig
            from app.ingestion.document_loader import default_registry
            from app.ingestion.ocr import OCRConfig

            ocr_cfg = OCRConfig(enabled=not args.no_ocr, language=args.ocr_lang)
            registry = default_registry(ocr_config=ocr_cfg, extract_tables=not args.no_tables)
            chunk_cfg = ChunkerConfig(
                strategy=args.chunking_strategy,
                max_tokens=args.max_tokens,
                token_overlap=args.token_overlap,
            )
            if args.ingest.is_file():
                res = store.ingest_file(
                    args.ingest,
                    embedder,
                    tenant_id=tenant,
                    registry=registry,
                    chunker_config=chunk_cfg,
                    retrieval_profile=args.retrieval_profile,
                )
                print(
                    f"  [{res.status.upper()}] {res.document_name} "
                    f"| chunks={res.chunk_count} {f'({res.reason})' if res.reason else ''}"
                )
            elif args.ingest.is_dir():
                summary = ingest_directory(
                    args.ingest,
                    store,
                    embedder,
                    tenant_id=tenant,
                    recursive=args.recursive,
                    registry=registry,
                    chunker_config=chunk_cfg,
                    retrieval_profile=args.retrieval_profile,
                )
                for item in summary.files:
                    print(
                        f"  [{item.status.upper()}] {item.file_name} | units={item.source_units} "
                        f"| chunks={item.chunks} {f'({item.reason})' if item.reason else ''}"
                    )
            else:
                raise SystemExit(f"Path not found: {args.ingest}")

        from app.retrieval.hybrid_retriever import HybridRetriever

        shared_retriever = HybridRetriever(store, embedder)
        queries = [args.query] if args.query else list(DEMO_QUERIES)
        for query in queries:
            rag_answer = run_pgvector_rag(
                query,
                tenant_id=tenant,
                embedder=embedder,
                store=store,
                llm_client=llm_client,
                top_k=args.top_k,
                retrieval_profile=args.retrieval_profile,
                retrieval_mode=args.retrieval_mode,
                hybrid_retriever=shared_retriever,
                bm25_k=args.bm25_k,
                dense_k=args.dense_k,
                fused_k=args.fused_k,
                rrf_k=args.rrf_k,
                temperature=args.temperature,
            )
            print("=" * 72)
            print(format_rag_answer(rag_answer))
            if args.diagnostics and rag_answer.retrieval_diagnostics is not None:
                d = rag_answer.retrieval_diagnostics
                print(
                    f"Diagnostics: mode={d.mode} profile={d.retrieval_profile} "
                    f"rev={d.corpus_revision} cache_hit={d.cache_hit} "
                    f"bm25={d.bm25_count} ({d.bm25_ms:.1f}ms) "
                    f"dense={d.dense_count} ({d.dense_ms:.1f}ms) "
                    f"fused={d.fused_count} ({d.fusion_ms:.1f}ms) "
                    f"rerank_ms={d.rerank_ms:.1f}ms init_ms={d.reranker_init_ms:.1f}ms "
                    f"truncated={d.reranker_truncated_pairs} fallback={d.fallback_used}"
                )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
