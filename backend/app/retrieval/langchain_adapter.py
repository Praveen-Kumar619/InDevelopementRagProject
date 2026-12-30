"""Genuine LangChain Document & BaseRetriever integration backed by HybridRetriever."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field

from app.retrieval.hybrid_retriever import HybridRetrievalConfig, HybridRetriever
from app.retrieval.scope import validate_candidate_scope
from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import require_tenant_id


def search_result_to_document(result: SearchResult) -> Document:
    """Losslessly convert a `SearchResult` into a LangChain `Document`."""
    return Document(
        page_content=result.text,
        metadata={
            "chunk_id": result.chunk_id,
            "document_id": result.document_id,
            "document_name": result.document_name,
            "document_version": result.document_version,
            "tenant_id": result.tenant_id,
            "page_number": result.page_number,
            "physical_page_number": result.physical_page_number,
            "file_format": result.file_format,
            "source_unit_type": result.source_unit_type,
            "source_location": result.source_location,
            "section_title": result.section_title,
            "retrieval_method": result.retrieval_method,
            "retrieval_profile": result.retrieval_profile,
            "rank": result.rank,
            "score": result.score,
            "dense_score": result.dense_score,
            "dense_rank": result.dense_rank,
            "bm25_score": result.bm25_score,
            "bm25_rank": result.bm25_rank,
            "rrf_score": result.rrf_score,
            "rerank_score": result.rerank_score,
        },
    )


def document_to_search_result(doc: Document) -> SearchResult:
    """Convert a LangChain `Document` produced by this adapter back to `SearchResult`."""
    m = doc.metadata or {}
    return SearchResult(
        rank=int(m.get("rank", 1)),
        score=float(m.get("score", 0.0)),
        chunk_id=str(m["chunk_id"]),
        document_id=str(m["document_id"]),
        document_name=str(m["document_name"]),
        document_version=int(m.get("document_version", 1)),
        tenant_id=str(m["tenant_id"]),
        page_number=int(m.get("page_number", 1)),
        text=doc.page_content,
        file_format=str(m.get("file_format", "pdf")),
        source_unit_type=str(m.get("source_unit_type", "page")),
        source_location=m.get("source_location"),
        section_title=m.get("section_title"),
        physical_page_number=m.get("physical_page_number"),
        retrieval_method=str(m.get("retrieval_method", "dense")),
        retrieval_profile=str(m.get("retrieval_profile", "default")),
        dense_score=m.get("dense_score"),
        dense_rank=m.get("dense_rank"),
        bm25_score=m.get("bm25_score"),
        bm25_rank=m.get("bm25_rank"),
        rrf_score=m.get("rrf_score"),
        rerank_score=m.get("rerank_score"),
    )


def documents_to_search_results(
    docs: Sequence[Document],
    *,
    tenant_id: str,
    retrieval_profile: str | None = None,
) -> list[SearchResult]:
    """Convert and scope-validate a sequence of LangChain Documents back to SearchResults."""
    converted = [document_to_search_result(d) for d in docs]
    return validate_candidate_scope(
        converted,
        tenant_id=tenant_id,
        retrieval_profile=retrieval_profile,
        stage="langchain_document_conversion",
    )


class EnterpriseLangChainRetriever(BaseRetriever):
    """Genuine LangChain `BaseRetriever` wrapping our authoritative `HybridRetriever`.

    Scope (`tenant_id` and `retrieval_profile`) is bound from trusted construction
    parameters and cannot be overridden via per-query text or metadata.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    retriever: HybridRetriever
    tenant_id: str
    config: HybridRetrievalConfig = Field(default_factory=HybridRetrievalConfig)

    def model_post_init(self, __context: Any) -> None:
        object.__setattr__(self, "tenant_id", require_tenant_id(self.tenant_id))

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        out = self.retriever.retrieve(
            query,
            tenant_id=self.tenant_id,
            config=self.config,
        )
        validated = validate_candidate_scope(
            out.results,
            tenant_id=self.tenant_id,
            retrieval_profile=self.config.retrieval_profile,
            stage="langchain_retriever",
        )
        return [search_result_to_document(r) for r in validated]

