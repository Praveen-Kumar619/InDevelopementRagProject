"""Tenant- and profile-scoped BM25 sparse retrieval with cached index lifecycle."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import TenantIsolationError, require_tenant_id

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*")


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying.

    Preserves compound technical identifiers (e.g. 'sev-1', 'fido2', 'soc2')
    and also emits sub-tokens on '-'/'_' so both exact and component matches work.
    """
    if not isinstance(text, str) or not text.strip():
        return []
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            for part in re.split(r"[-_]", tok):
                if part and part != tok:
                    tokens.append(part)
    return tokens


@dataclass(frozen=True)
class BM25ChunkRecord:
    """Metadata + text for a single chunk stored in a scoped BM25 index."""

    chunk_id: str
    document_id: str
    document_name: str
    document_version: int
    tenant_id: str
    page_number: int
    text: str
    file_format: str = "pdf"
    source_unit_type: str = "page"
    source_location: str | None = None
    section_title: str | None = None
    physical_page_number: int | None = None
    retrieval_profile: str = "default"


class BM25Index:
    """In-memory Okapi BM25 index strictly scoped to one (tenant_id, retrieval_profile).

    Note on scalability: `BM25Okapi` keeps tokenized corpus term-frequencies in RAM per
    process. Suitable for thousands of chunks on a single node; for >50k documents or
    multi-worker deployments, Phase 8+ can swap in a shared inverted index / Tantivy.
    """

    def __init__(
        self,
        chunks: Sequence[BM25ChunkRecord],
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
    ) -> None:
        self.tenant_id = require_tenant_id(tenant_id)
        self.retrieval_profile = retrieval_profile.strip() or "default"

        seen_ids: set[str] = set()
        validated: list[BM25ChunkRecord] = []
        tokenized: list[list[str]] = []

        for chunk in chunks:
            if chunk.tenant_id != self.tenant_id:
                raise TenantIsolationError(
                    f"Cross-tenant chunk '{chunk.chunk_id}' blocked from BM25Index '{self.tenant_id}'."
                )
            if chunk.retrieval_profile != self.retrieval_profile:
                raise ValueError(
                    f"Cross-profile chunk '{chunk.chunk_id}' ({chunk.retrieval_profile}) "
                    f"blocked from BM25Index '{self.retrieval_profile}'."
                )
            if chunk.chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id '{chunk.chunk_id}' in BM25Index.")
            seen_ids.add(chunk.chunk_id)
            validated.append(chunk)
            tokenized.append(tokenize_bm25(chunk.text))

        self._chunks: tuple[BM25ChunkRecord, ...] = tuple(validated)
        self._tokenized: list[list[str]] = tokenized
        self._token_sets: tuple[frozenset[str], ...] = tuple(frozenset(t) for t in tokenized)
        self._bm25: BM25Okapi | None = BM25Okapi(tokenized) if validated else None

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> tuple[BM25ChunkRecord, ...]:
        return self._chunks

    def search(self, query: str, *, top_k: int = 20) -> list[SearchResult]:
        """Return top-k lexical matches with positive BM25 scores."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if self._bm25 is None or not self._chunks:
            return []
        query_tokens = tokenize_bm25(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        query_set = frozenset(query_tokens)
        matched: list[tuple[int, float]] = []
        for idx in range(len(self._chunks)):
            overlap = len(self._token_sets[idx] & query_set)
            if overlap == 0:
                continue
            raw_score = float(scores[idx])
            # On tiny 1-2 doc corpora, BM25Okapi IDF can be <= 0 for terms in >50% of docs;
            # preserve genuine lexical matches with a small positive tie-break score.
            effective_score = raw_score if raw_score > 0.0 else (1e-6 * overlap)
            matched.append((idx, effective_score))
        if not matched:
            return []

        matched.sort(key=lambda item: (-item[1], self._chunks[item[0]].chunk_id))
        results: list[SearchResult] = []
        for rank, (idx, score) in enumerate(matched[:top_k], start=1):
            c = self._chunks[idx]
            results.append(
                SearchResult(
                    rank=rank,
                    score=score,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_name=c.document_name,
                    document_version=c.document_version,
                    tenant_id=c.tenant_id,
                    page_number=c.page_number,
                    text=c.text,
                    file_format=c.file_format,
                    source_unit_type=c.source_unit_type,
                    source_location=c.source_location,
                    section_title=c.section_title,
                    physical_page_number=c.physical_page_number,
                    retrieval_method="bm25",
                    retrieval_profile=self.retrieval_profile,
                    bm25_score=score,
                    bm25_rank=rank,
                )
            )
        return results


class BM25IndexManager:
    """Process-local cache & lifecycle manager for tenant/profile-scoped BM25 indexes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._indexes: dict[tuple[str, str], BM25Index] = {}

    def get(self, tenant_id: str, retrieval_profile: str = "default") -> BM25Index | None:
        key = (require_tenant_id(tenant_id), retrieval_profile.strip() or "default")
        with self._lock:
            return self._indexes.get(key)

    def put(self, index: BM25Index) -> BM25Index:
        key = (index.tenant_id, index.retrieval_profile)
        with self._lock:
            self._indexes[key] = index
        return index

    def invalidate(self, tenant_id: str, retrieval_profile: str | None = None) -> None:
        """Invalidate cached index for a tenant (and optionally a specific profile)."""
        tenant = require_tenant_id(tenant_id)
        with self._lock:
            if retrieval_profile is None:
                keys = [k for k in self._indexes if k[0] == tenant]
                for k in keys:
                    del self._indexes[k]
            else:
                self._indexes.pop((tenant, retrieval_profile.strip() or "default"), None)

    def upsert_chunks(
        self,
        new_chunks: Sequence[BM25ChunkRecord],
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
    ) -> BM25Index:
        """Add or replace chunks by chunk_id and rebuild the scoped index."""
        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() or "default"
        with self._lock:
            existing = self._indexes.get((tenant, profile))
            by_id: dict[str, BM25ChunkRecord] = (
                {c.chunk_id: c for c in existing.chunks} if existing is not None else {}
            )
            for c in new_chunks:
                by_id[c.chunk_id] = c
            updated = BM25Index(
                list(by_id.values()), tenant_id=tenant, retrieval_profile=profile
            )
            self._indexes[(tenant, profile)] = updated
            return updated

    def remove_document(
        self,
        document_id: str,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        document_version: int | None = None,
    ) -> BM25Index | None:
        """Remove all chunks belonging to a document (or specific version) from cache."""
        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() or "default"
        with self._lock:
            existing = self._indexes.get((tenant, profile))
            if existing is None:
                return None
            remaining = [
                c
                for c in existing.chunks
                if not (
                    c.document_id == document_id
                    and (document_version is None or c.document_version == document_version)
                )
            ]
            updated = BM25Index(remaining, tenant_id=tenant, retrieval_profile=profile)
            self._indexes[(tenant, profile)] = updated
            return updated

    def get_or_build(
        self,
        store: Any,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
    ) -> BM25Index:
        """Return cached BM25Index or build it once from `store.load_bm25_chunks()`."""
        tenant = require_tenant_id(tenant_id)
        profile = retrieval_profile.strip() or "default"
        cached = self.get(tenant, profile)
        if cached is not None:
            return cached
        records = store.load_bm25_chunks(
            tenant_id=tenant,
            retrieval_profile=profile,
            include_incomplete=include_incomplete,
        )
        return self.put(
            BM25Index(records, tenant_id=tenant, retrieval_profile=profile)
        )
