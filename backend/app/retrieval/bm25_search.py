"""Tenant- and profile-scoped BM25 sparse retrieval with revision-validated caching."""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rank_bm25 import BM25Okapi

from app.retrieval.vector_search import SearchResult
from app.storage.pgvector_store import TenantIsolationError, require_tenant_id

# Unicode-aware token pattern preserving compound technical identifiers
# (e.g. 'sev-1', 'err-pgv-409', 'fido2', 'tls-1.3-strict', accented letters).
_TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*", re.UNICODE)

BM25CacheKey = tuple[str, str, str, bool, str, str, bool]


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying.

    Supports Unicode letters and digits while preserving compound technical
    identifiers (e.g. 'sev-1', 'fido2', 'soc2', 'err-pgv-409') and emitting
    sub-tokens split on '-'/'_' so both exact and component matches work.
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
    """In-memory Okapi BM25 index strictly scoped to one corpus eligibility configuration.

    Duplicate chunk_ids are explicitly rejected at construction time.
    Tokenless corpora (empty or punctuation-only) construct safely without crashing.
    """

    def __init__(
        self,
        chunks: Sequence[BM25ChunkRecord],
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
        corpus_revision: int | None = None,
        corpus_namespace: str = "",
    ) -> None:
        self.tenant_id = require_tenant_id(tenant_id)
        self.retrieval_profile = retrieval_profile.strip() or "default"
        self.include_incomplete = bool(include_incomplete)
        self.model_name = model_name.strip() if model_name and model_name.strip() else None
        self.model_revision = (
            model_revision.strip() if model_revision and model_revision.strip() else None
        )
        self.strict_profile = bool(strict_profile)
        self.corpus_revision = corpus_revision
        self.corpus_namespace = corpus_namespace.strip() if isinstance(corpus_namespace, str) else ""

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
        has_any_tokens = any(tokenized)
        self._bm25: BM25Okapi | None = BM25Okapi(tokenized) if has_any_tokens else None

    @property
    def size(self) -> int:
        return len(self._chunks)

    @property
    def chunks(self) -> tuple[BM25ChunkRecord, ...]:
        return self._chunks

    @property
    def cache_key(self) -> BM25CacheKey:
        return make_bm25_cache_key(
            tenant_id=self.tenant_id,
            retrieval_profile=self.retrieval_profile,
            include_incomplete=self.include_incomplete,
            model_name=self.model_name,
            model_revision=self.model_revision,
            strict_profile=self.strict_profile,
            corpus_namespace=self.corpus_namespace,
        )

    def search(self, query: str, *, top_k: int = 20) -> list[SearchResult]:
        """Return top-k lexical matches with deterministic ordering."""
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


def make_bm25_cache_key(
    *,
    tenant_id: str,
    retrieval_profile: str = "default",
    include_incomplete: bool = False,
    model_name: str | None = None,
    model_revision: str | None = None,
    strict_profile: bool = True,
    corpus_namespace: str = "",
) -> BM25CacheKey:
    """Build a canonical cache key covering DB/schema namespace and corpus eligibility."""
    return (
        corpus_namespace.strip() if isinstance(corpus_namespace, str) else "",
        require_tenant_id(tenant_id),
        retrieval_profile.strip() or "default",
        bool(include_incomplete),
        model_name.strip() if model_name and model_name.strip() else "",
        model_revision.strip() if model_revision and model_revision.strip() else "",
        bool(strict_profile),
    )


class BM25IndexManager:
    """Thread-safe cache manager with database-backed corpus revision validation.

    Concurrency guarantees:
    - Each cached BM25Index is immutable; in-flight queries reading an already
      returned snapshot continue to see a consistent view without mutation.
    - When building from PostgreSQL via `load_bm25_snapshot()`, the revision and
      chunks are fetched from a single REPEATABLE READ snapshot outside the lock.
    - Publishing a freshly built index checks under `self._lock` that no strictly
      newer revision is already cached, preventing slow stale builds from
      overwriting newer snapshots.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._indexes: dict[BM25CacheKey, BM25Index] = {}
        self._build_counts: dict[BM25CacheKey, int] = {}

    def get(
        self,
        tenant_id: str,
        retrieval_profile: str = "default",
        *,
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
        corpus_namespace: str = "",
    ) -> BM25Index | None:
        key = make_bm25_cache_key(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
            corpus_namespace=corpus_namespace,
        )
        with self._lock:
            return self._indexes.get(key)

    def put(self, index: BM25Index) -> BM25Index:
        key = index.cache_key
        with self._lock:
            self._indexes[key] = index
        return index

    def build_count(
        self,
        tenant_id: str,
        retrieval_profile: str = "default",
        *,
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
        corpus_namespace: str = "",
    ) -> int:
        key = make_bm25_cache_key(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
            corpus_namespace=corpus_namespace,
        )
        with self._lock:
            return self._build_counts.get(key, 0)

    def invalidate(
        self,
        tenant_id: str,
        retrieval_profile: str | None = None,
        *,
        corpus_namespace: str | None = None,
    ) -> None:
        """Invalidate cached indexes for a tenant (and optionally profile/namespace)."""
        tenant = require_tenant_id(tenant_id)
        target_profile = (
            retrieval_profile.strip() or "default"
            if retrieval_profile is not None
            else None
        )
        with self._lock:
            keys = [
                k
                for k in self._indexes
                if k[1] == tenant
                and (target_profile is None or k[2] == target_profile)
                and (corpus_namespace is None or k[0] == corpus_namespace)
            ]
            for k in keys:
                del self._indexes[k]

    def upsert_chunks(
        self,
        new_chunks: Sequence[BM25ChunkRecord],
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> BM25Index:
        """Add or replace chunks by chunk_id and rebuild the scoped index."""
        key = make_bm25_cache_key(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
        )
        with self._lock:
            existing = self._indexes.get(key)
            by_id: dict[str, BM25ChunkRecord] = (
                {c.chunk_id: c for c in existing.chunks} if existing is not None else {}
            )
            for c in new_chunks:
                by_id[c.chunk_id] = c
            updated = BM25Index(
                list(by_id.values()),
                tenant_id=key[1],
                retrieval_profile=key[2],
                include_incomplete=key[3],
                model_name=key[4] or None,
                model_revision=key[5] or None,
                strict_profile=key[6],
                corpus_revision=existing.corpus_revision if existing is not None else None,
                corpus_namespace=key[0],
            )
            self._indexes[key] = updated
            return updated

    def remove_document(
        self,
        document_id: str,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        document_version: int | None = None,
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> BM25Index | None:
        """Remove all chunks belonging to a document (or specific version) from cache."""
        key = make_bm25_cache_key(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
        )
        with self._lock:
            existing = self._indexes.get(key)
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
            updated = BM25Index(
                remaining,
                tenant_id=key[1],
                retrieval_profile=key[2],
                include_incomplete=key[3],
                model_name=key[4] or None,
                model_revision=key[5] or None,
                strict_profile=key[6],
                corpus_revision=existing.corpus_revision,
                corpus_namespace=key[0],
            )
            self._indexes[key] = updated
            return updated

    def get_or_build_with_status(
        self,
        store: Any,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> tuple[BM25Index, bool]:
        """Return `(BM25Index, cache_hit)` synchronized with committed DB corpus revision."""
        namespace = ""
        if hasattr(store, "get_corpus_namespace"):
            raw_ns = store.get_corpus_namespace()
            if isinstance(raw_ns, str):
                namespace = raw_ns.strip()
        if not namespace:
            # Fail closed against cross-store cache aliasing for fakes without namespaces.
            namespace = f"obj:{id(store)}"

        key = make_bm25_cache_key(
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
            corpus_namespace=namespace,
        )
        ns, tenant, profile, inc_incomplete, m_name, m_rev, strict = key
        clean_model = m_name or None
        clean_rev = m_rev or None

        has_revisions = hasattr(store, "get_corpus_revision") and hasattr(
            store, "load_bm25_snapshot"
        )
        if has_revisions:
            current_rev = int(
                store.get_corpus_revision(
                    tenant_id=tenant, retrieval_profile=profile
                )
            )
            with self._lock:
                cached = self._indexes.get(key)
                if cached is not None and cached.corpus_revision == current_rev:
                    return cached, True

            snapshot_rev, records = store.load_bm25_snapshot(
                tenant_id=tenant,
                retrieval_profile=profile,
                include_incomplete=inc_incomplete,
                model_name=clean_model,
                model_revision=clean_rev,
                strict_profile=strict,
            )
            snapshot_rev = int(snapshot_rev)
            built = BM25Index(
                records,
                tenant_id=tenant,
                retrieval_profile=profile,
                include_incomplete=inc_incomplete,
                model_name=clean_model,
                model_revision=clean_rev,
                strict_profile=strict,
                corpus_revision=snapshot_rev,
                corpus_namespace=ns,
            )
            with self._lock:
                self._build_counts[key] = self._build_counts.get(key, 0) + 1
                existing = self._indexes.get(key)
                if existing is not None and existing.corpus_revision is not None:
                    if existing.corpus_revision > snapshot_rev:
                        return existing, False
                self._indexes[key] = built
                return built, False

        # Fallback for lightweight test fakes without corpus_revisions support.
        with self._lock:
            cached = self._indexes.get(key)
            if cached is not None:
                return cached, True
        records = store.load_bm25_chunks(
            tenant_id=tenant,
            retrieval_profile=profile,
            include_incomplete=inc_incomplete,
        )
        built = BM25Index(
            records,
            tenant_id=tenant,
            retrieval_profile=profile,
            include_incomplete=inc_incomplete,
            model_name=clean_model,
            model_revision=clean_rev,
            strict_profile=strict,
            corpus_revision=None,
            corpus_namespace=ns,
        )
        with self._lock:
            self._build_counts[key] = self._build_counts.get(key, 0) + 1
            self._indexes[key] = built
        return built, False

    def get_or_build(
        self,
        store: Any,
        *,
        tenant_id: str,
        retrieval_profile: str = "default",
        include_incomplete: bool = False,
        model_name: str | None = None,
        model_revision: str | None = None,
        strict_profile: bool = True,
    ) -> BM25Index:
        """Return cached BM25Index (if revision matches) or rebuild from `store`."""
        idx, _ = self.get_or_build_with_status(
            store,
            tenant_id=tenant_id,
            retrieval_profile=retrieval_profile,
            include_incomplete=include_incomplete,
            model_name=model_name,
            model_revision=model_revision,
            strict_profile=strict_profile,
        )
        return idx
