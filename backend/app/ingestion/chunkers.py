"""Token-aware, recursive structure-aware, and semantic chunking strategies."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.ingestion.chunker import DEFAULT_OVERLAP, DEFAULT_SIZE, Chunk, chunk_pages
from app.ingestion.pdf_loader import PageRecord

TokenCounter = Callable[[str], int | None]

VALID_STRATEGIES = ("fixed", "token", "recursive", "semantic")


class EmbedderLike(Protocol):
    """Minimal embedder interface required by token-aware and semantic chunkers."""

    model_name: str

    def count_tokens(self, text: str) -> int | None: ...

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class ChunkerConfig:
    """Unified configuration for all Phase 2 chunking strategies."""

    strategy: str = "fixed"
    chunk_size: int = DEFAULT_SIZE
    chunk_overlap: int = DEFAULT_OVERLAP
    max_tokens: int = 200
    token_overlap: int = 32
    min_chunk_tokens: int = 20
    semantic_similarity_threshold: float | None = None
    semantic_breakpoint_percentile: float = 25.0

    def __post_init__(self) -> None:
        if self.strategy not in VALID_STRATEGIES:
            raise ValueError(
                f"Unknown chunking strategy '{self.strategy}'. Choose from {VALID_STRATEGIES}."
            )
        if self.chunk_size < 1 or not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError("Need chunk_size >= 1 and 0 <= chunk_overlap < chunk_size.")
        if self.max_tokens < 8:
            raise ValueError("max_tokens must be >= 8.")
        if not (0 <= self.token_overlap < self.max_tokens):
            raise ValueError("Need 0 <= token_overlap < max_tokens.")
        if self.min_chunk_tokens < 1:
            raise ValueError("min_chunk_tokens must be >= 1.")
        if not (0.0 <= self.semantic_breakpoint_percentile <= 100.0):
            raise ValueError("semantic_breakpoint_percentile must be between 0 and 100.")

    def config_hash(self) -> str:
        """Return a deterministic short hash of meaningful chunking parameters."""
        payload = {
            "strategy": self.strategy,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "max_tokens": self.max_tokens,
            "token_overlap": self.token_overlap,
            "min_chunk_tokens": self.min_chunk_tokens,
            "semantic_similarity_threshold": self.semantic_similarity_threshold,
            "semantic_breakpoint_percentile": self.semantic_breakpoint_percentile,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:16]


def _default_token_counter(text: str) -> int:
    """Fallback whitespace+punctuation counter only used when no real tokenizer is passed."""
    return len(re.findall(r"\S+", text)) + 2


def _split_sentences(text: str) -> list[str]:
    """Split text into non-empty sentences while preserving abbreviations reasonably."""
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p and p.strip()]


def _bisect_to_token_limit(text: str, max_tokens: int, count_fn: TokenCounter) -> list[str]:
    """Split an oversized single segment (e.g. a huge unbroken word) to fit `max_tokens`."""
    if not text.strip():
        return []
    count = count_fn(text)
    if count is not None and count <= max_tokens:
        return [text]

    pieces: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        low = start + 1
        high = n
        best = start + 1
        while low <= high:
            mid = (low + high) // 2
            candidate = text[start:mid]
            c = count_fn(candidate)
            if c is None or c <= max_tokens:
                best = mid
                low = mid + 1
            else:
                high = mid - 1
        piece = text[start:best].strip()
        if piece:
            pieces.append(piece)
        start = best
        while start < n and text[start].isspace():
            start += 1
    return pieces


def split_text_by_tokens(
    text: str,
    *,
    max_tokens: int,
    token_overlap: int,
    count_fn: TokenCounter,
) -> list[tuple[str, int]]:
    """Split `text` into pieces each <= `max_tokens`, returning `(piece, token_count)`."""
    cleaned = text.strip()
    if not cleaned:
        return []

    total_tokens = count_fn(cleaned)
    if total_tokens is not None and total_tokens <= max_tokens:
        return [(cleaned, total_tokens)]

    # Build atomic units: sentences first, breaking oversized sentences into words,
    # and oversized words via binary search so no piece ever exceeds max_tokens.
    units: list[str] = []
    for sent in _split_sentences(cleaned):
        sent_tokens = count_fn(sent)
        if sent_tokens is not None and sent_tokens <= max_tokens:
            units.append(sent)
        else:
            for word in sent.split():
                w_tokens = count_fn(word)
                if w_tokens is not None and w_tokens <= max_tokens:
                    units.append(word)
                else:
                    units.extend(_bisect_to_token_limit(word, max_tokens, count_fn))

    if not units:
        return []

    chunks: list[tuple[str, int]] = []
    start_idx = 0
    while start_idx < len(units):
        end_idx = start_idx
        current_text = units[start_idx]
        current_tokens = count_fn(current_text) or 1

        while end_idx + 1 < len(units):
            candidate = current_text + " " + units[end_idx + 1]
            cand_tokens = count_fn(candidate)
            if cand_tokens is not None and cand_tokens <= max_tokens:
                end_idx += 1
                current_text = candidate
                current_tokens = cand_tokens
            else:
                break

        chunks.append((current_text, current_tokens))
        if end_idx >= len(units) - 1:
            break

        # Step backward from end_idx to achieve ~token_overlap without stalling.
        if token_overlap == 0:
            start_idx = end_idx + 1
        else:
            back_idx = end_idx
            overlap_buf = units[back_idx]
            while back_idx > start_idx:
                prev_cand = units[back_idx - 1] + " " + overlap_buf
                prev_tokens = count_fn(prev_cand) or 0
                if prev_tokens <= token_overlap:
                    back_idx -= 1
                    overlap_buf = prev_cand
                else:
                    break
            next_start = back_idx if back_idx > start_idx else end_idx + 1
            if next_start <= start_idx:
                next_start = end_idx + 1
            start_idx = next_start

    return chunks


def _recursive_split_segments(
    text: str,
    *,
    max_tokens: int,
    count_fn: TokenCounter,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", " "),
) -> list[str]:
    """Recursively split text using hierarchical structure boundaries."""
    stripped = text.strip()
    if not stripped:
        return []
    tok = count_fn(stripped)
    if tok is not None and tok <= max_tokens:
        return [stripped]

    if not separators:
        return [piece for piece, _ in split_text_by_tokens(
            stripped, max_tokens=max_tokens, token_overlap=0, count_fn=count_fn
        )]

    sep = separators[0]
    parts = [p.strip() for p in stripped.split(sep) if p and p.strip()]
    if len(parts) <= 1:
        return _recursive_split_segments(
            stripped, max_tokens=max_tokens, count_fn=count_fn, separators=separators[1:]
        )

    segments: list[str] = []
    buffer = ""
    for part in parts:
        part_tokens = count_fn(part)
        if part_tokens is not None and part_tokens > max_tokens:
            if buffer:
                segments.append(buffer)
                buffer = ""
            segments.extend(
                _recursive_split_segments(
                    part, max_tokens=max_tokens, count_fn=count_fn, separators=separators[1:]
                )
            )
            continue

        candidate = f"{buffer}{sep}{part}" if buffer else part
        cand_tokens = count_fn(candidate)
        if cand_tokens is not None and cand_tokens <= max_tokens:
            buffer = candidate
        else:
            if buffer:
                segments.append(buffer)
            buffer = part

    if buffer:
        segments.append(buffer)
    return segments


def _semantic_split_text(
    text: str,
    *,
    embedder: EmbedderLike,
    config: ChunkerConfig,
    count_fn: TokenCounter,
) -> list[tuple[str, int]]:
    """Split text at semantic topic boundaries using batched sentence embeddings."""
    sentences = _split_sentences(text)
    if not sentences:
        return []
    if len(sentences) == 1:
        return split_text_by_tokens(
            sentences[0],
            max_tokens=config.max_tokens,
            token_overlap=0,
            count_fn=count_fn,
        )

    # Ensure every sentence fits the embedder's token limit before batch embedding.
    safe_sentences: list[str] = []
    for sent in sentences:
        c = count_fn(sent)
        if c is not None and c > config.max_tokens:
            safe_sentences.extend(
                piece
                for piece, _ in split_text_by_tokens(
                    sent, max_tokens=config.max_tokens, token_overlap=0, count_fn=count_fn
                )
            )
        else:
            safe_sentences.append(sent)

    if len(safe_sentences) <= 1:
        return split_text_by_tokens(
            " ".join(safe_sentences),
            max_tokens=config.max_tokens,
            token_overlap=0,
            count_fn=count_fn,
        )

    # Batch-embed all sentences once (no repeated redundant embedding).
    matrix = embedder.embed_batch(safe_sentences)
    sims = [float(np.dot(matrix[i], matrix[i + 1])) for i in range(len(safe_sentences) - 1)]

    threshold = (
        config.semantic_similarity_threshold
        if config.semantic_similarity_threshold is not None
        else float(np.percentile(sims, config.semantic_breakpoint_percentile))
    )

    groups: list[list[str]] = [[safe_sentences[0]]]
    for idx, sim in enumerate(sims):
        if sim < threshold:
            groups.append([safe_sentences[idx + 1]])
        else:
            groups[-1].append(safe_sentences[idx + 1])

    # Merge tiny groups below min_chunk_tokens, then enforce max_tokens strictly.
    merged_texts: list[str] = []
    for group in groups:
        candidate_text = " ".join(group)
        if (
            merged_texts
            and (count_fn(merged_texts[-1]) or 0) < config.min_chunk_tokens
        ):
            combined = merged_texts[-1] + " " + candidate_text
            if (count_fn(combined) or 0) <= config.max_tokens:
                merged_texts[-1] = combined
                continue
        merged_texts.append(candidate_text)

    final_chunks: list[tuple[str, int]] = []
    for group_text in merged_texts:
        final_chunks.extend(
            split_text_by_tokens(
                group_text,
                max_tokens=config.max_tokens,
                token_overlap=0,
                count_fn=count_fn,
            )
        )
    return final_chunks


def chunk_pages_with_strategy(
    pages: list[PageRecord],
    config: ChunkerConfig | None = None,
    *,
    embedder: EmbedderLike | None = None,
    token_counter: TokenCounter | None = None,
) -> list[Chunk]:
    """Chunk PageRecords using 'fixed', 'token', 'recursive', or 'semantic' strategy."""
    cfg = config or ChunkerConfig()
    if cfg.strategy == "fixed":
        return chunk_pages(pages, size=cfg.chunk_size, overlap=cfg.chunk_overlap)

    count_fn: TokenCounter = (
        token_counter
        if token_counter is not None
        else (embedder.count_tokens if embedder is not None else _default_token_counter)
    )

    if cfg.strategy == "semantic" and embedder is None:
        raise ValueError("Semantic chunking requires an `embedder` instance.")

    if cfg.strategy in ("token", "recursive", "semantic") and embedder is not None:
        model_limit = getattr(embedder, "max_seq_length", None)
        if isinstance(model_limit, int) and model_limit > 0 and cfg.max_tokens > model_limit:
            raise ValueError(
                f"ChunkerConfig.max_tokens ({cfg.max_tokens}) exceeds embedder "
                f"max_seq_length ({model_limit}) for '{embedder.model_name}'."
            )

    chunks: list[Chunk] = []
    for page in pages:
        if not page.document_id or not page.document_id.strip():
            raise ValueError(
                "PageRecord must have a non-empty document_id to prevent chunk ID collisions"
            )
        if not page.text or not page.text.strip():
            continue

        if cfg.strategy == "token":
            pieces = split_text_by_tokens(
                page.text,
                max_tokens=cfg.max_tokens,
                token_overlap=cfg.token_overlap,
                count_fn=count_fn,
            )
        elif cfg.strategy == "recursive":
            segments = _recursive_split_segments(
                page.text,
                max_tokens=cfg.max_tokens,
                count_fn=count_fn,
            )
            pieces = [(seg, count_fn(seg) or 1) for seg in segments]
        else:  # semantic
            assert embedder is not None
            pieces = _semantic_split_text(
                page.text,
                embedder=embedder,
                config=cfg,
                count_fn=count_fn,
            )

        for index, (piece_text, tok_count) in enumerate(pieces, start=1):
            chunks.append(
                Chunk(
                    chunk_id=f"{page.document_id}:v{page.document_version}:p{page.page_number}:c{index}",
                    document_id=page.document_id,
                    document_name=page.document_name,
                    document_version=page.document_version,
                    tenant_id=page.tenant_id,
                    page_number=page.page_number,
                    text=piece_text,
                    file_format=page.file_format,
                    source_unit_type=page.source_unit_type,
                    source_location=page.source_location or f"page {page.page_number}",
                    section_title=page.section_title,
                    chunking_strategy=cfg.strategy,
                    token_count=tok_count,
                    physical_page_number=page.physical_page_number,
                )
            )
    return chunks
