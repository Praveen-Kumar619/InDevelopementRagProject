"""One-time Hugging Face model cache initializer (embedding + cross-encoder reranker).

Run inside the backend container (or locally) to populate the persistent cache volume
and verify real offline inference before setting `RAG_OFFLINE_MODELS=1`.
"""

from __future__ import annotations

from app.embeddings.embedder import DEFAULT_MODEL_NAME, LocalEmbedder
from app.retrieval.reranker import DEFAULT_RERANKER_MODEL, CrossEncoderReranker
from app.retrieval.vector_search import SearchResult


def main() -> None:
    print(f"Preparing embedding model: {DEFAULT_MODEL_NAME}")
    embedder = LocalEmbedder(model_name=DEFAULT_MODEL_NAME, offline_mode=False)
    vec = embedder.embed_query("model cache smoke check")
    print(f"  Embedding OK (dim={len(vec)}, rev={embedder.model_revision})")

    print(f"Preparing cross-encoder reranker: {DEFAULT_RERANKER_MODEL}")
    reranker = CrossEncoderReranker(model_name=DEFAULT_RERANKER_MODEL, offline_mode=False)
    dummy = SearchResult(
        rank=1,
        score=0.5,
        chunk_id="smoke-1",
        document_id="smoke-doc",
        document_name="smoke.txt",
        document_version=1,
        tenant_id="smoke",
        page_number=1,
        text="Enterprise annual leave policy specifies 20 days.",
    )
    out = reranker.rerank("annual leave days", [dummy], top_k=1)
    print(f"  Reranker OK (fallback_used={out.fallback_used}, rev={reranker.model_revision})")


if __name__ == "__main__":
    main()

