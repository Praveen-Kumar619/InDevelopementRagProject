# Decisions

1. One record per page, so every later chunk can cite a real page.
2. Blank pages are kept, so missing text is visible and numbering is complete.
3. PyMuPDF, as requested. It is AGPL-3.0 or commercial: review before distributing
   the app or offering it as a service.
4. Only dependencies needed for completed milestones are listed in `backend/requirements.txt`.
5. Pinned `pymupdf==2.3`. Version 2 bundles layout analysis and extra dependencies
   (including `numpy` and `onnxruntime`). We currently use only plain text extraction (`get_text`).
6. Chunks never cross pages, so each has one page citation. Sizes are in characters
   (800, overlap 150) as a starting baseline, to be compared against token-aware chunking later.
7. **Collision-free document identity:** Each extracted file receives a single UUID4 `document_id`
   shared across all its pages (or a caller-supplied `document_id` for new versions of the same
   logical document), separate from its SHA-256 `content_hash` (for future deduplication) and
   `document_name` (for human-readable citations). `document_version` (default `1`) and `tenant_id`
   (default `"default"`) anticipate future versioning and multi-tenant isolation. Chunk IDs follow
   `{document_id}:v{document_version}:p{page_number}:c{index}`.
8. **Conservative hyphen-break cleaning & reversibility:** Keep `KEEP_HYPHEN_PREFIXES` small and
   conservative (18 prefixes; avoiding ambiguous prefixes like `re-`, `pre-`, `sub-`, `co-`), and
   also preserve hyphens after uppercase acronyms (`first.isupper() and len(first) >= 2`, e.g.,
   `HR-policy`). `clean_pages()` stores the uncleaned text in `PageRecord.raw_text` so cleaning is
   never irreversible.
9. **Python 3.13.5 & CPU-only ML stack:** Created an isolated project `.venv` on Python 3.13.5.
   Verified native wheels and compatibility for `numpy==2.5.5`, `torch==2.16.0+cpu`, and
   `sentence-transformers==6.3.0`. Chose CPU-only PyTorch to keep the environment lightweight and
   zero-cost without multi-GB CUDA downloads.
10. **Initial embedding model (`sentence-transformers/all-MiniLM-L6-v2`):** Chosen for fast CPU
    inference, 384-dimensional compact vectors, Apache-2.0 licence, and strong English semantic
    similarity baseline. It uses a 256-token max sequence length; `LocalEmbedder.embed_chunks()`
    counts tokens without truncation and warns/flags `truncated=True` if a chunk exceeds the limit.
11. **In-memory NumPy arrays & lazy cached loading:** `EmbeddedChunk.embedding` stores a 1D
    `float32` NumPy array (no list conversion during computation). `LocalEmbedder` loads the model
    once and caches it on the instance. Eager imports were kept out of `app/embeddings/__init__.py`
    to avoid `runpy` warnings when executing `python -m app.embeddings.embedder`.
12. **Prefer `get_embedding_dimension()`** (with fallback to `get_sentence_embedding_dimension()`)
    to align with `sentence-transformers==6.3.0` and avoid `FutureWarning`.
13. **Decoupled NumPy cosine similarity search:** Similarity math (`cosine_similarities`,
    `search_by_vector`) is kept separate from `LocalEmbedder`, so it works identically with future
    embedding models or database comparison benchmarks (pgvector vs. NumPy). Ties break
    deterministically by `(-score, chunk_id)`. Zero vectors return `0.0` instead of `NaN`.
14. **Offline cache mode (`HF_HUB_OFFLINE=1` / `--offline`):** Passes `local_files_only=True`
    to `SentenceTransformer` so cached local inference makes zero outbound HTTP requests and raises
    an actionable error if the model is missing locally.
15. **Immutable `VectorIndex` & model compatibility checks:** `build_vector_index()` constructs a
    read-only matrix (`matrix.flags.writeable = False`) tightly coupled to `chunks` and
    `chunk_ids`, preventing silent row/citation misalignment. `search_index()` enforces matching
    `model_name`, `model_revision` (when known on both sides), and `embedding_dimension` via
    `EmbeddingCompatibilityError`.
16. **Strict pre-encoding token limits & zero-vector rejection:** Both oversized chunks and
    oversized queries raise `TokenLimitExceededError` instead of silently truncating. Zero-norm
    document vectors are rejected at index time and zero-norm query vectors are rejected at search
    time, while `cosine_similarities()` remains mathematically well-defined (`0.0`).
17. **Explicit truncated `MRR@K` naming:** Because `evaluate_retrieval()` only inspects up to
    `max(ks)` results, the metric is reported as `MRR@{max_k}` (e.g., `MRR@3`), not unrestricted
    `MRR`. `Recall@K` assumes one relevant `(document_name, page_number)` per query.
18. **PostgreSQL + pgvector schema (`documents` + `chunks`):** Logical document versions are keyed
    by `(document_id, document_version)` separately from `content_hash` (indexed with `tenant_id`
    for future per-tenant deduplication). `chunks` enforces foreign-key integrity with
    `ON DELETE CASCADE`, stores `model_name`, `model_revision`, `embedding_dimension`, `normalized`,
    and `token_count`, and uses `vector(384)` matching `all-MiniLM-L6-v2`.
19. **Exact pgvector cosine search before ANN indexing:** `PgVectorStore.search_similar()` uses
    exact cosine distance (`1 - (embedding <=> query)`) filtered by `model_name` (and optional
    `tenant_id` / `model_revision`) with deterministic `chunk_id` tie-breaking. Approximate indexes
    (HNSW / IVFFlat) are deferred until Phase 8 recall-vs-latency benchmarking on larger corpora.
20. **Driver & adapter (`psycopg[binary]==3.3.11` + `pgvector==0.5.1`):** Chosen for native
    Python 3.13.5 wheels, parameterized queries, clean transaction handling, and zero-cost local
    deployment via `docker-compose.yml`.
21. **Localhost-only, digest-pinned container & required env vars (Milestone 6.1):**
    `docker-compose.yml` binds PostgreSQL strictly to `127.0.0.1`, pins the image by SHA-256
    digest (`sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061`), and uses
    `${VAR:?...}` so no insecure fallback passwords exist in source control.
22. **Atomic ingestion, plain chunk inserts & complete page sets (Milestone 6.1):**
    `ingest_document()` validates all pages (`1..total_pages`, blank pages allowed), chunks,
    and metadata consistency before opening a single `with conn.transaction():` block. Plain
    `INSERT INTO chunks` (no silent `ON CONFLICT DO UPDATE`) prevents same-tenant or cross-tenant
    `chunk_id` collisions from clobbering existing data (`ChunkConflictError`).
23. **Tenant-aware composite keys & idempotent deduplication (Milestone 6.1):**
    `documents` uses PK `(tenant_id, document_id, document_version)`; `document_pages` and
    `chunks` enforce composite tenant-aware foreign keys. `uq_documents_tenant_content_config`
    prevents duplicate indexing for the same tenant, content hash, model/revision, and chunking
    config while keeping cross-tenant identical files completely independent.
24. **Explicit page-text provenance (`text_source`) & versioned migrations (Milestone 6.1):**
    `document_pages.text_source` distinguishes `'extracted'` pages from
    `'reconstructed_legacy_chunks'` backfilled during legacy upgrades. `migrations.py` tracks
    versions in `schema_migrations`, runs transactionally, and refuses destructive cleanup when
    conflicts exist.
25. **Conservative verified model revision policy (Milestone 6.1):**
    `LocalEmbedder` passes `revision=` to `SentenceTransformer` and verifies the loaded snapshot
    hash. `assert_models_compatible()` and `PgVectorStore` reject unknown (`None`) or mismatched
    revisions so legacy or unverified embeddings are never silently mixed.
26. **Isolated temporary-schema DB testing (Milestone 6.1):**
    Each `@pytest.mark.postgres` test creates and drops its own `rag_test_<id>` schema inside
    `TEST_DATABASE_URL`, keeping development tables in `public` clean and tests repeatable.
27. **Zero-dependency Ollama HTTP client & optional CPU mode (Milestone 7):**
    `OllamaClient` calls local Ollama (`http://127.0.0.1:11434/api/chat`) using Python's stdlib
    `urllib.request` so no extra SDK dependency is needed and inference stays 100% local and ₹0.
    Supports optional `num_gpu=0` (`--cpu`) to avoid Windows CUDA shared-object failures.
28. **Strict prompt grounding, 1:1 citation mapping & abstention (Milestone 7):**
    `build_context_and_citations()` omits whole chunks rather than overflowing
    `max_context_chars`, guaranteeing every `[S#]` tag maps 1:1 to a verified `Citation`.
    `extract_citations()` surfaces any hallucinated tag (`unknown_citations`). When retrieval is
    empty, `answer_from_results()` abstains immediately without invoking the LLM; when the LLM
    abstains, returned citations are cleared so unrelated pages are never cited.
29. **Fail-closed `AnswerStatus` & deterministic abstention parsing (Milestone 7.1):**
    Distinguishes `ANSWERED`, `INSUFFICIENT_EVIDENCE`, `INVALID_OUTPUT`, and `LLM_ERROR`.
    Empty/whitespace, truncated (`done=False` / `done_reason="length"`), uncited, unknown-citation
    (even mixed with valid tags), and mixed-abstention outputs are rejected as `INVALID_OUTPUT`.
    Valid `[S#]` syntax is explicitly documented as reference integrity only—not semantic proof
    of factual faithfulness.
30. **Local-only Ollama privacy guards (Milestone 7.1):**
    `validate_ollama_base_url()` permits only loopback hosts (`127.0.0.1`, `localhost`, `::1`)
    by default, rejecting remote/deceptive/credentialed URLs. Requests disable HTTP redirects
    (`_NoRedirectHandler`) and bypass system proxies (`ProxyHandler({})`) in local-only mode so
    document excerpts cannot silently leave the host. Remote endpoints require explicit opt-in.
31. **Defense-in-depth tenant validation at generation boundary (Milestone 7.1):**
    `answer_from_results()` requires `tenant_id` and validates every retrieved `SearchResult`
    before constructing context or invoking the LLM, failing closed with `TenantIsolationError`.
    Complements storage-level scoping without claiming full auth/RBAC/RLS.
32. **Delimited `<source>` blocks & tag neutralization (Milestone 7.1):**
    Context chunks are wrapped in `<source id="S#" document="..." page="...">...</source>`,
    deduplicated by `chunk_id`, and sanitized against embedded `</source>` tags. This reduces
    accidental delimiter confusion but does not eliminate prompt injection.
33. **Unified `DocumentLoaderRegistry` & format-accurate `SourceLocation` (Milestone 8):**
    Instead of separate pipelines per file type, all loaders emit `LoadedDocument` -> `SourceUnit`
    with explicit `SourceLocation` (`page`, `paragraph`, `line_range`, `image`, `table`).
    `SourceUnit.to_page_record()` preserves backward compatibility with `PgVectorStore` and
    `migrations.py` (`004_milestone_8_unified_sources`) without inventing fake page numbers for
    DOCX or TXT files.
34. **Optional local Tesseract OCR & conservative PDF fallback (Milestone 10):**
    `PDFLoader` checks native character density first (`min_native_chars=25`) and only invokes
    Tesseract OCR when native text is absent/insufficient and the page is not visually blank.
    OCR remains optional (`OCRUnavailableError` if missing) so text-only environments still work.
35. **Bounding-box table deduplication & header-aware row serialization (Milestone 11):**
    PDF tables detected via PyMuPDF `find_tables()` have their bounding boxes excluded from
    `get_text("blocks")` so table cells are not indexed twice. Rows are serialized as
    `Row N: Header: Value; ...` and oversized tables split at row boundaries with repeated headers.
36. **Real-tokenizer chunking & config-aware deduplication (Milestones 12–13):**
    `ChunkerConfig` + `chunk_pages_with_strategy()` unify `fixed`, `token`, `recursive`, and
    `semantic` strategies. `documents` includes `chunking_strategy` and `chunking_config_hash`
    (`005_milestone_12_chunking_config`) so changing chunking settings re-indexes cleanly rather
    than colliding with or falsely skipping stale representations.
37. **Recommended default strategy based on measured data (Milestone 14):**
    `token` chunking (or `recursive` for long structured docs) is recommended over `semantic`
    because `semantic` produced lower Recall@3 (0.8947 vs 0.9474) and MRR@5 (0.9079 vs 0.9211)
    on our 20-doc corpus while taking 843.36 ms vs 7.55 ms for `token`.
38. **Physical page numbers vs. logical unit indices (Phase 2.1):**
    `document_pages.page_number` and `chunks.page_number` remain the 1-indexed logical unit
    order so composite PKs `(tenant_id, document_id, document_version, page_number)` never
    collide when one physical PDF page yields multiple units (e.g., narrative + table).
    `physical_page_number` is stored separately for PDFs and used in all `<source>` and CLI
    citations, while non-PDF formats keep `physical_page_number = NULL`.
39. **Extraction-aware dedup & retrieval profile isolation (Phase 2.1, migration `006`):**
    `documents` stores `extraction_config_hash` (canonical JSON hash of loader, OCR, table,
    and cleaner settings), `retrieval_profile`, and `extraction_status`. A partial unique index
    `WHERE extraction_status = 'complete'` ensures failed/partial extractions never block retries.
    `search_similar()` and `load_tenant_index()` filter by `retrieval_profile` in SQL before
    ranking so multiple chunking/extraction profiles never contaminate one another.
40. **Two-level benchmark evaluation (Phase 2.1):**
    Document-level Hit@K / MRR@K (deduplicated by `document_name`) is reported separately from
    Evidence-level Hit@K / MRR@K (requiring `expected_substring` and `expected_row_context` in
    the retrieved chunk). Ground-truth validation (`validate_eval_dataset()`) runs before scoring.
41. **Database-backed corpus revisions for BM25 cache invalidation (Phase 3.1, migration `007`):**
    Instead of TTL-based expiry (which can serve deleted documents) or fragile caller-side
    invalidation hooks, `corpus_revisions(tenant_id, retrieval_profile, revision)` is incremented
    transactionally by PostgreSQL triggers on `documents` and `chunks`. Rollbacks automatically
    revert revision bumps, duplicate skipped ingestions do not advance revisions, and separate
    DB connections stay coherent. `load_bm25_snapshot()` reads `(revision, chunks)` in one
    `REPEATABLE READ` snapshot and `BM25IndexManager` refuses to overwrite a strictly newer
    cached revision with a slow stale build.
42. **Lazy thread-safe reranker reuse & connection-decoupled services (Phase 3.1):**
    `HybridRetriever` owns a reusable `BM25IndexManager` and lazily constructs one
    `CrossEncoderReranker` (via `_reranker_lock`) only for `hybrid_rerank` with non-empty fused
    candidates. `CrossEncoderReranker.load()` is double-checked locked so concurrent first-use
    calls load the model once. Neither `BM25IndexManager` nor `CrossEncoderReranker` stores a
    DB connection; `HybridRetriever.with_store()` enables safe connection replacement.
43. **Aligned sparse/dense eligibility & expanded BM25 cache key (Phase 3.1):**
    BM25 loading runs `_assert_profile_consistent()` and (when model identity is supplied, as
    in `HybridRetriever`) filters by `model_name` and `model_revision` so sparse and dense
    retrieval share an equivalent eligible corpus. Cache keys include
    `(tenant_id, retrieval_profile, include_incomplete, model_name, model_revision, strict_profile)`
    so permissive queries can never contaminate stricter queries.
44. **Strict per-method RRF deduplication & metadata validation (Phase 3.1):**
    `reciprocal_rank_fusion()` keeps only the best (lowest) valid integer rank >= 1 per
    `chunk_id` within each individual ranked list, rejects non-finite scores, and rejects
    conflicting `tenant_id`, `document_id`, `document_version`, or `retrieval_profile` metadata.
45. **Cross-encoder output validation & truncation transparency (Phase 3.1):**
    `CrossEncoderReranker` rejects wrong counts, invalid shapes, `NaN`/`inf`, and ragged
    outputs, preserving configurable RRF fallback without fabricating scores. Pairs exceeding
    `max_length=512` tokens are counted and exposed via `RerankOutput.truncated_pairs` and
    `RetrievalDiagnostics`.
46. **Unicode-aware BM25 tokenization & tokenless-corpus guard (Phase 3.1):**
    `tokenize_bm25()` uses Unicode word characters while preserving compound technical
    identifiers (`SEV-1`, `ERR-PGV-409`) and sub-tokens. Corpora with zero indexable tokens skip
    `BM25Okapi` initialization to avoid division-by-zero crashes.
47. **Credential-free DB/schema namespace for BM25 cache sharing (Phase 4 M1):**
    `PgVectorStore.get_corpus_namespace()` hashes `(host, port, current_database(), current_schema())`
    with SHA-256 (never exposing credentials) and includes it in `BM25CacheKey`, preventing
    `HybridRetriever.with_store()` from aliasing cached indexes across different databases or
    schemas that happen to share identical `(tenant_id, retrieval_profile, revision)`.
48. **Shared fail-closed candidate scope validation (Phase 4 M1):**
    `validate_candidate_scope()` (`backend/app/retrieval/scope.py`) verifies `tenant_id`,
    `retrieval_profile`, `chunk_id`, `document_id`, `document_version`, and identity consistency
    before fusion, reranking, evidence grading, graph accumulation, and generation.
49. **Genuine LangChain adapters wrapping local-first services (Phase 4 M2):**
    Pinned `langchain-core==1.9.8` and `langgraph==1.3.6`. `EnterpriseLangChainRetriever`
    subclasses `BaseRetriever` returning lossless `Document` objects, and `LocalOllamaChatModel`
    subclasses `BaseChatModel` wrapping our loopback-only stdlib `OllamaClient` (preserving
    redirect/proxy blocking, timeouts, truncation metadata, and zero remote fallback).
50. **Explicit 11-node LangGraph `StateGraph` with bounded budgets (Phase 4 M3–M8):**
    `AgenticRAGService` orchestrates query analysis, rewriting/decomposition, routing,
    revision-aware multi-query retrieval (rank-based RRF merging), conditional cross-encoder
    reranking, relevance/sufficiency grading, corrective retry planning, grounded generation,
    deterministic + optional LLM grounding validation, and finalization/abstention. All loops
    terminate deterministically via `max_retrieval_rounds`, `max_query_rewrites`,
    `max_generation_attempts`, `max_validation_rounds`, `max_model_calls`,
    `max_graph_steps` (`recursion_limit`), and `max_wall_clock_seconds`.
51. **Tenant-scoped checkpoint ownership & conversation hygiene (Phase 4 M8):**
    `InMemorySaver` checkpoint keys are prefixed with `{tenant_id}:{retrieval_profile}:{thread_id}`
    and enforced by `_thread_owners` (failing closed with `TenantIsolationError` on mismatch).
    Prior assistant turns serve only as bounded follow-up context; every turn retrieves fresh
    authorized evidence from PostgreSQL/BM25.
52. **Fail-closed semantic grounding vs. citation syntax (Phase 4.1 M2):**
    Valid `[S#]` syntax only proves reference integrity (`citation_syntax_ok=True`), never semantic
    entailment (`grounding_ok=False`, `verification_status=UNVERIFIED`). Mandatory grounding
    verification uses structured claim-level checks (`ClaimVerificationItem`), rejects unknown
    refs, and fails closed to `UNVERIFIED` on malformed output, timeout, truncation, or budget exhaustion.
53. **Decoupled sufficiency grading & answer-bearing signals (Phase 4.1 M3):**
    Topical overlap alone (or "no specific entitlement is listed") cannot yield `sufficient`.
    `enable_llm_evidence_grading` is configured independently of `routing_policy`.
54. **Actual evidence stage contracts & source-bound scoring (Phase 4.1 M1/M6/M7):**
    `AgenticRAGResult` exposes `retrieval_rounds`, `accumulated_evidence`, `reranked_evidence`,
    `relevant_evidence`, `generation_context_evidence`, and `cited_chunk_ids` directly for
    benchmarking and future Phase 5 RAGAS evaluation — eliminating reconstruction retrieval bias.
55. **Collision-safe checkpointing & strict budget accounting (Phase 4.1 M5):**
    Checkpoint keys use SHA-256 of JSON `[tenant_id, retrieval_profile, thread_id]`, per-turn
    working state uses unique execution IDs, thread locks serialize concurrent turns, and model
    calls are counted before invocation with budget reserved for mandatory verification.
56. **Local-first genuine RAGAS integration (`ragas==0.4.4`, Phase 5 M2):**
    Wrapped `LocalOllamaChatModel` via `LangchainLLMWrapper` and offline `LocalEmbedder` via
    `LocalSentenceTransformerEmbeddings` + `LangchainEmbeddingsWrapper` with zero hosted API
    fallbacks. `Faithfulness` evaluates actual `generation_contexts`; `LLMContextRecall`
    evaluates rank-ordered `retrieved_contexts`. Failures/NaNs/abstentions are explicitly recorded
    as `None` + reason rather than coerced to `0.0` or `1.0`.
57. **Versioned Phase 5 dataset & two-tier CI evaluation (Phase 5 M3/M8):**
    Built `data/eval_phase5/` (14 synthetic docs, 42 questions: 12 tuning / 30 held-out eval)
    with SHA-256 corpus/question manifest and source-bound validation. `.github/workflows/ci-eval.yml`
    separates fast CPU PR checks from manual/self-hosted real-model RAGAS gating (`regression.py`:
    exit `0`=pass, `1`=regression, `2`=incompatible/missing/NaN metric).
58. **Empirical recommendation (Phase 5 M7):**
    Measured Tier 1 retrieval confirms hybrid + cross-encoder reranking is the strongest ranking
    stage (`0.9821` MRR@5 vs `0.9286` dense). On Tier 2/3 real-model E2E (`n=6`), fixed
    `hybrid_rerank` remains recommended for routine single-hop workloads (`1.0000` fact correctness,
    `0` evidence lost), while agentic loops are reserved for workflows needing claim-level
    verification or corrective retries.
59. **Versioned regression schema & explicit baseline promotion (Phase 5.1 M1–M2):**
    `regression.py` normalizes both `phase5.1-v1` artifacts and legacy Phase 5
    `tier2_3_e2e_ragas.<config>` JSONs, requires explicit `--config` on multi-config artifacts,
    enforces full evaluation identity comparability, gates both RAGAS means and `coverage_rate`,
    and treats latency as informational when hardware differs. Ordinary `runner.py` runs write to
    isolated candidate directories and never overwrite approved baselines; promotion requires
    explicit `python -m app.evaluation.baseline`.
60. **Metric-specific applicability & explicit context metadata (Phase 5.1 M3–M5):**
    All four genuine RAGAS metrics (`faithfulness`, `answer_relevancy`, `context_precision`,
    `context_recall`) are configurable via CLI. Retrieval metrics evaluate ALL answerable
    questions even when generation abstains; generation metrics evaluate substantive non-abstained
    answers only. `RAGAnswer.generation_context` uses `None` (missing legacy metadata) vs `()`
    (explicitly empty) so `retrieved` is never silently substituted.
61. **Atomic checkpoint resumability & CI hardening (Phase 5.1 M6–M7):**
    Evaluation checkpoints persist atomically (`.tmp` + `os.replace`) keyed by a SHA-256
    fingerprint of evaluation identity, supporting `--resume` and `--retry-failed`.
    `.github/workflows/ci-eval.yml` runs fast unit/schema/CLI checks on PRs and restricts
    self-hosted real-model fresh-candidate evaluation to manual `workflow_dispatch`.
62. **Targeted plural-stemming fix for heuristic grading (Phase 5.1 M8):**
    Root-cause inspection of Phase 5 `D_full_agentic` failure on `e08` revealed exact-string
    overlap dropped rank #1 (`"Receipts"` vs `"receipt"`). Added minimal language-agnostic
    `_light_stem()` plural normalization in `validation.py` without dataset-specific rules.
63. **Defense-in-depth auth, RBAC, ACLs & PostgreSQL RLS (Phase 6):**
    Layered security enforces: (1) cryptographic JWT verification (`LocalJWTAuthProvider` HS256
    disabled by default, `EntraIDAuthProvider` RS256 with mocked JWKS validation),
    (2) tenant-scoped granular RBAC (`default deny`, separation of duties so `tenant_admin`
    does not automatically get `document:read`), (3) default-restricted `document_acls` with
    explicit `deny` overriding `allow`, (4) PostgreSQL RLS (`app_doc_read_allowed()`) tested
    directly under non-superuser `rag_runtime` (`NOBYPASSRLS`) via transaction-local
    `set_config(..., TRUE)`, (5) ACL-fingerprinted BM25 caching + pre-rerank/pre-generation
    revalidation, and (6) append-oriented, redacting `security_audit_events`.

64. **Explicit operation-specific RLS policies (Phase 6.1, migration `009`):**
    Replaced broad `FOR ALL` tenant policies (which PostgreSQL OR-combined with `SELECT` ACL
    policies) with explicit `SELECT`/`INSERT`/`UPDATE`/`DELETE` policies under
    `FORCE ROW LEVEL SECURITY`, eliminating read-isolation bypasses.
65. **Three separated PostgreSQL login roles (Phase 7.1 & 9.1):**
    Split database access into `rag_auth_login` (credential check only), `rag_admin_login`
    (RBAC/groups/ACLs), and `rag_app_login` (runtime retrieval/chat under RLS), enforcing least
    privilege across FastAPI dependencies.
66. **Persistent authorized conversation memory (Phase 7.1, migration `012`):**
    Persisted `conversations`, `conversation_messages`, `message_citations`, and
    `message_evidence_resources` in PostgreSQL. Prior turns are restored only after revalidating
    every contributing document version against current ACLs, preventing revoked data leakage.
67. **Transaction-bound document ownership trigger (Phase 9, migration `015`):**
    An `AFTER INSERT ON documents` `SECURITY DEFINER` trigger records `(creator_user_id,
    created_tx = txid_current())` in `document_ingestion_claims`. Initial ACL assignment
    requires same-transaction creation, preventing unauthorized claims on pre-existing or
    ACL-empty documents.
68. **Self-hosted Docker Compose & local-first scope (Phase 9–10):**
    Orchestrates `rag_pgvector`, non-root `rag_backend` (with offline `hf_cache` volume), and
    Nginx-backed `rag_frontend`, calling host Ollama via `host.docker.internal:11434` with
    explicit `OLLAMA_ALLOW_REMOTE=1` opt-in in Compose. No cloud services, paid APIs, Redis,
    Kafka, or Kubernetes are required for the completed local portfolio platform.
69. **Honest evaluation & portfolio reporting (Phase 10):**
    Documents verified Phase 8.1 and historical Phase 5/5.1 artifacts separately, explicitly
    recording small synthetic corpus caveats, shared-model judge bias, BM25's strong lexical
    performance vs reranking latency, and pending fresh 50-doc Agentic/RAGAS comparisons.
