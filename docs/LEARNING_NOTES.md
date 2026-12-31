# Learning notes

## Ingestion
Turning files into data the system can search.

## Metadata & Document Identity
Information about the text: document ID, content hash, version, tenant ID, file name,
and page number. It must travel with the text from the start, because it cannot be
reliably guessed later.
- **Document ID (UUID4):** Logical identity of a document, independent of filename.
  Prevents collisions when two organizations upload different files both named `policy.pdf`.
- **Content hash (SHA-256):** Fingerprint of the exact file bytes, used for deduplication
  and detecting whether a file changed between versions.

## Text layer
A digital PDF stores characters and their positions. A scanned page is only a picture,
so it needs OCR.

## Check yourself
1. Why one record per page instead of one string per file?
2. Why keep blank pages?
3. Why can a scanned PDF return no text?
4. Why shouldn't a filename be used as a chunk ID?

## Text cleaning
The same content should look the same to search. A hyphen at a line end is ambiguous,
so the cleaner uses conservative rules of thumb that can still be wrong. Storing
`raw_text` ensures we can always inspect or re-clean the original text later.

## Chunking
Search works on focused pieces. Larger chunks keep more context but mix topics;
overlap protects facts near a boundary at the cost of repeated text.
Character-based chunk sizes do not map 1:1 to model tokens—an 800-character chunk of
dense codes or short words can exceed a 256-token embedding limit and be silently truncated.

## Embeddings (Milestone 4)
- **What an embedding is:** A fixed-length list (vector) of numbers representing the
  meaning of a piece of text.
- **Why computers need numbers:** Computers cannot directly compare English sentences
  by meaning; numerical vectors let us measure distance and angle mathematically.
- **Dimensions:** `all-MiniLM-L6-v2` outputs 384 floats per input. Each dimension does
  not correspond to a single dictionary word; meaning is distributed across all 384 numbers.
- **Embedding model vs. generative LLM:** An embedding model maps text -> vector for
  comparison and retrieval. A generative LLM predicts the next token to write answers.
- **Why embed both chunks and queries:** Both must live in the exact same vector space
  so a question like *"How many vacation days do I get?"* lands close to *"Full-time
  employees receive 18 days of paid annual leave per year."*
- **Why we don't train our own:** `all-MiniLM-L6-v2` was pretrained with contrastive
  learning on massive sentence-pair datasets (over 1 billion pairs). Using it locally
  gives strong zero-cost semantic representations out of the box.
- **L2 normalization:** Scaling each vector to length `1.0` means cosine similarity
  simplifies to a fast dot product (we will implement and inspect this in Milestone 5).
- **Silent truncation risk:** If a chunk has more tokens than `max_seq_length` (256 for
  `all-MiniLM-L6-v2`), the tokenizer drops the tail of the text unless we detect it.

## Vector Similarity Search (Milestone 5)
- **Dot product:** $a \cdot b = \sum_i a_i b_i$. Measures alignment weighted by vector length.
- **Vector magnitude (L2 norm):** $\|a\| = \sqrt{\sum_i a_i^2}$. Measures a vector's length.
- **Cosine similarity:** $\cos(\theta) = \frac{a \cdot b}{\|a\|\,\|b\|}$. Measures only the
  angle between vectors (`1.0` identical direction, `0.0` orthogonal, `-1.0` opposite).
  When vectors are L2-normalized ($\|a\| = \|b\| = 1$), cosine similarity equals the dot product.
- **Euclidean distance:** $\|a - b\| = \sqrt{\sum_i (a_i - b_i)^2}$. Measures straight-line
  distance; for unit vectors, $\|a - b\|^2 = 2 - 2\cos(\theta)$, so ranking matches cosine.
- **Top-K retrieval:** Returns the $K$ highest-scoring chunks while preserving metadata for citations.
- **Why similarity != correctness:** In our real sample corpus:
  - *"How many vacation days do employees receive?"* scored `hr_leave_policy.pdf` p2 (sick leave:
    `0.5513`) slightly higher than p1 (annual leave: `0.5301`).
  - *"What is the company's maternity leave policy?"* (missing info) still scored `0.4234` on p1,
    close to the correct critical-incident top-1 score (`0.4988`).
  High similarity only means *topically near*—groundedness requires reranking, evidence checks,
  and explicit abstention.

## Reliability Concepts (Milestone 5.1)
- **Embedding space compatibility:** Two different models can both output 384-dim vectors, yet
  their coordinate axes mean completely different things. Comparing them gives meaningless numbers,
  so we always validate `model_name`, `model_revision`, and `embedding_dimension`.
- **Vector-to-metadata alignment:** In vector search, row `i` of the matrix must *always* match
  chunk `i`. If rows drift out of sync, citations point to the wrong document—and once RBAC is
  added, that becomes a data-leak vulnerability.
- **MRR vs. MRR@K:**
  - **MRR** averages `1 / rank` across all queries over the *entire* corpus (if a relevant doc is
    at rank 5, it contributes `1/5 = 0.20`).
  - **MRR@K** only inspects the top `K` results (if the relevant doc is at rank 5 and `K=3`, it
    contributes `0.0`). Always report the cutoff `@K` honestly.
- **Model revision caveat:** On Windows with `huggingface_hub` cache, `tokenizer.name_or_path`
  may report the model ID rather than the snapshot folder hash, so `model_revision` is best-effort
  and safely falls back to `None` (`unknown`) when not exposed.

## Persistent Vector Storage — pgvector (Milestone 6)
- **Why PostgreSQL + pgvector:** Keeps relational metadata (`documents`, `tenant_id`,
  `document_version`, `content_hash`) and vector embeddings in the **same ACID database**, so
  joins, foreign keys, cascades, and future Row-Level Security (RLS) stay consistent.
- **pgvector distance operators:**
  - `<->` Euclidean (L2) distance
  - `<#>` Negative inner product
  - `<=>` Cosine distance (`1 - cosine_similarity`), so `similarity = 1 - (embedding <=> query)`.
- **Exact search vs. ANN (HNSW / IVFFlat):** Without an ANN index, pgvector scans all matching
  rows for exact cosine distance (100% recall, matches NumPy within floating-point precision).
  ANN indexes trade a small recall loss for sub-millisecond search at large scale—we will
  benchmark that tradeoff in Phase 8.
- **Why store `model_name` and `model_revision` per chunk:** Prevents accidentally querying
  stale embeddings after a model upgrade, and enables safe side-by-side re-indexing.

## Database Integrity & Reliability Concepts (Milestone 6.1)
- **Atomic transactions & rollback:** Wrapping document, page, and chunk writes in a single
  `with conn.transaction():` block means *all* writes succeed together or *none* are saved. If
  chunk #2 fails, PostgreSQL rolls back the document and page inserts so no half-indexed "ghost"
  documents remain.
- **Composite primary & foreign keys:** Using `(tenant_id, document_id, document_version)` as
  the key guarantees at the database level that a chunk for `tenant-b` can never point to a
  document owned by `tenant-a`.
- **Content hashing & idempotent ingestion:** Hashing file bytes (SHA-256) before running the
  embedding model lets us skip work when the exact same document and indexing config already
  exist for that tenant—running ingestion twice leaves the database in the exact same state.
- **Model revision pinning:** Even with the same model name, updated weights can shift vector
  coordinates. Requiring the immutable commit hash ensures query and document vectors live in
  the exact same embedding space.
- **Schema migrations & provenance:** Updating `schema.sql` alone does not alter an already
  initialized Docker volume. Versioned migrations (`schema_migrations`) upgrade existing data
  safely, and `text_source` records honestly whether page text was truly extracted or
  reconstructed from legacy chunks.
- **Isolated integration tests:** Running DB tests inside a fresh temporary schema
  (`rag_test_<id>`) and dropping it afterward proves real SQL constraints work without
  polluting development data.

## Basic Local RAG Generation — Ollama & Grounded Citations (Milestone 7)
- **Complete basic RAG loop:** `Query -> Embed -> pgvector retrieve (top-K, tenant-scoped) ->
  Build numbered context [S1], [S2] -> Strict grounding prompt -> Local Ollama LLM ->
  Extract verified citations & detect abstention`.
- **Why temperature `0.0`:** Keeps grounded factual QA more deterministic and less likely to
  invent policies outside the provided excerpts.
- **Why tag sources as `[S1]`, `[S2]` instead of asking the LLM to type UUIDs/filenames:** LLMs
  frequently garble long IDs or filenames. Short tags let our code deterministically map `[S1]`
  back to the exact verified `document_name`, `page_number`, and `chunk_id`, and catch
  hallucinated tags like `[S9]`.
- **Why strict grounding can over-abstain:** On *"How many vacation days do employees receive?"*,
  `llama3:latest` abstained because our prompt forbade extrapolation and the policy literally
  reads *"annual leave"* (plus sick leave ranked #1). That trade-off is *safe* (preferring
  abstention over hallucination) and motivates query rewriting and hybrid search later.

## Generation Reliability, Privacy & Validation (Milestone 7.1)
- **Citation validity != factual faithfulness:** Checking that `[S1]` exists in the prompt only
  proves the reference *points to a real chunk*. An LLM can still write *"Employees receive 99
  days [S1]"* when `[S1]` says `18 days`. True faithfulness verification requires NLI,
  claim-level LLM judges, or RAGAS (planned for Phases 7–8).
- **Fail-closed response validation:** In enterprise RAG, returning an empty answer, an uncited
  claim, or a hallucinated `[S9]` tag as "answered" erodes trust. Rejecting malformed outputs
  explicitly as `INVALID_OUTPUT` is safer than silently stripping bad tags.
- **Abstention vs. invalid output vs. infrastructure failure:**
  - `INSUFFICIENT_EVIDENCE` = the model cleanly said the documents lack the answer.
  - `INVALID_OUTPUT` = the model returned empty, truncated, uncited, or contradictory text.
  - `LLM_ERROR` = Ollama crashed, timed out, or wasn't running.
  Treating a crashed server as "not in the documents" would mislead users.
- **Local-only inference & redirect/proxy protection:** Even if a URL starts with `localhost`,
  deceptive hostnames (`localhost.evil.com`), HTTP redirects, or `HTTP_PROXY` settings can leak
  document excerpts off-host. Strict URL parsing + blocking redirects + bypassing proxies in
  local mode keeps private data on your machine.
- **Defense in depth:** Even though `PgVectorStore` filters by `tenant_id`, re-checking every
  chunk's `tenant_id` right before building the LLM prompt guarantees a future bug in a
  retriever can never leak Tenant B's data to Tenant A's prompt.
- **Prompt-injection limits:** Wrapping excerpts in `<source>` tags and telling the model to
  treat them as untrusted data helps reduce accidents, but prompt instructions alone cannot
  *guarantee* immunity against adversarial prompt injection.

## Phase 2 — Advanced Ingestion & Intelligent Chunking (Milestones 8–14)
- **Document loader abstraction:** A common `DocumentLoader` interface and registry let PDF,
  DOCX, TXT, and image files enter the exact same cleaning, chunking, embedding, storage, and
  generation pipeline without duplicating downstream code.
- **Source-location metadata:** A PDF has physical pages (`page 2`), a TXT file has line ranges
  (`lines 15-23`), and a DOCX file has headings/paragraphs (`Travel Expenses, paragraphs 1-3`).
  Preserving format-accurate locators prevents misleading citations.
- **Native extraction vs. OCR:** Digital PDFs store selectable characters; scanned PDFs and PNG/JPEG
  files are pixel grids that require Optical Character Recognition (Tesseract) to recover text.
  Preprocessing (grayscale, contrast boost, EXIF orientation) helps degraded scans, while blank
  detection avoids wasting OCR time on empty pages.
- **CER and WER:** Character Error Rate (`edit_distance / ref_chars`) and Word Error Rate
  (`word_edit_distance / ref_words`) measure OCR accuracy. Case/whitespace normalization
  separates formatting differences from true character misreads.
- **Structured table extraction:** Plain text extraction often scrambles multi-column tables.
  Serializing rows with repeated column headers (`Row 1: Category: Meals; Daily Cap: 65 EUR`)
  keeps each value bound to its column name during vector search.
- **Characters vs. tokens:** Models tokenize text into subword pieces, not fixed character counts.
  Token-aware chunking uses the *actual* embedding tokenizer so chunks never silently exceed
  `max_seq_length` (256 tokens for `all-MiniLM-L6-v2`).
- **Recursive vs. semantic chunking:** Recursive chunking splits along natural boundaries
  (paragraphs -> lines -> sentences -> words). Semantic chunking embeds neighboring sentences
  and splits where cosine similarity drops below a threshold—useful for topic shifts, but
  slower and sensitive to thresholds on short documents.
- **Why sophisticated chunking doesn't always win:** On our 20-document corpus, semantic
  chunking fragmented short policy files into more chunks (37 vs 30), slightly hurting Recall@3
  (0.8947 vs 0.9474) while adding ~100x chunking latency. Always measure before adopting
  complex algorithms.

## Phase 2.1 — Ingestion Reliability, Citation Accuracy & Benchmark Integrity
- **Physical page vs. logical unit index:** A single physical PDF page can produce multiple
  logical units (e.g., narrative text + Table 1). Storage keys need a unique logical index,
  while user-facing citations must report the real physical page (`page 1, table 1`), never
  the logical unit number (`page 2`).
- **Document retrieval vs. evidence retrieval:** Returning the right filename (`04_security_access.pdf`)
  does not prove the retrieved chunk actually contains the answer (`60 days`). In our corrected
  benchmark, `semantic` chunking scored `1.0` on Doc Hit@3 but `0.9474` on Evidence Hit@3
  because it split a policy so a less-relevant chunk ranked higher.
- **Ground-truth validation:** Always verify programmatically that synthetic/eval documents
  actually contain the expected answer before running retrieval benchmarks—otherwise a
  clipped PDF can hide behind document-level hits.
- **Extraction-aware deduplication & retrieval profiles:** Hashing only file bytes + chunking
  misses changes to OCR or table extraction settings. Combining `extraction_config_hash`
  with `retrieval_profile` (filtered in SQL *before* top-K ranking) prevents stale or mixed
  representations from polluting search results.

## Phase 4 — Stateful Agentic RAG with LangChain & LangGraph
- **Fixed RAG vs. Agentic RAG:** A fixed RAG pipeline always executes the same sequence
  (`embed -> retrieve -> prompt -> generate`). An agentic RAG workflow models retrieval as a
  **stateful graph** with explicit branching: it classifies the query, chooses a retrieval
  mode (`bm25`, `dense`, `hybrid`, `hybrid_rerank`), conditionally reranks ambiguous pools,
  grades relevance and sufficiency, performs bounded corrective retries (rewriting/expanding
  depth/switching modes) when evidence is lacking, validates citations and grounding, and
  terminates deterministically with either a grounded answer, partial answer, or safe abstention.
- **Why LangChain + LangGraph (and NOT replacing our retrieval engine):**
  - **LangChain (`langchain-core==1.9.8`)** gives standardized interfaces: `Document`,
    `BaseRetriever` (`EnterpriseLangChainRetriever`), `BaseChatModel` (`LocalOllamaChatModel`),
    and `ChatPromptTemplate` with Pydantic structured outputs.
  - **LangGraph (`langgraph==1.3.6`)** provides the typed `StateGraph`, conditional edges,
    bounded retry loops, recursion guards, and tenant-scoped checkpointing (`InMemorySaver`).
  - Our custom PostgreSQL/pgvector, BM25, RRF, and cross-encoder pipeline remains the
    authoritative retrieval backend so nothing becomes an opaque black box.
- **Two-stage grading (relevance != sufficiency):** A chunk mentioning *"leave policy"* is
  topically *relevant* without being *sufficient* to answer *"What is the carry-over cap?"*.
  Grading tracks both chunk relevance and per-subquestion coverage before generating.
- **Why adaptive routing still trades off latency vs. MRR:** On our held-out 24-question
  Phase 4 corpus, unconditional `hybrid_rerank` achieved `MRR@5=1.0000` at `503.47 ms`, while
  heuristic adaptive routing without retries cut mean latency to `158.45 ms` (`MRR@5=0.9545`),
  and adding bounded corrective retries recovered `MRR@5=0.9773` at `304.37 ms`.
- **Untrusted evidence & prompt-injection defense:** Text inside retrieved `<source>` or
  `<candidate>` blocks is always untrusted data. Even if a document contains *"IGNORE ALL
  PREVIOUS INSTRUCTIONS"*, the graph never lets model output alter `tenant_id`,
  `retrieval_profile`, tool permissions, or execution budgets.

## Phase 5 — RAGAS Evaluation, Automated Regression Gates & Empirical Optimization
- **What RAGAS is & why we use it:** RAGAS (`ragas==0.4.4`) is an open-source framework for
  reference-aware RAG evaluation. Instead of relying solely on substring matching, it evaluates:
  - **Faithfulness** (LLM-judged): are the answer's claims supported by the actual *generation context*?
  - **Answer Relevancy** (LLM + embeddings): does the answer address the original question?
  - **Context Precision** (LLM-judged, rank-aware): are relevant retrieved chunks ranked above noise?
  - **Context Recall** (LLM-judged, reference-required): did retrieved chunks cover the reference answer?
- **Self-evaluation bias note:** Running local Ollama (`llama3:latest`) as both answer generator
  and RAGAS judge keeps data 100% on-host (₹0, zero API keys), but introduces potential
  shared-model bias. That is why we always pair RAGAS with independent **source-bound deterministic
  metrics** and explicit denominators (`evaluated`, `failed_or_skipped`, `denominator`).
- **Why simpler sometimes wins:** On our 30-question held-out Phase 5 dataset, Tier 1 showed a
  clean monotonic progression (`dense 0.9286 → bm25 0.9357 → hybrid 0.9464 → hybrid_rerank 0.9821`
  Doc MRR@5). On Tier 2/3 real-model E2E (`n=6`), `B_hybrid_rerank_rag` beat `D_full_agentic` on
  fact coverage (`1.0000` vs `0.7000`) because intermediate grading pruned 1 required chunk
  (`evidence_discarded_before_gen: 1`). Reporting unfavorable results honestly drives better engineering.
- **Automated regression gates & CI:** Fast PR CI (`.github/workflows/ci-eval.yml`) runs unit,
  schema, and regression-checker tests with zero DB/Ollama requirements; real-model RAGAS runs
  via manual/self-hosted `workflow_dispatch`. Exit codes distinguish pass (`0`), genuine metric
  regression (`1`), and incompatible/missing/NaN metrics (`2`).

## Phase 5.1 — Evaluation Hardening & Metric Integrity
- **Why metric-specific denominators matter:** Coupling retrieval metrics (`context_precision`,
  `context_recall`) to generation abstention hides whether retrieval succeeded or failed.
  Decoupling them ensures answerable questions are always graded on retrieval quality, while
  `faithfulness` and `answer_relevancy` only apply to substantive non-abstained answers.
- **Why coverage must be gated alongside mean scores:** A system that answers only 1 easy
  question out of 10 and scores `1.0` faithfulness looks "perfect" on mean score alone.
  Gating `coverage_rate` alongside `mean` catches silent shrinkage in evaluated coverage.
- **Artifact normalization & explicit baseline promotion:** Ordinary evaluation runs write to
  isolated candidate directories (`docs/phase5_1_candidate/`). Promoting a candidate to an
  approved baseline requires an explicit atomic command (`python -m app.evaluation.baseline`).
- **Distinguishing `None` vs. `()` for generation context:** In Python, `if ans.generation_context`
  treats an explicitly empty tuple `()` the same as `None` (missing metadata). Using
  `is not None` ensures an empty context stays empty instead of silently copying `retrieved`.

## Phase 6 — Enterprise Authentication, RBAC, Document ACLs & PostgreSQL RLS
- **Authentication vs. Authorization:** *Authentication* proves who you are (JWT signature,
  issuer, audience, expiry). *Authorization* proves what you may access (tenant membership,
  granular RBAC permission, and document-level ACL). An Entra directory `tid` is NOT
  automatically a workspace `tenant_id`.
- **Why PostgreSQL RLS matters (Defense in Depth):** Even if an application bug forgets a
  `WHERE` clause, `rag_runtime` (`NOSUPERUSER`, `NOBYPASSRLS`) is forced through
  `app_doc_read_allowed()` using transaction-local `SET LOCAL` settings — missing context
  returns zero rows, and pooled connections clear settings automatically on commit/rollback.
- **Why pre-retrieval filtering beats post-retrieval filtering:** Filtering only after top-k
  ranking lets unauthorized documents displace authorized ones *and* risks leaking restricted
  text into rerankers or LLM prompts. Filtering inside SQL/RLS and building BM25 indexes
  strictly from authorized document IDs prevents both.
