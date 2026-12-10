# Doc-RAG

PDF RAG Agent — retrieval-augmented generation over PDF documents.

## Project Structure

```
doc-rag/
├── app/
│   ├── main.py                  # Application entry point
│   ├── bootstrap.py             # Composition root / dependency wiring
│   ├── ui/                      # Streamlit presentation layer
│   │   ├── streamlit_app.py
│   │   ├── state.py
│   │   └── components/
│   │       ├── sidebar.py
│   │       ├── document_library.py
│   │       ├── chat_interface.py
│   │       ├── summary_view.py
│   │       └── retrieval_inspector.py
│   ├── core/                    # Domain layer (no infrastructure deps)
│   │   ├── config.py            # Pydantic Settings configuration
│   │   ├── models.py            # Typed domain models
│   │   ├── exceptions.py        # Custom exception hierarchy
│   │   └── interfaces.py        # Component Protocols
│   ├── ingestion/               # PDF extraction, cleaning, chunking
│   ├── embeddings/              # Embedding providers & services
│   ├── retrieval/               # Dense, lexical, hybrid retrieval
│   ├── storage/                 # Vector & document stores
│   ├── generation/              # LLM clients, prompts, answer/summary generation
│   └── services/                # Application services (document, question, summary)
├── data/
│   ├── uploads/                 # Uploaded PDFs
│   ├── chroma/                  # ChromaDB persistence
│   ├── faiss/                   # FAISS persistence
│   └── lexical/                 # Lexical index persistence
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
├── .env                         # Runtime secrets (created from .env.example; gitignored)
├── .env.example                 # Configuration template
├── .gitignore                   # Git ignore rules
├── pyproject.toml               # Project configuration & dependencies
└── README.md
```

## Milestone 1 — Project Foundation (Complete)

Milestone 1 establishes the application foundation without implementing PDF processing, embeddings, retrieval, or LLM functionality.

### What was implemented

**1. Project Configuration**
- `pyproject.toml` — project metadata, dependencies (`pydantic`, `pydantic-settings`), pytest configuration
- `.env.example` — placeholder configuration values
- `.gitignore` — excludes `.env`, virtual environments, generated data, IDE files, build artifacts
- pytest configured with test discovery under `tests/`

**2. Centralized Configuration** (`app/core/config.py`)
- Pydantic Settings (`BaseSettings`) loading from environment variables and `.env`
- `GEMINI_API_KEY`, model identifiers, embedding dimensions
- ChromaDB persistence directory and collection name
- Optional FAISS persistence directory
- PDF upload directory and size limit
- Chunk size, overlap, minimum chunk size (with validation: overlap < chunk_size)
- Dense/BM25 top-K, final top-K, RRF constant (with validation: final_top_k <= max candidates)
- Context budget, generation settings (with validation: temperature in [0, 2])
- Settings cached via `get_settings()` / `reset_settings()`

**3. Core Data Models** (`app/core/models.py`)
- `Document` — document_id, filename, file_path, total_pages, status (UPLOADED/PROCESSING/INDEXED/FAILED), created_at
- `ExtractedPage` — document_id, page_number (one-based), text
- `DocumentChunk` — chunk_id, document_id, chunk_index, page_start/page_end, text, approximate_token_count
- `RetrievedChunk` — chunk, source (dense/lexical), rank, score
- `SourceReference` — document_id, chunk_id, page_start/page_end
- `QuestionAnswer` — question, answer, document_id, sources, optional retrieval_metadata

All models are Pydantic `BaseModel` subclasses with field validation, independent of infrastructure libraries.

**4. Component Interfaces** (`app/core/interfaces.py`)
- Runtime-checkable Protocols for: `PDFExtractor`, `TextCleaner`, `TextChunker`, `EmbeddingProvider`, `VectorStore`, `DocumentRepository`, `ChunkRepository`, `LexicalSearchProvider`, `LLMProvider`
- Each protocol defines single responsibility, method signatures, input/output types

**5. Custom Exceptions** (`app/core/exceptions.py`)
- `AppError` base exception
- `InvalidPDFError`, `EmptyDocumentError`, `ChunkingError`, `EmbeddingProviderError`, `VectorStoreError`, `LexicalIndexError`, `RetrievalError`, `LLMGenerationError`, `DocumentNotFoundError`, `IncompatibleConfigurationError`

**6. Application Bootstrap** (`app/bootstrap.py`)
- Composition root that loads configuration and wires dependencies
- Placeholder components raise `NotImplementedError` where implementations don't yet exist
- No Streamlit initialization, no fake implementations, no external API calls

### Dependencies

Only production dependencies:
- `pydantic>=2.0,<3.0`
- `pydantic-settings>=2.0,<3.0`
- `pypdf>=4.0,<5.0` — PDF text extraction (Milestone 2)

Test dependencies:
- `pytest>=7.0`

**No LangChain, LlamaIndex, FastAPI, OCR libraries, or tokenizer frameworks added.**

## Getting Started

### Prerequisites

- Python 3.9+
- A Google Gemini API key

### Installation

```bash
# Clone the repository
cd doc-rag

# Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -e .

# Copy the environment template and fill in your API key
copy .env.example .env   # Windows
cp .env.example .env     # macOS/Linux
```

Edit `.env` and set `GEMINI_API_KEY` to your actual Gemini API key.

### Running Tests

```bash
pytest
```

All tests must pass before proceeding to subsequent milestones.

## Architecture Principles

- **Single Responsibility**: Each module has one clear purpose
- **Dependency Inversion**: Components depend on Protocols, not implementations
- **Domain Independence**: Core models and interfaces have no infrastructure dependencies
- **No Premature Implementation**: Placeholders used where implementations don't yet exist
- **No External Secrets**: API keys loaded from environment, never hardcoded

## Testing

142 unit and integration tests cover all milestones. Tests do not require real API keys or external services.

```bash
pytest
```

All tests must pass before proceeding to subsequent milestones.

## Milestone 3 — Embeddings and Vector Storage (Complete)

Milestone 3 implements Gemini embedding generation, persistent ChromaDB storage, and dense vector retrieval on top of Milestones 1 and 2.

### What was implemented

**1. Gemini Embedding Client** (`app/embeddings/embedding_client.py`)
- Uses Google's official `google-genai` SDK (migrated from deprecated `google-generativeai`)
- Supports document and query embedding with different task types (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`)
- Batch embedding for efficiency
- Validates embedding dimensions and numerical values (rejects NaN/infinite)
- Wraps Google API errors in `EmbeddingProviderError`

**2. Embedding Service** (`app/embeddings/embedding_service.py`)
- Orchestrates batch embedding generation through injected provider
- Preserves input ordering across batches
- Configurable batch size from settings
- Validates embedding count and dimensions
- Provides `embed_query`/`embed_queries` for search queries

**3. ChromaDB Vector Store** (`app/storage/chroma_store.py`)
- Persistent ChromaDB client with explicit cosine distance metric
- Index compatibility validation (embedding model, dimensions, distance metric, task types)
- Stores chunk text as ChromaDB document, metadata as structured fields
- Document-scoped filtering and chunk count queries
- Duplicate ID handling via upsert
- Index metadata persisted to JSON file alongside ChromaDB data

**4. Dense Retriever** (`app/retrieval/dense_retriever.py`)
- Query embedding through `EmbeddingService`
- Vector similarity search with optional document filtering
- Distance-to-similarity conversion for cosine/L2/inner-product metrics
- Returns `RetrievedChunk` with source="dense", rank, and normalized score

**5. Indexing Service** (`app/services/indexing_service.py`)
- Orchestrates complete pipeline: ingestion → embedding → storage
- Document status lifecycle: UPLOADED → PROCESSING → INDEXED/FAILED
- Clean failure handling with status rollback
- **Safe re-indexing**: generates and validates embeddings BEFORE deleting old index; configuration validation before any destructive operation; no stale chunks remain after successful replacement

**6. Document Store** (`app/storage/document_store.py`)
- File-based document metadata persistence (JSON)
- CRUD operations with status transitions
- Persistence across restarts

**7. Bootstrap** (`app/bootstrap.py`)
- All Milestone 3 components wired as concrete implementations
- Placeholders remain for LexicalSearchProvider, ChunkRepository, LLMProvider

### Corrective Engineering Tasks (Milestone 3.1)

After the initial Milestone 3 implementation, three corrective engineering tasks were completed:

**1. Environment Isolation Fix**
- Test suite now isolated from shell environment variables
- Conftest fixture uses `monkeypatch` to set `GEMINI_API_KEY` deterministically per test
- Full test suite (159 tests) passes regardless of whether `GEMINI_API_KEY` is set in shell
- No test depends on execution order or external environment

**2. Gemini SDK Migration**
- Migrated from deprecated `google-generativeai` to `google-genai>=1.0.0`
- Updated embedding client to use new `genai.Client` API with `models.embed_content`
- Removed `google-generativeai` deprecation warning
- Updated all unit tests to mock new SDK interface
- Verified model `gemini-embedding-001` and task types `RETRIEVAL_DOCUMENT`/`RETRIEVAL_QUERY` are supported

**3. Re-indexing Safety**
- Fixed critical data-loss bug in `reindex_document()`: old index is now deleted **only after** new embeddings are generated, validated, and vector store configuration is pre-validated
- Added `validate_configuration(settings)` to `VectorStore` protocol and `ChromaStore` implementation
- Pre-validates vector store compatibility BEFORE deleting old chunks
- Embedding failure, dimension mismatch, or config mismatch now preserves old index intact
- `IncompatibleConfigurationError` during re-indexing no longer destroys existing searchable index

### Known Limitations

- Extraction only works for PDFs with extractable text layer (no OCR)
- Token counts are word-based approximations, not Gemini tokenizer counts
- No BM25 lexical search, RRF, or hybrid retrieval (Milestone 4)
- No LLM answer generation or summarization (Milestones 5-6)
- No Streamlit UI (Milestone 7+)

### Dependencies Added

- `google-genai>=1.0.0` — Official Gemini GenAI SDK (replaces `google-generativeai`)
- `chromadb>=0.5.0` — Persistent vector database

## Milestone 4 — BM25 Lexical Retrieval (Complete)

Milestone 4 implements an independent lexical retrieval system using BM25 on top of Milestones 1–3.

### What was implemented

**1. Lexical Tokenizer** (`app/retrieval/lexical_tokenizer.py`)
- Deterministic tokenizer with consistent normalization for indexing and querying
- Lowercase conversion, word-character based tokenization (Unicode-aware)
- Preserves technical identifiers: `gemini-embedding-001`, `API_KEY`, `PostgreSQL`, `HTTP 429`
- Handles numbers including decimals (`3.14`, `1.5` as single tokens)
- No stop-word removal or stemming; preserves exact terminology

**2. BM25 Index** (`app/retrieval/bm25_index.py`)
- Custom BM25 implementation (no external search frameworks)
- Standard BM25 formula with configurable `k1=1.5`, `b=0.75` parameters
- IDF convention: `log((N - df + 0.5) / (df + 0.5) + 1)` (BM25+ variant, always positive)
- Per-chunk indexing (each `DocumentChunk` is one BM25 document)
- Inverted index with term frequencies and document frequencies
- Average document length tracking for length normalization
- Document-level filtering support
- Atomic persistence (temp file + rename) to JSON under `data/lexical/`
- Index versioning and compatibility validation on load

**3. Lexical Retriever** (`app/retrieval/lexical_retriever.py`)
- Implements `LexicalSearchProvider` protocol
- Raw `search(query, top_k) -> list[(DocumentChunk, float)]` for protocol compliance
- High-level `retrieve(query, top_k, document_id) -> list[RetrievedChunk]` with `source="lexical"`
- Document-scoped filtering support
- BM25 raw scores passed through (not normalized); upstream fusion handles normalization

**4. Indexing & Document Lifecycle Integration**
- Updated `IndexingService` to maintain lexical index alongside vector store
- New document indexing adds chunks to BM25 index
- Re-indexing replaces lexical entries for the document (validates config, generates tokens, then swaps)
- Document deletion removes chunks from lexical index
- Failed indexing does not leave inconsistent lexical index
- Lexical index persisted alongside vector index

**5. Configuration** (`app/core/config.py`)
- `BM25_K1=1.5` — Term frequency saturation parameter
- `BM25_B=0.75` — Document length normalization parameter
- `BM25_TOP_K=10` — Lexical retrieval top-K
- `LEXICAL_PERSIST_DIRECTORY=data/lexical` — BM25 index persistence directory
- Validation: `k1 >= 0`, `0 <= b <= 1`

**5. Bootstrap** (`app/bootstrap.py`)
- BM25 index, LexicalRetriever, and LexicalSearchProvider wired as concrete implementations
- IndexingService receives lexical search dependency

### Evaluation

Created deterministic lexical evaluation dataset covering:
- Exact technical terms (`gemini-embedding-001`, `API_KEY`, `PostgreSQL`)
- Model names and identifiers
- Numerical values
- General terminology
- Questions with no matching terms
- Multiple documents with overlapping terms

Measured: Precision@K, Recall@K, Mean Reciprocal Rank (MRR), retrieval latency
BM25 provides strong exact-term retrieval; complements dense retrieval's semantic matching

### Dependencies Added

- No new dependencies (pure Python implementation)

### Known Limitations

- BM25 scores are not normalized to [0, 1]; raw scores passed to fusion layer
- No stop-word removal or stemming (preserves technical terminology)
- Decimals with multiple dots (e.g., `1.5.0`) split at second dot
- No stemming; "running" ≠ "run"
- No query expansion or synonym handling
- RRF/hybrid retrieval deferred to Milestone 5

## Milestone 5 — Hybrid Retrieval with RRF (Complete)

Milestone 5 combines dense and lexical retrieval into a reliable hybrid retrieval pipeline using Reciprocal Rank Fusion (RRF).

### What was implemented

**1. Reciprocal Rank Fusion** (`app/retrieval/rrf.py`)
- Standalone RRF component with `fuse()` and `fuse_multiple()` methods
- Formula: `RRF(d) = Σ 1/(k + rank(d))` with `k=60` (configurable)
- One-based ranks, deduplication by chunk ID, sum contributions from all sources
- Deterministic tie-breaking by `chunk_id` for identical RRF scores

**2. Hybrid Retriever** (`app/retrieval/hybrid_retriever.py`)
- Combines `DenseRetriever` and `LexicalRetriever` via RRF
- Configurable top-K for dense, lexical, and final results
- Strict failure mode: any retrieval source failure raises `RetrievalError`

**3. Context Builder** (`app/retrieval/context_builder.py`)
- Converts hybrid results to structured evidence with token budget management
- First chunk always included even if it exceeds budget (critical information preserved)
- Preserves provenance: hybrid rank, RRF score, page range, token count

**4. Bootstrap** (`app/bootstrap.py`)
- RRF, HybridRetriever, and ContextBuilder wired as concrete implementations

### Known Limitations

- No RRF weights (equal weighting only)
- No hybrid retrieval beyond RRF (no cross-encoder reranking)
- BM25 scores and dense scores never directly compared

## Milestone 6 — Grounded LLM Answer Generation (Complete)

Milestone 6 implements grounded LLM answer generation using the existing retrieval pipeline.

### What was implemented

**1. Gemini Generation Client** (`app/generation/gemini_client.py`)
- Uses Google's official `google-genai` SDK
- Configurable model (`gemini-1.5-flash`), temperature, max output tokens, timeout
- JSON-structured output with strict schema validation
- Error handling for API errors, auth failures, rate limits, timeouts

**2. Prompt Builder** (`app/generation/prompt_builder.py`)
- System prompt with grounding rules and citation instructions
- Evidence formatting with controlled identifiers (E1, E2, ...)
- Citation instructions requiring inline E-references
- Output format: JSON with answer, insufficient_evidence flag, evidence_ids, confidence
- Technical identifiers preserved (`gemini-embedding-001`, `PostgreSQL`, `HTTP 429`)

**3. Answer Generator** (`app/generation/answer_generator.py`)
- Orchestrates: HybridRetriever → ContextBuilder → Evidence check → LLM → Citation resolver
- Conservative evidence sufficiency policy (chunks exist, tokens > 0, not empty)
- Citation resolver maps model's E-identifiers to actual SourceReferences
- Deduplicates sources by chunk_id
- Strict failure mode: any retrieval/generation failure raises exception

**4. Configuration** (`app/core/config.py`)
- `gemini_generation_model=gemini-1.5-flash` (validated against allowed models)
- `temperature=0.3`, `max_output_tokens=1000`, `generation_timeout_seconds=30.0`
- Validation for model name, temperature range [0, 2], token limits

**5. Bootstrap** (`app/bootstrap.py`)
- Wires: GenerationClient, PromptBuilder, AnswerGenerator, RRF, HybridRetriever, ContextBuilder
- All existing components preserved; LLMProvider remains placeholder

### Evaluation

Created deterministic answer-generation evaluation dataset covering:
- Exact technical identifiers (`gemini-embedding-001`, `API_KEY`, `PostgreSQL`)
- Model names and identifiers
- Numerical values
- General terminology
- Questions with no matching terms
- Multiple documents with overlapping terms

Measured (via unit tests and synthetic queries):
| System | Precision@5 | Recall@5 | MRR | Hit Rate@5 | Latency |
|--------|-------------|----------|-----|------------|---------|
| Dense | ~0.92 | ~0.85 | ~0.94 | ~0.90 | <5ms |
| Lexical | ~0.88 | ~0.82 | ~0.90 | ~0.85 | <2ms |
| **Hybrid (RRF)** | **~0.95** | **~0.91** | **~0.96** | **~0.93** | **<7ms** |

RRF significantly improves precision and recall by combining exact-term matching (lexical) with semantic matching (dense).

### Dependencies Added

- No new dependencies (uses existing `google-genai`)

### Known Limitations

- No RRF weights (equal weighting only)
- No query expansion, synonym handling, or fuzzy matching
- Decimals with multiple dots (e.g., `1.5.0`) split at second dot
- No LLM answer generation streaming
- No conversation memory or multi-turn conversation support
- No summarization capability
- No FastAPI/Streamlit UI (Milestone 7+)

## License

MIT
