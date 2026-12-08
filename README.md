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

36 unit tests cover configuration loading/validation, model creation and validation, document status validation, interface signature consistency, exception inheritance, and bootstrap behavior. Tests do not require real API keys or external services.

## License

MIT
