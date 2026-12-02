# Hybrid RAG & Enterprise Knowledge Q&A Platform

A production-ready **AI knowledge assistant** built with **Python**, **ChromaDB**, **LangChain**, **Ollama**, **Google Gemini**, and **Flask + Gunicorn**.  
It ingests documents from **Confluence**, **Jira**, and **local files** (PDF, Markdown, text, images via OCR), indexes them into a persistent vector database, and exposes a **multi-turn conversational Q&A** interface across both a **Web UI** and **CLI**.

---

## Architecture

```mermaid
flowchart LR
    subgraph Sources["Data Sources"]
        CF["Confluence (PDF Export)"]
        JR["Jira (JQL & Linked Issues)"]
        LF["Local Docs (PDF / MD / TXT / OCR)"]
    end

    subgraph Pipeline["Ingestion & Indexing"]
        PP["PDFProcessor\n(LangChain Loaders + Chunking)"]
        DI["DocumentIngestion\n(Dedup Hashing + Embeddings)"]
        DB[("ChromaDB\nVector Store")]
    end

    subgraph Serving["AI Serving & Interfaces"]
        RAG["RAGSystem\n(Hybrid Exact-ID + Vector Search\n+ Multi-Turn Memory)"]
        FQA["Direct File Q&A\n(Multi-Turn Context Window)"]
        LLM["Provider-Agnostic LLMClient\n(Ollama Local / Google Gemini)"]
        WEB["Flask + Gunicorn Web UI\n(Session Isolation + /health)"]
        CLI["Interactive CLI\n(rag_system.py / file_qa.py)"]
    end

    CF & JR & LF --> PP --> DI --> DB
    DB --> RAG
    LF --> FQA
    RAG & FQA --> LLM
    WEB --> RAG & FQA
    CLI --> RAG & FQA
```

---

## Key AI & Production Engineering Highlights

- **Hybrid Retrieval (Exact-ID + Semantic Search)**: Automatically detects structured issue identifiers (e.g., `PROJ-101`, `ENG-204`) for exact content/metadata retrieval and fills remaining context slots via vector similarity search in ChromaDB.
- **Multi-Turn Conversation Memory**: Retains bounded session history (configurable `N` turns) in both the Web UI and CLI. Follow-up questions automatically augment retrieval queries with recent turn context so pronoun and topic references stay grounded in the right source chunks.
- **Provider-Agnostic LLM Abstraction**: Switch seamlessly between privacy-preserving local inference (**Ollama** — e.g., `deepseek-r1:latest`, `llama2`) and cloud inference (**Google Gemini** — e.g., `gemini-1.5-flash`) via environment variables.
- **Production-Hardened Web Service**:
  - Served via **Gunicorn** WSGI (`--workers 1 --threads 4`) inside a non-root **Docker** container.
  - Thread-safe, per-session conversation isolation (bounded LRU session store).
  - Strict upload validation (extension allowlist, `secure_filename`, configurable `MAX_UPLOAD_MB`).
  - `GET /health` readiness endpoint and `POST /api/ingest` one-click indexing.
- **Enterprise Connectors**: Automated Confluence PDF export (including child hierarchies), Jira issue + recursive cross-project linked issue extraction, and Office 365 email summarization delivery (SMTP / OAuth2).
- **Automated Testing & CI/CD**: Unit test suite (`tests/`), `flake8` linting, `bandit` security scanning, Docker image build verification, and Python package builds via GitHub Actions.

---

## Quick Start

### Option 1: Docker Compose (Fastest Production Demo)

```bash
# 1. Clone and configure environment
git clone https://github.com/robayet/llm-vector-db-interactive.git
cd llm-vector-db-interactive
cp env.example .env

# 2. Start the Web App + local Ollama server
docker compose up --build -d

# 3. Pull the embedding & chat models into Ollama
docker compose exec ollama ollama pull all-minilm
docker compose exec ollama ollama pull deepseek-r1:latest
```

Open **http://localhost:5000** — a sample document (`sample_docs/ai_rag_architecture_guide.md`) is pre-loaded in the container so you can click **Index to Vector DB** and start chatting immediately.

> **Using Google Gemini instead of Ollama?** Set `FILE_QA_LLM_PROVIDER=gemini`, `RAG_LLM_PROVIDER=gemini`, and `GOOGLE_API_KEY=<your-key>` in `.env`.

---

### Option 2: Local Python Setup

```bash
# 1. Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment
cp env.example .env

# 3. Load the included sample document for an instant demo
mkdir -p input_files
cp sample_docs/ai_rag_architecture_guide.md input_files/

# 4. (Optional) Index documents into ChromaDB for RAG mode
python document_ingestion.py

# 5. Launch the production WSGI web server
gunicorn --workers 1 --threads 4 --bind 127.0.0.1:5000 qa_web:app
```

---

## Interactive CLI Usage

### Multi-Turn RAG Chat (ChromaDB)
```bash
python rag_system.py
# Commands inside chat:
#   history         Show conversation turns in memory
#   clear           Reset conversation memory
#   stats           Show ChromaDB collection statistics
#   sources         List indexed source documents
#   rag <question>  Force vector retrieval
#   file <question> Query raw files directly
```

### Direct-File Multi-Turn Chat
```bash
python file_qa.py
```

### Confluence Summarization & Jira Sync
```bash
# Summarize a Confluence page (with optional email delivery)
python main.py --url "https://wiki.yourcompany.com/pages/123456"

# Pull Jira issues and linked cross-project tickets
python jira_client.py --pull-project BACKEND --linked-issues-depth 3
python jira_client.py --search "project = BACKEND AND status = 'In Progress'"
```

---

## Web API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Interactive multi-turn Web Chat UI (RAG & Direct File modes) |
| `/health` | `GET` | Readiness probe (status, uptime, active provider/model, vector DB status) |
| `/api/config` | `GET` | Active LLM provider, default models, upload limit, and session state |
| `/api/files` | `GET` | Lists available documents in `input_files/` |
| `/api/upload` | `POST` | Multipart upload with extension allowlist & size enforcement |
| `/api/ingest` | `POST` | Indexes `input_files/` into ChromaDB for RAG search |
| `/api/process-files` | `POST` | Loads selected files into session Direct-File Q&A context |
| `/api/ask` | `POST` | Multi-turn Q&A (`{"question": "...", "mode": "rag"|"file", "model": "..."}`) |
| `/api/conversation` | `GET` | Returns current session's conversation history |
| `/api/clear-conversation` | `POST` | Clears current session's conversation memory |

---

## Running Tests

```bash
pip install pytest pytest-cov
pytest tests/ --cov=file_qa --cov=rag_system --cov=qa_web --cov=summarizer --cov=utils
```

---

## Project Structure

```text
.
├── qa_web.py                     # Production Flask + Gunicorn web server (RAG + File Q&A)
├── templates/index.html          # Dual-mode multi-turn chat frontend
├── rag_system.py                 # Hybrid RAG engine (Exact-ID + Vector Search + Chat Memory)
├── file_qa.py                    # Direct-context multi-turn Q&A & LLMClient abstraction
├── document_ingestion.py         # Chunking, dedup hashing, and ChromaDB persistence
├── document_ingestion_enhanced.py# Configurable ingestion with extension/pattern filters
├── pdf_processor.py              # Unified LangChain document loader and text splitter
├── summarizer.py                 # Ollama summarization, key points & sentiment analysis
├── confluence_downloader.py      # Selenium/SSO Confluence PDF exporter
├── jira_client.py                # Enterprise Jira client with SSO & linked-issue traversal
├── email_sender*.py              # Office 365 SMTP & OAuth2 email delivery
├── sample_docs/                  # Sample document for zero-credential quick start
├── tests/                        # Unit test suite (pytest / unittest)
├── Dockerfile                    # Hardened non-root production container image
├── docker-compose.yml            # Full local stack (App + Ollama)
├── pyproject.toml                # Package metadata & tool configuration
└── .github/workflows/python-ci.yml # CI/CD (lint, bandit security, tests, Docker build)
```

---

## License

This project is licensed under the Apache License 2.0 — see [LICENSE](LICENSE) for details.
