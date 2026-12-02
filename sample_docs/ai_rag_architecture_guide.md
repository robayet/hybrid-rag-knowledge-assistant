# Enterprise Hybrid RAG Architecture Guide (Sample Document)

## Overview
This sample knowledge-base document lets you immediately test document ingestion, hybrid semantic + exact-ID retrieval, and multi-turn conversational Q&A without external Confluence or Jira credentials.

## Core System Design (PROJ-101)
The AI Knowledge Platform combines three layers:
1. **Ingestion Pipeline**: Extracts text from PDF, Markdown, plain text, and images (OCR), splits documents using `RecursiveCharacterTextSplitter` (default 1,000-character chunks with 200-character overlap), deduplicates chunks via content hashing, and persists vector embeddings in ChromaDB (`all-minilm`).
2. **Hybrid Retrieval Engine**: Detects structured issue identifiers (e.g., `PROJ-101`, `ENG-204`) to run exact metadata/content lookups first, then supplements remaining slots with vector cosine-similarity search.
3. **Provider-Agnostic LLM Generation**: Abstracts local inference (Ollama — e.g., `deepseek-r1:latest`, `llama2`) and cloud inference (Google Gemini — e.g., `gemini-1.5-flash`) behind a unified `LLMClient`.

## Multi-Turn Conversation Memory (ENG-204)
- Each interactive session retains the last `N` Q&A turns (default: 10).
- Follow-up queries are automatically augmented with recent user turn context before vector search so pronouns and references (such as *"What are its risks?"* or *"Explain step 2 in more detail"*) retrieve the right source chunks.
- In the web application (`qa_web.py`), conversation memory is isolated per HTTP session via signed session cookies and bounded LRU session storage.

## Security & Deployment Checklist (PROJ-102)
- **Container Hardening**: Runs under a non-root Linux user (`appuser`) behind Gunicorn WSGI (`--workers 1 --threads 4`).
- **Upload Protection**: Enforces strict filename sanitization (`secure_filename`), extension allowlisting, and a configurable 25 MB request payload ceiling (`MAX_UPLOAD_MB`).
- **Observability**: Exposes `GET /health` for Docker and orchestrator readiness probes.
- **Privacy**: Local Ollama mode keeps all documents, embeddings, and prompts entirely within private infrastructure with zero third-party API calls.
