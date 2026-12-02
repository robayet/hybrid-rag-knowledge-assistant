#!/usr/bin/env python3
"""
Production-Ready Web GUI for Document Q&A & Hybrid RAG System.
Supports multi-turn conversation memory, dual-mode querying (ChromaDB RAG and
Direct File Context), session isolation, file upload validation, and health checks.
"""

import os
import secrets
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from datetime import datetime
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from flask import Flask, has_request_context, jsonify, render_template, request, session
from werkzeug.utils import secure_filename

# Import application modules
from file_qa import (
    LLMClient,
    ask_question,
    download_confluence_content,
    get_local_file_paths,
    load_config,
    organize_qa_context,
    setup_logging,
)
from pdf_processor import PDFProcessor

# Load environment variables
load_dotenv()

START_TIME = time.time()
ALLOWED_UPLOAD_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tiff",
}
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_SESSIONS = int(os.getenv("MAX_WEB_SESSIONS", "200"))

app = Flask(__name__)
app.config["SECRET_KEY"] = (
    os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# Setup logging
logger = setup_logging()

# Resolve input folder from configuration
_initial_config = load_config()
input_folder = _initial_config.get("input_folder", "input_files")
if not os.path.isabs(input_folder):
    input_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), input_folder)

max_history_turns = int(os.getenv("FILE_QA_MAX_HISTORY_TURNS", "10"))
os.makedirs(input_folder, exist_ok=True)

# Optionally seed sample document when starting with an empty input folder (e.g. Docker demo)
if os.getenv("AUTO_SEED_SAMPLE_DOC", "false").lower() == "true" and not get_local_file_paths(
    input_folder
):
    _sample_doc = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "sample_docs",
        "ai_rag_architecture_guide.md",
    )
    if os.path.isfile(_sample_doc):
        shutil.copy2(_sample_doc, os.path.join(input_folder, os.path.basename(_sample_doc)))

# Thread-safe per-session state store (bounded LRU to prevent unbounded memory growth)
_state_lock = threading.Lock()
_sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
_llm_client_cache: Dict[str, LLMClient] = {}
_rag_system: Optional[Any] = None


def _get_session_id() -> str:
    """Return a stable session ID for the active HTTP session (or default in direct calls)."""
    if not has_request_context():
        return "default"
    sid = session.get("sid")
    if not sid:
        sid = str(uuid.uuid4())
        session["sid"] = sid
    return sid


def _get_session_state() -> Dict[str, Any]:
    """Retrieve or initialize thread-safe state for the current user session."""
    sid = _get_session_id()
    with _state_lock:
        if sid in _sessions:
            _sessions.move_to_end(sid)
            return _sessions[sid]

        state = {
            "context_data": None,
            "selected_files": [],
            "conversation_history": [],
        }
        _sessions[sid] = state
        while len(_sessions) > MAX_SESSIONS:
            _sessions.popitem(last=False)
        return state


def _get_llm_client(
    provider: Optional[str] = None, model_name: Optional[str] = None
) -> LLMClient:
    """Return a cached LLMClient for the requested provider/model combination."""
    cache_key = f"{provider or ''}:{model_name or ''}"
    with _state_lock:
        if cache_key not in _llm_client_cache:
            _llm_client_cache[cache_key] = LLMClient(
                provider=provider or None, model_name=model_name or None
            )
        return _llm_client_cache[cache_key]


def _get_rag_system():
    """Lazily initialize and cache the RAGSystem instance."""
    global _rag_system
    with _state_lock:
        if _rag_system is None:
            from rag_system import RAGSystem

            _rag_system = RAGSystem()
        return _rag_system


def _is_allowed_filename(filename: str) -> bool:
    """Check whether an uploaded filename has an allowed extension."""
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_UPLOAD_EXTENSIONS


@app.errorhandler(413)
def handle_file_too_large(_error):
    """Return clean JSON when an upload exceeds MAX_CONTENT_LENGTH."""
    return (
        jsonify(
            {
                "success": False,
                "error": f"Upload exceeds maximum allowed size of {MAX_UPLOAD_MB} MB.",
            }
        ),
        413,
    )


@app.errorhandler(500)
def handle_internal_error(error):
    """Return clean JSON for unexpected server errors."""
    logger.exception("Unhandled server error: %s", error)
    return jsonify({"success": False, "error": "Internal server error"}), 500


@app.route("/")
def index():
    """Main web UI page."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Production health check endpoint for containers and load balancers."""
    provider = os.getenv("FILE_QA_LLM_PROVIDER", "ollama").lower()
    default_model = (
        os.getenv("FILE_QA_MODEL_GEMINI") or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        if provider == "gemini"
        else os.getenv("FILE_QA_MODEL_OLLAMA")
        or os.getenv("OLLAMA_MODEL", "deepseek-r1:latest")
    )
    persist_dir = os.getenv("PERSIST_DIRECTORY", "db")
    if not os.path.isabs(persist_dir):
        persist_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), persist_dir)

    vector_db_ready = os.path.isdir(persist_dir) and bool(os.listdir(persist_dir))
    return jsonify(
        {
            "status": "ok",
            "uptime_seconds": round(time.time() - START_TIME, 2),
            "provider": provider,
            "default_model": default_model,
            "input_files_count": len(get_local_file_paths(input_folder)),
            "vector_db_ready": vector_db_ready,
        }
    )


@app.route("/api/config")
def get_config():
    """Return active LLM provider, default model, and session metadata."""
    state = _get_session_state()
    provider = os.getenv("FILE_QA_LLM_PROVIDER", "ollama").lower()
    if provider == "gemini":
        default_model = os.getenv("FILE_QA_MODEL_GEMINI") or os.getenv(
            "GEMINI_MODEL", "gemini-1.5-flash"
        )
    else:
        default_model = os.getenv("FILE_QA_MODEL_OLLAMA") or os.getenv(
            "OLLAMA_MODEL", "deepseek-r1:latest"
        )

    rag_provider = os.getenv("RAG_LLM_PROVIDER", provider).lower()
    rag_model = (
        os.getenv("RAG_GENERATION_MODEL_GEMINI") or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
        if rag_provider == "gemini"
        else os.getenv("RAG_GENERATION_MODEL_OLLAMA")
        or os.getenv("OLLAMA_MODEL", "deepseek-r1:latest")
    )

    return jsonify(
        {
            "success": True,
            "provider": provider,
            "default_model": default_model,
            "rag_provider": rag_provider,
            "rag_model": rag_model,
            "max_history_turns": max_history_turns,
            "max_upload_mb": MAX_UPLOAD_MB,
            "selected_files": state["selected_files"],
            "context_loaded": bool(
                state["context_data"] and state["context_data"].get("files")
            ),
        }
    )


@app.route("/api/files")
def get_files():
    """Get list of available local files."""
    try:
        file_paths = get_local_file_paths(input_folder)
        files = []
        for file_path in sorted(file_paths):
            filename = os.path.basename(file_path)
            rel_path = os.path.relpath(file_path, input_folder)
            size = os.path.getsize(file_path)
            files.append(
                {
                    "name": filename,
                    "rel_path": rel_path,
                    "path": file_path,
                    "size": size,
                    "size_formatted": format_file_size(size),
                }
            )
        return jsonify({"success": True, "files": files})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})


@app.route("/api/upload", methods=["POST"])
def upload_files():
    """Upload allowed document files to input_folder."""
    try:
        uploaded_files = request.files.getlist("files")
        uploaded_count = 0
        rejected: List[str] = []

        for file in uploaded_files:
            if not file.filename:
                continue
            filename = secure_filename(file.filename)
            if not filename or not _is_allowed_filename(filename):
                rejected.append(file.filename)
                continue
            file_path = os.path.join(input_folder, filename)
            file.save(file_path)
            uploaded_count += 1

        if uploaded_count == 0 and rejected:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": f"Unsupported file type(s): {', '.join(rejected)}",
                    }
                ),
                400,
            )

        msg = f"Uploaded {uploaded_count} file(s)"
        if rejected:
            msg += f" (skipped unsupported: {', '.join(rejected)})"

        return jsonify(
            {
                "success": True,
                "message": msg,
                "uploaded_count": uploaded_count,
                "rejected": rejected,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/download-confluence", methods=["POST"])
def download_confluence():
    """Download Confluence pages into input_folder in the background."""
    try:
        data = request.get_json(silent=True) or {}
        urls = [u.strip() for u in data.get("urls", []) if u and u.strip()]

        if not urls:
            return jsonify({"success": False, "error": "No URLs provided"}), 400

        config = load_config()
        if not all(
            [
                config.get("confluence_url"),
                config.get("confluence_username"),
                config.get("confluence_api_token"),
            ]
        ):
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "Confluence credentials not configured in .env (CONFLUENCE_URL, CONFLUENCE_USERNAME, CONFLUENCE_API_TOKEN)",
                    }
                ),
                400,
            )

        def download_thread():
            try:
                downloaded_files = download_confluence_content(
                    urls, config, input_folder
                )
                logger.info("Downloaded %d Confluence page(s)", len(downloaded_files))
            except Exception as e:
                logger.error("Download failed: %s", e)

        thread = threading.Thread(target=download_thread, daemon=True)
        thread.start()

        return jsonify(
            {
                "success": True,
                "message": f"Started download of {len(urls)} Confluence URL(s)",
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/process-files", methods=["POST"])
def process_files():
    """Process selected files to build structured Direct-File Q&A context for this session."""
    state = _get_session_state()

    try:
        data = request.get_json(silent=True) or {}
        requested_files = set(data.get("files", []))

        if not requested_files:
            return jsonify({"success": False, "error": "No files selected"}), 400

        file_paths = get_local_file_paths(input_folder)
        selected_file_paths = []

        for file_path in file_paths:
            rel_path = os.path.relpath(file_path, input_folder)
            if (
                rel_path in requested_files
                or os.path.basename(file_path) in requested_files
            ):
                selected_file_paths.append(file_path)

        if not selected_file_paths:
            return jsonify({"success": False, "error": "Selected files not found"}), 404

        pdf_processor = PDFProcessor()
        organized = organize_qa_context(selected_file_paths, pdf_processor)

        total_chars = sum(len(text) for text in organized.get("files", {}).values())
        if total_chars == 0:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "No text was extracted from the selected files",
                    }
                ),
                400,
            )

        state["context_data"] = organized
        state["selected_files"] = [
            os.path.relpath(p, input_folder) for p in selected_file_paths
        ]

        return jsonify(
            {
                "success": True,
                "message": f"Processed {len(selected_file_paths)} file(s) ({total_chars:,} characters)",
                "file_count": len(selected_file_paths),
                "context_length": total_chars,
            }
        )
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/ingest", methods=["POST"])
def ingest_to_vector_db():
    """Index files from input_folder into ChromaDB for RAG vector search."""
    global _rag_system
    try:
        from document_ingestion import DocumentIngestion

        ingestion = DocumentIngestion(input_folder=input_folder)
        vectorstore = ingestion.process_documents()

        if not vectorstore:
            return (
                jsonify(
                    {
                        "success": False,
                        "error": "No documents were indexed. Ensure files exist in input_files/ and Ollama embedding service is running.",
                    }
                ),
                400,
            )

        # Reset cached RAG instance so it picks up fresh collection state
        with _state_lock:
            _rag_system = None

        return jsonify(
            {
                "success": True,
                "message": "Documents indexed into ChromaDB vector store. Ready for RAG search!",
            }
        )
    except Exception as e:
        logger.error("Vector DB ingestion failed: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/ask", methods=["POST"])
def ask():
    """Ask a question using either RAG vector search or Direct File Context with multi-turn memory."""
    state = _get_session_state()

    try:
        data = request.get_json(silent=True) or {}
        question = data.get("question", "").strip()
        mode = (data.get("mode") or "file").strip().lower()
        model = (data.get("model") or "").strip() or None
        provider = (data.get("provider") or "").strip() or None

        if not question:
            return jsonify({"success": False, "error": "No question provided"}), 400

        history = state["conversation_history"]
        sources: List[Dict[str, Any]] = []

        if mode == "rag":
            rag = _get_rag_system()
            result = rag.rag_query(
                question,
                model=model,
                conversation_history=history,
                remember=False,
            )
            if result.get("metadata", {}).get("error"):
                return (
                    jsonify({"success": False, "error": result["answer"]}),
                    500,
                )
            answer = result["answer"]
            sources = [
                {
                    "source": s.get("source", "unknown"),
                    "similarity": round(float(s.get("similarity", 0.0)), 3),
                }
                for s in result.get("sources", [])
            ]
        else:
            context_data = state["context_data"]
            if not context_data or not context_data.get("files"):
                return (
                    jsonify(
                        {
                            "success": False,
                            "error": "No documents processed. Please select and process files first, or switch to RAG mode.",
                        }
                    ),
                    400,
                )

            llm_client = _get_llm_client(provider=provider, model_name=model)
            answer = ask_question(
                context_data,
                question,
                llm_client=llm_client,
                conversation_history=history,
                max_history_turns=max_history_turns,
            )
            if answer.startswith("Error asking question:"):
                return jsonify({"success": False, "error": answer}), 500

        conversation_entry = {
            "question": question,
            "answer": answer,
            "mode": mode,
            "sources": sources,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        history.append(conversation_entry)

        return jsonify(
            {
                "success": True,
                "answer": answer,
                "mode": mode,
                "sources": sources,
                "conversation": history,
                "turns_in_memory": len(history),
            }
        )
    except Exception as e:
        logger.error("Error handling /api/ask: %s", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route("/api/conversation")
def get_conversation():
    """Get conversation history for the current session."""
    state = _get_session_state()
    history = state["conversation_history"]
    return jsonify(
        {
            "success": True,
            "conversation": history,
            "turns_in_memory": len(history),
        }
    )


@app.route("/api/clear-conversation", methods=["POST"])
def clear_conversation():
    """Clear conversation history for the current session."""
    state = _get_session_state()
    state["conversation_history"] = []
    return jsonify(
        {
            "success": True,
            "message": "Conversation cleared",
            "turns_in_memory": 0,
        }
    )


def format_file_size(size_bytes: int) -> str:
    """Format file size in human readable format."""
    if size_bytes == 0:
        return "0B"
    size_names = ["B", "KB", "MB", "GB"]
    i = 0
    size = float(size_bytes)
    while size >= 1024 and i < len(size_names) - 1:
        size /= 1024.0
        i += 1
    return f"{size:.1f}{size_names[i]}"


if __name__ == "__main__":
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "5000"))
    print("🌐 Starting Document Q&A & Hybrid RAG Web Interface...")
    print(f"📱 Open your browser and go to: http://{host}:{port}")
    print(f"💬 Multi-turn chat memory enabled (last {max_history_turns} turns per session)")
    print("=" * 60)

    app.run(debug=False, host=host, port=port)
