FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=5000

WORKDIR /app

# Install minimal system dependencies (OCR + healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy application source
COPY *.py ./
COPY templates ./templates
COPY sample_docs ./sample_docs
COPY env.example ./

# Create runtime directories and switch to a non-root user
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/input_files /app/db /app/output \
    && cp /app/sample_docs/ai_rag_architecture_guide.md /app/input_files/ \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://localhost:5000/health || exit 1

# Single worker + 4 threads keeps embedded ChromaDB SQLite and session memory consistent
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--timeout", "120", "--bind", "0.0.0.0:5000", "qa_web:app"]
