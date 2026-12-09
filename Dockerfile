# syntax=docker/dockerfile:1
# SciCheck — API + demo page in one image.
#   docker build -t scicheck .
#   docker run -p 8000:8000 scicheck                       # offline rule verifier
#   docker run -p 8000:8000 -e SCICHECK_PROVIDER=deepseek -e SCICHECK_API_KEY=sk-... scicheck
#
# Two stages: the builder installs dependencies, downloads the corpus and the
# embedding model and pre-computes the corpus vectors, so the final image starts
# in seconds and needs no network access at runtime (except the optional LLM API).

# ---------- stage 1: dependencies, data, model, index ----------
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.hf

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# CPU-only torch keeps the image small (no CUDA libraries)
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

WORKDIR /app
COPY src ./src
COPY scripts ./scripts
COPY data ./data

# Full SciFact corpus (5,183 abstracts): use the local copy if present, else download
RUN test -f data/full/corpus.jsonl || python scripts/build_full.py

# Bake the embedding model and the corpus vectors into the image
RUN python -c "from scicheck.pipeline import Pipeline; \
p = Pipeline.load('data/full/corpus.jsonl', retriever='dense'); \
print('indexed', len(p.docs), 'documents with', p.retriever_info())"

# ---------- stage 2: runtime ----------
FROM python:3.11-slim

LABEL org.opencontainers.image.title="SciCheck" \
      org.opencontainers.image.description="Evidence-grounded scientific claim verification: hybrid retrieval + citation-validated LLM agent" \
      org.opencontainers.image.source="https://github.com/PengCheng-cloud/scicheck" \
      org.opencontainers.image.licenses="MIT"

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    SCICHECK_CORPUS=/app/data/full/corpus.jsonl \
    SCICHECK_CACHE_DIR=/app/.cache/embeddings \
    PORT=8000

# Run as an unprivileged user
RUN useradd --create-home --uid 1000 scicheck
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder --chown=scicheck:scicheck /app /app
USER scicheck

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"

# One worker: the index lives in process memory and the rate limiter is in-process
CMD ["sh", "-c", "exec uvicorn scicheck.api:app --host 0.0.0.0 --port ${PORT} --log-level info"]
