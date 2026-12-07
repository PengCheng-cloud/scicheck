# SciCheck API image
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    SCICHECK_CORPUS=/app/data/full/corpus.jsonl

# CPU-only torch keeps the image small (no CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY scripts ./scripts
COPY data ./data
# Build the full corpus if it was not copied in (downloads SciFact, ~3 MB)
RUN test -f data/full/corpus.jsonl || python scripts/build_full.py

EXPOSE 8000
# LLM mode is optional: pass -e SCICHECK_PROVIDER=deepseek -e SCICHECK_API_KEY=...
CMD ["uvicorn", "scicheck.api:app", "--host", "0.0.0.0", "--port", "8000"]
