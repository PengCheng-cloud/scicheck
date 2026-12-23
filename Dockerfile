# One image for a laptop, a server and AWS Lambda.
#   docker build -t scicheck .
#   docker run -p 8000:8000 -e SCICHECK_API_KEY=... scicheck

# ---- stage 1: packages, SciFact library, embedding model, vectors ----
FROM python:3.14-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app/src HF_HOME=/app/.hf \
    SCICHECK_CACHE_DIR=/app/.cache/embeddings
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY constraints.txt requirements.txt ./
# The extra index has torch without GPU libraries, which keeps the image small.
RUN pip install -r requirements.txt -c constraints.txt --extra-index-url https://download.pytorch.org/whl/cpu
# First only the files that make the library and its vectors. So a change of the page or the agent does not
# encode about 46,000 sentences again. This step takes minutes; to leave some processor cores free:
#   docker build --build-arg OMP_NUM_THREADS=3 -t scicheck .
ARG OMP_NUM_THREADS
COPY scripts/build_full.py ./scripts/
COPY src/scicheck/__init__.py src/scicheck/config.py src/scicheck/corpus.py src/scicheck/tokenize.py src/scicheck/bm25.py \
     src/scicheck/hybrid.py src/scicheck/dense.py src/scicheck/pipeline.py ./src/scicheck/
RUN python scripts/build_full.py \
 && python -c "from scicheck.pipeline import Pipeline; Pipeline.load().prepare_sentences()"
COPY scripts ./scripts
COPY src ./src

# ---- stage 2: only what is needed to run ----
FROM python:3.14-slim
LABEL org.opencontainers.image.title="SciCheck" \
      org.opencontainers.image.source="https://github.com/PengCheng-cloud/scicheck" \
      org.opencontainers.image.licenses="MIT"
# Lets the same web server run inside AWS Lambda. Does nothing outside Lambda.
COPY --from=public.ecr.aws/awsguru/aws-lambda-adapter:1.1.0 /lambda-adapter /opt/extensions/lambda-adapter
ENV PATH=/opt/venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/app/.hf HF_HUB_OFFLINE=1 SCICHECK_CACHE_DIR=/app/.cache/embeddings \
    PORT=8000 AWS_LWA_PORT=8000 AWS_LWA_READINESS_CHECK_PATH=/health AWS_LWA_ASYNC_INIT=true
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /app /app
RUN chmod -R a+rX /app && useradd --uid 1000 scicheck
USER scicheck
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ['PORT'], timeout=4)"
CMD ["sh", "-c", "exec uvicorn scicheck.api:app --host 0.0.0.0 --port ${PORT} --no-access-log"]
