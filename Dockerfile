# syntax=docker/dockerfile:1
FROM python:3.11-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --prefix=/install ".[api,milvus,redis,postgres,parsers]"

FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    RAG_CONFIG_FILE=/app/configs/config.yaml
RUN useradd --system --uid 10001 --home-dir /app rag \
    && mkdir -p /app/data/uploads \
    && chown -R rag:rag /app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY --chown=rag:rag configs ./configs
USER rag
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=3s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/health/live', timeout=2)" || exit 1
CMD ["rag-cli", "serve", "--host", "0.0.0.0", "--port", "8080", "--workers", "2"]
