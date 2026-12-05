FROM python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEN_LLM_GATEWAY_HOST=0.0.0.0 \
    DEN_LLM_GATEWAY_PORT=8091

RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --create-home --shell /usr/sbin/nologin appuser

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY contracts ./contracts
COPY api-manifest.yaml ./

RUN pip install --no-cache-dir uv==0.12.19 \
    && uv export --frozen --no-dev --no-emit-project --format requirements-txt -o /tmp/requirements.txt \
    && uv pip install --system --no-cache --require-hashes -r /tmp/requirements.txt \
    && uv pip install --system --no-cache --no-deps . \
    && rm -f /tmp/requirements.txt \
    && mkdir -p /app/.runtime \
    && chown -R appuser:appgroup /app

USER 10001:10001

EXPOSE 8091

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8091/health').read()"]

CMD ["uvicorn", "den_llm_gateway.app:app", "--host", "0.0.0.0", "--port", "8091"]
