FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

ENV LOKY_MAX_CPU_COUNT=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY config ./config
COPY src ./src
COPY frontend ./frontend
COPY data/sample ./data/sample

RUN uv sync --no-dev --frozen

EXPOSE 8000

CMD ["sh", "-c", "/app/.venv/bin/uvicorn quantedge.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
