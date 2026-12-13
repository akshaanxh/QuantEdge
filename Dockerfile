FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

COPY pyproject.toml README.md ./
COPY config ./config
COPY src ./src
COPY frontend ./frontend
COPY data/sample ./data/sample

RUN uv sync --no-dev && uv run --no-sync python -c "from quantedge.api.main import precompute_defaults; precompute_defaults()"

EXPOSE 8000

CMD ["sh", "-c", "uv run --no-sync uvicorn quantedge.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
