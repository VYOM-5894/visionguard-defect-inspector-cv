FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UV_LINK_MODE=copy VISIONGUARD_ARTIFACT_DIR=/app/artifacts
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY configs ./configs
COPY src ./src
RUN uv sync --frozen --no-dev && uv run python -m cv_classifier.train && uv run python -m cv_classifier.export_onnx

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD curl -fsS http://127.0.0.1:8000/ready || exit 1
CMD ["sh", "-c", "uv run --no-sync uvicorn cv_classifier.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
