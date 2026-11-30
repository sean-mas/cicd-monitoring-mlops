# One image for three services: MLflow server, prediction API and drift monitor.
# Sharing it keeps the MLflow client and server on exactly the same version.
FROM ghcr.io/astral-sh/uv:0.13.5 AS uv
FROM python:3.13.17-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app

WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH" \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    PYTHONWARNINGS=ignore::SyntaxWarning

COPY --from=uv /uv /uvx /bin/

# Dependencies first: this layer is reused until uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

# Then the code. No model inside: the API and the monitor pull the
# @production model and its reference data from MLflow at startup.
COPY src ./src
COPY app ./app
COPY monitor ./monitor
COPY params.yaml ./
RUN uv sync --locked --no-dev --no-cache

USER app
EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
