FROM python:3.12-slim

# LightGBM on Linux requires libgomp1 (OpenMP runtime)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# 1. Cache third-party dependencies from lockfile
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2. Copy application code and install local package
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

COPY scripts ./scripts
COPY analysis ./analysis
COPY experiments ./experiments

RUN mkdir -p /app/data /app/output

CMD ["python", "-m", "scripts.run_all"]
