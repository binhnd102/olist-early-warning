FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.17 /uv /uvx /bin/

WORKDIR /app

# Pre-install dependencies from lockfile for fast layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

COPY scripts ./scripts
COPY analysis ./analysis
COPY experiments ./experiments

CMD ["uv", "run", "--no-dev", "python", "-m", "scripts.run_all"]
