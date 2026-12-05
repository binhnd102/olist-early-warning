# Olist Early-Warning System — Technical Overview

> **Status:** Initial project scaffold (`chore/scaffold`).

## Overview
Proactive 2-stage (`T0` Order Approved -> `T1` Carrier Handoff) early-warning pipeline for Olist Marketplace Operations, designed to flag orders at risk of a poor experience (`review_score <= 2` or undelivered/canceled) before customer delivery (`T2` strictly excluded).

## Repository Layout
```text
├── data/
│   ├── raw/                  # 9 immutable Olist CSVs (gitignored)
│   ├── staging/              # One-off cleaned & deduplicated Parquet tables
│   └── mart/                 # Order-grain mart + time-safe seller priors
├── src/                      # Shared library (strict typing, contracts, features, models)
│   ├── contracts/            # Feature glossary contract, custom exceptions, protocols
│   ├── data/                 # raw_to_staging & staging_to_mart builders
│   ├── features/             # Pluggable FeatureBuilder modules (event-time, EB priors)
│   ├── models/               # Training, calibration, uncertainty, SHAP explanations
│   └── evaluation/           # Capacity elbow policy, 3-layer metrics, plots
├── scripts/                  # Thin runnable CLI entrypoints
├── analysis/                 # Exploratory data checks (1 folder per analysis)
├── experiments/              # Model & feature progression (writes results.json)
├── tests/                    # pytest TDD suite
└── output/                   # Final reproducible artefacts (regenerated via Docker)
```

## Quickstart

### Local Development (`uv`)
```bash
uv sync
uv run pytest
uv run mypy --strict src scripts tests
uv run ruff check .
```

### Single-Command Docker Execution
Place the 9 raw Olist CSVs in `data/raw/`, then run:
```bash
docker compose up --build
```
