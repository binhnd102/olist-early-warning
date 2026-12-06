# AGENTS.md — Quick-Start & Verification Guide for Coding Agents

This repository implements a leakage-free, 2-stage (`T0 -> T1`) early-warning system for Olist customer satisfaction. Use this guide to run, verify, or inspect the project cleanly.

---

## 1. Prerequisites & Raw Data Setup

Download the 9 CSVs from Kaggle (`olistbr/brazilian-ecommerce`) and place them in **`data/raw/`** (or directly in **`data/`** — `scripts/run_all.py` auto-detects both):
- `olist_orders_dataset.csv`, `olist_order_items_dataset.csv`, `olist_order_payments_dataset.csv`, `olist_order_reviews_dataset.csv`, `olist_products_dataset.csv`, `olist_sellers_dataset.csv`, `olist_customers_dataset.csv`, `olist_geolocation_dataset.csv`, `product_category_name_translation.csv`.

---

## 2. How to Run End-to-End (~20s on CPU, No GPU Required)

### Option A — Docker (Recommended)
```bash
docker compose up --build --exit-code-from pipeline
```

### Option B — Local Python 3.12 (`uv`)
```bash
uv sync
uv run python -m scripts.run_all
```

Both commands execute the full pipeline (`staging -> mart -> splits -> 2-stage cascade, TreeSHAP, plots, model export -> reports`) and write all artefacts to `output/`.

---

## 3. How to Verify Correctness

### Quality Gates (Run Locally with `uv`)
```bash
uv run pytest                          # Expect: 43 passed
uv run mypy --strict src scripts tests # Expect: 0 issues
uv run ruff check .                    # Expect: All checks passed
```

### Expected Deterministic Outputs in `output/`
- `output/models/cascade_bundle.joblib` (~3.1 MB — 5 T0 bootstrap LGBMs, T1 50/30/20 heads, Val Isotonic calibrators, 3 frozen policies, TreeSHAP surrogate)
- `output/operating_menu.{md,csv}` & `output/cascade_metrics.json`:
  - `T0 Bootstrap` Val / Test ROC-AUC: **`0.6533` / `0.6117`**
  - `T1 50/30/20` Val / Test ROC-AUC: **`0.7033` / `0.6799`**
  - Holdout Test Operating Menu (frozen Val thresholds, `N = 25,739`, base `10.96%`):
    - **Conservative (Top 5%):** `4.2%` flagged (`T0=590, T1=482`), **`49.4%`** prec (**`4.51×`**), `530` TP
    - **Recommended Elbow (Top 10%):** `7.4%` flagged (`T0=823, T1=1,085`), **`39.1%`** prec (**`3.57×`**), `746` TP
    - **Aggressive (Top 20%):** `14.0%` flagged (`T0=1,147, T1=2,450`), **`28.2%`** prec (**`2.57×`**), `1,013` TP
- `output/sample_ops_alerts.csv`, `output/ops_inference_examples.{md,csv}`, `output/experiment_summary.{md,csv}`
- `output/capacity_elbow_curve.png`, `output/calibration_reliability.png`, `output/shap_summary.png`

---

## 4. Repository Map & Guardrails

- `src/` — Self-contained production code (`contracts/`, `data/`, `features/`, `models/heads.py`, `models/cascade.py`, `models/predict.py`, `evaluation/`). **Invariant:** `src/` never imports from `experiments/` (enforced by `tests/test_architecture.py`), and `T2_FORBIDDEN` columns never enter `X` (enforced by `src/contracts/feature_glossary.py` + `tests/test_mart.py`).
- `scripts/` — CLI entrypoints (`run_all.py`, `run_staging.py`, `run_mart.py`, `run_splits.py`, `run_cascade.py`, `collect_reports.py`).
- `experiments/` — Reproducible chronological log (`exp01`–`exp10`) showing how each modeling decision was validated.
- `RECOMMENDATION.md` & `README.md` — Stakeholder memo and technical overview (also published interactively in `docs/` via GitHub Pages).
- Never commit `data/` or `output/` (both are gitignored).
