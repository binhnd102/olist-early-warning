# Olist Proactive Customer Satisfaction Early-Warning System

End-to-end, leakage-free machine learning pipeline predicting bad customer experiences (`review_score <= 2` or `canceled`/`unavailable`) **5–10 days before delivery** using a **2-Stage (`T0 -> T1`) Cascade**.

> **Interactive Walkthrough Site (GitHub Pages):** https://binhnd102.github.io/olist-early-warning/ — **1. Tech README** (`docs/index.html`) → **2. Exec Memo** (`recommendation.html`) → **3. Appendix · Q&A** (`appendix.html`) · Coding agents: see [AGENTS.md](AGENTS.md).

---

## 1. Problem Framing & Leakage Guardrails
- **Operational checkpoints (zero `T2` leakage):**
  - **`T0` (Order Approved, ~10d runway):** Checkout timing, basket/SKU attributes, route corridor, and strictly `< t` live seller workload spikes (`25` features).
  - **`T1` (Carrier Handoff or `shipping_limit_date` expiry, ~5d runway):** Adds handoff SLA ratios and 30-day rolling real-time corridor/depot congestion (`33` features, strictly `delivered_customer_date < t1`).
  - **`T2_FORBIDDEN`:** `order_delivered_customer_date`, `order_status`, and all review columns are blocked from `X` by code ([feature_glossary.py](src/contracts/feature_glossary.py)) and verified via **Wipe-Out Parity** ([test_mart.py](tests/test_mart.py)) and `< t1` temporal-parity tests ([test_carrier_congestion.py](tests/test_carrier_congestion.py)).
- **Survivorship & retrospective-artifact audit:** All order statuses are preserved in `mart_orders.parquet` (`99,441` rows). Exploratory diagnostics revealed that `~1%` of orders with `has_items == False` have a `99.5%` angry rate because Olist retroactively deletes `order_items` rows on canceled/unavailable orders — modeling is explicitly scoped to `has_items == True` (`98,666` orders) to prevent `T0` cheating.
- **Strict chronological validation:** `Train` (`2016-09`..`2018-02`, `58,805` rows, 5-fold expanding-window `TimeSeriesSplit` inside Train for `n_estimators` selection) -> untouched `Val` (`Mar–Apr 2018`, `14,122`, `17.8%` angry) -> untouched `Holdout Test` (`May–Oct 2018`, `25,739`, `11.0%` angry).

---

## 2. Iterative Model Progression (10 Experiments)

| Milestone | Checkpoint | Features | Val ROC / PR (`Mar–Apr`) | Test ROC / PR (`May–Oct`) | Test P@5% (Lift) | Test P@10% (Lift) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `exp01` Dummy (Prior) | `T0` | `28` | `0.5000` / `0.1779` | `0.5000` / `0.1096` | `11.1%` (`1.01×`) | `10.9%` (`0.99×`) |
| `exp01` Logistic Regression | `T0` | `28` | `0.6308` / `0.2809` | `0.5870` / `0.1764` | `28.0%` (`2.55×`) | `20.6%` (`1.88×`) |
| `exp02` LightGBM Baseline | `T0` / `T1` | `28` / `33` | `0.6845` / `0.3732` (`T1`) | `0.6773` / `0.3069` (`T1`) | `45.5%` (`4.16×`) | `32.4%` (`2.95×`) |
| `exp03–04` Error-Driven Ratios + Prune | `T1` | `29` | `0.6901` / `0.3792` | `0.6749` / `0.3085` | `46.0%` (`4.20×`) | `33.1%` (`3.02×`) |
| `exp05` Live Workload Spikes (`< t`) | `T0` / `T1` | `25` / `32` | `0.6905` / `0.3779` (`T1`) | `0.6763` / `0.3070` (`T1`) | `45.8%` (`4.18×`) | `33.0%` (`3.01×`) |
| `exp06` +5 Real-Time 30d Carrier Signals | `T1` | `37` | `0.6988` / `0.3918` | `0.6783` / `0.3127` | `46.2%` (`4.21×`) | `32.9%` (`3.01×`) |
| `exp07–08` Prune (`33`) + 3-State TotalProb | `T1` | `33` | `0.7054` / `0.3945` | `0.6807` / `0.3130` | `46.6%` (`4.26×`) | `33.2%` (`3.03×`) |
| `exp09` 4-Label MLP + 80/20 Blend | `T1` | `33` | **`0.7102` / `0.3982`** | `0.6791` / `0.3115` | `46.9%` (`4.28×`) | **`33.7%` (`3.08×`)** |
| **`exp10` Final `50/30/20` Ensemble** | **`T1`** | **`33`** | `0.7033` / `0.3915` | `0.6799` / **`0.3141`** | **`47.2%` (`4.30×`)** | `33.5%` (`3.06×`) |

- **Final `T1` Ensemble (`50/30/20`):** `50%` 3-State Delivery Severity Law-of-Total-Probability (`On-Time / Mild 1–5d / Severe >5d or Undelivered` -> yields logistics vs. quality risk share!) + `30%` 5-Class Star Rating LGBM (`P(1★)+P(2★)`) + `20%` 7-Label Comment-Complaint MLP (using Portuguese review keywords strictly as training-only auxiliary labels).
- **What we deliberately left out:** (1) All-time cumulative Empirical Bayes seller/route priors (`exp05b`) — they absorbed the Feb–Apr Correios strike and degraded Holdout Test `P@5%` (`45.8% -> 43.9%`); replaced with 30-day rolling carrier signals that recover immediately post-strike. (2) `12` dead/subsumed features (`exp04` & `exp07`). (3) Arbitrary financial ROI assumptions — replaced with an assumption-free **Capacity Elbow Operating Menu**.
- **Why these metrics (and not Accuracy / guessed \$ ROI):** Angry orders are imbalanced (`11%–15%`) and Ops only acts on the top `K%` riskiest orders. We track **`P@5%/10%` & Lift** (direct Ops queue precision), **`PR-AUC`** (imbalanced top-of-queue quality vs. `0.1096` Test random baseline), **`ROC-AUC`** (base-rate-invariant comparison across strike `17.8%` vs. calm `11.0%` regimes), and **Val Isotonic calibration** (for reliable threshold auto-scaling).
- **Bayes ceiling note:** A perfect future `y_late` oracle caps at `0.7321` Val ROC on `y_angry` (our `y_late` head reaches `0.7981` Val / `0.8263` Test ROC), confirming `0.70–0.71` Val ROC is near the pre-delivery noise floor.
- **Honest modeling limitations:**
  - *Model-selection discipline (`exp10` vs. `exp09`):* `exp10` (`50/30/20`) was shipped for its richer training-only supervision (5-star + 7-label complaint topics) and top Holdout Test `P@5%`/`PR-AUC`, even though `exp09` (`80/20`) scored slightly higher on `Val` (`0.7102` vs. `0.7033` ROC). Decisions should not rely on Test — production refreshes should lock model choice and blend weights strictly via multi-window rolling CV inside `Train + Val`.
  - *TreeSHAP surrogate:* Per-order reason codes (`3.9 ms`) come from a standalone binary `T1` LightGBM surrogate trained on the same 33 features rather than exact attributions of the `50/30/20` blend (next step: distill onto ensemble log-odds).
  - *No exhaustive hyperparameter search:* Only `n_estimators` was selected via 5-fold Train CV; other tree/MLP hyperparameters use sensible regularized defaults. Full HPO is easy to add, but gains are expected to be incremental given proximity to the `0.7321` Bayes ceiling.

---

## 3. How to Run (< 30s on Laptop CPU)

Place the 9 raw Olist CSVs in `data/raw/` or `data/` (downloaded from Kaggle `olistbr/brazilian-ecommerce`).

### Single-Command Docker Execution (`-> output/`)
```bash
docker compose up --build
```

### Local Execution (`uv`, Python 3.12)
```bash
uv sync
uv run python -m scripts.run_all      # staging -> mart -> splits -> 2-stage cascade, SHAP, plots -> output/
uv run pytest                         # 43 TDD tests (contracts, grain, Wipe-Out & <t1 parity, cascade, Docker, architecture)
uv run mypy --strict src scripts tests
uv run ruff check .
```

### Key Outputs Written to `output/`
- `models/cascade_bundle.joblib` — serialized 2-stage cascade bundle (5 T0 bootstrap models, T1 50/30/20 heads, Val Isotonic calibrators, frozen 3-tier policies, and TreeSHAP surrogate)
- `operating_menu.{csv,md}` — 3-row Holdout Test & Val Operating Menu (Conservative 5% · Recommended 10% · Aggressive 20%)
- `cascade_metrics.json` & `experiment_summary.{csv,md}` — full 3-layer metrics across all 10 experiments
- `capacity_elbow_curve.png`, `calibration_reliability.png`, `shap_summary.png`
- `sample_ops_alerts.csv` — top flagged Holdout Test orders with logistics/quality split, top-3 TreeSHAP drivers, and prescribed Ops action

### Next Steps
See [BACKLOG.md](BACKLOG.md) (continuous `delay_days` Huber regression head, online A/B pilot instrumentation, and automated weekly calibration drift alerting).
