# Modeling & Feature Engineering Backlog

- [x] **3-State Delivery Severity Head (`0`: On-Time, `1`: Mild Late `1–5d`, `2`: Severe Late `>5d` or Undelivered):** Validated in `exp08_severity_3state_decomp` (`Val PR 0.3945 / ROC 0.7054`, `50/50` Test `ROC 0.6807 / P@5% 46.6% [4.26×]`).
- [ ] **Continuous `delay_days` Regression Head:** Predict `actual_delivery_date - estimated_delivery_date` (Huber/L1 loss) to surface concrete ETA overrun estimates for Operations.
- [x] **2-Stage `T0 -> T1` Cascade + Probability Calibration + Capacity Elbow Operating Menu + SHAP:** Shipped in `src/models/cascade.py`, `src/evaluation/capacity_elbow.py`, `src/models/shap_explainer.py`, and `scripts/run_all.py` (`26.7s` end-to-end).
