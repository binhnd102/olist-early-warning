# Modeling & Feature Engineering Backlog

- [ ] **3-State Delivery Severity Head (`0`: On-Time, `1`: Mild Late `1–5d`, `2`: Severe Late `>5d` or Undelivered):** Replace binary `y_late` with a 3-class multiclass head (`9.48%` -> `31.37%` -> `77.03%` `y_angry` gradient on Train) inside the Law-of-Total-Probability decomposition.
- [ ] **Continuous `delay_days` Regression Head:** Predict `actual_delivery_date - estimated_delivery_date` (Huber/L1 loss) to surface concrete ETA overrun estimates for Operations.
- [ ] **2-Stage `T0 -> T1` Cascade + Probability Calibration + Capacity Elbow Operating Menu + SHAP:** Final production packaging once `T1` modeling choices are locked.
