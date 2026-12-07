# Proactive Customer Satisfaction Early-Warning System
**To:** Head of Marketplace Operations  
**From:** Data Science  
**Subject:** Catching At-Risk Orders Days Before Delivery — Operating Menu & Rollout Plan

---

## Executive Summary
Roughly **15% of Olist orders** end in a 1–2★ review or cancellation — driven overwhelmingly by delivery failures (**54%** angry when late; **77%** when >5 days late or undelivered, vs. **9.5%** when on time). Today, Operations only learns about these failures *after* the customer leaves a bad review.

We built a **2-Stage Early-Warning System** that flags high-risk orders **5 to 10 days before the promised delivery date**, tells Operations **why** each order is at risk (shipping delay vs. seller/product quality), and automatically scales alert volume down when carrier conditions normalize.

- **Stage 1 — Order Approved (`T0`, ~10 days runway):** Flags only high-confidence risks (e.g., overloaded seller backlog, high-risk multi-item corridors) so Ops can nudge the seller or adjust expectations early. Uncertain orders automatically wait for Stage 2.
- **Stage 2 — Carrier Handoff / Dispatch Deadline (`T1`, ~5 days runway):** Re-scores deferred orders once we observe whether the seller missed their handoff deadline and how congested the destination corridor is over the past 30 days.

---

## Recommended Operating Menu (Untouched Holdout: May–Oct 2018)
Rather than assuming fragile dollar values for intervention costs or save rates, Operations simply chooses a **daily capacity tier**. Thresholds were frozen on March–April 2018 and tested untouched on **25,739 May–October 2018 orders** (where the baseline angry rate was `11.0%`):

| Ops Capacity Tier | Actual Orders Flagged | Stage 1 (`T0`) / Stage 2 (`T1`) Split | Alert Precision (% Truly Bad) | Lift vs. Random | Bad Orders Caught |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Conservative (Top 5%)** | `4.2%` | `590` early / `482` deferred | **`49.4%`** | **`4.51×`** | `530` (`18.8%` recall) |
| **Recommended Elbow (Top 10%)** | `7.4%` | `823` early / `1,085` deferred | **`39.1%`** | **`3.57×`** | `746` (`26.5%` recall) |
| **Aggressive (Top 20%)** | `14.0%` | `1,147` early / `2,450` deferred | **`28.2%`** | **`2.57×`** | `1,013` (`35.9%` recall) |

**Recommendation:** Start at **Recommended Elbow (Top 10% budget)** — nearly **4 in 10** flagged orders are truly headed for a 1–2★ outcome (`3.57×` random), catching **over a quarter** of all dissatisfied customers while touching only `7.4%` of orders.

---

## How Operations Should Act (Reason-Code Routing)
Every flagged order includes a **Logistics vs. On-Time Quality risk split** and its **top 3 plain-English drivers** (see `output/sample_ops_alerts.csv`):
1. **Flagged at `T0` (Early Warning, ~10d runway):** Send automated seller dispatch reminder and add a proactive ETA buffer on known congested corridors.
2. **Flagged at `T1` — Logistics-Driven (`≥ 55%` shipping risk):** Escalate with the carrier and send the customer a proactive ETA update (or goodwill credit) *before* the promised date passes.
3. **Flagged at `T1` — Quality-Driven (`< 55%` shipping risk):** **Do not waste money expediting shipping** (the package is predicted to arrive on time!). Route the seller/SKU for a listing/packing quality audit and a post-delivery check-in.

---

## Safe 3-Phase Rollout & Measurement Plan
Historical data measures **risk**, not **causal save rate** — we must verify that proactive outreach reduces 1–2★ reviews rather than annoying customers:
1. **Weeks 1–2 (Shadow Mode):** Run `T0 -> T1` daily with **zero customer actions**. Verify data freshness, daily queue size, and live score calibration.
2. **Weeks 3–8 (50/50 Randomized A/B Pilot):** Randomize *inside* the flagged Recommended queue — **50% Treatment** (Ops playbook) vs. **50% Control** (status quo). Cluster seller audits by `seller_id` to prevent spillover.
3. **Week 9+ (Full Rollout + Permanent 5–10% Holdout):** Ship to 90–95% of flagged orders while keeping a **permanent un-intervened holdout** to measure ongoing lift and retrain cleanly (preventing the *intervention feedback loop* where rescued orders teach the model that late handoffs are safe).

---

## Honest Limitations (What the Data Cannot Do)
- **Irreducible human/quality noise:** Even a theoretical future-seeing oracle that knows with 100% certainty which packages will arrive late only reaches `0.73` ROC-AUC on angry reviews (our leak-free `T1` model reaches `0.70–0.71`), because **~9.5% of on-time orders** still get 1–2★ for subjective taste, sizing, or transit damage invisible in pre-delivery logs.
- **Regime & base-rate drift:** Angry rates shifted from `17.8%` (Mar–Apr Correios strike) to `11.0%` (May–Oct). Weekly calibration monitoring and monthly retraining on the permanent holdout are mandatory.
