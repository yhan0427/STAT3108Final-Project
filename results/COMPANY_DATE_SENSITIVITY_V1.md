# Company and date weighting sensitivity

Question: do the existing information increments survive perturbing company composition as well as market dates?

Both saved evaluation cohorts form balanced 481-date ×19-company panels, with38 distinct firms. No model is retrained. Circular date blocks are shared across firms and cohorts; independent company counts are sampled within each cohort and held fixed through time. The pooled estimand gives each cohort equal weight. All results below are post-result sensitivities on inspected2024–2025 data, not a fresh holdout or representative-company inference.

## Pooled contrasts: 60-session blocks

| Backbone | Added information / control | Mean ΔQLIKE | Dates only95% | Companies + dates95% |
|---|---|---:|---|---|
| Ridge | financial vs filing_age | -0.004232 | [-0.006190, -0.002137] | [-0.008716, -0.000671] |
| Ridge | text vs text_control | -0.001955 | [-0.004183, +0.000484] | [-0.008418, +0.003295] |
| Ridge | all vs financial_text_control | -0.000518 | [-0.002132, +0.001080] | [-0.005861, +0.003814] |
| LSTM | financial vs filing_age | +0.006298 | [+0.002196, +0.010300] | [-0.002955, +0.015834] |
| LSTM | text vs text_control | +0.008787 | [-0.003339, +0.018673] | [-0.028761, +0.032968] |
| LSTM | all vs financial_text_control | +0.012573 | [+0.002133, +0.021917] | [-0.018150, +0.035025] |

Negative differences favor added information. The CSV retains both cohorts separately, both block lengths and both resampling modes, including unfavorable findings.

## Financial-minus-age within each cohort

| Cohort | Backbone | Company +60-date95% interval |
|---|---|---|
| original19 | Ridge | [-0.012287, +0.000599] |
| original19 | LSTM | [-0.010120, +0.023486] |
| additional19 | Ridge | [-0.009997, +0.000599] |
| additional19 | LSTM | [-0.002535, +0.018343] |

Both individual-cohort Ridge intervals cross zero once company weights vary. The pooled Ridge interval remains below zero under this empirical sensitivity, but the limited-family interval below is close to zero. LSTM financial-minus-age is uncertain under company/date resampling, even though its date-only pooled interval is positive. These differences qualify claims about company generalization; fixed-cohort date intervals answer a narrower question.

## Financial-minus-age: limited two-contrast family

| Backbone | Company +60-date97.5% interval |
|---|---|
| Ridge | [-0.009733, -0.000119] |
| LSTM | [-0.004569, +0.017623] |

These wider marginal intervals use a Bonferroni-style adjustment for only the two pooled financial-minus-age comparisons. They do not adjust all exploratory analyses, account for model retraining, make companies randomly sampled from the market or restore untouched evaluation status. Company resampling measures sensitivity to the empirical firm mixture; rare sectors and reference/provider selection remain limitations. Do not select whichever resampling mode or block length gives a favorable interval.2026 remains sealed.
