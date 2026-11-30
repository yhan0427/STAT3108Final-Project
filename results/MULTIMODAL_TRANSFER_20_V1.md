# Frozen-model transfer to additional companies

Question: do the previously observed information increments persist when the same trained procedures are applied to additional companies?

Twenty issuers were selected by fixed sector quotas and issuer hashes outside the original 100-issuer multimodal cohort. Nineteen meet the common guarded history requirement, providing 9,139 evaluation origins. GE remains in the selection record but lacks sufficient post-April-2024 standalone-business history; it was not replaced. All weights, imputation/clipping/scaling, target normalization, PCA and volatility-calibration factors remain unchanged. No estimator, reducer or calibration was fitted to these companies.

This is transfer of the frozen 80-fitting-company multimodal bundle. These firms and calendar years were already inspected in earlier full-market and full-financial development studies; it is not a globally untouched company sample or fresh temporal confirmation. The original and additional evaluation cohorts contain 38 distinct firms in total. Do not add their reused daily rows to the full-market observation count.

## Source and implementation checks

- 249 original filings; 199 candidate sections; 116 active-period/flagged sections inspected. Thirteen CDW spans excluded because they include substantive Item 7A content. Missing text does not remove companies.
- 183 entity-eligible frozen document vectors projected through the old 475-document PCA; zero new fitting documents. Valid text is available for 78.95% of new evaluation origins versus 94.34% in the original cohort. Coverage and company composition differ.
- The independent prediction-only helper reconstructed 200 saved parent cases across 36 procedures within 5.34e-8. Previously cached new-company controls reconcile with the full feature pipeline within 0.

## Calibrated forecast loss

| Procedure |Original 19 QLIKE |Additional 19 QLIKE |Additional MAE (volatility pp) |
|---|---:|---:|---:|
| Ridge_market | 0.303285 | 0.323683 | 8.912 |
| Ridge_filing_age | 0.291624 | 0.312254 | 8.759 |
| Ridge_financial | 0.287095 | 0.308318 | 8.665 |
| Ridge_text | 0.299644 | 0.320451 | 8.856 |
| Ridge_all | 0.286470 | 0.307888 | 8.677 |
| LSTM_market | 0.294506 | 0.317344 | 8.249 |
| LSTM_filing_age | 0.281734 | 0.302459 | 8.135 |
| LSTM_financial | 0.287409 | 0.309381 | 8.134 |
| LSTM_text | 0.310104 | 0.335659 | 8.679 |
| LSTM_all | 0.307373 | 0.324527 | 8.521 |

Absolute loss levels across cohorts are not an estimate of information value. Compare paired procedures on the same new company-date origins.

| Additional-cohort calibrated contrast |Mean QLIKE difference |20-session 95% interval |60-session 95% interval |
|---|---:|---|---|
| Ridge: financial minus filing_age | -0.003936 | [-0.006901, -0.001066] | [-0.006609, -0.001045] |
| Ridge: text minus text_control | -0.001822 | [-0.006577, +0.002906] | [-0.006508, +0.002606] |
| Ridge: all minus financial_text_control | -0.000421 | [-0.004024, +0.002925] | [-0.003769, +0.002815] |
| LSTM: financial minus filing_age | +0.006922 | [+0.001391, +0.014040] | [+0.000268, +0.014618] |
| LSTM: text minus text_control | +0.011935 | [-0.013996, +0.033341] | [-0.013062, +0.034706] |
| LSTM: all minus financial_text_control | +0.010621 | [-0.008896, +0.028303] | [-0.007877, +0.027567] |

Ridge financial values improve over the age-only control in both cohorts and both calendar-year means under this fixed recipe; the new-cohort date intervals are below zero. LSTM financial values have higher mean loss than age alone, with both new-cohort intervals above zero. This supports backbone-dependent information value, not universal superiority of an architecture or economic-content causality.

FinBERT increments remain small and uncertain for Ridge. LSTM embedding increments have higher mean loss here, but the new-company intervals cross zero. The stronger worsening evidence from the original cohort should not be presented as statistically established harm in every cohort. Both raw and calibrated scores and every declared comparison are retained in CSV/JSON.

## Portfolio decisions on separately frozen new baskets

The application retains 1,824 outcomes: 38 raw/calibrated procedures, two new baskets, three cost rates, two cash-yield settings and four strategies. Baskets were frozen before new-company multimodal scoring. The fixed-equity fraction uses earlier validation forecasts/prices for each new basket; no target labels fit predictors or volatility calibration.

| Basket |Calibrated procedure |Risk-error Δ(pp) |Net-return Δ(pp) |60-session risk-error interval (pp) |
|---|---|---:|---:|---|
| Transfer nonfinancial sectors | Ridge_financial | +0.827 | -9.28 | [-0.736, +2.589] |
| Transfer nonfinancial sectors | Ridge_all | +0.823 | -9.22 | [-0.731, +2.576] |
| Transfer nonfinancial sectors | LSTM_financial | +0.856 | -8.59 | [-0.467, +2.330] |
| Transfer nonfinancial sectors | LSTM_all | +0.867 | -8.49 | [-0.440, +2.305] |
| Transfer technology pair | Ridge_financial | +0.051 | -2.22 | [-0.589, +0.530] |
| Transfer technology pair | Ridge_all | +0.034 | -2.22 | [-0.597, +0.505] |
| Transfer technology pair | LSTM_financial | +0.200 | -2.65 | [-0.624, +0.896] |
| Transfer technology pair | LSTM_all | +0.235 | -3.29 | [-0.605, +0.906] |

Primary setting is a 10% target, 10bps costs and zero cash return. Differences are dynamic minus validation-fixed equity. These displayed new-cohort cases have higher mean risk-target error and lower net returns than fixed equity; their risk-error intervals cross zero. A forecast-loss improvement does not establish a useful dynamic allocation policy. Drawdown, mean equity, turnover and all unfavorable costs/cash outcomes remain in the complete CSV.

Whole dates are resampled in 20/60-session blocks; intervals condition on the fixed model bundle and observed cohorts. They omit complete retraining uncertainty, company-population sampling uncertainty and multiplicity adjustment. Source selection, sampled older-text QA, entity-spell assumptions, revised prices and covariance/execution assumptions remain limitations. No 2026 market prices were downloaded or scored.
