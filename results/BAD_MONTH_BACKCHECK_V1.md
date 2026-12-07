# Back-check of the dollar risk scenarios

Back-check the app's dollar risk scenarios against realized 21-trading-day returns.

The app turns an annual volatility sigma into a month scale m = sigma * sqrt(21/252) and shows
  typical month: a log return inside +-m
  bad-month scenario: a log return below -1.645 m (normal approximation, 5% level).
This script counts how often realized returns fell outside those bands on saved study dates.

Estimators
  app_trailing: stdev of the last 20 daily log returns (ddof=1) * sqrt(252), computed from prices
                exactly as the app does (research.MarketPanel.trailing_vol). No fitting involved.
  Ridge60_calibrated, LSTM60_calibrated: saved full-cohort forecasts, reported only on held companies
                in 2024-25, because calibration was fitted on 2022-23 training companies.

Every origin date is a 21-day window that overlaps its neighbours, so rates are also reported for
non-overlapping windows (every 21st study date per company). Companies come from the fixed Dec 31, 2025
roster (survivor sample). Rates are descriptive, not a test of the normal approximation.

| Estimator | Period | Sample | Windows | Bad-month rate | Inside typical | Non-overlapping windows | Bad-month rate | Inside typical |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Recent 20-day volatility (app) | 2022-23 | training companies (387) | 183,780 | 7.2% | 65.8% | 8,810 | 6.0% | 68.5% |
| Recent 20-day volatility (app) | 2024-25 | held companies (97) | 46,657 | 5.5% | 66.4% | 2,231 | 7.4% | 63.1% |
| Ridge, calibrated | 2024-25 | held companies (97) | 46,657 | 3.6% | 72.6% | 2,231 | 3.9% | 70.1% |
| LSTM, calibrated | 2024-25 | held companies (97) | 46,657 | 3.6% | 72.0% | 2,231 | 4.2% | 68.5% |

Nominal values under the normal approximation: 5.0% bad-month rate, 68.3% inside the typical range.
