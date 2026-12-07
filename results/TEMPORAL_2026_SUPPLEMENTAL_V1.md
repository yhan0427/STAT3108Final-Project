# 2026 temporal evaluation

The separately registered supplemental evaluation scored 7,144 forecast origins from 38 companies that were held out from model fitting. The January 2–October 30, 2026 schedule provided 188 eligible signal dates with complete 20-session targets. Signals were formed after close, positions executed at the next close, and target returns began one session after execution.

The original registered evaluation stopped at its market-snapshot gate. The separately authorized [amendment](../config/temporal-2026-supplemental-registration.json) changed source-comparison tolerances before any held-period scores, based on discrepancies in the pre-2026 overlap. The source discrepancy remains unexplained. The same company roster, window, model weights, preprocessing, calibration, comparison families, and portfolio settings were used. Inference used frozen assets and preceded target construction. This evaluation retains the protocol change explicitly and does not establish that the original snapshot gate passed.

## Primary forecast comparisons

Both comparisons measure the effect of adding accounting values to the filing-age control within a backbone. Differences are paired QLIKE with financial values minus QLIKE with the filing-age control. Lower is better. The intervals apply to these cohorts and frozen procedures.

| Forecast model | Pooled QLIKE difference | Original cohort | Transfer cohort | 60-session block, 97.5% interval |
|---|---:|---:|---:|---:|
| Ridge | −0.00315 | −0.00458 | −0.00173 | [−0.00495, −0.00176] |
| LSTM | +0.00363 | +0.00179 | +0.00547 | [−0.00242, +0.00969] |

The Ridge point estimates favor adding accounting values in both cohorts and the pooled interval remains below zero with 20-session blocks. The LSTM point estimate is positive and its intervals include zero with either block length. Secondary contrasts, company results and company-resampling sensitivity are in the [scoring artifact](TEMPORAL_2026_SUPPLEMENTAL_V1.json).

## Decision comparisons

The table shows full-information LSTM versus its validation-fixed equity control, using the registered 10% annualized target, 10 bps cost, and zero cash yield. These strategy paths run January 5–October 21, 2026. All entries are percentage-point differences, dynamic minus fixed. Risk error is the average absolute gap from target. Costs are expressed relative to initial capital.

| Basket | Risk error | Net return | Avg. equity exposure | Cost |
|---|---:|---:|---:|---:|
| Original nonfinancial sectors | −0.224 | +0.533 | +18.414 | +0.091 |
| Original technology trio | +1.878 | −0.376 | +4.834 | +0.023 |
| Transfer nonfinancial sectors | +0.651 | −0.131 | +10.607 | +0.050 |
| Transfer technology pair | −2.106 | −3.241 | −5.768 | +0.028 |

Risk-tracking differences change sign across baskets. The transfer technology pair's lower risk error coincides with lower average equity exposure and lower net return. These comparisons describe matched historical strategies. They do not establish a general dynamic-allocation benefit. The scoring artifact retains all 1,344 strategy records, including realized volatility, drawdown, turnover and cash/cost sensitivities.

[Original snapshot stop](TEMPORAL_2026_SNAPSHOT_STOP_V1.md) · [Execution receipt](TEMPORAL_2026_SUPPLEMENTAL_STARTED_V1.json)
