# Does a net-income forecast improve volatility estimates?

The pilot adds a point-in-time quarterly earnings forecast to a shared frozen financial Ridge volatility forecast. The earnings model uses earlier public net-income labels from the 80 non-held development issuers only. Each held issuer can contribute its own earlier disclosed financial statements as inputs. Earnings signals originate from four consecutive filed quarters and do not require the next earnings outcome to exist. Availability and age use a fixed 90-calendar-day limit. Dispersion is variability of historical quarterly net income. The equity-risk stack is fitted on 37,730 non-held 2022–23 validation origins and is then held fixed for both 2024–25 cohorts.

| Method | Original 19 QLIKE | Additional 19 QLIKE |
|---|---:|---:|
| Archived calibrated financial Ridge | 0.287095 | 0.308318 |
| Refit using only the shared forecast | 0.304209 | 0.343722 |
| Refit + earnings signal availability and age | 0.296512 | 0.333260 |
| Refit + historical mean earnings | 0.294860 | 0.328969 |
| Refit + Ridge earnings forecast | 0.295672 | 0.331355 |
| Refit + Ridge earnings forecast and historical dispersion | 0.303932 | 0.341091 |

All procedures use the same 9,139 origins per cohort, retaining missing signals. Signal coverage is 62.9% and 74.8% respectively. Relative to the metadata-only stack, the earnings forecast changes QLIKE by −0.000840 in the original group and −0.001905 in transfer. The 60-date intervals are [−0.002170, +0.000554] and [−0.003939, −0.000267]. The historical mean stack has lower QLIKE than the model-forecast stack in both groups. In the same interval method the model-minus-mean differences are [+0.000096, +0.001545] and [+0.000679, +0.004360]. These are unadjusted empirical date-block comparisons.

The model-based earnings feature did not improve on a simple earnings summary or the archived financial model. The intercept-and-slope refit itself increased QLIKE, so comparisons within the stack and comparisons with the archived model answer different questions. Adding historical dispersion increased QLIKE within the model-forecast stack in both cohorts. The results relate to this particular normalized SEC earnings signal, stack and reference cohort. They have limited relevance to analyst expectations, earnings-release events or direct finance-model fusion. No investment decision benefit was evaluated in this experiment.

This is an exploratory test on previously inspected 2024–25 data, conditional on selected issuers and historical filings. Company Facts coverage and original filing verification remain limitations, and ambiguous fiscal tags are left out of the earnings signal. Source values are retained locally. The 2026 market data were not used for this experiment. See the [complete metrics](EARNINGS_VOLATILITY_PILOT_V1.json) and [runner](../scripts/evaluate_earnings_volatility_pilot.py).
