# Earnings forecasts and historical portfolio risk

The portfolio pilot uses the same four preset baskets and 20-session signal schedule as the historical Portfolio Risk Lab. Each procedure's constant equity comparator uses its own earlier held-company validation forecasts and trailing prices. Costs, cash scenarios, exposure limits and next-close execution follow the existing simulator. The historical run produced 576 strategy records.

At the primary cost of 10 bps and zero cash yield, the table compares the earnings-forecast rule with the original calibrated financial Ridge. Positive risk error differences indicate worse tracking of the annualized 10% risk target. Intervals are paired 60-session bootstrap intervals in percentage points.

| Basket | Risk error difference (pp) | 95% interval (pp) | Net return difference (pp) |
|---|---:|---:|---:|
| Original nonfinancial sectors | +0.276 | [−0.005, +0.607] | −0.19 |
| Original technology trio | −0.076 | [−0.625, +0.510] | +1.62 |
| Transfer nonfinancial sectors | +0.394 | [+0.110, +0.731] | +0.95 |
| Transfer technology pair | +0.518 | [+0.235, +0.798] | +0.91 |

The earnings-forecast rule also had higher risk error than the simple earnings-mean rule in three baskets, with intervals above zero. The technology trio difference was uncertain. Higher returns in some cases coexist with poorer risk targeting. The study remains exploratory, conditions on previously inspected dates and selected baskets, and does not demonstrate a deployable advantage.

The [full strategy grid](EARNINGS_PORTFOLIO_PILOT_V1.csv) includes the fixed exposure, historical risk and buy-and-hold comparisons, drawdown, equity, turnover and cost. The [audit](EARNINGS_PORTFOLIO_PILOT_V1.json) contains the remaining bootstrap contrasts. The study did not use the 2026 holdout.
