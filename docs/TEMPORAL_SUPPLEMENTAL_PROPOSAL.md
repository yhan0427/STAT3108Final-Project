# Supplemental 2026 evaluation proposal for the stopped snapshot

The original registered protocol remains stopped. The vendor snapshot missed its predeclared threshold and has no accepted receipt. No 2026 predictions, realized-variance targets or portfolio results were produced.

The price-vintage diagnostic used only observations through 2025. Raw daily high, low and volume values are identical for all 39 series; 31 adjusted-close series exceed a simple single-rounding bound after constant rescaling. The source of differences is therefore unresolved. The separate forecast sensitivity changed only the pre-2026 price vintage. Across 18,278 historical forecast origins and all 28 frozen forecast columns, the maximum change was 5.14e-6 in annualized volatility units, or about 0.000514 percentage points. See the [precision audit](../results/TEMPORAL_SNAPSHOT_PRECISION_V1.json) and [forecast sensitivity](../results/TEMPORAL_SNAPSHOT_FORECAST_STABILITY_V1.json).

A separate evaluation version could use the already staged snapshot under the following numerical tolerances, chosen from the historical discrepancy audit before any 2026 forecasts or scores. These changes affect only source verification.

| Quantity | Proposed absolute limit |
|---|---:|
| Adjusted daily simple return on the overlap | 0.000002 |
| Daily log return, absolute log return and 20-day log momentum | 0.000002 each |
| Rolling annualized volatility inputs, including SPY | 0.000020 each |
| SPY daily log return, log intraday range and log volume change | 0.000001 each |

Keep the same company roster, source bytes, trading calendar, statement timestamps, models, calibration, matched comparisons, bootstrap and portfolio settings. No re-fitting or choosing firms from 2026 results. Preserve the original stopped result and present any new scores as a separately amended evaluation following a source discrepancy. The numerical allowances are motivated by inspecting pre-2026 source overlap after acquisition. That distinction must accompany any result.

This proposal is unregistered and has not been used to score the staged data. The original registration specifically rules out changing its tolerances after acquisition. A decision to proceed with the separate analysis changes that research protocol.
