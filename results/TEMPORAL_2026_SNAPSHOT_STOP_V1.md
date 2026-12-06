# 2026 temporal acquisition stopped before scoring

The candidate window and model inputs were frozen in commit `69906c1`. The authorized download staged all 38 fixed equity series and SPY in a separate local directory. The original snapshot gate stopped at AEE. The maximum difference in overlapping adjusted daily returns was 1.35779074e-6 versus the registered tolerance of 1e-6. No successfully validated receipt was issued.

The [diagnostic](TEMPORAL_2026_SNAPSHOT_STOP_V1.json) uses overlapping prices through December 31, 2025. Across the 39 series, 27 exceeded the fixed adjusted-return tolerance, with the largest difference about 1.59e-6 at LEN. All 39 matched the staged historical date indices. The diagnostic also checked the raw range and volume transformations against their registered tolerances. Neither exceeded the tolerance on this overlap. These figures describe vendor snapshot disagreement. They do not establish its cause.

The acquired snapshot is preserved locally. The runner did not generate 2026 forecasts, realized-volatility targets or portfolio outcomes. The original threshold and registration remain in force. A compatible independent source may be checked under the same rule. Any different rule requires a separate, explicitly documented evaluation decision and cannot be presented as a passed original protocol.
