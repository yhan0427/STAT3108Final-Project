# Methods and code guide

This guide describes the completed implementation, not a proposed model list. Read the [current evidence](../README.md) and [reproduction guide](REPRODUCIBILITY.md) alongside it. Results through 2025 have been inspected during development; 2026 market outcomes remain sealed.

## 1. What problem does the application solve?

A holder of a specified stock basket wants to keep portfolio volatility near a target. The application estimates portfolio risk and compares transparent equity/cash rules, accounting for delayed execution and trading costs. It asks whether forecast-driven allocation adds value beyond keeping a lower constant equity fraction. Predicting individual-stock volatility is an intermediate task; it does not predict price direction, identify arbitrage or establish investment alpha.

There are three separate units of evidence:

| Level | Completed scope | What it supports |
|---|---|---|
| Market construction | 491 retained issuer histories; 1,428,780 unique company-date rows | A broad public-data forecasting panel, subject to reference-cohort and provider selection |
| Matched information experiment | 100 selected issuers: 80 fitting, 20 held, 19 eligible for common evaluation | Comparing financial/text inputs on identical observations |
| Frozen transfer | 20 additional selected issuers, 19 eligible | Reusing the original fitted procedures on additional companies |

The two multimodal evaluation cohorts contain 38 distinct eligible companies. Their rows are subsets of the market panel, not extra observations to add to 1,428,780. The reconstructed 2025-12-31 reference cohort is not historical S&P 500 membership at every date. Financial firms are excluded from the matched information experiment, not from the full market panel. See [cohort](FULL_COHORT.md) and [identity continuity](ENTITY_CONTINUITY.md).

## 2. What is the forecast target?

Let r[t] be the close-to-close log return ending at session t. A signal issued after close t executes at close t+1. Its target is the population standard deviation of the 20 returns r[t+2], …, r[t+21], multiplied by sqrt(252). The first earned return therefore starts after execution.

In [aligned.py](../src/volrisk/aligned.py), `execution_target` implements this as `rolling(20).std(ddof=0).shift(-21) * sqrt(252)`. `align_panel` records target start/end dates and preserves the earlier pilot target separately. Older pilot scores with t+1…t+20 targets must not be silently combined with this protocol.

Training origins are in 2015–2021; non-held validation origins are in 2022–2023; development evaluation origins are in 2024–2025. Origins whose labels cross a partition boundary are purged. Held-company validation predictions are saved for the later exposure control, not used for model fitting, model selection or volatility calibration.

The common evaluation eligibility requires 512 observed trailing rv20 values, even though Ridge/LSTM use 60-session market inputs. This aligns observations with the foundation-model comparator; it also restricts which young or reorganized companies can be evaluated.

## 3. Which inputs and models actually exist?

The matched runner is [train_multimodal.py](../scripts/train_multimodal.py). Ridge uses flattened 60 × 10 market inputs plus a 52-coordinate static branch. LSTM uses the same market history, a 24-unit recurrent encoder and a 16-unit static projection before the prediction head. All information groups keep the same static dimensionality; masks change the supplied information. Ridge and LSTM are not capacity-matched to each other.

Ridge regularization is selected on non-held validation log-volatility error from the documented broad grid. LSTM uses three seeds, at most 15 epochs and patience four; validation selects the checkpoint. Predictions average the three members in volatility units. See [models.py](../src/volrisk/models.py), [stream_ridge.py](../src/volrisk/stream_ridge.py) and the saved audit/configuration for exact settings.

`TrainOnlyScaler.fit` estimates training medians, 1st/99th percentile clipping bounds, means and standard deviations. Later data use `transform` only. Log-target normalization is also training-only. Appended missingness indicators distinguish imputed entries from observed values.

### Financial inputs: 16 coordinates

Seven economic variables—parent equity/assets, cash/assets, current ratio, current liabilities/assets, income/assets, cash flow from operations/assets and revenue growth—plus filing age form eight values; eight missing flags give 16 coordinates. Content older than 180 days becomes missing while age remains available. The alternative accounting definitions improve coverage but are not imputations of the original economic quantities. See [financial schema](FINANCIAL_SCHEMA_V3.md).

SEC facts are joined strictly after their filing calendar date. Later disclosures must not flow backward. Original-report spot checks support sampled values; the current Company Facts endpoint is not a complete immutable point-in-time archive. Identity guards restrict specified predecessor/reorganization histories and do not certify every company.

### Text inputs: four metadata coordinates and 32 components

Original annual-report MD&A sections pass structural checks and documented sampled review. Unsupported sections abstain; firms with missing text remain in the sample. See [mda.py](../src/volrisk/mda.py) and the text QA reports.

Frozen FinBERT produces a 768-dimensional hidden representation, not its three sentiment probabilities. Content is divided into chunks of at most 510 tokens plus special tokens. Content-token-weighted hidden-state means combine chunks; the procedure does not simply truncate each filing to 512 tokens. See [text_embeddings.py](../src/volrisk/text_embeddings.py) and [encoder runner](../scripts/embed_finbert_pilot.py).

The 32-component PCA is fitted on 475 unique documents actually joined to fitting-company training-period origins. Daily repetitions do not reweight this PCA. Held and later documents are transformed only. Component scaling subsequently uses available training origins. Four metadata inputs describe age, log token count, availability and whether a newer original filing could not supply an accepted section. A strict past-only join and 550-day staleness limit apply. See [text_features.py](../src/volrisk/text_features.py) and [panel builder](../scripts/build_multimodal_panel.py).

Encoder tensors and tokenizer artifacts match the original 2020 release. This supports availability before the evaluated periods; it is not complete certification of the encoder's original training corpus.

### The recent time-series comparator

Timestral 5M is a frozen recent Transformer evaluated on 512 trailing volatility observations, with matched-origin calibration. It is a different-information-set comparator, not an architecture-only ablation or a locally trained multimodal Transformer. Its 2026 release and unresolved pretraining cutoff prevent a historical deployment claim or assuming that sealed local 2026 data were unseen by it. TTM, evaluated earlier, is a Mixer, not a Transformer. No supervised Transformer fusion model has been trained locally.

## 4. What comparisons identify incremental information?

| Comparison | Question |
|---|---|
| Financial vs market | Does the entire financial branch help? |
| Financial vs financial control | Do values add to filing age and missingness? |
| Financial vs simple filing age | Does the gain survive a strong, small metadata control? |
| Text vs text control | Do embeddings add to age, length and availability? |
| All vs financial + text metadata | Do embeddings add conditional on financial values? |

All vs market cannot isolate a language increment. Extra metadata coordinates can themselves affect estimation; a favorable comparison against one control does not justify ignoring a stronger control. These are predictive ablations, not causal interventions on disclosures.

The calibrated Ridge financial-minus-age contrast favors financial inputs in both 19-company cohorts under this procedure. LSTM does not show the same financial-content result. Embeddings do not establish stable incremental benefit. These findings do not imply that all language representations or complex models are ineffective.

## 5. Why report raw and calibrated predictions?

For actual volatility y and prediction p, `qlike` uses q − log(q) − 1 with q = (y/p)^2. A positive multiplicative correction k to p minimizes validation QLIKE at k = sqrt(mean((y/p)^2)); see `variance_calibration` in [aligned.py](../src/volrisk/aligned.py).

This factor is estimated only on non-held validation observations and then frozen. It can improve variance calibration without improving every absolute-error metric or company. Report raw and calibrated procedures, QLIKE, MAE/RMSE and period/company diagnostics. Do not interpret a post-calibration ranking as a pure architecture effect.

Paired bootstrap comparisons resample whole dates in circular blocks of 20 and 60 sessions, preserving the same date draw across companies. This addresses some time and cross-company dependence. Intervals condition on these fitted procedures and observed firms; they do not include retraining uncertainty, resampling new companies or correction for the many exploratory comparisons. Overlapping company-date labels are not independent trials. See [metrics.py](../src/volrisk/metrics.py).

The [additional company/date sensitivity](../results/COMPANY_DATE_SENSITIVITY_V1.md) also samples company weights independently within each cohort, holding each firm's sampled weight fixed through time and sharing the date draw across both cohorts. Individual-cohort Ridge financial-minus-age intervals then cross zero; the pooled 38-company gain remains small and below zero in this empirical sensitivity. LSTM financial-minus-age and embedding increments are uncertain. The pooled two-financial-contrast family additionally reports 97.5% marginal intervals; this limited adjustment does not cover the entire exploratory search. No model is retrained. These are empirical weight perturbations, not proof of generalization to randomly sampled future companies. See [panel_bootstrap.py](../src/volrisk/panel_bootstrap.py).

## 6. What makes the company transfer frozen?

[transfer.py](../src/volrisk/transfer.py) uses saved scalers, coefficients, neural weights, target normalization, PCA and calibration. It calls prediction/transform methods and checks artifact hashes. It does not refit on the additional companies. [The reconstruction check](../scripts/check_frozen_transfer.py) compares its parent-cohort predictions with saved outputs before transfer scoring.

The new cohort has lower text availability, which is retained rather than repaired through outcome-driven replacements. However, its companies and dates appeared in earlier broader market/financial experiments. It tests transfer of this particular fitted bundle; it is not a wholly untouched company or temporal holdout.

## 7. How do forecasts become a decision?

For stock-basket weights w, both historical and forecast rules share the same 60-session Ledoit–Wolf correlation estimate R. Replace marginal volatility with the appropriate vector sigma to form covariance `diag(sigma) R diag(sigma)`. Portfolio risk is sqrt(w' covariance w); the unlevered equity fraction is min(1, risk target / estimated risk). The rest stays in cash. See [portfolio.py](../src/volrisk/portfolio.py).

Signals rebalance every 20 sessions at the next close. `simulate` first applies returns to existing holdings, then trades; new holdings earn the following session's return. Between trades weights drift. `rebalance` solves the post-cost allocation with costs on dollars bought and sold, including initial entry. There is no forced terminal sale.

The fixed comparator is the mean *planned* equity fraction computed from earlier validation forecasts and prices for that basket/model, then frozen. It is not fitted to evaluation returns or matched to realized evaluation risk/exposure. See [temporal.py](../src/volrisk/temporal.py).

Evaluate risk-target error alongside net return, drawdown, average equity, turnover and costs. Risk-target error uses rolling 20-session volatility of net simple strategy returns; the forecast target uses individual-stock log returns. Turnover is cumulative traded dollars divided by contemporaneous pre-trade NAV, not half-turnover or annualized turnover. Cost is summed relative to initial capital. Zero cash yield is primary; a constant 4% is a hypothetical sensitivity, not observed Treasury returns.

The registered decision grids do not establish reliable dynamic superiority over fixed exposure. A lower single-stock QLIKE does not automatically improve covariance estimates, execution or portfolio utility.

## 8. What does the demo verify?

The selected date changes the point-in-time risk decision. Revealing historical results displays the declared full research evaluation window, not a backtest newly starting at that date. The original matched 19-company study and preliminary 30-stock study have distinct model menus and stock pools; the additional transfer cohort is separately summarized in research results.

The assistant receives server-computed evidence for the applied selection. Future outcome evidence is absent until explicit reveal. It explains saved research; it does not supply live prices, news or broker execution. Live answer quality remains unverified without an API key. See [walkthrough](DEMO_WALKTHROUGH.md) and integration tests.

## 9. What remains before final confirmation?

Training leakage and adaptive reuse are distinct. Code can prevent future-feature joins, boundary-crossing labels and evaluation-fitted transforms. It cannot make already inspected 2024–2025 observations untouched again.

The [2026 policy](HOLDOUT_POLICY.md) requires a final frozen protocol and explicit authorization before download or scoring. The existing `temporal-2026-v1.json` is an old draft for a smaller study; it is not a freeze of the current multimodal experiment. A replacement must pin the chosen existing procedures, common universe, source/checkpoint hashes, controls, dates, missing-data policy and primary contrasts before access. No additional model grid should be selected by its 2026 results.

The next confirmation should test a small set of existing financial/age procedures and their decision controls. Timestral is ineligible for a claimed fresh 2026 primary test without independent cutoff evidence. The outcome may confirm, weaken or reverse the exploratory findings; a positive gain is not a completion requirement.
