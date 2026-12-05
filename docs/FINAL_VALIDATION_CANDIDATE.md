# Candidate final temporal validation — draft, 2026-11-30

**Status: design candidate, not registered or authorized.** No 2026 market prices or outcomes have been acquired or scored for this study. This document proposes concrete choices that can be implemented and checked before the user decides whether to open the holdout.

## Relationship to the proposal

The original research question and modality comparisons remain central. The [proposal alignment](PROPOSAL_ALIGNMENT.md) records the execution-aligned target, annual MD&A scope, retrospective Transformer comparator and decision application as explicit changes, along with unfinished original deliverables. The test below is a proposed temporal confirmation of a selected subset; it does not by itself complete every proposal item.

The longer-term [earnings and volatility roadmap](EARNINGS_VOLATILITY_ROADMAP.md) proposes a separate subsequent research stage. Earnings forecasts and analyst expectations are not inputs to this candidate test; future development must not be represented as already implemented or retroactively folded into its frozen comparison.

## Question and estimand

For the fixed 38 eligible issuers from the two previously studied nonfinancial cohorts, does adding financial values to market history improve calibrated volatility forecasting over filing age alone in 2026? The principal estimand is the equal-company, equal-cohort mean of paired QLIKE differences, financial minus filing-age, across common eligible dates. Negative values favor financial inputs. Report Ridge and LSTM separately; the two contrasts form the primary family. Use two-sided 97.5% marginal percentile intervals as a Bonferroni-style 5% family adjustment. Report unadjusted 95% intervals too. This is temporal validation of an adaptively developed specification, conditional on these selected firms; it is not evidence for all S&P 500 firms.

Predefined secondary comparisons are embedding increment conditional on financial values and text metadata, text versus text metadata, and financial versus market, separately by backbone. Present raw and calibrated QLIKE, MAE and RMSE, both cohorts and each year covered, as well as company-level differences. No result-based model or firm selection is allowed. A null or adverse result is informative.

## Sample and calendar

Start from the exact two 19-company evaluation rosters recorded in `results/FINAL_VALIDATION_READINESS_V1.json`; no replacement or outcome-driven inclusion. Candidate evaluation origins start 2026-01-02. Fix the last usable target close at **2026-10-30**, a partial-year cutoff selected before access; include an origin only when its t+2 through t+21 target is fully observed by that close. Prices through the cutoff and a sufficiently long pre-2026 context are needed. Do not change the cutoff in response to results.

For the primary balanced panel, require all 38 issuers to have valid inputs and targets on a common origin. Financial/text missingness is handled by the frozen models and is not grounds for excluding an issuer; missing required market prices or an identity discontinuity is different. If any issuer lacks a usable historical sequence or calendar, stop and document the reason before scoring. Do not drop it or shorten the window silently. A predeclared secondary available-origin analysis may report coverage and per-company results after the primary failure is disclosed, but must not be described as the original balanced primary test.

## Inputs and leakage controls

Reuse the original 80-company estimators, training-only scalers, target transformation, FinBERT encoder, 475-document PCA and non-held validation calibration unchanged. Preserve the existing filing-age, staleness, strict disclosure-date joins and entity-spell guards. Review 2026 filings and extraction quality with the same documented procedures before outcomes are scored; retain unavailable text as missing. Raw current SEC Company Facts is not a complete point-in-time archive, and later restatements/provider revisions require explicit examination. Document sources and checksums without claiming complete vintage certification.

Acquire a separate immutable adjusted-price snapshot, never overwrite the development cache. Compare overlapping pre-2026 daily adjusted returns against the existing source. **Proposed gate:** every common finite return must agree within absolute 1e-6, and expected calendar/identity mappings must pass; discrepancies halt processing for investigation and a separately documented decision before any 2026 outcome scoring. This threshold is a proposed data-consistency gate, not a guarantee against vendor errors. Do not splice incompatible adjusted-price levels.

Timestral is excluded from the fresh temporal primary and secondary comparisons because its 2026 pretraining cutoff and overlap remain unresolved. The 2020 FinBERT provenance supports earlier availability but does not certify its original corpus.

## Uncertainty and decision application

Apply paired circular whole-date bootstrap blocks of 20 and 60 sessions with 10,000 replicates and a fixed seed. The 60-session interval is primary; the 20-session interval is sensitivity. Share date draws across all firms and both cohorts. Also report the previously implemented company/date weighting sensitivity, separately labelled: it perturbs the empirical firm mix and does not capture retraining uncertainty or create a representative sample.

For each of the four already registered baskets, reuse its existing validation-fixed planned exposure per procedure and the same 10% target, 20-session rebalance, next-close execution, 60-return correlation estimate, 10 bps primary cost and zero cash return. Report forecast versus fixed exposure and historical-volatility rule, with risk-target error, total return, drawdown, average stock exposure, turnover and cost. The 0/25 bps and hypothetical 4% cash cases are sensitivities. These are separate decision outcomes; a favorable QLIKE result alone cannot establish decision benefit. If a basket has missing required prices or a corporate action that breaks its frozen interpretation, stop that basket and disclose it; do not substitute a company.

## Before registration and access

1. Implement acquisition, point-in-time features, immutable snapshot checks and prediction-only scoring with explicit seal guards; test on synthetic data and the already inspected 2024–2025 data.
2. Verify the frozen artifacts and old validation-exposure constants; hash the final source, configuration, roster, model bundle and controls. Record exact date and timestamp of freeze.
3. Confirm how to handle vendor revisions, corporate actions, data gaps, 2026 filing quality and an incomplete primary balanced panel. Perform those checks without examining target outcomes or strategy results.
4. Only after the above is complete, request the user's explicit authorization to acquire and evaluate 2026 market data. The existing permission to continue the project or push code does not itself open this previously sealed holdout.
5. Score the registered family once and publish all outcomes and limitations. Later changes based on those outcomes are exploratory and require a later unseen period for new confirmation.

This draft is a concrete working proposal; the acquisition and evaluation pipeline has not yet been completed or frozen.

## Implementation progress

Standalone checks now exist for adjusted-return reconciliation and balanced, matured origins (`src/volrisk/snapshot_checks.py` and `src/volrisk/holdout_gate.py`). The latter requires an independently supplied trading calendar so an entirely missing session cannot silently shift the target. Synthetic tests cover return revisions, missing sessions and target maturity. These functions are not yet connected to an acquisition, filing-feature, prediction or scoring pipeline and do not enforce the seal on their own. Source selection, historical snapshot reconciliation, point-in-time filing QA, end-to-end replay, authorization mechanism and a hash-pinned final registration are still outstanding. Do not characterize this as a frozen or ready-to-open protocol.

The pure paired-scoring component `src/volrisk/holdout_scoring.py` was independently run on the already inspected two 2024–2025 cohorts. The two pooled financial-minus-age means and 60-date 95% intervals reconcile with `results/COMPANY_DATE_SENSITIVITY_V1.csv` to 1e-12. This checks the calculation only; it is not an end-to-end 2026 pipeline, a new result or permission to access the sealed sample.

The [historical reconstruction rehearsal](../results/TEMPORAL_REHEARSAL_V1.json) goes one step further: it loads hash-verified saved feature panels and PCA coordinates, applies the frozen scalers and financial/age Ridge and LSTM weights, and reconstructs all 18,278 held-company evaluation origins. Its maximum prediction difference from saved historical forecasts is zero and its two pooled scores reconcile with the earlier report. This does not reproduce acquisition, 2026 filings, text extraction or the portfolio engine. Existing feature helpers contain deliberate pre-2026 guards and require a separately versioned, tested implementation before any later-disclosure run; do not remove those guards from the historical pipeline.

An independent audit identified that the original two baskets did not have filing-age model validation-exposure controls in the old decision grid. The [supplementary controls](../results/AGE_EXPOSURE_CONTROLS_V1.json) were calculated from held-company 2022–2023 validation forecasts and prices through 2023; target columns are not loaded. An independent recalculation matched all eight to 1e-12. The source CSV is read before date restriction, so this documents computational use rather than claiming later rows were never read. The current caches contain no 2026 market prices. These are supplementary controls, not a finalized or registered test protocol.

The pure provenance checker `src/volrisk/holdout_provenance.py` tests issuer identity, strict filing dates, text staleness and explicit t+2…t+21 target boundaries on synthetic rows. It does not inspect data sources, establish vintage integrity, replace feature construction, enforce authorization or prove absence of leakage. Integration and adversarial end-to-end tests remain necessary.

Independent review found no evidence that held-company or test labels entered the existing matched-model calibration. The [calibration separation audit](../results/CALIBRATION_SEPARATION_V1.json) independently recomputes all 19 factors using 37,730 training-company validation origins, with zero difference from recorded factors. The CSV contains other rows, which the audit reads before discarding; role and time filtering precede all calibration calculations. This does not certify upstream source vintages or all historical experiments.

Two additional historical checks cover the held evaluation rows only: [provenance checks](../results/HISTORICAL_PROVENANCE_CHECK_V1.json) check 18,278 target windows and filing/document timing and identity; [target recomputation](../results/HISTORICAL_TARGET_AUDIT_V1.json) reconstructs 18,278 realized targets from cached adjusted prices with zero difference. A separately implemented per-window numerical check in `holdout_provenance.py` also reproduces these targets to 2.3e-14 and enforces a supplied cutoff. Neither function enforces authorization or proves source vintages; a complete runner must integrate the checks before it can be frozen. In particular, text age/length and the `newer_original_unavailable` flag can carry information even when the text vector is unavailable; their source joins need independent scrutiny.

The separate [historical text-metadata audit](../results/TEXT_METADATA_AUDIT_V1.json) reconstructs accepted source-document IDs, age, length, staleness and the newer-original flag from the hash-bound historical registries for all 350,687 rows across both panels. All comparisons pass. This is an internal consistency check of existing local registries; it does not establish that each SEC source was complete or properly extracted and cannot certify future 2026 joins. The earlier parent [PCA audit](../results/MULTIMODAL_DATA_CHECKS_100_V1.json) separately checks the fitting document set and projection.

The [historical financial join audit](../results/FINANCIAL_JOIN_AUDIT_V1.json) reconstructs seven financial ratios, filing age and disclosure date for the same 350,687 rows from issuer-linked local snapshots; all comparisons pass. GE/LIN transfer snapshots lacked individually pinned hashes in the original transfer manifest, so their current hashes are recorded here but cannot independently establish the original bytes. This checks the join to local snapshots, not that every SEC fact or economic interpretation is correct, nor does it validate a future 2026 implementation.
