# Final holdout policy

## Decision recorded 2026-11-11

The planned 2026 extension is reserved for final evaluation. No 2026 price acquisition or scoring was performed in this stage. `config/temporal-2026-v1.json` is a draft, not a completed preregistration or authorization to open the holdout.

Use the already inspected 2024–2025 periods for further development, including fixed-exposure controls, cash-return sensitivity, implementation checks and model-design changes. These results are exploratory. Keep the existing 2015–2021 fitting and 2022–2023 validation boundaries for current frozen coefficients, calibration and constant-exposure controls. Do not present 2024–2025 as an untouched final test merely because a new experiment version is created.

Before accessing 2026 outcomes, finish the implementation and freeze the model/checkpoint, parameters, preprocessing, calibration, universe, portfolio rules, primary comparisons, metrics and missing-data policy. Save timestamped source/configuration hashes and the fixed validation exposures. Opening the final evaluation requires explicit authorization after this development stage.

Score the frozen methods once and report all predeclared comparisons, including unfavorable findings. Once inspected, the observations remain the reported test set for that frozen experiment, but cannot supply an untouched test of later changes guided by its results. Any such revision must be labeled exploratory and needs later unseen observations for new confirmation. Do not manufacture a fresh holdout by hiding or deleting previously inspected scores.

Training leakage (future labels/features or test-fitted transformations) and adaptive test-set overfitting (changing choices after seeing test outcomes) are separate risks. The code must guard against the former; this evaluation policy guards against the latter. Neither policy proves that a pretrained model never encountered related financial data. The TTM corpus/cutoff limitations and the survivor-selected universe remain explicit.

## Pretrained-model eligibility, updated 2026-11-18

The sealed local price cache is not sufficient evidence that a pretrained model has never encountered 2026 outcomes. Timestral was released in 2026 and its complete pretraining cutoff/overlap is unresolved. It is a retrospective methods comparator in the current experiments. Exclude it from any claimed fresh 2026 primary confirmation unless independent provenance establishes that those outcomes were absent from training. Alternatively, reserve a genuinely later period after its documented cutoff. Do not describe local sealing as resolving pretrained overlap.

FinBERT provenance is narrower and stronger: all 202 parameter tensors match the original 2020 binary exactly; vocabulary, tokenizer, special-token and model-config bytes match repository objects last modified in 2020. See `FINBERT_WEIGHT_PROVENANCE_V1.json` and `FINBERT_TOKENIZER_PROVENANCE_V1.json`. This supports earlier model availability, not exhaustive certification of its original training corpus or of the entire historical data pipeline. Training-only PCA and strict disclosure joins remain required.

The completed 100-issuer matched study, its supplementary age control and recent-model matched comparison all reuse inspected 2024–2025 dates. They do not authorize acquisition of 2026 prices or convert those dates into fresh tests.

## Current readiness and remaining freeze, 2026-11-29

The [offline inventory](../results/FINAL_VALIDATION_READINESS_V1.json) verifies 40 frozen artifacts and exactly reconstructs 144 registered validation-exposure constants. The [runner](../scripts/audit_final_validation_readiness.py) uses pre-2026 data, discards target labels before exposure reconstruction and performs no model fitting or acquisition. This passes an artifact-integrity gate; it is not authorization or a final protocol registration.

The old `config/temporal-2026-v1.json` draft specifies 30 companies and earlier models. It must not be treated as the final protocol for the current matched study. The next freeze should be a new version and resolve these concrete choices before acquisition:

1. **Question and comparisons.** Use the existing financial-versus-age comparison as the principal information question, with Ridge and LSTM reported separately. Keep embedding increments conditional on financial/text metadata as a declared secondary family. Do not select a model by its 2026 score. Declare interval levels and any multiple-comparison adjustment in advance.
2. **Universe.** The existing two cohorts provide 38 evaluated companies. Retain the original selection/identity rules and report each cohort separately as well as any predeclared pooled summary. Decide in advance how a missing history affects matched forecast evaluation and each fixed basket; no outcome-driven replacements or basket reweighting. New financial firms or securities require a separate design.
3. **Calendar.** Fix the evaluation cutoff and target-maturity rule rather than taking whichever end date a provider returns. Download may include earlier history for context, but only complete post-execution labels within the declared outcome window are scored. A partial-year result must be labeled as such.
4. **Features and sources.** Keep the original model/scaler/PCA/calibration bundle frozen. Declare the acquisition snapshot, old/new adjusted-return reconciliation tolerances, filing-date joins, accounting staleness and text extraction/QA rules before new outcomes. Provider revisions must not silently overwrite the original development snapshot. Missing or rejected text remains missing.
5. **Decisions.** Reuse the registered baskets and their model-specific validation exposure constants; pin the execution/cost/cash/correlation rules. Primary risk tracking must be accompanied by net returns, drawdown, equity exposure, turnover and costs. Forecast improvement alone does not count as decision success.
6. **Sealing.** Save exact configuration, source and artifact hashes before access. Explicit user authorization is still required after that freeze. The inventory does not create an authorization flag or bypass. Timestral remains outside a claimed fresh-2026 primary test while its pretraining cutoff is unresolved.

This is a preparation checklist, not a claim that all final acquisition and evaluation code has been implemented. Historical development results and frozen-estimator transfer are complete; final temporal confirmation is pending.
