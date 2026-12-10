# Portfolio Risk Lab

**Research question:** Do better volatility forecasts improve portfolio risk targeting after execution delays and transaction costs, beyond simply reducing equity exposure?

Han Yang · STAT UN3108, Applied Deep Learning and AI · Final project.

**Try it:** a [static demo](https://yhan0427.github.io/STAT3108Final-Project/) runs in the browser with no install. It holds ten companies (AAPL, NVDA, MSFT, AMZN, GOOGL, META, JPM, TSLA, WMT, HD) as of 2025-11-28, the default ten-stock portfolio and two sample AI answers and recorded Research Agent replies for that portfolio, NVDA and AAPL, all from the full app. Your own questions, other dates and other tickers need the local app below.

**Report and slides:** the [two-page report](report/portfolio_risk_lab_report.pdf) ([Word source](report/portfolio_risk_lab_report.docx)) and the [final presentation slides](presentation/portfolio_risk_lab_presentation.pptx), with speaker notes and the demo recording.

The project connects a public-data pipeline, chronological forecasting experiments and an equity/cash decision simulator. The current study compares sequence Ridge, LSTM and a pinned recent Transformer (Timestral 5M). Financial experiments and the fixed 100-issuer annual-text data/quality/FinBERT pipeline are complete. The first matched multimodal Ridge/LSTM experiment and its registered portfolio evaluation are complete; frozen FinBERT embeddings do not establish stable incremental value in this specification.

## Current evidence

| Component | Completed scope |
|---|---|
| Reference cohort | 500 CIK-defined issuers reconstructed for 2025-12-31; 491 retained price histories |
| Market data | 1,428,780 unique company-date observations, ending in 2025 |
| Unified forecasting | 386 fitting companies; common held-company evaluation: 97 firms / 46,657 origins |
| Forecast comparison | Validation-calibrated QLIKE: LSTM 0.3533; Ridge 0.3646 after broad-grid audit (original grid: 0.3731); Timestral 0.4122 |
| Decision evaluation | Two declared baskets; costs, hypothetical cash-yield sensitivity and validation-fixed exposure controls; 384 strategy records |
| Financial/text extension | Structured coverage: 491 firms; financial experiments: 81 held / 80 under identity guard; 100-issuer text pipeline and matched forecasting complete (19 evaluated firms); 1,632 decision outcomes |
| 2026 temporal evaluation | Original protocol stopped at the market snapshot gate. The separately registered supplement scored 7,144 forecast origins across 38 companies and retained 1,344 portfolio strategy records. |

The mean LSTM–Ridge QLIKE difference favors LSTM, but paired 20/60-date block intervals both cross zero, including after the [stronger regularization audit](results/RIDGE_REGULARIZATION_AUDIT_V1.md). The portfolio evaluation does not establish a reliable dynamic-policy advantage over validation-fixed equity exposure. These findings do not establish equivalence, universal model superiority or alpha.

This is a reconstructed **fixed reference-date cohort**, not historical S&P 500 membership at every date. Full independent official roster verification remains qualified. Missing histories and current-provider availability can induce selection bias. Company and market observation counts do not imply equally broad financial or text coverage.

## Read the research

Start with the [methods and code guide](docs/METHODS_AND_CODE.md) for target timing, preprocessing, information controls and the allocation rule.

1. [Cohort definition](docs/FULL_COHORT.md) and [actual coverage](results/FULL_COHORT_COVERAGE_V2.md).
2. [Full-cohort forecast results](results/FULL_TRAINING_V1.md), with [period diagnostics](results/FULL_TRAINING_PERIODS_V1.csv) and [company comparisons](results/FULL_TRAINING_COMPANY_RATIOS_V1.csv).
3. [Full-cohort portfolio results](results/FULL_PORTFOLIO_V1.md), [tradeoff figure](results/FULL_PORTFOLIO_V1.png) and [complete metric grid](results/FULL_PORTFOLIO_V1.csv).
4. [Decision protocol](docs/PORTFOLIO_PROTOCOL.md), [method-transfer definitions](docs/ALIGNED_METHOD_TRANSFER.md) and [sealed-holdout policy](docs/HOLDOUT_POLICY.md).
5. [Next financial/text stage](docs/MULTIMODAL_NEXT_STAGE.md) and [financial coverage audit](results/FINANCIAL_COVERAGE_V1.md). The structured coverage audit is complete; [joint availability and matching diagnostics](results/FINANCIAL_MATCHING_V1.md) document the design that preceded the completed matched experiments. The [ten-company filing metadata pilot](results/FILING_MANIFEST_PILOT_V1.md) is complete; the [multimodal pipeline pilot](results/MULTIMODAL_PIPELINE_PILOT_V1.md) documents original-report checks, extraction failures and 19 completed frozen FinBERT embeddings. No text predictive improvement is established.

Completed smaller studies remain available through the [experiment index and reproduction guide](docs/REPRODUCIBILITY.md). They preserve earlier findings and specifications; they are not additional independent confirmations of the current study.

The [matched financial experiment](results/FINANCIAL_FULL_V1.md) separately compares market history, disclosure availability/age and financial content on the same non-financial origins. Much of its observed calibrated loss difference is also obtained by metadata controls; incremental financial-content intervals cross zero. These scores use a different population from the 97-firm full-market comparison.

The [documented identity sensitivity](results/FINANCIAL_ENTITY_V1.md) preserves prior results and restricts unverified predecessor histories. Financial-content gains over the simpler filing-age control still have intervals crossing zero. The [100-company text pipeline](results/TEXT_PIPELINE_100_V1.md) reports extraction failures, sampled QA and frozen FinBERT provenance; it does not yet establish text forecast improvement.

The [matched multimodal experiment](results/MULTIMODAL_100_V1.md) compares the four information groups and metadata controls on identical origins. Ridge gains from financial values in this subset; LSTM gains depend on the control. Embedding increments are small/uncertain for Ridge and worsen the financial LSTM. [Company/year diagnostics](results/MULTIMODAL_FAILURES_100_V1.md) retain the failures. The [registered decision grid](results/MULTIMODAL_PORTFOLIO_V1.md) does not establish reliable dynamic superiority over fixed equity; the concentrated technology basket exposes worse LSTM risk tracking.

The [recent Transformer comparison on the same 19 companies](results/MATCHED_TIMESTRAL_V1.md) recalibrates frozen Timestral forecasts on the matched non-held validation set. Its calibrated QLIKE is 0.3199; differences from market-only Ridge/LSTM remain uncertain in both date-block intervals. This is a different-information-set retrospective comparator, not locally trained Transformer fusion. Its unresolved pretraining cutoff also prevents assuming a sealed local 2026 sample is unseen by the pretrained model.

The [prediction-only company transfer](results/MULTIMODAL_TRANSFER_20_V1.md) adds 20 selected firms, of which 19 meet the guarded history rule. It reuses every parameter, preprocessing transform, PCA and calibration factor without fitting. Together the two multimodal cohorts evaluate 38 distinct firms. Ridge's financial increment over filing age persists under this recipe; language increments remain uncertain, and forecast gains still do not establish dynamic allocation value. The transfer application retains 1,824 additional strategy outcomes. These companies and years were also inspected in earlier market/financial studies, so this is not a wholly untouched holdout.

The [original 2026 attempt](results/TEMPORAL_2026_SNAPSHOT_STOP_V1.md) stopped at the source check before forecasting or scoring. The [separately registered 2026 evaluation](results/TEMPORAL_2026_SUPPLEMENTAL_V1.md) updated source tolerances based on the historical overlap and kept the models, sample and comparisons frozen. Financial values improved Ridge QLIKE relative to filing age; the corresponding LSTM interval includes zero. Portfolio results vary by basket. The [earnings extension](results/EARNINGS_VOLATILITY_PILOT_V1.md) and its [portfolio evaluation](results/EARNINGS_PORTFOLIO_PILOT_V1.md) use development data through 2025 and do not establish gains over the existing financial-volatility baseline.

The [company/date weighting sensitivity](results/COMPANY_DATE_SENSITIVITY_V1.md) qualifies generalization: individual-cohort Ridge financial-minus-age intervals cross zero when company composition also varies. Pooling the 38 firms retains a small Ridge gain under this empirical sensitivity; the corresponding LSTM contrast and text increments remain uncertain. This post-result resampling does not refit models or turn a selected reference cohort into a representative company sample.

The [current research poster](output/pdf/portfolio_risk_lab_research_poster.pdf) summarizes the information and decision findings, actual cohort counts and remaining limits. Earlier poster files remain historical exploratory drafts.

## Timing and validation

The current execution-aligned forecast is issued after close t, trades at close t+1, and targets the annualized population standard deviation of daily log returns **t+2 through t+21**. The original forecasting pilot instead used t+1 through t+20; compare results only within their declared protocol.

- Training origins: 2015–2021. Validation origins: 2022–2023. Inspected development evaluation: 2024–2025.
- Labels crossing partition boundaries are purged. Preprocessing is fitted on training observations; calibration and model selection use non-held validation labels.
- Whole-date block bootstrap retains cross-company dependence, with 20/60-session sensitivity. Intervals are conditional on the fitted procedures and observed cohort.
- Ridge and LSTM share 60-session market inputs. Timestral uses 512 trailing-volatility observations and frozen pretrained weights; this is not an architecture-only ablation. TTM, used in an earlier experiment, is a Mixer rather than a Transformer.
- Timestral pretraining overlap remains unresolved. Its late-2026 release prevents claiming that this model could have been traded in 2024–2025. Its results are retrospective method transfer.
- Earlier company holdouts informed development. The scored 2026 window is now also observed and must be treated as development evidence for future model selection.

## Run the local application

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps --no-build-isolation -e .
python -m pytest -q
python -m volrisk.server --port 8766
```

Open http://127.0.0.1:8766/. The workspace has **Home**, **Company Outlook**, **Risk Weather**, **Check AI**, **Research Agent** (shown only when a model key is configured) and **Method** tabs.

- **Company Outlook** builds a research report for one company: a four-card verdict (growth, profitability, cash, risk) with the source filing behind each card, key figures, peers, archived earnings forecasts, and a PDF export.
- **Risk Weather** turns a portfolio's forecast volatility into plain dollars: a typical month and a 1-in-20 bad month on a chosen amount, with a slider for the stock share. An explicit reveal then compares the model rule, a fixed stock share and doing nothing on what actually happened.
- **Check AI** takes an AI-written answer about a company, extracts its numeric claims and grades each against the SEC filing, linking the filed value. Verdicts are computed deterministically. Without a key it uses an offline pattern extractor, which found 22 of 27 hand-labeled claims in a 25-sentence check (precision 0.88, recall 0.81; [details](results/FACTCHECK_EXTRACTOR_V1.json)). This is a small check, not an error-rate benchmark of AI models.
- **Method** summarizes the study and the [back-check of the dollar scenarios](results/BAD_MONTH_BACKCHECK_V1.md): on held companies in 2024–25 the app's recent-volatility bad month was breached 5.5% of the time against a nominal 5%.

A fresh checkout requires locally acquired price data and the five V2 volatility prediction files before the application can start. Optional matched-study access also requires its local forecasts, audit and application configuration. Follow the [reproduction guide](docs/REPRODUCIBILITY.md). With completed local matched artifacts, the replay defaults to the 19-held-company financial/text study. Its model menu includes market, financial, text and metadata controls, with a validation-fixed equity comparator. Earlier thirty-company V2 windows remain separately selectable. The stock pool, presets and models change together. The assistant receives evidence for the selected company or applied portfolio. The portfolio outcome reveal is explicit.

**Company Outlook** covers 503 securities from the reconstructed December 31, 2025 reference list, representing 500 issuers. All 503 have an earnings estimate at that date. The demo uses expanding Ridge for 434 securities, last-quarter parent net income for 26, a separately labeled accounting proxy with last-quarter persistence for 42, and a post-merger run-rate for one. Separate share classes of an issuer share its earnings result. Earlier dates can have missing estimates and saved volatility forecasts cover a narrower research sample. Risk Weather shows earnings by holding and the stock weight covered. The Research Agent can explain either selection. Earnings display is independent of the risk allocation calculation.

The historical [earnings archive](results/DEMO_EARNINGS_V1.json.gz) records the forecast method, accounting scope, filing provenance and issuance date. Rebuild it with `python scripts/build_demo_earnings.py` using the audited SEC Company Facts snapshots. `--fetch-missing` obtains the nine reference issuers outside the existing SEC audit using the contact in `.local.json`. Replay uses facts filed by December 31, 2025 and makes estimates available the following calendar day. Proxy estimates use common-stockholder or consolidated earnings and should be interpreted using the displayed accounting scope. The Paramount Skydance run-rate scales its reported 54-day successor period to 91 days. The availability figures describe demo coverage. Predictive accuracy was evaluated separately on a smaller research sample.

Run `python scripts/build_demo_earnings.py --audit-cutoff 2024-12-31` to rebuild using only facts filed by that date and compare each historical row with the corresponding row in the published archive. Checks at 2022-12-31, 2024-12-31 and 2025-09-30 matched 5,647, 9,452 and 10,889 rows respectively. The check uses the same cached Company Facts vintage for both runs and assesses sensitivity to later-dated filings, without reconstructing historical SEC API snapshots.

The [demo earnings benchmark](results/DEMO_EARNINGS_EVALUATION_V1.json) compares the published Ridge predictions on 2,521 matched issuer-quarters for 372 companies outside the fitting set. On 2024–2025 historical origins, normalized mean absolute error was 0.454 for Ridge, 0.543 for latest-quarter persistence and 0.471 for the trailing four-quarter mean. Each error is scaled by that issuer's mean absolute net income over its four input quarters. The comparison requires a unique subsequent reported target by the cutoff. Proxy metrics, the post-merger run-rate and unmatched forecasts are outside this score.

The simulator is long-only and unlevered, with drifting holdings, next-close execution and self-financing transaction costs. Defaults: 10% annual risk target, 20-session rebalancing, sixty-session correlation estimates, 10 bps per dollar traded and zero cash return. The [walkthrough](docs/DEMO_WALKTHROUGH.md) explains the controls and outcome reveal.

The Research Agent is optional. Set `OPENAI_API_KEY` in the server environment, or put it in a git-ignored `.env` file in the project root (`OPENAI_API_KEY=...`); `OPENAI_MODEL` overrides the default `gpt-4.1-mini`. Real environment variables take precedence over `.env`. The key is never entered in the page, sent to the browser or written to Git. Questions and the selected evidence are sent to OpenAI. The agent answers only from numbered evidence cards (E1, E2, ...) built by the server, must cite them for every finding, and may not write numbers in its prose; an answer that does is asked for one rewrite and otherwise rejected. Company questions can reference the same-scope differences against reported quarters that appear in Company Outlook. The post-merger short-period forecast omits those comparisons. Numeric evidence is server-computed. Live model response quality and user efficiency have not been validated.

In **Company Outlook**, select a reference ticker and historical as-of date, then choose **Generate research report**. Read quarterly results and archived forecast comparisons, as well as up to five eligible fiscal years, before choosing **Export PDF report**. Individual figures link to the SEC filings where available. The annual archive uses originally reported full-year facts visible by the selected date. Missing annual facts are disclosed explicitly. If the Research Agent is connected, the same evidence-linked model interpretation appears in the web report and PDF. The figures, charts and PDF work without a model key. To rebuild annual figures from the archived SEC snapshots, run `python scripts/build_demo_annual_financials.py`.

The static demo is rebuilt by running the full app in-process without a model key, saving its responses and adding the Research Agent replies recorded by `scripts/record_agent_replies.py`: `PYTHONPATH=src python scripts/build_static_site.py build/pages/STAT3108Final-Project`. The output is published to the `gh-pages` branch. For an authenticated deployment of the same workspace, see the [hosted rollout guide](deploy/README.md).

## Data and reproducibility

Prices come from [Yahoo Finance via yfinance](https://github.com/ranaroussi/yfinance); structured financials come from [SEC EDGAR](https://www.sec.gov/search-filings/edgar-application-programming-interfaces). Local manifests record resolved identities, retrieval metadata, source hashes and exclusions. Raw vendor data, model weights, per-stock volatility predictions and credentials are excluded from Git. Source rights and pretrained-model licenses are separate from this repository's code license.

Financial information becomes usable strictly after its filing calendar date. Later disclosures must not flow backward; stale content and unsupported tags remain missing. Current SEC Company Facts is not a complete immutable point-in-time archive. The completed matched multimodal study applies documented identity guards and sampled extraction review; exhaustive historical identity and filing certification remain limitations.

There are separate core and foundation-model environments, pinned in `requirements-lock.txt` and `requirements-foundation-lock.txt`. Existing run directories are preserved; substantive revisions require new versioned runs. AI coding assistance is disclosed; the author is responsible for understanding, verifying and explaining the implementation and findings.

```text
config/          Frozen settings, company roles and source definitions
src/volrisk/     Acquisition, features, models, evaluation and application
scripts/         Versioned study runners, audits and report generators
tests/           Timing, leakage, accounting and numerical invariants
docs/            Methods, protocols and reproduction guide
results/         Shareable aggregate evidence and audits
poster/          Current academic poster source and earlier draft source
output/pdf/      Current research poster and retained historical drafts
```

Local ignored artifacts live under `data/raw/`, `data/processed/`, `data/models/` and the run-specific result directories. Only load trusted local pickle/joblib files. The demo is a historical research tool; no live feed, trading reliability or investment-performance benefit has been established.

## References

- Araci, D. (2019). FinBERT: Financial sentiment analysis with pre-trained language models. [arXiv:1908.10063](https://arxiv.org/abs/1908.10063). Frozen text encoder for annual-report language.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174–196. [doi:10.1093/jjfinec/nbp001](https://doi.org/10.1093/jjfinec/nbp001). Motivates the multi-horizon volatility features.
- Gu, S., Kelly, B., & Xiu, D. (2020). Empirical asset pricing via machine learning. *Review of Financial Studies*, 33(5), 2223–2273. [doi:10.1093/rfs/hhaa009](https://doi.org/10.1093/rfs/hhaa009). Motivates strong linear baselines alongside neural models.
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735). The LSTM architecture.
- Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411. [doi:10.1016/S0047-259X(03)00096-4](https://doi.org/10.1016/S0047-259X(03)00096-4). Shrinkage correlation in the decision simulator.
- Moreira, A., & Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611–1644. [doi:10.1111/jofi.12513](https://doi.org/10.1111/jofi.12513). Volatility-targeting decision rule.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246–256. [doi:10.1016/j.jeconom.2010.03.034](https://doi.org/10.1016/j.jeconom.2010.03.034). QLIKE loss for comparing volatility forecasts.
- Mistral AI. Timestral 5M, pinned model card. Frozen pretrained Transformer comparator.
