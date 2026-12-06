# Long-term research goal: earnings information and equity volatility

## Goal and current status

The long-term goal is to connect a company's future operating performance and earnings uncertainty to its future stock-price volatility, and test whether that connection improves a practical portfolio-risk decision. This extends the existing volatility study; it does not imply that an earnings model, analyst forecasts, or an earnings-based trading strategy has already been built.

Current completed work uses past market data, disclosed accounting ratios and annual-report MD&A embeddings to forecast future 20-session realized volatility. The existing financial inputs are not predictions of future earnings. Portfolio Risk Lab evaluates historical risk-targeting decisions. Results to date are exploratory, and 2026 market outcomes remain sealed under the existing holdout policy.

## Main research question

**Can information about future earnings and its uncertainty, available at a decision date, improve stock-volatility forecasts and portfolio-risk decisions beyond market history and already disclosed financials?**

Distinguish three quantities:

1. **Earnings prediction:** forecast a clearly specified future operating outcome, such as next-quarter EPS or income, with a consistent accounting definition and per-share adjustment policy.
2. **Earnings expectations and uncertainty:** measure the information known before the announcement. Analyst consensus, estimate dispersion and revisions require historical point-in-time snapshots; model predictive intervals are a different proxy and must not be called analyst consensus.
3. **Volatility prediction:** forecast the scale of future returns, not their direction. An earnings surprise is actual earnings minus the expectation available before the announcement; it is unavailable as an input before release.

Profit growth, forecast errors and volatility can move in different directions. Neither a profitable company nor a good earnings forecast automatically implies a rising stock price, low volatility or a profitable trading strategy.

## Research sequence

### 1. Complete the current volatility study

Finish the present methods, risk-application evaluation, report and reproducibility work. Complete and freeze a final temporal protocol before requesting explicit authorization to access 2026 market outcomes. Keep previously inspected periods labeled exploratory. Do not revise the existing holdout protocol after observing its results and still call it untouched.

### 2. Specify and audit an earnings target

Choose one primary quarterly target only after checking data coverage, accounting consistency and feasibility. Preserve issuer/security mapping, fiscal quarter end, filing and earnings-announcement availability dates, unit conventions, splits, restatements and missingness. The quarter's outcome is usable as a model label only after it has been publicly disclosed. Use the earliest reliable announcement timestamp; when only a calendar date is reliable, use a conservative next-session rule. SEC filing dates alone do not establish the earnings release time.

Compare earnings forecasts with simple persistence, seasonal/last-year-quarter and regularized structured-data baselines before adding complex models. Define chronological splits and training-only preprocessing. Evaluate point accuracy and interval calibration, as well as coverage and company/period sensitivity; do not select firms according to outcomes.

### 3. Verify expectation data before using surprise or dispersion

Investigate whether a licensed point-in-time analyst-estimate dataset is available, for example through university resources. Record provider, access rights, historical coverage, timestamp, revisions and issuer/period identifiers before choosing a source. A present-day consensus snapshot is not historical point-in-time consensus. If reliable analyst data cannot be obtained, proceed with an explicitly labeled historical earnings-model forecast and uncertainty proxy; do not present it as market consensus or claim an analyst-based surprise.

The [source assessment](EARNINGS_DATA_SOURCES.md) identifies SEC public facts for accounting outcomes and Columbia's listed I/B/E/S Academic subscription as a candidate for analyst forecasts. The user's actual access and point-in-time field coverage remain unverified.

### 4. Test the incremental link to volatility

On identical eligible company-date observations compare:

| Group | Information available at the forecast origin |
|---|---|
| Market | Recent market history |
| Market + disclosed financials | Market history plus filing-aligned accounting values and missingness/age controls |
| Market + earnings prediction | The same baseline plus a genuinely out-of-sample earnings forecast and its uncertainty |
| Combined | Financials plus earnings prediction/uncertainty; analyst-consensus variables only if reliably available |

Use rolling-origin or cross-fitted earnings predictions: each prediction must come from a model trained only on labels available before its own origin. Align forecasts, analyst estimates and announcement times to the information available at the decision. Never substitute realized future earnings, future analyst revisions or post-release surprise into a pre-release prediction. Specify separate pre-announcement and post-announcement questions if both are studied; only the latter may use a surprise after it is public.

Use paired QLIKE, MAE and RMSE on a shared sample, with date-block uncertainty and company sensitivity. Report the individual earnings-forecast performance as well as incremental volatility performance. Preserve simple baselines, unfavorable results and data exclusions. Predictive associations do not establish that earnings information causes volatility.

### 5. Evaluate a concrete application

If data and validation support it, extend Portfolio Risk Lab with an earnings-event risk review: show an upcoming earnings date, the available earnings forecast or analyst estimate, its uncertainty and a volatility forecast, each with timestamp, source and limitations. Compare forecasts against existing market/financial baselines and evaluate whether a predeclared risk-monitoring or exposure rule improves risk tracking after execution delay and costs. Include return, drawdown, stock exposure, turnover and transaction costs. Treat this as an experiment, not a recommendation or a demonstrated source of alpha.

## Completion gates

- Data and timestamps are auditable; identity changes and missing observations are reported.
- Earnings and volatility evaluations have strong baselines and no future-information leakage.
- Any analyst-expectation claims are supported by genuinely point-in-time data; otherwise use and label the model-based alternative.
- The combined signal is tested against matched information controls, with uncertainty and adverse findings reported.
- The application is evaluated on a predeclared decision task with trading frictions, rather than inferred from forecast accuracy alone.
- New research choices made after inspecting a test set require a later unseen evaluation period for fresh confirmation.

This roadmap is a planned extension, not a commitment to positive findings or to a particular model architecture. Its final size and timing depend on data access and the course deadline.

The first joint predictive comparison is recorded in the [earnings and volatility pilot](../results/EARNINGS_VOLATILITY_PILOT_V1.md). It uses the same historical evaluation rows for every stack, with strong controls for signal availability, age and a trailing earnings mean. The Ridge earnings forecast did not beat the simple earnings value or the archived financial-volatility model. The application stage has yet to be evaluated for this signal.

The [earnings portfolio pilot](../results/EARNINGS_PORTFOLIO_PILOT_V1.md) now evaluates the application layer on the four existing baskets. It reports mixed return changes and poorer risk-target tracking in both transfer baskets relative to the archived financial Ridge. The evidence does not support deploying the earnings forecast as a risk-targeting improvement in this specification.
