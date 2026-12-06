"""Compare earnings signals with matched financial-volatility controls, on pre-2026 data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.earnings_forecast import FEATURES, consecutive_examples
from volrisk.earnings_labels import add_derived_net_income_q4, first_reported_quarters
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.metrics import block_bootstrap, forecast_metrics, qlike


def issuance_rows(quarters, ticker):
    """Generate earnings feature rows without consulting the next quarter."""
    quarters = quarters.sort_values('start').reset_index(drop=True)
    rows = []
    for i in range(4, len(quarters) + 1):
        history = quarters.iloc[i - 4:i]
        if not ((history.start - history.end.shift()).iloc[1:].dt.days == 1).all():
            continue
        values = history.value.to_numpy(dtype=float)
        scale = np.abs(values).mean()
        if not np.isfinite(scale) or scale <= 0:
            continue
        origin = history.filed.max() + pd.Timedelta(days=1)
        if origin > history.end.iloc[-1] + pd.Timedelta(days=90):
            continue
        latest, year_ago = values[-1] / scale, values[0] / scale
        rows.append({'ticker': ticker, 'earnings_origin': origin, 'latest': latest, 'year_ago': year_ago,
            'trailing_mean': values.mean() / scale, 'annual_change': latest - year_ago,
            'scale_usd': float(scale), 'latest_fiscal_end': history.end.iloc[-1],
            'earnings_dispersion': float(np.std(values / scale))})
    return rows


def earnings_signals(roster, training):
    sources = {r['ticker']: r for r in read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies']
        if r['status'] == 'ready'}
    policy = read_json(ROOT / 'config/entity-spells-transfer-v1.json')['spells']
    examples, issuances, skipped = [], [], {}
    for ticker in sorted(set(roster)):
        source = sources[ticker]
        file = ROOT / source['source_path']
        if sha256(file) != source['source_sha256']:
            raise ValueError('SEC source checksum differs')
        data = read_json(file)
        if int(data['cik']) != int(source['cik']):
            raise ValueError('SEC issuer does not match')
        direct = first_reported_quarters(data, 'NetIncomeLoss', 'USD', '2025-12-31')
        quarters = add_derived_net_income_q4(data, direct, '2025-12-31')
        lower = max('2010-01-01', policy.get(ticker, {}).get('start', '2010-01-01'))
        quarters = quarters.loc[quarters.start.ge(pd.Timestamp(lower))].sort_values('start')
        if quarters.start.le(quarters.end.cummax().shift()).any():
            skipped[ticker] = 'overlapping tagged fiscal periods'
            continue
        issuances.extend(issuance_rows(quarters, ticker))
        if ticker in training:
            examples.append(consecutive_examples(quarters, ticker))
    labels = pd.concat(examples, ignore_index=True)
    if labels.duplicated(['ticker', 'target_end']).any() or set(labels.ticker) - set(training):
        raise ValueError('Unexpected earnings training identity')
    predictions = []
    all_issuance = pd.DataFrame(issuances)
    if all_issuance.duplicated(['ticker', 'earnings_origin']).any():
        raise ValueError('Overlapping earnings issuance')
    for issued, group in all_issuance.loc[all_issuance.earnings_origin.ge('2021-09-01')].groupby('earnings_origin'):
        available = labels.loc[labels.origin.lt(issued) & labels.target_filed.lt(issued)]
        if len(available) < 100:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(available[FEATURES], available.actual)
        predictions.append(group.assign(earnings_forecast=model.predict(group[FEATURES]),
                                       last_training_filing=available.target_filed.max()))
    return pd.concat(predictions, ignore_index=True), skipped


def align_signals(frame, signals):
    pieces = []
    for ticker, observations in frame.groupby('ticker'):
        rows = signals.loc[signals.ticker.eq(ticker)].drop(columns='ticker').sort_values('earnings_origin')
        joined = pd.merge_asof(observations.sort_values('date'), rows, left_on='date',
            right_on='earnings_origin', direction='backward', tolerance=pd.Timedelta(days=90))
        valid = joined.earnings_origin.notna()
        if not (joined.loc[valid, 'last_training_filing'] < joined.loc[valid, 'earnings_origin']).all():
            raise ValueError('Future label entered an earnings signal')
        joined['signal_available'] = valid.astype(float)
        joined['signal_age'] = (joined.date - joined.earnings_origin).dt.days
        pieces.append(joined)
    return pd.concat(pieces, ignore_index=True)


def load_predictions(inventory, cohort, directory):
    path = ROOT / 'results/financial' / directory / 'predictions.csv'
    if sha256(path) != inventory['cohorts'][cohort]['predictions_sha256']:
        raise ValueError('Saved volatility forecasts changed')
    fields = ['ticker', 'date', 'role', 'split', 'target_end', 'target', 'rv20', 'Ridge_financial_calibrated']
    data = pd.read_csv(path, usecols=fields, parse_dates=['date', 'target_end'])
    if data.date.max() >= pd.Timestamp('2026-01-01') or data.target_end.max() >= pd.Timestamp('2026-01-01'):
        raise ValueError('This exploratory study cannot access 2026 outcomes')
    return data


def fit_earnings_stacks(fit, tests):
    training = set(fit.ticker)
    held = set().union(*(set(test.ticker) for test in tests.values()))
    if training & held:
        raise ValueError('Held issuers present in earnings or volatility training')
    signals, skipped = earnings_signals(training | held, training)
    fit = fit.assign(log_vol=np.log(fit.Ridge_financial_calibrated))
    aligned_fit = align_signals(fit, signals)
    specs = {'recalibrated_financial': ['log_vol'],
        'earnings_availability': ['log_vol', 'signal_available', 'signal_age'],
        'earnings_naive': ['log_vol', 'signal_available', 'signal_age', 'trailing_mean'],
        'earnings_forecast': ['log_vol', 'signal_available', 'signal_age', 'earnings_forecast'],
        'earnings_and_dispersion': ['log_vol', 'signal_available', 'signal_age', 'earnings_forecast', 'earnings_dispersion']}
    models = {}
    for name, fields in specs.items():
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=100.0))
        model.fit(aligned_fit[fields], np.log(aligned_fit.target))
        models[name] = model
    return models, specs, signals, skipped


def apply_earnings_stacks(rows, models, specs, signals):
    test = align_signals(rows.assign(log_vol=np.log(rows.Ridge_financial_calibrated)), signals)
    for name, fields in specs.items():
        test[name] = np.exp(models[name].predict(test[fields]))
    return test


def main():
    out = ROOT / 'results/EARNINGS_VOLATILITY_PILOT_V1.json'
    if out.exists():
        raise FileExistsError('Preserve completed pilot')
    inventory_file = ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json'
    inventory = read_json(inventory_file)
    original = load_predictions(inventory, 'original', 'multimodal-age-v1')
    other = load_predictions(inventory, 'transfer', 'transfer-20-v1')
    fit = original.loc[original.role.eq('training_company') & original.split.eq('validation')].copy()
    if fit.date.min() < pd.Timestamp('2022-01-01') or fit.target_end.max() >= pd.Timestamp('2024-01-01'):
        raise ValueError('Second-stage fit differs from the declared training dates')
    tests = {'original': original.loc[original.role.eq('held_company') & original.split.eq('test')].copy(),
             'transfer': other.loc[other.role.eq('held_company') & other.split.eq('test')].copy()}
    models, specs, signals, skipped = fit_earnings_stacks(fit, tests)
    results = {}
    for name, rows in tests.items():
        test = apply_earnings_stacks(rows, models, specs, signals)
        comparisons = [('earnings_forecast', 'earnings_availability'),
                       ('earnings_forecast', 'earnings_naive'),
                       ('earnings_and_dispersion', 'earnings_forecast')]
        contrasts = {}
        for first, second in comparisons:
            diff = qlike(test.target, test[first]) - qlike(test.target, test[second])
            daily = test.assign(difference=diff).groupby('date').difference.mean()
            contrasts[first + '_minus_' + second] = {str(window): block_bootstrap(daily, window)
                                                      for window in [20, 60]}
        results[name] = {'origins': len(test), 'firms': test.ticker.nunique(),
            'earnings_coverage': float(test.signal_available.mean()), 'contrasts': contrasts,
            'scores': {model: forecast_metrics(test.target, test[model], test.rv20)
                       for model in ['Ridge_financial_calibrated', *specs]}}
    write_json(out, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'fitting_origins': len(fit), 'fitting_issuers': fit.ticker.nunique(), 'eligible_signal_rows': len(signals),
        'skipped_earnings_issuers': skipped, 'results': results, 'market_outcomes_2026_accessed': False,
        'scope': 'Exploratory fixed-penalty stacking on the original non-held 2022–23 volatility validation data. Earnings forecasts use only previously filed non-held issuer labels; held issuer prior public financial facts can supply inputs. The archived financial model is shared across stacks. Same evaluation rows for all models and no 2026 access. Forecast scale/dispersion use SEC net income, not analyst expectation or calibrated prediction uncertainty. Study does not establish trading value or independent temporal confirmation.'})
    print({name: (r['origins'], r['earnings_coverage']) for name, r in results.items()})


if __name__ == '__main__':
    main()
