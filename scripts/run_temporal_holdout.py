"""Score the fixed temporal holdout from an independently staged snapshot."""
import argparse
from io import BytesIO
from pathlib import Path
import hashlib
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.holdout_scoring import score_paired_cohorts
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.metrics import forecast_metrics
from volrisk.temporal import evaluate_policies
from volrisk.temporal_covariates import candidate_calendar, load_candidate_covariates
from volrisk.temporal_inference import attach_temporal_targets, predict_temporal_cohorts
from volrisk.temporal_snapshot import verify_market_snapshot

CONFIG = 'config/temporal-2026-candidate-v2.json'
REGISTRATION = 'config/temporal-2026-registration.json'
GROUPS = ['market', 'filing_age', 'financial', 'text_control', 'text', 'financial_text_control', 'all']


def summarize(settings, evaluated, closes):
    bootstrap = settings['bootstrap']
    pairs = settings['forecast_contrasts']
    comparisons = {}
    for block in [bootstrap['block_sessions_primary'], bootstrap['block_sessions_sensitivity']]:
        comparisons[str(block)] = {
            variant: {family: score_paired_cohorts(list(evaluated.values()), contrasts,
                block, bootstrap['replicates'], bootstrap['seed'], resample_companies=resample)
                for family, contrasts in pairs.items()}
            for variant, resample in [('date_only', False), ('company_and_date', True)]
        }
    models = [c for c in next(iter(evaluated.values())).columns if c.startswith(('Ridge_', 'LSTM_'))]
    cohorts = {**evaluated, 'pooled': pd.concat(evaluated.values(), ignore_index=True)}
    def metrics(frame):
        return {model: forecast_metrics(frame.target, frame[model], frame.rv20) for model in [*models, 'rv20']}
    scores = {'cohort': {cohort: metrics(frame) for cohort, frame in cohorts.items()},
              'company': {ticker: metrics(frame) for ticker, frame in cohorts['pooled'].groupby('ticker')}}
    plan = settings['portfolio']
    supplemental = read_json(ROOT / plan['supplemental_age_controls'])['exposures']
    records = []
    for cohort, frame in evaluated.items():
        decision = read_json(ROOT / plan[f'{cohort}_audit'])
        for basket, weights in decision['plan']['baskets'].items():
            subset = frame.loc[frame.ticker.isin(weights)]
            saved = decision['frozen_validation_exposures'][basket]
            calibration = {**saved, **supplemental.get(basket, {})}
            for model in [name for name in models if name.endswith('_calibrated')]:
                for cost in plan['cost_bps_grid']:
                    for cash in plan['cash_yield_grid']:
                        result = evaluate_policies(closes, subset, weights, model, calibration[model],
                            cost, cash, plan['risk_target'])
                        records.extend({'cohort': cohort, 'basket': basket, 'model': model, 'cost_bps': cost,
                            'cash_yield': cash, 'start': result['start'], 'end': result['end'],
                            'strategy': strategy, **values['metrics']}
                            for strategy, values in result['strategies'].items())
    return comparisons, scores, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('market_snapshot', type=Path)
    args = parser.parse_args()
    registration_path = ROOT / REGISTRATION
    registration = read_json(registration_path)
    if registration['status'] != 'frozen' or registration['planned_configuration'] != CONFIG:
        raise ValueError('Final procedure needs a frozen registration before accessing the snapshot')
    pinned = registration['sha256']
    required = {CONFIG, 'scripts/run_temporal_holdout.py', 'src/volrisk/temporal_inference.py',
                'src/volrisk/temporal_snapshot.py', 'src/volrisk/temporal_covariates.py'}
    if not required.issubset(pinned):
        raise ValueError('Registration is missing executable sources')
    for path, expected in pinned.items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f'Frozen input changed: {path}')
    output = ROOT / 'results/TEMPORAL_2026_RESULTS_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed temporal result')
    settings = read_json(ROOT / CONFIG)
    if (settings['target_horizon_sessions'], settings['execution_lag_sessions'], settings['annualization']) != (20, 1, 252):
        raise ValueError('Configuration disagrees with frozen model target')
    inventory = read_json(ROOT / settings['roster_source'])
    roster = inventory[settings['roster_key']]
    for path, digest in inventory['artifact_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError(f'Frozen model asset changed: {path}')
    schedule, origins = candidate_calendar(settings)
    covariates, vectors = load_candidate_covariates(ROOT, settings, roster, origins)
    history = ROOT / 'data/raw/market'
    old = pd.DatetimeIndex(pd.read_csv(history / 'SPY.csv', usecols=['date'], parse_dates=['date']).date)
    if old.max() != pd.Timestamp('2025-12-31'):
        raise ValueError('Historical reference calendar has an unexpected boundary')
    calendar = old.append(schedule)
    cutoff = schedule[-1]
    symbols = [*sorted(ticker for tickers in roster.values() for ticker in tickers), 'SPY']
    receipt = read_json(args.market_snapshot / 'receipt.json')
    if (receipt['acquisition']['registration_sha256'] != sha256(registration_path)
            or receipt['acquisition']['provider_symbols'] != registration['market_provider_symbols']
            or set(receipt['checks']) != set(symbols)):
        raise ValueError('Market snapshot receipt is tied to a different registration')
    checks = verify_market_snapshot(args.market_snapshot, history, symbols, calendar, cutoff,
        tolerance=settings['overlapping_adjusted_return_tolerance'],
        feature_tolerance=settings['overlapping_market_feature_tolerance'])
    if checks != receipt['checks']:
        raise ValueError('Source snapshot no longer matches its receipt')

    def market(symbol):
        data = (args.market_snapshot / f'{symbol}.csv').read_bytes()
        if hashlib.sha256(data).hexdigest() != checks[symbol]['sha256']:
            raise ValueError(f'Validated price snapshot changed: {symbol}')
        return pd.read_csv(BytesIO(data), parse_dates=['date']).set_index('date')

    spells = {cohort: read_json(ROOT / path)['spells'] for cohort, path in settings['entity_policies'].items()}
    models = read_json(ROOT / settings['model_inventory'])['frozen_models']
    forecasts = predict_temporal_cohorts(ROOT, market, spells, roster, origins, covariates, vectors,
        GROUPS, models)
    evaluated = attach_temporal_targets(forecasts, market, origins, cutoff, calendar)
    closes = pd.DataFrame({s: market(s).adj_close for s in symbols})
    comparisons, scores, portfolios = summarize(settings, evaluated, closes)
    write_json(output, {'completed_utc': utc_now(), 'registration_sha256': sha256(registration_path),
        'snapshot_checks': checks, 'forecasts_evaluated': sum(map(len, evaluated.values())),
        'forecast_scores': scores, 'contrasts': comparisons, 'portfolio_scores': portfolios,
        'scope': 'Frozen temporal evaluation. No fitting, calibration or evaluation-based model selection.'})


if __name__ == '__main__':
    main()
