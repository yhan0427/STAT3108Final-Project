"""Evaluate the historical earnings stacks on the four existing risk baskets."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluate_earnings_volatility_pilot import apply_earnings_stacks, fit_earnings_stacks, load_predictions
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.metrics import block_bootstrap, forecast_metrics
from volrisk.temporal import evaluate_policies, freeze_validation_exposure


def main():
    output = ROOT / 'results/EARNINGS_PORTFOLIO_PILOT_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed pilot')
    inventory = read_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json')
    plan = read_json(ROOT / 'config/temporal-2026-candidate-v2.json')['portfolio']
    previous = read_json(ROOT / 'results/EARNINGS_VOLATILITY_PILOT_V1.json')
    all_rows = {
        'original': load_predictions(inventory, 'original', 'multimodal-age-v1'),
        'transfer': load_predictions(inventory, 'transfer', 'transfer-20-v1'),
    }
    original = all_rows['original']
    train = original.loc[original.role.eq('training_company') & original.split.eq('validation')]
    if train.date.min() < pd.Timestamp('2022-01-01') or train.target_end.max() >= pd.Timestamp('2024-01-01'):
        raise ValueError('Second-stage fit crossed the frozen time boundary')
    tests = {cohort: rows.loc[rows.role.eq('held_company') & rows.split.eq('test')]
             for cohort, rows in all_rows.items()}
    models, specs, signals, _ = fit_earnings_stacks(train, tests)
    model_names = ['Ridge_financial_calibrated', *specs]
    records, comparisons = [], []
    for cohort, test in tests.items():
        data = all_rows[cohort]
        validation = data.loc[data.role.eq('held_company') & data.split.eq('validation'),
                              ['ticker', 'date', 'Ridge_financial_calibrated']]
        validation = apply_earnings_stacks(validation, models, specs, signals)
        test = apply_earnings_stacks(test, models, specs, signals)
        for name in model_names:
            new = forecast_metrics(test.target, test[name], test.rv20)['qlike']
            if abs(new - previous['results'][cohort]['scores'][name]['qlike']) > 1e-12:
                raise ValueError('Earnings stack lost historical reproducibility')
        decision = read_json(ROOT / plan[f'{cohort}_audit'])
        for basket, weights in decision['plan']['baskets'].items():
            price = {}
            for symbol in weights:
                path = ROOT / 'data/raw/market' / f'{symbol}.csv'
                dates = pd.read_csv(path, usecols=['date'], parse_dates=['date']).date
                if dates.empty or dates.max() >= pd.Timestamp('2026-01-01'):
                    raise ValueError('Pilot requires pre-2026 market prices')
                price[symbol] = pd.read_csv(path, usecols=['date', 'adj_close'], parse_dates=['date']).set_index('date').adj_close
            price = pd.DataFrame(price).sort_index()
            val = validation.loc[validation.ticker.isin(weights)]
            test_basket = test.loc[test.ticker.isin(weights)]
            expected_firms = len(weights)
            if not val.groupby('date').ticker.nunique().eq(expected_firms).all():
                raise ValueError('Mismatched basket validation calendar')
            fixed = {model: freeze_validation_exposure(price, val, weights, model, plan['risk_target'])
                     for model in model_names}
            if abs(fixed[model_names[0]] - decision['frozen_validation_exposures'][basket][model_names[0]]) > 1e-12:
                raise ValueError('Archived fixed exposure differs')
            for cost in plan['cost_bps_grid']:
                for cash in plan['cash_yield_grid']:
                    forecasts = {}
                    for model in model_names:
                        result = evaluate_policies(price, test_basket, weights, model, fixed[model], cost,
                            cash, plan['risk_target'])
                        forecasts[model] = result['strategies']['forecast']
                        records.extend({'cohort': cohort, 'basket': basket, 'cost_bps': cost, 'cash_yield': cash,
                            'model': model, 'strategy': strategy, **row['metrics']}
                            for strategy, row in result['strategies'].items())
                    if cost == plan['primary_cost_bps'] and cash == plan['primary_cash_yield']:
                        for comparator in ['Ridge_financial_calibrated', 'earnings_naive']:
                            added = forecasts['earnings_forecast']
                            base = forecasts[comparator]
                            added_risk = np.asarray(added['rolling_volatility'], dtype=float)
                            base_risk = np.asarray(base['rolling_volatility'], dtype=float)
                            loss = np.abs(added_risk - plan['risk_target']) - np.abs(base_risk - plan['risk_target'])
                            comparisons.append({'cohort': cohort, 'basket': basket, 'comparator': comparator,
                                'net_return_difference': added['metrics']['total_return'] - base['metrics']['total_return'],
                                'volatility_target_error_intervals': {str(n): block_bootstrap(loss, n) for n in [20, 60]}})
    csv = ROOT / 'results/EARNINGS_PORTFOLIO_PILOT_V1.csv'
    pd.DataFrame(records).to_csv(csv, index=False)
    write_json(output, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'csv_sha256': sha256(csv), 'strategy_records': len(records), 'primary_comparisons': comparisons,
        'market_outcomes_2026_accessed': False,
        'scope': 'Exploratory portfolio extension of the matched historical earnings stacks. Four original baskets, validation-only constant exposures, next-close execution and fixed cost/cash settings. These periods were previously inspected and do not establish live value.'})
    print('Portfolio strategy rows:', len(records))


if __name__ == '__main__':
    main()
