"""Replay the candidate primary procedures on already inspected portfolio data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal import evaluate_policies


def main():
    output = ROOT / 'results/TEMPORAL_PORTFOLIO_REHEARSAL_V1.json'
    if output.exists():
        raise FileExistsError('Preserve the completed rehearsal')
    cutoff = pd.Timestamp('2026-01-01')
    models = [f'{backbone}_{group}_calibrated' for backbone in ['Ridge', 'LSTM']
              for group in ['financial', 'filing_age']]
    cases = [
        ('original', 'multimodal-age-v1', 'MULTIMODAL_AGE_100_AUDIT_V1', 'MULTIMODAL_PORTFOLIO'),
        ('transfer', 'transfer-20-v1', 'MULTIMODAL_TRANSFER_AUDIT_20_V1', 'TRANSFER_PORTFOLIO_20'),
    ]
    age = read_json(ROOT / 'results/AGE_EXPOSURE_CONTROLS_V1.json')
    counts, largest = {}, 0.
    for cohort, directory, forecast_audit, decision_stem in cases:
        path = ROOT / 'results/financial' / directory / 'predictions.csv'
        forecast_hash = sha256(path)
        audit_path = ROOT / 'results' / f'{forecast_audit}.json'
        if forecast_hash != read_json(audit_path)['predictions_sha256']:
            raise ValueError('Forecast hash mismatch')
        frame = pd.read_csv(path, parse_dates=['date', 'target_end'])
        if frame.date.max() >= cutoff or frame.target_end.max() >= cutoff:
            raise ValueError('Historical rehearsal requires pre-2026 data')
        frame = frame.loc[frame.role.eq('held_company') & frame.split.eq('test')]
        decision_path = ROOT / 'results' / f'{decision_stem}_AUDIT_V1.json'
        decision = read_json(decision_path)
        plan = decision['plan']
        if cohort == 'original' and (age['predictions_sha256'] != forecast_hash or
                age['original_portfolio_audit_sha256'] != sha256(decision_path)):
            raise ValueError('Supplementary exposures do not match source')
        reference = pd.read_csv(ROOT / 'results' / f'{decision_stem}_V1.csv')
        prices = {}
        for symbol in sorted({symbol for w in plan['baskets'].values() for symbol in w}):
            price_path = ROOT / 'data/raw/market' / f'{symbol}.csv'
            if cohort == 'original' and sha256(price_path) != age['price_sha256'][symbol]:
                raise ValueError('Validation price hash changed')
            s = pd.read_csv(price_path, parse_dates=['date']).set_index('date').adj_close
            if s.index.max() >= cutoff or s.index.has_duplicates or not s.index.is_monotonic_increasing:
                raise ValueError('Invalid or sealed price calendar')
            prices[symbol] = s
        prices = pd.DataFrame(prices).sort_index()
        matched, supplemental = 0, 0
        for basket, weights in plan['baskets'].items():
            subset = frame.loc[frame.ticker.isin(weights)]
            if len(subset) != frame.date.nunique() * len(weights) or subset.duplicated(['date', 'ticker']).any():
                raise ValueError('Unbalanced basket origins')
            for model in models:
                registered = decision['frozen_validation_exposures'][basket]
                known = model in registered
                fixed = registered[model] if known else age['exposures'][basket][model]
                for cost in [0, 10, 25]:
                    for cash in [0., .04]:
                        run = evaluate_policies(prices, subset, weights, model, fixed, cost, cash, plan['target'])
                        expected = reference.loc[reference.basket.eq(basket) & reference.model.eq(model)
                                                 & reference.cost_bps.eq(cost) & reference.cash_annual.eq(cash)]
                        if len(expected) != (4 if known else 0):
                            raise ValueError('Unexpected archived decision record count')
                        for strategy, values in run['strategies'].items():
                            metrics = values['metrics']
                            if not all(np.isfinite(metrics[m]) for m in plan['required_metrics']):
                                raise ValueError('Missing or nonfinite decision metric')
                            if known:
                                row = expected.loc[expected.strategy.eq(strategy)].iloc[0]
                                if row.start != run['start'] or row.end != run['end']:
                                    raise ValueError('Decision date range changed')
                                error = max(abs(metrics[m] - row[m]) for m in plan['required_metrics'])
                                if error > 1e-12:
                                    raise ValueError('Decision metrics do not reconcile')
                                largest = max(largest, error)
                                matched += 1
                            else:
                                supplemental += 1
        counts[cohort] = {'archived_records_matched': matched, 'supplemental_records_exercised': supplemental}
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'cohorts': counts, 'maximum_archived_metric_error': largest,
        'market_outcomes_2026_accessed': False,
        'scope': 'Historical calibrated financial/age procedures across four baskets and six cost/cash settings. Original age records exercise supplementary controls without an archived comparison. No new data, fit, or holdout registration.'})
    print(counts, 'Maximum archived error:', largest)


if __name__ == '__main__':
    main()
