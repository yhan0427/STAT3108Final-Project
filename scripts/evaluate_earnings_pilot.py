"""Evaluate a public SEC net-income baseline on existing pre-2026 sources."""
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.earnings_forecast import consecutive_examples, expanding_forecasts
from volrisk.earnings_labels import add_derived_net_income_q4, first_reported_quarters
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--derive-q4', action='store_true')
    parser.add_argument('--recent-first-filing', action='store_true', help='Require an original-period fact within 120 days of period end')
    args = parser.parse_args()
    derive = args.derive_q4
    if args.recent_first_filing and not derive:
        parser.error('--recent-first-filing requires --derive-q4')
    max_lag = 120 if args.recent_first_filing else None
    version = 'V3' if args.recent_first_filing else ('V2' if derive else 'V1')
    out = ROOT / 'results' / f'EARNINGS_FORECAST_PILOT_{version}.json'
    if out.exists():
        raise FileExistsError('Preserve completed pilot')
    metadata = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')
    sources = {r['ticker']: r for r in metadata['companies'] if r['status'] == 'ready'}
    inventory = ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json'
    rosters = read_json(inventory)['candidate_existing_evaluation_universes']
    policy = read_json(ROOT / 'config/entity-spells-transfer-v1.json')['spells']
    counts, panels = {}, []
    for ticker in sorted(t for group in rosters.values() for t in group):
        source = sources[ticker]
        path = ROOT / source['source_path']
        if sha256(path) != source['source_sha256']:
            raise ValueError(f'Company Facts changed for {ticker}')
        payload = read_json(path)
        if int(payload['cik']) != int(source['cik']):
            raise ValueError(f'Issuer mismatch for {ticker}')
        quarters = first_reported_quarters(payload, 'NetIncomeLoss', 'USD', '2025-12-31',
                                           max_filing_lag_days=max_lag)
        if derive:
            quarters = add_derived_net_income_q4(payload, quarters, '2025-12-31')
        lower = max('2010-01-01', policy.get(ticker, {}).get('start', '2010-01-01'))
        quarters = quarters.loc[quarters.start.ge(pd.Timestamp(lower))]
        overlap = quarters.sort_values('start')
        overlapping = overlap.start.le(overlap.end.cummax().shift())
        if overlapping.any():
            counts[ticker] = {'exact_periods': len(quarters), 'eligible_examples': 0, 'status': 'overlapping_periods_require_review'}
            continue
        examples = consecutive_examples(quarters, ticker)
        counts[ticker] = {'exact_periods': len(quarters), 'eligible_examples': len(examples),
                          'status': 'ready' if len(examples) else 'no_consecutive_examples'}
        if len(examples):
            panels.append(examples)
    data = pd.concat(panels, ignore_index=True)
    if data.duplicated(['ticker', 'target_end']).any() or not data.origin.lt(data.target_filed).all():
        raise ValueError('Invalid earnings target panel')
    forecasts = expanding_forecasts(data, '2022-01-01')
    metrics = {}
    for period, frame in [('all', forecasts), *forecasts.groupby(forecasts.origin.dt.year)]:
        rows = {}
        for name in ['latest', 'year_ago', 'trailing_mean', 'ridge']:
            error = frame[name] - frame.actual
            rows[name] = {'mae_scaled': float(error.abs().mean()),
                          'rmse_scaled': float(np.sqrt(np.mean(error ** 2))),
                          'mae_usd': float(np.mean(np.abs(error) * frame.scale_usd))}
        metrics[str(period)] = {'origins': len(frame), 'issuers': frame.ticker.nunique(), 'models': rows}
    write_json(out, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'engine_sha256': sha256(ROOT / 'src/volrisk/earnings_forecast.py'), 'roster_inventory_sha256': sha256(inventory),
        'total_candidate_examples': len(data), 'derived_q4_enabled': derive, 'maximum_direct_filing_lag_days': max_lag, 'candidate_counts': counts, 'metrics': metrics,
        'scope': 'Exploratory next-quarter GAAP NetIncomeLoss using directly tagged consecutive 70–105-day periods, earliest cached disclosures, 2022–25 expanding inference and a fixed Ridge penalty. The optional Q4 sensitivity uses annual minus nine-month facts. The 120-day run excludes later comparative-only direct tags before building quarter sequences. No analyst consensus, verified earliest press release, equity price input, original filing review or independent temporal confirmation. Sparse coverage and first-observed Company Facts vintage limit interpretation.'})
    print(metrics['all'])


if __name__ == '__main__':
    main()
