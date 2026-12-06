"""Rebuild price-derived features and labels for the fixed historical cohorts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_market import MARKET_FEATURES, build_market_inputs, build_market_targets


def read_prices(symbol):
    file = ROOT / 'data/raw/market' / f'{symbol}.csv'
    history = pd.read_csv(file, parse_dates=['date']).set_index('date')
    if history.empty or history.index.max() >= pd.Timestamp('2026-01-01'):
        raise ValueError('Market rehearsal requires pre-2026 prices')
    return history


def main():
    result_path = ROOT / 'results/TEMPORAL_MARKET_REHEARSAL_V2.json'
    if result_path.exists():
        raise FileExistsError('Preserve completed rehearsal')
    benchmark = read_prices('SPY')
    cases = [('multimodal-100-v1', 'entity-spells-v1.json'),
             ('multimodal-transfer-20-v1', 'entity-spells-transfer-v1.json')]
    reports = {}
    for directory, entity_policy in cases:
        folder = ROOT / 'data/processed' / directory
        manifest = read_json(folder / 'manifest.json')
        policy = ROOT / 'config' / entity_policy
        if sha256(policy) != manifest['entity_policy_sha256'] or sha256(folder / 'panel.pkl') != manifest['files']['panel.pkl']:
            raise ValueError('Historical inputs changed')
        panel = pd.read_pickle(folder / 'panel.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01') or panel.target_end.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Market rehearsal requires pre-2026 origins and labels')
        frame = panel.loc[panel.role.eq('held_company') & panel.split.eq('test') & panel.context_ready]
        spells = read_json(policy)['spells']
        largest_feature, largest_target = 0., 0.
        for ticker, group in frame.groupby('ticker'):
            stock = read_prices(ticker)
            features, positions = build_market_inputs(stock, benchmark, group.date,
                entity_start=spells.get(ticker, {}).get('start'))
            targets = build_market_targets(stock.adj_close, group.date, '2025-12-31', reference_calendar=benchmark.index)
            dates = ['target_start', 'target_end']
            if not np.array_equal(targets[dates].to_numpy(dtype='datetime64[D]'),
                                  group[dates].to_numpy(dtype='datetime64[D]')):
                raise ValueError(f'Target windows changed for {ticker}')
            largest_feature = max(largest_feature, float(np.max(np.abs(
                features.iloc[positions][MARKET_FEATURES].to_numpy() - group[MARKET_FEATURES].to_numpy()))))
            largest_target = max(largest_target, float(np.max(np.abs(targets.target.to_numpy() - group.target.to_numpy()))))
        if not len(frame) or not np.isfinite([largest_feature, largest_target]).all() or max(largest_feature, largest_target) > 1e-12:
            raise ValueError(f'Market replay mismatch for {directory}')
        reports[directory] = {'companies': frame.ticker.nunique(), 'origins': len(frame),
                              'max_feature_difference': largest_feature, 'max_target_difference': largest_target}
    write_json(result_path, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'builder_sha256': sha256(ROOT / 'src/volrisk/temporal_market.py'), 'cohorts': reports,
        'market_outcomes_2026_accessed': False,
        'scope': 'Historical adjusted-price feature and target replay using existing market caches. No new source, vintage verification or experiment registration.'})
    print(reports)


if __name__ == '__main__':
    main()
