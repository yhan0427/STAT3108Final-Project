"""Recompute inspected development targets directly from source adjusted prices."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    out = ROOT / 'results/HISTORICAL_TARGET_AUDIT_V1.json'
    if out.exists():
        raise FileExistsError('Preserve completed target audit')
    reports = {}
    for name in ['multimodal-100-v1', 'multimodal-transfer-20-v1']:
        folder = ROOT / 'data/processed' / name
        manifest = read_json(folder / 'manifest.json')
        if sha256(folder / 'panel.pkl') != manifest['files']['panel.pkl']:
            raise ValueError('Panel changed')
        panel = pd.read_pickle(folder / 'panel.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Rehearsal refuses 2026 data')
        panel = panel.loc[panel.role.eq('held_company') & panel.split.eq('test') & panel.context_ready]
        errors, price_hashes = [], {}
        for ticker, group in panel.groupby('ticker'):
            path = ROOT / f'data/raw/market/{ticker}.csv'
            price = pd.read_csv(path, usecols=['date', 'adj_close'], parse_dates=['date']).set_index('date').adj_close
            if price.index.has_duplicates or not price.index.is_monotonic_increasing or price.index.max() >= pd.Timestamp('2026-01-01') or price.isna().any() or (price <= 0).any():
                raise ValueError('Invalid or sealed price cache')
            returns = np.log(price).diff()
            # Independent rolling implementation: end at t+21, covering t+2..t+21.
            target = returns.rolling(20, min_periods=20).std(ddof=0).shift(-21) * np.sqrt(252)
            rebuilt = target.reindex(group.date).to_numpy()
            if not np.isfinite(rebuilt).all():
                raise ValueError('Missing mature target')
            errors.extend(np.abs(rebuilt - group.target.to_numpy()))
            price_hashes[ticker] = sha256(path)
        largest = float(np.max(errors))
        if largest > 1e-10:
            raise ValueError('Target does not match source-price reconstruction')
        reports[name] = {'origins': len(errors), 'firms': len(price_hashes), 'max_absolute_error': largest,
                         'panel_sha256': manifest['files']['panel.pkl'], 'price_sha256': price_hashes}
    write_json(out, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)), 'cohorts': reports,
        'market_outcomes_2026_accessed': False,
        'scope': 'Recompute historical 2024–25 held-company targets from cached adjusted-close prices; same vendor may have revisions and no raw source point-in-time guarantee. No new acquisition, 2026, or portfolio scoring.'})
    print({k: (v['origins'], v['max_absolute_error']) for k, v in reports.items()})


if __name__ == '__main__':
    main()
