"""Diagnose the stopped temporal acquisition using pre-2026 overlapping rows only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_registration import load_frozen_registration

COLUMNS = ['adj_close', 'high', 'low', 'volume']


def read_overlap(path, cutoff):
    # Filter dates before interpreting any held-period market values.
    frame = pd.read_csv(path, usecols=['date', *COLUMNS], dtype=str)
    historical = frame.loc[frame.date.le(cutoff)].copy()
    return historical.set_index('date').astype(float)


def main():
    output = ROOT / 'results/TEMPORAL_2026_SNAPSHOT_STOP_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed stop audit')
    registration_path, registration, settings = load_frozen_registration(ROOT)
    staged = ROOT / 'data/raw/temporal-2026-market/v1'
    if (staged / 'receipt.json').exists():
        raise ValueError('Snapshot has a completion receipt. Use the registered scoring workflow.')
    if (ROOT / 'results/TEMPORAL_2026_RESULTS_V1.json').exists():
        raise ValueError('Temporal results already exist')
    acquisition = read_json(staged / 'acquisition.json')
    if acquisition['registration_sha256'] != sha256(registration_path):
        raise ValueError('Acquisition is for another registration')
    limit = settings['overlapping_adjusted_return_tolerance']
    feature_limit = settings['overlapping_market_feature_tolerance']
    rows = {}
    for symbol in sorted(registration['market_provider_symbols']):
        new_file = staged / f'{symbol}.csv'
        old_file = ROOT / 'data/raw/market' / f'{symbol}.csv'
        digest = sha256(new_file)
        if digest != read_json(new_file.with_suffix('.source.json'))['sha256']:
            raise ValueError('Candidate source changed')
        old = read_overlap(old_file, '2025-12-31')
        fresh = read_overlap(new_file, '2025-12-31')
        description = {'old_rows': len(old), 'new_rows': len(fresh), 'staged_sha256': digest,
                       'same_overlap_calendar': old.index.equals(fresh.index)}
        if old.index.equals(fresh.index):
            diff = (old.adj_close.pct_change(fill_method=None) - fresh.adj_close.pct_change(fill_method=None)).abs().dropna()
            old_range, new_range = np.log(old.high / old.low), np.log(fresh.high / fresh.low)
            volume_diff = (np.log1p(old.volume).diff() - np.log1p(fresh.volume).diff()).abs().dropna()
            range_diff = (old_range - new_range).abs()
            description.update(max_return_difference=float(diff.max()),
                return_discrepancies=int(diff.gt(limit).sum()), max_return_difference_date=diff.idxmax(),
                max_log_range_difference=float(range_diff.max()), range_discrepancies=int(range_diff.gt(feature_limit).sum()),
                max_log_volume_change_difference=float(volume_diff.max()), volume_discrepancies=int(volume_diff.gt(feature_limit).sum()))
        rows[symbol] = description
    counts = {
        'calendar_mismatch': sum(not row['same_overlap_calendar'] for row in rows.values()),
        'return_mismatch': sum(row.get('return_discrepancies', 0) > 0 for row in rows.values()),
        'range_mismatch': sum(row.get('range_discrepancies', 0) > 0 for row in rows.values()),
        'volume_mismatch': sum(row.get('volume_discrepancies', 0) > 0 for row in rows.values()),
    }
    write_json(output, {'checked_utc': utc_now(), 'registration_sha256': sha256(registration_path),
        'source_sha256': sha256(Path(__file__)), 'status': 'stopped_before_scoring',
        'first_gate_failure': 'AEE adjusted-return overlap discrepancy exceeds 1e-6',
        'symbols': len(rows), 'failing_symbols_by_check': counts,
        'per_symbol': rows, 'market_outcomes_2026_acquired': True,
        'market_outcomes_2026_scored': False,
        'scope': 'Pre-2026 overlap diagnostic after acquisition stopped. No held-period return, realized-volatility target, forecast or portfolio result computed. Range and volume checks are diagnostic and do not replace the frozen full snapshot gate.'})
    print(counts)


if __name__ == '__main__':
    main()
