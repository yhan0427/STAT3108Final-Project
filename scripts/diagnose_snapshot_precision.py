"""Characterize historical price differences without scoring the temporal sample."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from audit_temporal_snapshot_failure import read_overlap
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    out = ROOT / 'results/TEMPORAL_SNAPSHOT_PRECISION_V1.json'
    if out.exists():
        raise FileExistsError('Preserve completed diagnostic')
    stopped = ROOT / 'results/TEMPORAL_2026_SNAPSHOT_STOP_V1.json'
    inventory = read_json(stopped)
    rows = {}
    for symbol, prior in inventory['per_symbol'].items():
        old_path = ROOT / 'data/raw/market' / f'{symbol}.csv'
        new_path = ROOT / 'data/raw/temporal-2026-market/v1' / f'{symbol}.csv'
        if sha256(new_path) != prior['staged_sha256']:
            raise ValueError('Candidate file changed after the snapshot stop')
        old = read_overlap(old_path, '2025-12-31')
        new = read_overlap(new_path, '2025-12-31')
        if not old.index.equals(new.index):
            raise ValueError('Expected matching historical sessions')
        x, y = old.adj_close.to_numpy(), new.adj_close.to_numpy()
        factor = np.median(y / x)
        residual = np.abs(y - factor * x)
        # Neighboring binary32 price steps diagnose sensitivity to storage
        # rounding. The fitted median factor is descriptive and not a repair.
        old_step = np.spacing(x.astype(np.float32)).astype(float)
        new_step = np.spacing(y.astype(np.float32)).astype(float)
        budget = .5 * (new_step + factor * old_step)
        exceeds_rounding = residual > budget + 1e-12
        rows[symbol] = {'median_new_old_price_ratio': float(factor),
            'max_relative_residual_after_constant_scaling': float((residual / y).max()),
            'days_outside_single_rounding_bound': int(exceeds_rounding.sum()),
            'old_high_identical': bool(old.high.eq(new.high).all()),
            'old_low_identical': bool(old.low.eq(new.low).all()),
            'old_volume_identical': bool(old.volume.eq(new.volume).all())}
    write_json(out, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'stop_audit_sha256': sha256(stopped), 'symbols': len(rows),
        'symbols_outside_single_rounding_bound': sum(r['days_outside_single_rounding_bound'] > 0 for r in rows.values()),
        'max_scaled_residual': max(r['max_relative_residual_after_constant_scaling'] for r in rows.values()),
        'per_symbol': rows, 'market_outcomes_2026_scored': False,
        'scope': 'Only samples through 2025 are converted to numerical values. Median scaling is a diagnostic, not recovery of pricing observations or a source repair. It cannot identify the true vendor adjustment history or prove a precision-only cause.'})
    print('Series outside the single-rounding band:', sum(r['days_outside_single_rounding_bound'] > 0 for r in rows.values()))


if __name__ == '__main__':
    main()
