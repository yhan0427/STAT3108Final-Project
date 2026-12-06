"""Exercise the source snapshot preflight using only verified historical caches."""
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_snapshot import verify_market_snapshot


def main():
    output = ROOT / 'results/TEMPORAL_SNAPSHOT_PREFLIGHT_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed preflight')
    historical = ROOT / 'data/raw/market'
    plan = ROOT / 'config/temporal-2026-candidate-v2.json'
    settings = read_json(plan)
    roster = read_json(ROOT / settings['roster_source'])[settings['roster_key']]
    symbols = sorted({*roster['original'], *roster['transfer'], 'SPY'})
    if len(symbols) != 39:
        raise ValueError('Candidate roster changed')
    cutoff = pd.Timestamp('2025-12-31')
    with TemporaryDirectory(prefix='portfolio-snapshot-') as tmp:
        stage = Path(tmp)
        for symbol in symbols:
            source = historical / f'{symbol}.csv'
            date_column = pd.read_csv(source, usecols=['date'], parse_dates=['date']).date
            if date_column.empty or date_column.isna().any() or date_column.max() > cutoff:
                raise ValueError('Historical rehearsal requires pre-2026 data')
            shutil.copyfile(source, stage / source.name)
        calendar = pd.DatetimeIndex(pd.read_csv(stage / 'SPY.csv', usecols=['date'], parse_dates=['date']).date)
        checks = verify_market_snapshot(stage, historical, symbols, calendar, cutoff,
            tolerance=settings['overlapping_adjusted_return_tolerance'],
            feature_tolerance=settings['overlapping_market_feature_tolerance'])
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'validator_sha256': sha256(ROOT / 'src/volrisk/temporal_snapshot.py'),
        'candidate_config_sha256': sha256(plan), 'symbols_checked': len(checks),
        'compared_returns': sum(v['compared_returns'] for v in checks.values()),
        'max_absolute_return_difference': max(v['max_absolute_difference'] for v in checks.values()),
        'max_absolute_market_feature_difference': max(max(v['max_absolute_feature_difference'].values()) for v in checks.values()),
        'market_outcomes_2026_accessed': False,
        'scope': 'Pre-2026 cache-copy rehearsal using historical SPY dates. Tests distinct input directories and roster coverage; it is not a test of an independent provider snapshot, exchange calendar or security identity.'})
    print('Verified', len(checks), 'historical symbols')


if __name__ == '__main__':
    main()
