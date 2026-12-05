"""Rebuild historical financial joins from issuer-specific cached snapshots."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    output = ROOT / 'results/FINANCIAL_JOIN_AUDIT_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed audit')
    sources = {r['ticker']: r for r in read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies'] if r['status'] == 'ready'}
    entity = read_json(ROOT / 'data/processed/financial-entity-v1/manifest.json')
    guarded = {r['ticker']: r for r in entity['changes']}
    transfer = read_json(ROOT / 'data/processed/transfer-financial-20-v1/manifest.json')
    transfer_guards = {r['ticker'] for r in transfer['source_guards']}
    summaries = {}
    for name in ['multimodal-100-v1', 'multimodal-transfer-20-v1']:
        folder = ROOT / 'data/processed' / name
        manifest = read_json(folder / 'manifest.json')
        if sha256(folder / 'panel.pkl') != manifest['files']['panel.pkl']:
            raise ValueError('Changed panel')
        panel = pd.read_pickle(folder / 'panel.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Historical audit refuses 2026')
        total, paths = 0, {}
        for ticker, group in panel.groupby('ticker', sort=False):
            group = group.sort_values('date').reset_index(drop=True)
            source = sources[ticker]
            if group.issuer_id.nunique() != 1 or int(group.issuer_id.iloc[0].replace('CIK', '')) != int(source['cik']):
                raise ValueError('Issuer mapping mismatch')
            if name == 'multimodal-transfer-20-v1' and ticker in transfer_guards:
                path = ROOT / f'data/processed/transfer-financial-20-v1/{ticker}_snapshots.csv'
                # Supplemental guard snapshots were not individually hashed in the
                # original transfer manifest. Record their current hashes honestly.
                expected_hash = None
            elif ticker in guarded:
                path = ROOT / f'data/processed/financial-entity-v1/{ticker}_snapshots.csv'
                expected_hash = guarded[ticker]['snapshot_sha256']
            else:
                path = ROOT / source['snapshots_path']
                expected_hash = source['snapshots_sha256']
            digest = sha256(path)
            if expected_hash is not None and digest != expected_hash:
                raise ValueError('Snapshot checksum mismatch')
            snapshots = pd.read_csv(path, parse_dates=['filing_date', 'report_end']).sort_values('filing_date')
            if snapshots.filing_date.max() >= pd.Timestamp('2026-01-01'):
                raise ValueError('Historical snapshots contain later filing')
            joined = pd.merge_asof(pd.DataFrame({'date': group.date}), snapshots,
                left_on='date', right_on='filing_date', direction='backward', allow_exact_matches=False)
            age = (joined.date - joined.filing_date).dt.days.to_numpy(dtype=float)
            for feature in V3_FEATURES[:-1]:
                expected = joined[feature].to_numpy(dtype=float).copy()
                expected[age > 180] = np.nan
                np.testing.assert_allclose(expected, group[feature].to_numpy(dtype=float), atol=1e-10, rtol=1e-10, equal_nan=True)
            np.testing.assert_allclose(age, group.filing_age_days, atol=0, rtol=0, equal_nan=True)
            if not np.array_equal(pd.to_datetime(joined.filing_date).to_numpy(), pd.to_datetime(group.financial_filing_date).to_numpy(), equal_nan=True):
                raise ValueError('Disclosure date mismatch')
            total += len(group)
            paths[ticker] = {'snapshot_sha256': digest, 'preexisting_snapshot_hash_verified': expected_hash is not None}
        summaries[name] = {'rows_checked': total, 'companies': len(paths), 'source_snapshots': paths, 'panel_manifest_sha256': sha256(folder / 'manifest.json')}
    write_json(output, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)), 'cohorts': summaries,
        'market_outcomes_2026_accessed': False,
        'scope': 'Reconstructs stored financial values, age and filing date from ticker-linked local snapshots for all rows of both historical panels. GE/LIN transfer snapshot hashes are first recorded here rather than independently pinned in their original manifest. Does not independently establish SEC original facts, validity of accounting definitions, complete entity histories or 2026 pipeline readiness.'})
    print({k: (v['rows_checked'], v['companies']) for k, v in summaries.items()})


if __name__ == '__main__':
    main()
