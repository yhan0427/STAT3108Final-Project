"""Recompute historical V3 feature rows from the original SEC Company Facts cache."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_financials import build_temporal_financials


def main():
    output = ROOT / 'results/TEMPORAL_FINANCIAL_REHEARSAL_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed rehearsal')
    report = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')
    sources = {r['ticker']: r for r in report['companies'] if r['status'] == 'ready'}
    roster = read_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json')['candidate_existing_evaluation_universes']
    cases = [('original', 'multimodal-100-v1', 'entity-spells-v1.json'),
             ('transfer', 'multimodal-transfer-20-v1', 'entity-spells-transfer-v1.json')]
    counts = {}
    for cohort, directory, policy in cases:
        base = ROOT / 'data/processed' / directory
        manifest = read_json(base / 'manifest.json')
        policy_path = ROOT / 'config' / policy
        if sha256(policy_path) != manifest['entity_policy_sha256'] or sha256(base / 'panel.pkl') != manifest['files']['panel.pkl']:
            raise ValueError('Panel or entity policy changed')
        panel = pd.read_pickle(base / 'panel.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Historical rehearsal requires pre-2026 market data')
        spells = read_json(policy_path)['spells']
        rows, firms = 0, 0
        for ticker in roster[cohort]:
            source = sources[ticker]
            path = ROOT / source['source_path']
            if sha256(path) != source['source_sha256']:
                raise ValueError('Cached SEC source changed')
            group = panel.loc[panel.ticker.eq(ticker)].reset_index(drop=True)
            if group.empty or not group.issuer_id.eq(source['issuer_id']).all():
                raise ValueError('Wrong issuer panel')
            rebuilt = build_temporal_financials(read_json(path), group.date, cik=source['cik'],
                cutoff='2025-12-31', entity_start=spells.get(ticker, {}).get('start'))
            if not np.array_equal(rebuilt.filing_date.to_numpy(dtype='datetime64[D]'),
                                  group.financial_filing_date.to_numpy(dtype='datetime64[D]'), equal_nan=True):
                raise ValueError(f'Filing date mismatch for {ticker}')
            np.testing.assert_allclose(rebuilt[V3_FEATURES], group[V3_FEATURES], atol=1e-10,
                rtol=1e-10, equal_nan=True, err_msg=ticker)
            rows += len(rebuilt)
            firms += 1
        counts[cohort] = {'firms': firms, 'rows': rows}
        print(cohort, counts[cohort], flush=True)
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'builder_sha256': sha256(ROOT / 'src/volrisk/temporal_financials.py'), 'cohorts': counts,
        'market_outcomes_2026_accessed': False,
        'scope': 'Rebuild V3 accounting feature values and filing dates from cached Company Facts with a pre-2026 cutoff. Source payloads may carry later facts, which are discarded before snapshot construction. This rehearses computational alignment without certifying vendor vintages or final holdout readiness.'})


if __name__ == '__main__':
    main()
