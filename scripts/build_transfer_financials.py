"""Prepare additional held issuers without fitting any new transformations or models."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.entity_spells import current_spell_windows, restrict_spell_disclosures
from volrisk.financial_coverage import audit_snapshots
from volrisk.fundamentals import align_snapshots
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.io import read_json, write_json, sha256, utc_now


def main():
    roster_path = ROOT / 'config/multimodal-transfer-20-v1.csv'
    cohort = read_json(roster_path.with_suffix('.json'))
    if sha256(roster_path) != cohort['roster_sha256']:
        raise ValueError('Frozen transfer sample changed')
    parent = ROOT / 'data/processed/financial-entity-v1/panel.pkl'
    if sha256(parent) != cohort['parent_entity_panel_sha256']:
        raise ValueError('Frozen parent panel changed')
    for path, expected in cohort['frozen_models'].items():
        if sha256(ROOT / path) != expected:
            raise ValueError('Prediction-only parent model changed')
    destination = ROOT / 'data/processed/transfer-financial-20-v1'
    if destination.exists():
        raise FileExistsError('Preserve transfer financial dataset')
    roster = pd.read_csv(roster_path)
    panel = pd.read_pickle(parent)
    panel = panel.loc[panel.ticker.isin(roster.ticker)].copy().reset_index(drop=True)
    if panel.ticker.nunique() != 20 or not panel.role.eq('held_company').all():
        raise ValueError('Cross-role transfer contamination')
    if panel.date.max() >= pd.Timestamp('2026-01-01'):
        raise ValueError('Sealed data found')
    policy_path = ROOT / 'config/entity-spells-transfer-v1.json'
    policy = read_json(policy_path)
    coverage = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')
    sources = {r['ticker']: r for r in coverage['companies'] if r['status'] == 'ready'}
    destination.mkdir(parents=True)
    changes = []
    for ticker, spell in policy['spells'].items():
        group = panel.loc[panel.ticker.eq(ticker)]
        if group.empty:
            continue
        source = sources[ticker]
        path = ROOT / source['source_path']
        if int(source['cik']) != spell['cik'] or sha256(path) != source['source_sha256']:
            raise ValueError('Transfer source identity/hash mismatch')
        snapshots = audit_snapshots(restrict_spell_disclosures(read_json(path), spell['start']))
        snapshots.to_csv(destination / f'{ticker}_snapshots.csv', index=False)
        aligned = align_snapshots(group.date, snapshots)
        aligned.loc[aligned.filing_age_days.gt(180), V3_FEATURES[:-1]] = np.nan
        panel.loc[group.index, V3_FEATURES] = aligned[V3_FEATURES].to_numpy()
        panel.loc[group.index, 'financial_filing_date'] = aligned.filing_date.to_numpy()
        sequence, foundation = current_spell_windows(group.date, spell['start'])
        panel.loc[group.index[~sequence], 'split'] = 'excluded'
        panel.loc[group.index[~foundation], 'context_ready'] = False
        changes.append({'ticker': ticker, 'start': spell['start'], 'sources': spell['sources']})
    counts = []
    for split, group in panel.loc[panel.split.ne('excluded')].groupby('split'):
        ready = group.loc[group.context_ready.eq(True)]
        counts.append({'split': split, 'companies_context60': group.ticker.nunique(), 'origins_context60': len(group),
            'companies_context512': ready.ticker.nunique(), 'origins_context512': len(ready)})
    panel.to_pickle(destination / 'panel.pkl')
    manifest = {'created_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'cohort_sha256': sha256(roster_path), 'parent_panel_sha256': sha256(parent),
        'policy_sha256': sha256(policy_path), 'panel_sha256': sha256(destination / 'panel.pkl'),
        'selected_companies': 20, 'market_rows': len(panel), 'counts': counts, 'source_guards': changes,
        'fitted_anything': False, 'scope': 'Prediction-only company transfer; GE remains selected but lacks current-business512history through2025. No availability-driven replacement. Prior inspected calendar years and full-market outcomes remain acknowledged.',
        'market_outcomes_2026_accessed': False}
    write_json(destination / 'manifest.json', manifest)
    write_json(ROOT / 'results/TRANSFER_FINANCIAL_20_V1.json', manifest)
    print(pd.DataFrame(counts).to_string(index=False))


if __name__ == '__main__':
    main()
