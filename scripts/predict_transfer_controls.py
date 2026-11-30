"""Precompute frozen market/financial controls while transfer text QA proceeds; no scoring."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now
from volrisk.transfer import frozen_inputs, frozen_predictions


def main():
    cohort_path = ROOT / 'config/multimodal-transfer-20-v1.json'
    cohort = read_json(cohort_path)
    destination = ROOT / 'results/financial/transfer-controls-20-v1'
    if destination.exists():
        raise FileExistsError('Preserve frozen prediction cache')
    source = ROOT / 'data/processed/transfer-financial-20-v1/panel.pkl'
    manifest = read_json(source.parent / 'manifest.json')
    if sha256(source) != manifest['panel_sha256']:
        raise ValueError('Transfer financial panel changed')
    check = read_json(ROOT / 'results/FROZEN_TRANSFER_CHECKS_V1.json')
    if sha256(ROOT / 'src/volrisk/transfer.py') != check['transfer_source_sha256']:
        raise ValueError('Unchecked transfer implementation')
    panel = pd.read_pickle(source)
    indices = panel.index[panel.split.isin(['validation', 'test']) & panel.context_ready.eq(True)].to_numpy()
    if not panel.loc[indices, 'role'].eq('held_company').all() or not np.array_equal(panel.loc[indices, 'ticker'], panel.loc[indices - 59, 'ticker']):
        raise ValueError('Wrong role or cross-company market window')
    preprocessing_path = ROOT / 'results/financial/multimodal-100-v1/preprocessing.joblib'
    if sha256(preprocessing_path) != cohort['frozen_models'][str(preprocessing_path.relative_to(ROOT))]:
        raise ValueError('Parent preprocessing changed')
    market, static = frozen_inputs(panel, joblib.load(preprocessing_path))
    groups = ['market', 'financial_control', 'financial', 'filing_age']
    predictions = frozen_predictions(ROOT, market, static, indices, groups, cohort['frozen_models'])
    destination.mkdir(parents=True)
    frame = panel.loc[indices, ['date', 'ticker', 'sector', 'role', 'split', 'rv20', 'target_end']].copy()
    for key, values in predictions.items():
        frame[key] = values
    frame.to_csv(destination / 'predictions.csv', index=False)
    write_json(ROOT / 'results/TRANSFER_CONTROL_PREDICTIONS_20_V1.json', {'completed_utc': utc_now(),
        'cohort_sha256': sha256(cohort_path), 'source_panel_sha256': sha256(source),
        'source_sha256': sha256(Path(__file__)), 'transfer_module_sha256': sha256(ROOT / 'src/volrisk/transfer.py'),
        'predictions_sha256': sha256(destination / 'predictions.csv'), 'companies': frame.ticker.nunique(),
        'origins': len(frame), 'groups': groups, 'fitted_anything': False, 'scored_outcomes': False,
        'scope': 'Predictions only; outcome values absent from cache. Wait for complete text quality/alignment before scoring matched modalities.',
        'market_outcomes_2026_accessed': False})
    print('Frozen control predictions:', len(frame), 'origins;', frame.ticker.nunique(), 'companies; no scoring')


if __name__ == '__main__':
    main()
