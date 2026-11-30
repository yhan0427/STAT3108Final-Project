"""Reconstruct saved parent predictions before using the prediction-only transfer helper."""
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
    policy = read_json(ROOT / 'config/multimodal-transfer-20-v1.json')
    for name, expected in policy['frozen_models'].items():
        if sha256(ROOT / name) != expected:
            raise ValueError('Changed parent estimator/preprocessing')
    for name, key in [('MULTIMODAL_100_AUDIT_V1.json', 'parent_main_audit_sha256'),
                      ('MULTIMODAL_AGE_100_AUDIT_V1.json', 'parent_age_audit_sha256')]:
        if sha256(ROOT / 'results' / name) != policy[key]:
            raise ValueError('Changed parent calibration/specification')
    directory = ROOT / 'data/processed/multimodal-100-v1'
    manifest = read_json(directory / 'manifest.json')
    for name in ['panel.pkl', 'document_vectors.npz']:
        if sha256(directory / name) != manifest['files'][name]:
            raise ValueError('Changed parent feature data')
    panel = pd.read_pickle(directory / 'panel.pkl')
    base = pd.read_csv(ROOT / 'results/financial/multimodal-age-v1/predictions.csv')
    preprocessing = joblib.load(ROOT / 'results/financial/multimodal-100-v1/preprocessing.joblib')
    reduced = np.load(directory / 'document_vectors.npz')['reduced']
    market, static = frozen_inputs(panel, preprocessing, reduced)
    keys = panel.reset_index()[['index', 'ticker', 'date']]
    keys['date'] = keys.date.dt.strftime('%Y-%m-%d')
    sample = base.iloc[np.linspace(0, len(base) - 1, 200, dtype=int)]
    indices = sample[['ticker', 'date']].merge(keys, on=['ticker', 'date'], validate='one_to_one')['index'].to_numpy()
    groups = list(read_json(ROOT / 'results/MULTIMODAL_100_AUDIT_V1.json')['registered_plan']['masks']) + ['filing_age']
    predictions = frozen_predictions(ROOT, market, static, indices, groups, policy['frozen_models'])
    differences = {name: float(np.max(np.abs(value - sample[name].to_numpy()))) for name, value in predictions.items()}
    if max(differences.values()) > 2e-6:
        raise ValueError('Saved parent predictions not reconstructed')
    write_json(ROOT / 'results/FROZEN_TRANSFER_CHECKS_V1.json', {'completed_utc': utc_now(),
        'source_sha256': sha256(Path(__file__)), 'sample_cases': len(sample), 'procedures': len(predictions),
        'per_procedure_max_absolute_difference': differences, 'max_absolute_difference': max(differences.values()),
        'transfer_source_sha256': sha256(ROOT / 'src/volrisk/transfer.py'),
        'scope': 'Prediction-only reconstruction of evenly spaced saved parent cases across validation/evaluation; no estimator,PCA or calibration fitted.',
        'market_outcomes_2026_accessed': False})
    print('Reconstructed', len(sample), 'cases;', len(predictions), 'procedures; maximum difference', max(differences.values()))


if __name__ == '__main__':
    main()
