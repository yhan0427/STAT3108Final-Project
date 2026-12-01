"""Offline, pre-2026 reconstruction rehearsal; cannot read 2026 or fetch data."""
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.transfer import frozen_inputs, frozen_predictions
from volrisk.holdout_scoring import score_paired_cohorts


def main():
    destination = ROOT / 'results/TEMPORAL_REHEARSAL_V1.json'
    if destination.exists():
        raise FileExistsError('Preserve completed rehearsal')
    policy = read_json(ROOT / 'config/multimodal-transfer-20-v1.json')
    for name, digest in policy['frozen_models'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError('Changed model artifact')
    for name, key in [('MULTIMODAL_100_AUDIT_V1.json', 'parent_main_audit_sha256'), ('MULTIMODAL_AGE_100_AUDIT_V1.json', 'parent_age_audit_sha256')]:
        if sha256(ROOT / 'results' / name) != policy[key]:
            raise ValueError('Changed audit/calibration')
    preprocessor = joblib.load(ROOT / 'results/financial/multimodal-100-v1/preprocessing.joblib')
    inputs = [('multimodal-100-v1', 'results/financial/multimodal-age-v1/predictions.csv', 'MULTIMODAL_AGE_100_AUDIT_V1.json'),
              ('multimodal-transfer-20-v1', 'results/financial/transfer-20-v1/predictions.csv', 'MULTIMODAL_TRANSFER_AUDIT_20_V1.json')]
    frames, errors, records = [], {}, []
    for directory, prediction_file, audit_file in inputs:
        data = ROOT / 'data/processed' / directory
        manifest = read_json(data / 'manifest.json')
        for name in ['panel.pkl', 'document_vectors.npz']:
            if sha256(data / name) != manifest['files'][name]:
                raise ValueError('Changed panel/vector input')
        path = ROOT / prediction_file
        if sha256(path) != read_json(ROOT / 'results' / audit_file)['predictions_sha256']:
            raise ValueError('Changed saved predictions')
        panel = pd.read_pickle(data / 'panel.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Rehearsal refuses 2026 panel')
        stored = pd.read_csv(path, parse_dates=['date', 'target_end'])
        stored = stored.loc[stored.role.eq('held_company') & stored.split.eq('test')].copy()
        if stored.date.max() >= pd.Timestamp('2026-01-01') or stored.target_end.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Rehearsal refuses 2026 outcomes')
        keys = panel.reset_index()[['index', 'ticker', 'date']]
        aligned = stored[['ticker', 'date']].merge(keys, on=['ticker', 'date'], validate='one_to_one', how='left')
        if aligned['index'].isna().any():
            raise ValueError('Missing feature origin')
        indices = aligned['index'].to_numpy(dtype=int)
        if not np.array_equal(panel.loc[indices, 'ticker'].to_numpy(), panel.loc[indices - 59, 'ticker'].to_numpy()):
            raise ValueError('Sequence crosses company')
        np.testing.assert_allclose(panel.loc[indices, 'target'], stored.target, rtol=0, atol=1e-12)
        matrix = np.load(data / 'document_vectors.npz')['reduced']
        market, static = frozen_inputs(panel, preprocessor, matrix)
        predictions = frozen_predictions(ROOT, market, static, indices, ['financial', 'filing_age'], policy['frozen_models'])
        for name, values in predictions.items():
            difference = float(np.max(np.abs(values - stored[name].to_numpy())))
            if difference > 2e-6:
                raise ValueError(f'Forecast reconstruction failed: {name}')
            errors[directory + '/' + name] = difference
            stored[name] = values
        frames.append(stored)
        records.append({'cohort': directory, 'origins': len(stored), 'companies': stored.ticker.nunique(),
                        'panel_sha256': manifest['files']['panel.pkl'], 'saved_predictions_sha256': sha256(path)})
    contrasts = [(f'{b}_financial_calibrated', f'{b}_filing_age_calibrated') for b in ['Ridge', 'LSTM']]
    scores = score_paired_cohorts(frames, contrasts, 60, 10000, 7)
    previous = pd.read_csv(ROOT / 'results/COMPANY_DATE_SENSITIVITY_V1.csv')
    for score in scores:
        backbone = score['first'].split('_')[0]
        row = previous.loc[previous.scope.eq('pooled38') & previous.backbone.eq(backbone) & previous['first'].eq('financial') & previous.block_sessions.eq(60) & ~previous.company_resampling].iloc[0]
        if abs(score['mean'] - row.mean_qlike_difference) > 2e-6:
            raise ValueError('Score mismatch after reconstruction')
        np.testing.assert_allclose(score['ci95'], [row.ci95_low, row.ci95_high], atol=2e-6, rtol=0)
    result = {'created_utc': utc_now(), 'source_sha256': sha256(Path(__file__)), 'cohorts': records,
              'max_prediction_absolute_difference': max(errors.values()), 'per_model_errors': errors,
              'score_reconstruction': scores, 'market_outcomes_2026_accessed': False,
              'scope': 'Historical fixed-model replay from cached engineered panels and document vectors; no acquisition, new filing parsing, PCA fitting, portfolio simulation or unseen confirmation. Already-inspected outcomes; not end-to-end 2026 readiness.'}
    write_json(destination, result)
    print('Replayed', sum(r['origins'] for r in records), 'origins; max forecast error', max(errors.values()))


if __name__ == '__main__':
    main()
