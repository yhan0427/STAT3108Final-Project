"""Independently reproduce frozen calibration using only non-held validation rows."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.aligned import variance_calibration
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    destination = ROOT / 'results/CALIBRATION_SEPARATION_V1.json'
    if destination.exists():
        raise FileExistsError('Preserve completed calibration audit')
    policy = read_json(ROOT / 'config/multimodal-transfer-20-v1.json')
    audits = [('MULTIMODAL_100_AUDIT_V1.json', 'parent_main_audit_sha256'),
              ('MULTIMODAL_AGE_100_AUDIT_V1.json', 'parent_age_audit_sha256')]
    calibration = {}
    for file, key in audits:
        path = ROOT / 'results' / file
        if sha256(path) != policy[key]:
            raise ValueError('Frozen calibration audit changed')
        calibration.update(read_json(path)['calibration'])
    data = ROOT / 'results/financial/multimodal-age-v1/predictions.csv'
    if sha256(data) != read_json(ROOT / 'results/MULTIMODAL_AGE_100_AUDIT_V1.json')['predictions_sha256']:
        raise ValueError('Saved forecasts changed')
    # Read only columns needed for calibration and split verification.
    fields = ['date', 'ticker', 'role', 'split', 'target', 'target_end', *calibration]
    frame = pd.read_csv(data, usecols=fields, parse_dates=['date', 'target_end'])
    validation = frame.loc[frame.role.eq('training_company') & frame.split.eq('validation')].copy()
    if validation.empty or validation.date.min() < pd.Timestamp('2022-01-01') or validation.target_end.max() >= pd.Timestamp('2024-01-01'):
        raise ValueError('Validation origin/label crosses declared boundary')
    if validation.date.isna().any() or validation.target_end.isna().any() or validation.duplicated(['ticker', 'date']).any():
        raise ValueError('Missing or duplicate validation observations')
    eligible_tickers = set(validation.ticker)
    held_tickers = set(frame.loc[frame.role.eq('held_company'), 'ticker'])
    if eligible_tickers & held_tickers:
        raise ValueError('Held companies present in calibration')
    # Discard all test and held-company rows before calculating anything.
    del frame
    errors = {}
    for model, expected in calibration.items():
        got = variance_calibration(validation.target, validation[model])
        errors[model] = abs(got - expected)
        if errors[model] > 1e-12:
            raise ValueError('Calibration factor mismatch: ' + model)
    write_json(destination, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'predictions_sha256': sha256(data), 'calibration_factors_checked': len(errors),
        'validation_rows': len(validation), 'validation_companies': len(eligible_tickers),
        'first_origin': str(validation.date.min().date()), 'last_origin': str(validation.date.max().date()),
        'last_label_end': str(validation.target_end.max().date()), 'per_model_absolute_error': errors,
        'maximum_absolute_error': max(errors.values()), 'market_outcomes_2026_accessed': False,
        'scope': 'Verifies saved factors against pooled 2022–23 training-company validation predictions and labels. Loading CSV initially reads existing test rows; test rows are excluded before calculating. Does not certify upstream feature provenance, selection history or pretraining corpus.'})
    print('Recomputed', len(errors), 'factors from', len(validation), 'non-held validation rows; max error', max(errors.values()))


if __name__ == '__main__':
    main()
