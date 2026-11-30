"""Offline inventory of frozen artifacts; never acquire or score sealed data.

This is a readiness check, not a final protocol registration or authorization.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now
from volrisk.temporal import freeze_validation_exposure


def main():
    policy = read_json(ROOT / 'config/multimodal-transfer-20-v1.json')
    expected = dict(policy['frozen_models'])
    expected.update({
        'results/MULTIMODAL_100_AUDIT_V1.json': policy['parent_main_audit_sha256'],
        'results/MULTIMODAL_AGE_100_AUDIT_V1.json': policy['parent_age_audit_sha256'],
        'data/processed/multimodal-100-v1/training_document_pca.joblib': policy['pca_sha256'],
    })
    for name, digest in expected.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Frozen artifact changed: {name}')

    cohorts = [
        ('original', 'results/financial/multimodal-age-v1/predictions.csv',
         'results/MULTIMODAL_AGE_100_AUDIT_V1.json', 'results/MULTIMODAL_PORTFOLIO_AUDIT_V1.json'),
        ('transfer', 'results/financial/transfer-20-v1/predictions.csv',
         'results/MULTIMODAL_TRANSFER_AUDIT_20_V1.json', 'results/TRANSFER_PORTFOLIO_20_AUDIT_V1.json'),
    ]
    summaries, universes, constants = {}, {}, {}
    max_error = 0.
    for name, predictions, audit_name, decision_name in cohorts:
        source, decision = read_json(ROOT / audit_name), read_json(ROOT / decision_name)
        if sha256(ROOT / predictions) != source['predictions_sha256']:
            raise ValueError('Changed saved predictions')
        frame = pd.read_csv(ROOT / predictions, parse_dates=['date', 'target_end'])
        if frame.date.max() >= pd.Timestamp('2026-01-01') or frame.target_end.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Readiness check must use pre-2026 data only')
        held = frame.loc[frame.role.eq('held_company')]
        validation = held.loc[held.split.eq('validation')].copy()
        evaluation = held.loc[held.split.eq('test')]
        if validation.empty or evaluation.empty or held.duplicated(['date', 'ticker']).any():
            raise ValueError('Invalid frozen company partitions')
        universes[name] = sorted(evaluation.ticker.unique())
        summaries[name] = {'companies': len(universes[name]), 'evaluation_origins': len(evaluation),
                           'predictions_sha256': sha256(ROOT / predictions),
                           'decision_audit_sha256': sha256(ROOT / decision_name)}
        plan = decision['plan']
        models = list(next(iter(decision['frozen_validation_exposures'].values())))
        # The historical parent application predates the supplementary age group.
        # Only reproduce constants actually registered in each decision study.
        symbols = sorted({t for weights in plan['baskets'].values() for t in weights})
        prices = {}
        for ticker in symbols:
            price = pd.read_csv(ROOT / f'data/raw/market/{ticker}.csv', parse_dates=['date']).set_index('date').adj_close
            if price.index.max() >= pd.Timestamp('2026-01-01'):
                raise ValueError('Unexpected sealed prices in development cache')
            prices[ticker] = price
        prices = pd.DataFrame(prices).sort_index()
        # Deliberately discard all target labels before reconstructing the control.
        validation = validation[['date', 'ticker', *models]]
        constants[name] = {}
        for basket, weights in plan['baskets'].items():
            subset = validation.loc[validation.ticker.isin(weights)]
            counts = subset.groupby('date').ticker.nunique()
            subset = subset.loc[subset.date.isin(counts.index[counts.eq(len(weights))])]
            values = {}
            for model in models:
                value = freeze_validation_exposure(prices, subset, weights, model, plan['target'])
                error = abs(value - decision['frozen_validation_exposures'][basket][model])
                max_error = max(max_error, error)
                if not np.isfinite(value) or not 0 <= value <= 1 or error > 1e-12:
                    raise ValueError('Frozen validation control not reproduced')
                values[model] = value
            constants[name][basket] = values
    if set(universes['original']) & set(universes['transfer']):
        raise ValueError('Overlapping evaluated-company cohorts')
    result = {
        'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'status': 'OFFLINE INVENTORY PASSED; FINAL PROTOCOL NOT REGISTERED; 2026 STILL SEALED',
        'frozen_artifacts_checked': len(expected), 'artifact_sha256': expected,
        'cohorts': summaries, 'candidate_existing_evaluation_universes': universes,
        'validation_controls_reconstructed': sum(len(v) for baskets in constants.values() for v in baskets.values()),
        'max_control_absolute_difference': max_error,
        'frozen_validation_exposures': constants,
        'market_outcomes_2026_accessed': False,
        'scope': 'Reads only historical saved predictions/prices. No fitting, download or 2026 scoring. Does not establish final acquisition dates, text QA completion for new filings, future coverage, pretrained cutoff or user authorization.',
        'remaining_before_access': [
            'Finalize evaluation window, common-company rule and vendor-snapshot reconciliation tolerances.',
            'Register a small primary comparison family and separate secondary modality/application comparisons.',
            'Pin feature acquisition/QA rules and missing-data handling before outcomes; never replace firms by performance.',
            'Pin all inference and evaluation source hashes, frozen calibration and validation exposures in the final protocol.',
            'Exclude Timestral from claimed fresh 2026 confirmation unless independent pretraining-cutoff evidence permits it.',
            'Obtain explicit user authorization after the final protocol freeze; this inventory does not open the holdout.',
        ],
    }
    write_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json', result)
    print(f"Verified {len(expected)} frozen artifacts and {result['validation_controls_reconstructed']} validation controls; max difference {max_error:.3g}. 2026 remains sealed.")


if __name__ == '__main__':
    main()
