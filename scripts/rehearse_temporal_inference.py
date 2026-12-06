"""Verify the general temporal inference and outcome interfaces on the two archived cohorts."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_covariates import candidate_calendar, load_candidate_covariates
from volrisk.temporal_inference import attach_temporal_targets, predict_temporal_cohorts
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.transfer import TEXT_METADATA


def main():
    output = ROOT / 'results/TEMPORAL_INFERENCE_REHEARSAL_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed rehearsal')
    config_path = ROOT / 'config/temporal-2026-candidate-v2.json'
    config = read_json(config_path)
    inventory = read_json(ROOT / config['roster_source'])
    roster = inventory[config['roster_key']]
    schedule, candidate_origins = candidate_calendar(config)
    candidate, _ = load_candidate_covariates(ROOT, config, roster, candidate_origins)
    for path, digest in inventory['artifact_sha256'].items():
        if sha256(ROOT / path) != digest:
            raise ValueError('Frozen artifact changed')
    cutoff = pd.Timestamp('2025-12-31')

    def market(symbol):
        path = ROOT / 'data/raw/market' / f'{symbol}.csv'
        dates = pd.read_csv(path, usecols=['date'], parse_dates=['date']).date
        if dates.empty or dates.isna().any() or dates.max() > cutoff:
            raise ValueError('Historical price outside pre-2026 window')
        return pd.read_csv(path, parse_dates=['date']).set_index('date')

    calendar = market('SPY').index
    origins = calendar[(calendar >= '2024-01-01') & (np.arange(len(calendar)) + 21 < len(calendar))]
    prepared, matrices, offset = [], [], 0
    for cohort, name in [('original', 'multimodal-100-v1'), ('transfer', 'multimodal-transfer-20-v1')]:
        folder = ROOT / 'data/processed' / name
        manifest = read_json(folder / 'manifest.json')
        for file in ['panel.pkl', 'document_vectors.npz']:
            if sha256(folder / file) != manifest['files'][file]:
                raise ValueError('Historical panel changed')
        panel = pd.read_pickle(folder / 'panel.pkl')
        if panel.date.max() > cutoff:
            raise ValueError('Historical covariates outside pre-2026 window')
        columns = ['ticker', 'date', *V3_FEATURES, 'text_document_id', *TEXT_METADATA]
        frame = panel.loc[panel.ticker.isin(roster[cohort]) & panel.date.isin(origins), columns].copy()
        ids = frame.text_document_id
        frame.loc[ids.ge(0), 'text_document_id'] = ids.loc[ids.ge(0)] + offset
        reduced = np.load(folder / 'document_vectors.npz', allow_pickle=False)['reduced']
        offset += len(reduced)
        matrices.append(reduced)
        prepared.append(frame.assign(cohort=cohort))
    source = read_json(ROOT / config['model_inventory'])
    spells = {cohort: read_json(ROOT / path)['spells'] for cohort, path in config['entity_policies'].items()}
    groups = ['market', 'filing_age', 'financial', 'text_control', 'text', 'financial_text_control', 'all']
    forecasts = predict_temporal_cohorts(ROOT, market, spells, roster, origins, pd.concat(prepared),
                                         np.concatenate(matrices), groups, source['frozen_models'])
    evaluated = attach_temporal_targets(forecasts, market, origins, cutoff, calendar)
    results = {}
    for cohort, archive in [('original', 'multimodal-age-v1'), ('transfer', 'transfer-20-v1')]:
        file = ROOT / 'results/financial' / archive / 'predictions.csv'
        if sha256(file) != inventory['cohorts'][cohort]['predictions_sha256']:
            raise ValueError('Archived forecast file changed')
        reference = pd.read_csv(file, parse_dates=['date'])
        reference = reference.loc[reference.role.eq('held_company') & reference.split.eq('test')]
        keys = ['ticker', 'date']
        frame = evaluated[cohort].set_index(keys).sort_index()
        reference = reference.set_index(keys).sort_index()
        if not set(frame.index) == set(reference.index):
            raise ValueError('Generated historical forecast keys differ')
        columns = [c for c in frame if c != 'target_start' and c != 'target_end']
        differences = (frame[columns] - reference[columns]).abs().to_numpy()
        if not np.isfinite(differences).all() or differences.max() > 2e-6:
            raise ValueError('Archived predictions and labels do not reconcile')
        results[cohort] = {'origins': len(frame), 'compared_columns': len(columns),
                           'maximum_absolute_difference': float(differences.max())}
    write_json(output, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'candidate_config_sha256': sha256(config_path), 'historical_replay': results,
        'scheduled_2026_sessions': len(schedule), 'verified_2026_covariate_rows': len(candidate),
        'market_outcomes_2026_accessed': False,
        'scope': 'Calls the shared inference and outcome interfaces on archived historical prices and filing inputs. Independently validates staged 2026 filing inputs without reading 2026 market data.'})
    print(results)


if __name__ == '__main__':
    main()
