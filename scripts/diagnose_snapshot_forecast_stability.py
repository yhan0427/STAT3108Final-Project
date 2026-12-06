"""Measure the effect of price-vintage differences on historical forecasts only."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.dataset import MARKET_FEATURES, market_features
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_inference import predict_temporal_cohorts
from volrisk.temporal_registration import load_frozen_registration
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.transfer import TEXT_METADATA


def main():
    output = ROOT / 'results/TEMPORAL_SNAPSHOT_FORECAST_STABILITY_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed diagnostic')
    registration_path, _, settings = load_frozen_registration(ROOT)
    inventory = read_json(ROOT / settings['roster_source'])
    roster = inventory[settings['roster_key']]
    stopped = read_json(ROOT / 'results/TEMPORAL_2026_SNAPSHOT_STOP_V1.json')
    old_root = ROOT / 'data/raw/market'
    new_root = ROOT / 'data/raw/temporal-2026-market/v1'
    fields = ['date', 'adj_close', 'close', 'high', 'low', 'volume']

    def files(folder):
        def read(symbol):
            path = folder / f'{symbol}.csv'
            if folder == new_root and sha256(path) != stopped['per_symbol'][symbol]['staged_sha256']:
                raise ValueError('Candidate bytes changed since the original stop')
            data = pd.read_csv(path, usecols=fields, dtype=str)
            data = data.loc[data.date.le('2025-12-31')].copy()
            data.date = pd.to_datetime(data.date)
            return data.set_index('date').astype(float)
        return read

    old, fresh = files(old_root), files(new_root)
    calendar = old('SPY').index
    origins = calendar[(calendar >= '2024-01-01') & (np.arange(len(calendar)) + 21 < len(calendar))]
    pieces, matrices, offset = [], [], 0
    for cohort, panel_name in [('original', 'multimodal-100-v1'), ('transfer', 'multimodal-transfer-20-v1')]:
        directory = ROOT / 'data/processed' / panel_name
        manifest = read_json(directory / 'manifest.json')
        for artifact in ['panel.pkl', 'document_vectors.npz']:
            if sha256(directory / artifact) != manifest['files'][artifact]:
                raise ValueError('Historical feature archive changed')
        panel = pd.read_pickle(directory / 'panel.pkl')
        if panel.date.max() > pd.Timestamp('2025-12-31'):
            raise ValueError('This diagnostic requires historical features')
        columns = ['date', 'ticker', *V3_FEATURES, 'text_document_id', *TEXT_METADATA]
        selected = panel.loc[panel.ticker.isin(roster[cohort]) & panel.date.isin(origins), columns].copy()
        mask = selected.text_document_id.ge(0)
        selected.loc[mask, 'text_document_id'] += offset
        vectors = np.load(directory / 'document_vectors.npz', allow_pickle=False)['reduced']
        matrices.append(vectors)
        offset += len(vectors)
        pieces.append(selected.assign(cohort=cohort))
    spells = {cohort: read_json(ROOT / p)['spells'] for cohort, p in settings['entity_policies'].items()}
    groups = ['market', 'filing_age', 'financial', 'text_control', 'text', 'financial_text_control', 'all']
    frozen = read_json(ROOT / settings['model_inventory'])['frozen_models']
    def forecast(source):
        return predict_temporal_cohorts(ROOT, source, spells, roster, origins,
            pd.concat(pieces, ignore_index=True), np.concatenate(matrices), groups, frozen)

    results = {}
    historical, staged = forecast(old), forecast(fresh)
    for cohort, frame in historical.items():
        keys = ['ticker', 'date']
        a, b = frame.set_index(keys), staged[cohort].set_index(keys)
        if not a.index.equals(b.index):
            raise ValueError('Forecast origin mismatch between vintages')
        errors = (a - b).abs()
        results[cohort] = {'origins': len(a), 'max_prediction_absolute_change': float(errors.max().max()),
            'per_model_max_absolute_change': errors.max().to_dict()}
    probe = {'horizon': 20, 'annualization': 252, 'lookback': 60, 'train_start': '1900-01-01',
             'validation_start': '1900-01-02', 'test_start': '1900-01-03', 'test_end_exclusive': '1900-01-04'}
    features = dict.fromkeys(MARKET_FEATURES, 0.)
    old_spy, new_spy = old('SPY'), fresh('SPY')
    for symbol in [*sorted(set().union(*roster.values())), 'SPY']:
        a, b = old(symbol), fresh(symbol)
        left = market_features(a, old_spy.loc[a.index], probe)[MARKET_FEATURES]
        right = market_features(b, new_spy.loc[b.index], probe)[MARKET_FEATURES]
        for name, value in (left - right).abs().max().items():
            features[name] = max(features[name], float(value))
    write_json(output, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'registration_sha256': sha256(registration_path), 'max_overlapping_feature_change': features,
        'historical_forecast_changes': results, 'market_outcomes_2026_scored': False,
        'scope': 'Pre-2026 features and frozen historical forecasts only. No labels or evaluation metrics. Does not revise the stopped registration or authorize an amended gate.'})
    print(results.keys(), {name: row['max_prediction_absolute_change'] for name, row in results.items()})


if __name__ == '__main__':
    main()
