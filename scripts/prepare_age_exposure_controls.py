"""Supplement original baskets with age-model validation controls; no test labels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal import freeze_validation_exposure


def main():
    dest = ROOT / 'results/AGE_EXPOSURE_CONTROLS_V1.json'
    if dest.exists():
        raise FileExistsError('Preserve previously registered supplemental controls')
    predictions = ROOT / 'results/financial/multimodal-age-v1/predictions.csv'
    audit_path = ROOT / 'results/MULTIMODAL_AGE_100_AUDIT_V1.json'
    original = ROOT / 'results/MULTIMODAL_PORTFOLIO_AUDIT_V1.json'
    audit, decision = read_json(audit_path), read_json(original)
    if sha256(predictions) != audit['predictions_sha256']:
        raise ValueError('Frozen predictions changed')
    models = ['Ridge_filing_age', 'LSTM_filing_age', 'Ridge_filing_age_calibrated', 'LSTM_filing_age_calibrated']
    # Load only decision-time columns. Target and target_end are not read at all.
    columns = ['date', 'ticker', 'role', 'split', *models]
    frame = pd.read_csv(predictions, usecols=columns, parse_dates=['date'])
    frame = frame.loc[frame.role.eq('held_company') & frame.split.eq('validation')].copy()
    if frame.empty or frame.date.min() < pd.Timestamp('2022-01-01') or frame.date.max() >= pd.Timestamp('2024-01-01'):
        raise ValueError('Validation rows outside declared period')
    frame = frame.drop(columns=['role', 'split'])
    if frame.duplicated(['date', 'ticker']).any():
        raise ValueError('Duplicate validation predictions')
    baskets = decision['plan']['baskets']
    symbols = sorted({ticker for weights in baskets.values() for ticker in weights})
    prices, hashes = {}, {}
    for symbol in symbols:
        path = ROOT / f'data/raw/market/{symbol}.csv'
        raw = pd.read_csv(path, usecols=['date', 'adj_close'], parse_dates=['date']).set_index('date').adj_close
        if raw.index.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Unexpected 2026 price in development cache')
        # The last eligible signal is in November 2023; all computation and
        # the required following-session index are restricted to validation history.
        raw = raw.loc[:'2023-12-31'].copy()
        prices[symbol], hashes[symbol] = raw, sha256(path)
    prices = pd.DataFrame(prices).sort_index()
    constants = {}
    for basket, weights in baskets.items():
        sub = frame.loc[frame.ticker.isin(weights)].copy()
        counts = sub.groupby('date').ticker.nunique()
        sub = sub.loc[sub.date.isin(counts.index[counts.eq(len(weights))])]
        if sub.empty or sub.date.max() >= pd.Timestamp('2024-01-01'):
            raise ValueError('Missing or invalid validation basket')
        constants[basket] = {}
        for model in models:
            value = freeze_validation_exposure(prices, sub, weights, model, decision['plan']['target'])
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Invalid exposure')
            constants[basket][model] = value
    write_json(dest, {'created_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'predictions_sha256': sha256(predictions), 'age_audit_sha256': sha256(audit_path),
        'original_portfolio_audit_sha256': sha256(original), 'price_sha256': hashes,
        'exposures': constants, 'market_outcomes_2026_accessed': False,
        'scope': 'Supplementary 2022–23 held-company validation price/prediction controls for original baskets; target columns not read, no training or calibration, no 2026 data. The input file is read before date slicing; only prices through 2023 enter the calculation. Not an untouched study or final protocol registration.'})
    print('Prepared', sum(map(len, constants.values())), 'supplementary validation-only controls.')


if __name__ == '__main__':
    main()
