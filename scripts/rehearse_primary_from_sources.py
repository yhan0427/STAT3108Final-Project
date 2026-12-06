"""Replay the primary financial-versus-age comparison from historical caches."""
from pathlib import Path
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.holdout_scoring import score_paired_cohorts
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_financials import build_temporal_financials
from volrisk.temporal_market import build_market_inputs, build_market_targets
from volrisk.temporal_sources import TemporalSources
from volrisk.transfer import frozen_inputs, frozen_predictions


def price_history(symbol, cutoff):
    path = ROOT / 'data/raw/market' / f'{symbol}.csv'
    dates = pd.read_csv(path, usecols=['date'], parse_dates=['date']).date
    if dates.empty or dates.isna().any() or dates.max() > cutoff:
        raise ValueError('Historical replay requires a bounded price cache')
    return pd.read_csv(path, parse_dates=['date']).set_index('date')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    report_name = 'PRIMARY_STAGED_REHEARSAL_V1.json' if args.snapshot else 'PRIMARY_SOURCE_REHEARSAL_V1.json'
    output = ROOT / 'results' / report_name
    if output.exists():
        raise FileExistsError('Preserve completed rehearsal')
    cutoff = pd.Timestamp('2025-12-31')
    inventory = read_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json')
    for path, expected in inventory['artifact_sha256'].items():
        if sha256(ROOT / path) != expected:
            raise ValueError(f'Frozen artifact changed: {path}')
    policy = read_json(ROOT / 'config/multimodal-transfer-20-v1.json')
    files = [
        ('original', 'multimodal-age-v1', 'entity-spells-v1.json'),
        ('transfer', 'transfer-20-v1', 'entity-spells-transfer-v1.json'),
    ]
    financial = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')
    sources = {r['ticker']: r for r in financial['companies'] if r['status'] == 'ready'}
    preprocess = joblib.load(ROOT / 'results/financial/multimodal-100-v1/preprocessing.joblib')
    bundle = None
    if args.snapshot:
        universe = pd.read_csv(ROOT / 'config/full-cohort-v1.csv').set_index('ticker')
        tickers = [ticker for group in inventory['candidate_existing_evaluation_universes'].values() for ticker in group]
        securities = {t: {'cik': int(universe.loc[t, 'cik']), 'provider_symbol': str(universe.loc[t, 'provider_symbol'])}
                      for t in tickers}
        bundle = TemporalSources(args.snapshot, cutoff, securities)
        if bundle.receipt['kind'] != 'historical_rehearsal':
            raise ValueError('This entry point accepts only historical rehearsal receipts')
    def prices(symbol):
        return bundle.market(symbol) if bundle else price_history(symbol, cutoff)

    benchmark = prices('SPY')
    # Derive origins independently of the archive prediction rows.
    origins = benchmark.index[(benchmark.index >= '2024-01-01') &
        (np.arange(len(benchmark)) + 21 <= benchmark.index.get_loc(cutoff))]
    cohorts, counts, predicted = [], {}, {}
    for cohort, directory, entity_policy in files:
        spells = read_json(ROOT / 'config' / entity_policy)['spells']
        chunks, indices, offset = [], [], 0
        tickers = inventory['candidate_existing_evaluation_universes'][cohort]
        for ticker in tickers:
            src = sources[ticker]
            facts = ROOT / src['source_path']
            if bundle:
                payload = bundle.financial(ticker)
            else:
                if sha256(facts) != src['source_sha256']:
                    raise ValueError(f'Changed Company Facts: {ticker}')
                payload = read_json(facts)
            stock = prices(ticker)
            entity_start = spells.get(ticker, {}).get('start')
            features, idx = build_market_inputs(stock, benchmark, origins, entity_start=entity_start)
            structured = build_temporal_financials(payload, features.date,
                cik=src['cik'], cutoff=cutoff, entity_start=entity_start)
            features = features.merge(structured, on='date', validate='one_to_one', sort=False)
            if len(features) != len(structured) or not pd.DatetimeIndex(features.date.iloc[idx]).equals(origins):
                raise ValueError('Financial join changed market sequence positions')
            indices.append(idx + offset)
            offset += len(features)
            chunks.append(features)
        market, static = frozen_inputs(pd.concat(chunks, ignore_index=True), preprocess)
        forecasts = frozen_predictions(ROOT, market, static, np.concatenate(indices),
            ['financial', 'filing_age'], policy['frozen_models'])
        keys = pd.MultiIndex.from_product([tickers, origins], names=['ticker', 'date']).to_frame(index=False)
        predicted[cohort] = keys.assign(**forecasts)
    # Evaluation begins only after both cohorts have been predicted.
    for cohort, directory, _ in files:
        tickers = inventory['candidate_existing_evaluation_universes'][cohort]
        outcomes = [build_market_targets(prices(ticker).adj_close, origins, cutoff,
                                    reference_calendar=benchmark.index)
                    .assign(ticker=ticker) for ticker in tickers]
        frame = predicted[cohort].merge(pd.concat(outcomes, ignore_index=True), on=['ticker', 'date'],
                                        how='left', validate='one_to_one')
        if frame.target.isna().any():
            raise ValueError('Missing evaluation outcome')
        prediction_file = ROOT / 'results/financial' / directory / 'predictions.csv'
        if sha256(prediction_file) != inventory['cohorts'][cohort]['predictions_sha256']:
            raise ValueError('Archived predictions changed')
        reference = pd.read_csv(prediction_file, parse_dates=['date'])
        reference = reference.loc[reference.role.eq('held_company') & reference.split.eq('test')]
        columns = ['target', *predicted[cohort].columns.drop(['ticker', 'date'])]
        merged = frame.merge(reference[['date', 'ticker', *columns]], on=['date', 'ticker'],
                             suffixes=('', '_archive'), validate='one_to_one')
        if len(merged) != len(frame) or len(frame) != len(reference):
            raise ValueError('Archive and independently generated origin rosters differ')
        error = max(float(np.max(np.abs(merged[c] - merged[c + '_archive']))) for c in columns)
        if not np.isfinite(error) or error > 2e-6:
            raise ValueError('Archived forecasts and rebuilt data do not reconcile')
        counts[cohort] = {'origins': len(frame), 'firms': frame.ticker.nunique(), 'maximum_absolute_difference': error}
        cohorts.append(frame)
        print(cohort, counts[cohort], flush=True)
    pairs = [(f'{b}_financial_calibrated', f'{b}_filing_age_calibrated') for b in ['Ridge', 'LSTM']]
    scores = score_paired_cohorts(cohorts, pairs, block=60)
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)), 'cohorts': counts,
        'scores': scores, 'market_outcomes_2026_accessed': False,
        'snapshot_receipt_sha256': sha256(bundle.directory / 'receipt.json') if bundle else None,
        'scope': 'Primary historical pipeline from existing adjusted-price and SEC caches, with fixed transforms and weights. Archived evaluation labels and forecasts are used after prediction for reconciliation only. No fitting, new source acquisition, text branch or 2026 access.'})


if __name__ == '__main__':
    main()
