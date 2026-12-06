"""Prediction-only stages shared by the temporal rehearsal and candidate run."""
import joblib
import numpy as np
import pandas as pd

from .temporal_market import build_market_inputs, build_market_targets
from .transfer import frozen_inputs, frozen_predictions


def predict_temporal_cohorts(root, market_source, spells, roster, origins,
                             covariates, vectors, groups, frozen_hashes):
    """Produce firm-date forecasts without creating targets or fitting parameters."""
    from pathlib import Path
    from .io import sha256

    root = Path(root)
    preprocessor = 'results/financial/multimodal-100-v1/preprocessing.joblib'
    if sha256(root / preprocessor) != frozen_hashes[preprocessor]:
        raise ValueError('Frozen preprocessing changed')
    preprocessing = joblib.load(root / preprocessor)
    benchmark = market_source('SPY')
    outputs = {}
    for cohort, tickers in roster.items():
        panels, indices, offset = [], [], 0
        for ticker in tickers:
            features, positions = build_market_inputs(market_source(ticker), benchmark, origins,
                entity_start=spells[cohort].get(ticker, {}).get('start'))
            accounting_text = covariates.loc[covariates.cohort.eq(cohort) & covariates.ticker.eq(ticker)]
            if len(accounting_text) != len(origins) or set(accounting_text.date) != set(origins):
                raise ValueError(f'Missing inference covariates for {ticker}')
            joined = features.merge(accounting_text.drop(columns=['cohort', 'ticker']), on='date',
                how='left', sort=False, validate='one_to_one')
            if not pd.DatetimeIndex(joined.date.iloc[positions]).equals(origins):
                raise ValueError('Covariate join moved a market sequence')
            if vectors is not None:
                joined['text_document_id'] = joined.text_document_id.fillna(-1).astype(int)
            indices.append(positions + offset)
            panels.append(joined)
            offset += len(joined)
        market, static = frozen_inputs(pd.concat(panels, ignore_index=True), preprocessing, vectors)
        forecasts = frozen_predictions(root, market, static, np.concatenate(indices), groups, frozen_hashes)
        keys = pd.MultiIndex.from_product([tickers, origins], names=['ticker', 'date']).to_frame(index=False)
        outputs[cohort] = keys.assign(**forecasts)
    return outputs


def attach_temporal_targets(forecasts, market_source, origins, cutoff, calendar):
    """Derive the mature targets as a separate post-inference step."""
    evaluated = {}
    for cohort, frame in forecasts.items():
        targets = []
        for ticker in frame.ticker.unique():
            price = market_source(ticker)
            values = build_market_targets(price.adj_close, origins, cutoff, reference_calendar=calendar)
            targets.append(values.assign(ticker=ticker, rv20=(
                np.log(price.adj_close).diff().rolling(20).std(ddof=0) * np.sqrt(252)).loc[origins].to_numpy()))
        merged = frame.merge(pd.concat(targets, ignore_index=True), on=['ticker', 'date'],
                             how='left', validate='one_to_one')
        if merged.target.isna().any() or merged.rv20.isna().any():
            raise ValueError('Unmatched forecast or persistence value')
        evaluated[cohort] = merged
    return evaluated
