"""Validate an independent market snapshot against the registered calendar and cache."""
from pathlib import Path

import numpy as np
import pandas as pd

from .io import sha256
from .snapshot_checks import compare_adjusted_returns
from .dataset import MARKET_FEATURES, market_features


def verify_market_snapshot(staged, historical, symbols, calendar, cutoff, *, tolerance=1e-6,
                           feature_tolerance=1e-6, overlap_cutoff='2025-12-31'):
    """Return checks and byte hashes for a complete staged snapshot.

    Calendar dates must come from the registered reference calendar, not from
    a union or intersection of the supplied security files. An initial listing
    may begin later than the calendar, but overlapping historical dates may
    not disappear. This check neither fetches nor authorizes market data.
    """
    staged, historical = Path(staged).resolve(), Path(historical).resolve()
    if not isinstance(symbols, (tuple, list)) or not symbols or len(set(symbols)) != len(symbols):
        raise ValueError('Expected a unique, fixed symbol roster')
    calendar = pd.DatetimeIndex(pd.to_datetime(calendar, errors='raise'))
    cutoff, overlap_cutoff = pd.Timestamp(cutoff), pd.Timestamp(overlap_cutoff)
    if (calendar.empty or calendar.hasnans or calendar.has_duplicates or
            not calendar.is_monotonic_increasing or calendar[-1] != cutoff):
        raise ValueError('Invalid reference calendar or cutoff')
    if staged == historical:
        raise ValueError('Stage the candidate separately from historical files')
    if 'SPY' not in symbols or not np.isfinite(feature_tolerance) or feature_tolerance < 0:
        raise ValueError('An SPY benchmark and valid feature tolerance are required')
    needed = ['adj_close', 'close', 'high', 'low', 'volume']
    result, old_frames, new_frames = {}, {}, {}
    for symbol in symbols:
        if not isinstance(symbol, str) or not symbol or Path(symbol).name != symbol:
            raise ValueError('Invalid roster symbol')
        path = staged / f'{symbol}.csv'
        original_path = historical / f'{symbol}.csv'
        if path.resolve().parent != staged or path.resolve() == original_path.resolve():
            raise ValueError(f'{symbol}: staged path is not independent')
        digest = sha256(path)
        price = pd.read_csv(path, usecols=['date', *needed], parse_dates=['date']).set_index('date')
        old = pd.read_csv(original_path, usecols=['date', *needed], parse_dates=['date']).set_index('date')
        old = old.loc[old.index <= min(overlap_cutoff, cutoff)]
        if price.empty or not price.index.equals(calendar[calendar >= price.index[0]]):
            raise ValueError(f'{symbol}: staged dates differ from the reference calendar')
        if (not np.isfinite(price.to_numpy(dtype=float)).all()
                or (price[needed[:-1]] <= 0).any().any() or (price.volume < 0).any()):
            raise ValueError(f'{symbol}: invalid staged market values')
        if sha256(path) != digest:
            raise ValueError(f'{symbol}: staged bytes changed during verification')
        try:
            overlap = compare_adjusted_returns(old.adj_close, price.adj_close, tolerance=tolerance)
        except ValueError as error:
            raise ValueError(f'{symbol}: {error}') from error
        result[symbol] = {'sha256': digest, 'rows': len(price), **overlap}
        old_frames[symbol], new_frames[symbol] = old, price.loc[old.index]
    config = {'horizon': 20, 'annualization': 252, 'lookback': 60,
              'train_start': '1900-01-01', 'validation_start': '1900-01-02',
              'test_start': '1900-01-03', 'test_end_exclusive': '1900-01-04'}
    for symbol in symbols:
        old, new = old_frames[symbol], new_frames[symbol]
        old_features = market_features(old, old_frames['SPY'].loc[old.index], config)[MARKET_FEATURES]
        new_features = market_features(new, new_frames['SPY'].loc[new.index], config)[MARKET_FEATURES]
        if not np.array_equal(old_features.isna(), new_features.isna()):
            raise ValueError(f'{symbol}: market feature availability changed')
        errors = (old_features - new_features).abs().max().fillna(0)
        if not np.isfinite(errors).all() or errors.max() > feature_tolerance:
            raise ValueError(f'{symbol}: overlap market feature discrepancy in {errors.idxmax()}')
        result[symbol]['max_absolute_feature_difference'] = {name: float(value) for name, value in errors.items()}
        result[symbol]['feature_tolerance'] = float(feature_tolerance)
    return result
