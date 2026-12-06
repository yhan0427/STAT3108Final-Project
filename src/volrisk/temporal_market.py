"""Build fixed-origin market inputs separately from post-origin outcomes."""
import numpy as np
import pandas as pd

from .aligned import execution_target
from .dataset import MARKET_FEATURES, market_features
from .entity_spells import current_spell_windows


def build_market_inputs(stock, benchmark, origins, *, entity_start=None):
    """Construct frozen model inputs using prices through the last signal only."""
    origins = pd.DatetimeIndex(origins)
    if origins.empty or origins.hasnans or origins.has_duplicates or not origins.is_monotonic_increasing:
        raise ValueError('Origins must be unique chronological sessions')
    if not isinstance(stock.index, pd.DatetimeIndex) or not isinstance(benchmark.index, pd.DatetimeIndex):
        raise ValueError('Market histories must have dated indices')
    if stock.empty or benchmark.empty or not stock.index.is_monotonic_increasing or stock.index.has_duplicates:
        raise ValueError('Invalid stock history')
    stock = stock.loc[:origins[-1]]
    benchmark = benchmark.loc[stock.index[0]:origins[-1]]
    for data in (stock, benchmark):
        price = data['adj_close'].to_numpy(dtype=float)
        if not np.isfinite(price).all() or (price <= 0).any():
            raise ValueError('Nonfinite or nonpositive adjusted prices')
    required = stock[['high', 'low', 'close', 'volume']].to_numpy(dtype=float)
    if not np.isfinite(required).all() or (stock.volume < 0).any():
        raise ValueError('Invalid market features')
    positions = stock.index.get_indexer(origins)
    if (positions < 0).any():
        raise ValueError('Origin missing from stock calendar')
    config = {'horizon': 20, 'annualization': 252, 'lookback': 60,
              'train_start': '1900-01-01', 'validation_start': '1900-01-02',
              'test_start': '1900-01-03', 'test_end_exclusive': '1900-01-04'}
    # The legacy producer also calculates a historical target and partition.
    # Only past-only feature columns and market readiness are extracted here.
    data = market_features(stock, benchmark, config)
    ready = data.rv20.notna().rolling(512, min_periods=512).sum().eq(512) & data.sequence_ready
    if entity_start:
        sequence, context = current_spell_windows(data.date, entity_start)
        ready &= sequence & context & data.date.ge(pd.Timestamp(entity_start))
    if not ready.iloc[positions].all():
        raise ValueError('Insufficient guarded market history at an origin')
    return data[['date', *MARKET_FEATURES]], positions


def build_market_targets(adjusted_close, origins, cutoff, *, reference_calendar):
    """Construct 20-session targets once the execution window has matured."""
    cutoff = pd.Timestamp(cutoff)
    if not adjusted_close.index.is_monotonic_increasing or adjusted_close.index.has_duplicates or cutoff not in adjusted_close.index:
        raise ValueError('Outcome history requires unique ordered sessions through cutoff')
    prices = adjusted_close.loc[:cutoff].astype(float)
    calendar = pd.DatetimeIndex(reference_calendar)
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing or cutoff not in calendar:
        raise ValueError('Invalid reference calendar through cutoff')
    if not prices.index.equals(calendar[(calendar >= prices.index[0]) & (calendar <= cutoff)]):
        raise ValueError('Outcome sessions differ from the reference calendar')
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError('Nonfinite or nonpositive adjusted prices')
    origins = pd.DatetimeIndex(origins)
    positions = prices.index.get_indexer(origins)
    if origins.empty or origins.hasnans or origins.has_duplicates or (positions < 0).any() or (positions + 21 >= len(prices)).any():
        raise ValueError('Missing or immature target')
    target = execution_target(np.log(prices).diff()).iloc[positions].to_numpy()
    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError('Invalid realized volatility')
    return pd.DataFrame({'date': origins, 'target_start': prices.index[positions + 2],
                         'target_end': prices.index[positions + 21], 'target': target})
