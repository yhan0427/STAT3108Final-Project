"""Pure checks for a proposed temporal holdout; no acquisition or scoring."""
import numpy as np
import pandas as pd


def validate_balanced_origins(frame, tickers, start, cutoff, trading_calendar, horizon=20, lag=1):
    """Check a fully matured, common panel against its explicit trading calendar.

    Input is the complete trading-session panel including the pre-origin context
    and future closes needed to mature targets. Observations must have a common
    calendar and boolean feature_ready; missing financial/text values can be
    represented by the trained model's missingness handling before this gate.
    """
    required = {'date', 'ticker', 'feature_ready'}
    if not required.issubset(frame.columns) or frame.duplicated(['date', 'ticker']).any():
        raise ValueError('Missing columns or duplicate company-date rows')
    expected = set(tickers)
    if not expected or len(expected) != len(tickers) or set(frame.ticker) != expected:
        raise ValueError('Ticker roster differs from fixed sample')
    dates = pd.to_datetime(frame.date, errors='raise')
    if dates.isna().any() or frame.feature_ready.isna().any() or not frame.feature_ready.isin([True, False]).all():
        raise ValueError('Invalid dates or feature readiness')
    sample = frame.assign(date=dates).copy()
    if sample.duplicated(['date', 'ticker']).any():
        raise ValueError('Duplicate company-date rows after date normalization')
    calendar = pd.DatetimeIndex(pd.to_datetime(trading_calendar, errors='raise'))
    if calendar.hasnans or calendar.has_duplicates or not calendar.is_monotonic_increasing:
        raise ValueError('Reference calendar must have unique sorted dates')
    if not pd.DatetimeIndex(sorted(sample.date.unique())).equals(calendar):
        raise ValueError('Panel dates differ from independently supplied reference calendar')
    counts = sample.groupby('date').ticker.nunique()
    if not counts.eq(len(expected)).all():
        raise ValueError('Missing company-date observations')
    if horizon < 2 or lag < 0:
        raise ValueError('Invalid target timing')
    start, cutoff = pd.Timestamp(start), pd.Timestamp(cutoff)
    if cutoff not in calendar or start > cutoff:
        raise ValueError('Cutoff must be an observed trading session after start')
    end_index = calendar.get_loc(cutoff)
    origin_end = end_index - horizon - lag
    if origin_end < 0:
        raise ValueError('Insufficient mature target history')
    eligible = calendar[(calendar >= start) & (np.arange(len(calendar)) <= origin_end)]
    if eligible.empty:
        raise ValueError('No mature evaluation origins')
    selected = sample.loc[sample.date.isin(eligible)]
    if not selected.feature_ready.all():
        raise ValueError('An eligible company-origin lacks required market features')
    return {'dates': eligible, 'companies': len(expected), 'origins': len(selected),
            'last_target_end': calendar[calendar.get_loc(eligible[-1]) + horizon + lag]}
