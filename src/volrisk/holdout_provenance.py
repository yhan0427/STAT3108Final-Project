"""Pure provenance checks for a future, separately authorized holdout runner."""
import numpy as np
import pandas as pd


def validate_origin_provenance(frame, calendar, *, horizon=20, lag=1, stale_days=550):
    """Check disclosure timestamps, issuer identity and explicit target windows.

    Inputs are preassembled rows; this function neither acquires data nor proves
    provider vintages, document quality, price correctness or user authorization.
    Missing text is allowed; usable text requires the correct issuer and date.
    """
    columns = {'date', 'issuer_id', 'financial_filing_date', 'financial_content_present', 'text_filing_date',
               'text_issuer_id', 'text_available', 'target_start', 'target_end'}
    if not columns.issubset(frame.columns) or frame.empty:
        raise ValueError('Missing provenance columns or empty panel')
    dates = pd.to_datetime(frame.date, errors='raise')
    cal = pd.DatetimeIndex(pd.to_datetime(calendar, errors='raise'))
    if cal.hasnans or cal.has_duplicates or not cal.is_monotonic_increasing:
        raise ValueError('Invalid reference calendar')
    if dates.isna().any() or frame.issuer_id.isna().any() or frame.issuer_id.eq('').any():
        raise ValueError('Missing date or issuer identity')
    if frame.assign(date=dates).duplicated(['date', 'issuer_id']).any():
        raise ValueError('Duplicate issuer-origin')
    if not isinstance(horizon, int) or not isinstance(lag, int) or horizon < 2 or lag < 0 or stale_days < 0:
        raise ValueError('Invalid timing configuration')
    index = cal.get_indexer(dates)
    if (index < 0).any() or (index + lag + horizon >= len(cal)).any():
        raise ValueError('Origin absent or target does not mature')
    starts = pd.to_datetime(frame.target_start, errors='raise')
    ends = pd.to_datetime(frame.target_end, errors='raise')
    if starts.isna().any() or ends.isna().any() or not np.array_equal(starts.to_numpy(), cal[index + lag + 1].to_numpy()) or not np.array_equal(ends.to_numpy(), cal[index + lag + horizon].to_numpy()):
        raise ValueError('Target window does not match execution lag and horizon')
    financial = pd.to_datetime(frame.financial_filing_date, errors='raise')
    if (financial.notna() & (financial >= dates)).any():
        raise ValueError('Same-day or future financial disclosure')
    if frame.financial_content_present.isna().any() or not frame.financial_content_present.isin([0, 1]).all():
        raise ValueError('Invalid financial content flag')
    fin_age = (dates - financial).dt.days
    if (frame.financial_content_present.eq(1) & (financial.isna() | fin_age.gt(180))).any():
        raise ValueError('Financial content missing disclosure date or stale')
    text = pd.to_datetime(frame.text_filing_date, errors='raise')
    if frame.text_available.isna().any() or not frame.text_available.isin([0, 1]).all():
        raise ValueError('Invalid text availability')
    available = frame.text_available.eq(1)
    age = (dates - text).dt.days
    if (text.notna() & (text >= dates)).any():
        raise ValueError('Same-day or future text disclosure')
    if (available & (text.isna() | age.gt(stale_days) | frame.text_issuer_id.isna() | frame.text_issuer_id.ne(frame.issuer_id))).any():
        raise ValueError('Usable text is stale, missing or belongs to another issuer')
    return {'rows': len(frame), 'financial_dates_checked': int(financial.notna().sum()),
            'usable_text_checked': int(available.sum()), 'target_windows_checked': len(frame)}


def validate_realized_targets(frame, prices, calendar, cutoff, *, horizon=20, lag=1, annualization=252, tolerance=1e-10):
    """Recalculate mature target values from positive prices on a fixed calendar.

    Inputs must already have passed issuer and snapshot-vintage checks. This
    function is a numerical check, not authorization to load holdout prices.
    """
    required = {'date', 'ticker', 'target', 'target_start', 'target_end'}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError('Missing target fields')
    cal = pd.DatetimeIndex(pd.to_datetime(calendar, errors='raise'))
    if cal.hasnans or cal.has_duplicates or not cal.is_monotonic_increasing:
        raise ValueError('Invalid reference calendar')
    if not isinstance(horizon, int) or horizon < 2 or not isinstance(lag, int) or lag < 0:
        raise ValueError('Invalid timing')
    if not np.isfinite(annualization) or annualization <= 0 or not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid target parameters')
    if not prices.index.equals(cal) or prices.columns.has_duplicates:
        raise ValueError('Prices must match the independent calendar')
    clean = frame.copy()
    clean['date'] = pd.to_datetime(clean.date, errors='raise')
    clean['target_start'] = pd.to_datetime(clean.target_start, errors='raise')
    clean['target_end'] = pd.to_datetime(clean.target_end, errors='raise')
    if clean[['date', 'target_start', 'target_end']].isna().any().any() or clean.duplicated(['date', 'ticker']).any():
        raise ValueError('Missing or duplicate target rows')
    if not set(clean.ticker).issubset(prices.columns):
        raise ValueError('Price ticker missing')
    positions = cal.get_indexer(clean.date)
    if (positions < 0).any() or (positions + lag + horizon >= len(cal)).any():
        raise ValueError('Origin absent or target incomplete')
    end = cal[positions + lag + horizon]
    start = cal[positions + lag + 1]
    if (end > pd.Timestamp(cutoff)).any() or not np.array_equal(clean.target_end.to_numpy(), end.to_numpy()) or not np.array_equal(clean.target_start.to_numpy(), start.to_numpy()):
        raise ValueError('Target exceeds cutoff or window is misaligned')
    errors = []
    for ticker, group in clean.groupby('ticker', sort=False):
        vals = prices[ticker].to_numpy(dtype=float)
        if not np.isfinite(vals).all() or (vals <= 0).any():
            raise ValueError('Invalid price history')
        logreturns = np.diff(np.log(vals), prepend=np.nan)
        expected = np.array([np.std(logreturns[i + lag + 1:i + lag + horizon + 1], ddof=0) * np.sqrt(annualization) for i in cal.get_indexer(group.date)])
        actual = group.target.to_numpy(dtype=float)
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError('Nonfinite target')
        errors.extend(np.abs(expected - actual))
    largest = float(np.max(errors))
    if largest > tolerance:
        raise ValueError('Stored targets do not match price-derived targets')
    return {'targets_checked': len(errors), 'max_absolute_difference': largest}
