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
