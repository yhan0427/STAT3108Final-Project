import pandas as pd
import pytest
from volrisk.snapshot_checks import compare_adjusted_returns


def test_constant_adjustment_factor_is_allowed_but_return_revision_is_not():
    dates = pd.bdate_range('2025-01-01', periods=5)
    old = pd.Series([100., 101., 99., 102., 103.], index=dates)
    assert compare_adjusted_returns(old, old * .5)['max_absolute_difference'] < 1e-12
    changed = old.copy()
    changed.iloc[2] *= 1.01
    with pytest.raises(ValueError, match='discrepancy'):
        compare_adjusted_returns(old, changed)


def test_missing_or_extra_calendar_dates_stop_check():
    dates = pd.bdate_range('2025-01-01', periods=5)
    old = pd.Series(range(1, 6), index=dates, dtype=float)
    with pytest.raises(ValueError, match='misses'):
        compare_adjusted_returns(old, old.drop(dates[2]))
    extra = pd.concat([old, pd.Series([3.], index=[dates[2] + pd.Timedelta(hours=1)])]).sort_index()
    with pytest.raises(ValueError, match='calendars'):
        compare_adjusted_returns(old, extra)
