import pandas as pd
import pytest

from volrisk.temporal_snapshot import verify_market_snapshot


def test_snapshot_rejects_common_missing_session_and_vendor_revision(tmp_path):
    old, new = tmp_path / 'old', tmp_path / 'new'
    old.mkdir()
    new.mkdir()
    dates = pd.bdate_range('2025-12-22', periods=12, name='date')
    frame = pd.DataFrame({'adj_close': range(10, 22), 'close': 10., 'high': 11.,
                          'low': 9., 'volume': 100.}, index=dates)
    for symbol in ['A', 'SPY']:
        frame.loc[:'2025-12-31'].to_csv(old / f'{symbol}.csv')
        frame.to_csv(new / f'{symbol}.csv')
    args = new, old, ['A', 'SPY'], dates, dates[-1]
    assert verify_market_snapshot(*args)['A']['max_absolute_difference'] == 0.
    for symbol in ['A', 'SPY']:
        frame.drop(dates[-2]).to_csv(new / f'{symbol}.csv')
    with pytest.raises(ValueError, match='reference calendar'):
        verify_market_snapshot(*args)
    frame.to_csv(new / 'SPY.csv')
    changed = frame.copy()
    changed.loc[dates[1], 'adj_close'] += 2
    changed.to_csv(new / 'A.csv')
    with pytest.raises(ValueError, match='Adjusted-return discrepancy'):
        verify_market_snapshot(*args)
    changed = frame.copy()
    changed.loc[dates[1], 'volume'] *= 2
    changed.to_csv(new / 'A.csv')
    with pytest.raises(ValueError, match='volume_change'):
        verify_market_snapshot(*args)
