import numpy as np
import pandas as pd
import pytest

from volrisk.temporal_market import build_market_inputs, build_market_targets


def test_post_origin_prices_affect_targets_but_do_not_enter_features():
    dates = pd.bdate_range('2022-01-01', periods=600)
    close = 100 * np.exp(np.cumsum(np.sin(np.arange(600)) / 100))
    stock = pd.DataFrame({'close': close, 'adj_close': close, 'high': close * 1.01,
                          'low': close * .99, 'volume': 1000}, index=dates)
    origins = dates[550:560]
    altered = stock.copy()
    altered.loc[dates[565], 'adj_close'] *= 2
    first, idx = build_market_inputs(stock, stock, origins)
    second, _ = build_market_inputs(altered, stock, origins)
    pd.testing.assert_frame_equal(first, second)
    assert first.date.iloc[idx[-1]] == origins[-1]
    assert not np.allclose(build_market_targets(stock.adj_close, origins, dates[-1], reference_calendar=dates).target,
                           build_market_targets(altered.adj_close, origins, dates[-1], reference_calendar=dates).target)
    with pytest.raises(ValueError, match='immature'):
        build_market_targets(stock.adj_close, origins, dates[561], reference_calendar=dates)

    with pytest.raises(ValueError, match='reference calendar'):
        build_market_targets(stock.adj_close.drop(dates[565]), origins, dates[-1], reference_calendar=dates)
