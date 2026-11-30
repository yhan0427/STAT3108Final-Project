import numpy as np
import pandas as pd
import pytest
from volrisk.holdout_scoring import score_paired_cohorts


def test_better_forecast_has_negative_paired_loss_and_common_shocks():
    dates = pd.bdate_range('2024-01-01', periods=70)
    rows = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'ticker']).to_frame(index=False)
    rows['target'] = 0.2
    rows['good'] = 0.2
    rows['bad'] = 0.4
    other = rows.assign(ticker=rows.ticker.map({'A': 'C', 'B': 'D'}))
    result = score_paired_cohorts([rows, other], [('good', 'bad')], block=20, repetitions=100)
    assert result[0]['mean'] < 0
    np.testing.assert_allclose(result[0]['ci95'], [result[0]['mean']] * 2)
    other.loc[0, 'bad'] = np.nan
    with pytest.raises(ValueError, match='finite and positive'):
        score_paired_cohorts([rows, other], [('good', 'bad')], block=20, repetitions=100)


def test_unbalanced_panel_is_rejected():
    dates = pd.bdate_range('2024-01-01', periods=70)
    rows = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'ticker']).to_frame(index=False)
    rows['target'], rows['a'], rows['b'] = .2, .3, .4
    other = rows.assign(ticker=rows.ticker.map({'A': 'C', 'B': 'D'}))
    with pytest.raises(ValueError, match='Unbalanced'):
        score_paired_cohorts([rows.iloc[1:], other], [('a', 'b')], block=20, repetitions=100)
    with pytest.raises(ValueError, match='overlap'):
        score_paired_cohorts([rows, rows], [('a', 'b')], block=20, repetitions=100)
