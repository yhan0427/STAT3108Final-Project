import numpy as np
import pandas as pd

from volrisk.earnings_forecast import FEATURES, expanding_forecasts


def test_future_and_same_day_label_values_do_not_affect_frozen_origin_prediction():
    dates = pd.date_range('2020-01-01', periods=10, freq='30D')
    panel = pd.DataFrame({'origin': dates, 'target_filed': dates + pd.Timedelta(days=60),
                          'actual': np.arange(10, dtype=float)})
    for j, feature in enumerate(FEATURES):
        panel[feature] = np.arange(10, dtype=float) + j
    origin = dates[6]
    original = expanding_forecasts(panel, origin, min_training_rows=3)
    changed = panel.copy()
    changed.loc[changed.target_filed.ge(origin), 'actual'] += 1000
    modified = expanding_forecasts(changed, origin, min_training_rows=3)
    assert original.ridge.iloc[0] == modified.ridge.iloc[0]
    assert original.last_training_label_filed.iloc[0] < origin
    assert original.training_rows.iloc[0] == 4
