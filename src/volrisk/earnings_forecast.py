"""Filing-time quarterly net-income prediction for observed consecutive quarters."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ['latest', 'year_ago', 'trailing_mean', 'annual_change']


def consecutive_examples(quarters, ticker):
    """Predict the next quarter using four consecutive, already filed quarters."""
    q = quarters.sort_values(['start', 'end']).reset_index(drop=True)
    rows = []
    for i in range(4, len(q)):
        window = q.iloc[i - 4:i + 1]
        ends = window.end.iloc[:-1].reset_index(drop=True)
        starts = window.start.iloc[1:].reset_index(drop=True)
        if not ((starts - ends).dt.days == 1).all():
            continue
        historical = window.iloc[:4]
        target = window.iloc[4]
        # Use the first calendar date after all four required disclosures.
        origin = historical.filed.max() + pd.Timedelta(days=1)
        if not origin < target.filed or not origin <= target.end:
            continue
        values = historical.value.to_numpy(dtype=float)
        scale = float(np.mean(np.abs(values)))
        if not np.isfinite(scale) or scale <= 0:
            continue
        recent, seasonal = values[-1] / scale, values[0] / scale
        rows.append({'ticker': ticker, 'origin': origin, 'target_end': target.end,
                     'target_filed': target.filed, 'actual': float(target.value) / scale,
                     'scale_usd': scale, 'latest': recent, 'year_ago': seasonal,
                     'trailing_mean': float(values.mean() / scale),
                     'annual_change': recent - seasonal})
    return pd.DataFrame(rows)


def expanding_forecasts(panel, prediction_start, *, min_training_rows=100):
    """Train with labels disclosed strictly before each forecast date."""
    past = panel.sort_values('origin')
    predictions = []
    for origin, group in past.loc[past.origin.ge(pd.Timestamp(prediction_start))].groupby('origin'):
        train = past.loc[past.origin.lt(origin) & past.target_filed.lt(origin)]
        if len(train) < min_training_rows:
            raise ValueError('Insufficient strictly available training outcomes')
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(train[FEATURES], train.actual)
        prediction = group.copy()
        prediction['ridge'] = model.predict(group[FEATURES])
        prediction['training_rows'] = len(train)
        prediction['last_training_label_filed'] = train.target_filed.max()
        predictions.append(prediction)
    if not predictions:
        raise ValueError('No eligible prediction dates')
    return pd.concat(predictions, ignore_index=True)
