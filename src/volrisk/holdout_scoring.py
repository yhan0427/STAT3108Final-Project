"""Pure scoring of a balanced paired panel; this module never reads files."""
import numpy as np
import pandas as pd
from .metrics import qlike
from .panel_bootstrap import panel_draws


def score_paired_cohorts(cohorts, comparisons, block=60, repetitions=10000, seed=7, *, resample_companies=False):
    """Calculate equal-cohort means and paired date-block percentile intervals.

    Callers must independently verify provenance, authorization, label maturity,
    calendar completeness, finite positive inputs and information timestamps.
    This function does not authorize acquisition, inspect a seal or fit models.
    """
    if len(cohorts) != 2 or not comparisons:
        raise ValueError('Require two cohorts and at least one comparison')
    if set(cohorts[0].ticker) & set(cohorts[1].ticker):
        raise ValueError('Company cohorts overlap')
    matrices, dates = [], []
    for frame in cohorts:
        if frame.duplicated(['date', 'ticker']).any():
            raise ValueError('Duplicate company-date')
        arrays = []
        for first, second in comparisons:
            if not all(name in frame for name in ['date', 'ticker', 'target', first, second]):
                raise ValueError('Missing required column')
            values = frame[['target', first, second]].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError('Targets and predictions must be finite and positive')
            d = frame.assign(diff=qlike(values[:, 0], values[:, 1]) - qlike(values[:, 0], values[:, 2]))
            pivot = d.pivot(index='date', columns='ticker', values='diff').sort_index().sort_index(axis=1)
            if pivot.empty or pivot.isna().any().any():
                raise ValueError('Unbalanced cohort panel')
            arrays.append(pivot.to_numpy())
        dates.append(pivot.index)
        matrices.append(np.stack(arrays, axis=-1))
    if not dates[0].equals(dates[1]):
        raise ValueError('Cohort calendars differ')
    _, pooled = panel_draws(matrices, block, repetitions, seed, resample_companies=resample_companies)
    means = [p.mean(axis=(0, 1)) for p in matrices]
    result = []
    for idx, (first, second) in enumerate(comparisons):
        row = {'first': first, 'second': second, 'mean': float(np.mean([x[idx] for x in means])),
               'ci95': np.quantile(pooled[:, idx], [.025, .975]).tolist(),
               'cohort_means': [float(x[idx]) for x in means]}
        if len(comparisons) == 2:
            row['family97_5'] = np.quantile(pooled[:, idx], [.0125, .9875]).tolist()
        result.append(row)
    return result
