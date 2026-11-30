"""Pre-score adjusted-return consistency checks for independent snapshots."""
import numpy as np
import pandas as pd


def compare_adjusted_returns(old, new, tolerance=1e-6):
    """Compare returns on the old calendar; refuse gaps and silent alignment.

    Inputs are positive price Series with unique, sorted datetime indices.
    No individual price level is compared because adjusted levels can differ
    by a constant after a later corporate action.
    """
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Invalid tolerance')
    for s in (old, new):
        if not isinstance(s.index, pd.DatetimeIndex) or s.index.has_duplicates or not s.index.is_monotonic_increasing:
            raise ValueError('Prices require unique sorted datetime indices')
        if not len(s) or not np.isfinite(s.to_numpy(dtype=float)).all() or (s <= 0).any():
            raise ValueError('Prices must be finite and positive')
    if not old.index.isin(new.index).all():
        raise ValueError('New snapshot misses old-calendar observations')
    overlap = new.loc[old.index[0]:old.index[-1]]
    if not overlap.index.equals(old.index):
        raise ValueError('Snapshots have different overlapping calendars')
    if len(old) < 2:
        raise ValueError('Need at least two overlapping observations')
    differences = np.abs(old.pct_change().iloc[1:].to_numpy() - overlap.pct_change().iloc[1:].to_numpy())
    largest = float(differences.max())
    if largest > tolerance:
        raise ValueError(f'Adjusted-return discrepancy exceeds tolerance: {largest:.9g}')
    return {'compared_returns': len(differences), 'max_absolute_difference': largest, 'tolerance': float(tolerance)}
