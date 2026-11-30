"""Conditional company/date weight sensitivity for balanced paired loss panels."""
import numpy as np


def panel_draws(panels, block, replicates=10000, seed=7, resample_companies=True):
    """Return per-cohort and equal-cohort pooled mean-loss bootstrap draws.

    Each panel is dates x companies x contrasts, with the same ordered dates
    and contrasts. Circular date draws are shared across cohorts/companies.
    Company counts are sampled independently within each fixed cohort and
    held constant through time in each replicate. No estimators are refitted.
    """
    arrays = [np.asarray(p, dtype=float) for p in panels]
    if not arrays or any(p.ndim != 3 or not np.isfinite(p).all() or min(p.shape) < 1 for p in arrays):
        raise ValueError('Need finite nonempty balanced loss panels')
    days, _, contrasts = arrays[0].shape
    if any(p.shape[0] != days or p.shape[2] != contrasts for p in arrays):
        raise ValueError('Panels must share dates and contrasts')
    if not isinstance(block, int) or not 1 <= block <= days or not isinstance(replicates, int) or replicates < 2:
        raise ValueError('Invalid block or replicate count')
    # Separate streams make the date draw identical with/without firm resampling.
    streams = np.random.SeedSequence(seed).spawn(len(arrays) + 1)
    date_rng = np.random.default_rng(streams[0])
    firm_rngs = [np.random.default_rng(s) for s in streams[1:]]
    output = np.empty((replicates, len(arrays), contrasts))
    for start in range(0, replicates, 256):
        count = min(256, replicates - start)
        starts = date_rng.integers(0, days, size=(count, int(np.ceil(days / block))))
        dates = ((starts[..., None] + np.arange(block)) % days).reshape(count, -1)[:, :days]
        date_weights = np.zeros((count, days))
        np.add.at(date_weights, (np.arange(count)[:, None], dates), 1 / days)
        for cohort, (panel, rng) in enumerate(zip(arrays, firm_rngs)):
            companies = panel.shape[1]
            weights = rng.multinomial(companies, np.full(companies, 1 / companies), size=count) / companies if resample_companies else np.full((count, companies), 1 / companies)
            output[start:start + count, cohort] = np.einsum('bd,dck,bc->bk', date_weights, panel, weights, optimize=True)
    return output, output.mean(axis=1)
