import numpy as np
import pytest

from volrisk.panel_bootstrap import panel_draws


def test_shared_dates_preserve_opposite_cohort_shocks():
    values = np.arange(31, dtype=float)[:, None, None]
    first = np.repeat(values, 3, axis=1)
    second = np.repeat(-values, 5, axis=1)
    cohorts, pooled = panel_draws([first, second], 7, replicates=300)
    np.testing.assert_allclose(pooled, 0, atol=1e-13)
    assert cohorts[:, 0].std() > 0


def test_firm_resampling_keeps_firm_effects_across_dates():
    panel = np.broadcast_to(np.array([-2., 0., 2.])[None, :, None], (40, 3, 1))
    fixed, _ = panel_draws([panel], 20, replicates=300, resample_companies=False)
    varied, _ = panel_draws([panel], 20, replicates=300)
    np.testing.assert_allclose(fixed, 0, atol=1e-13)
    # A firm draw is fixed over time, so 40 copies must not dilute its variance.
    assert varied.std() > .7


def test_constant_contrasts_and_panel_validation():
    panel = np.full((40, 3, 2), .25)
    cohorts, pooled = panel_draws([panel], 20, replicates=20)
    np.testing.assert_allclose(cohorts, .25)
    np.testing.assert_allclose(pooled, .25)
    with pytest.raises(ValueError):
        panel_draws([panel, panel[:-1]], 20)
    with pytest.raises(ValueError):
        panel_draws([np.full((40, 3, 1), np.nan)], 20)
