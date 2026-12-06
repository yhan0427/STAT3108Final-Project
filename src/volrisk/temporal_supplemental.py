"""Additional snapshot checks for a separately registered supplemental evaluation."""
from .temporal_snapshot import verify_market_snapshot

FEATURE_LIMITS = {
    'return': 2e-6, 'abs_return': 2e-6, 'momentum20': 2e-6,
    'rv5': 2e-5, 'rv20': 2e-5, 'rv60': 2e-5, 'market_rv20': 2e-5,
    'market_return': 1e-6, 'log_range': 1e-6, 'volume_change': 1e-6,
}


def verify_supplemental_snapshot(staged, historical, symbols, calendar, cutoff):
    """Preserve the original calendar and apply the separately proposed limits."""
    checks = verify_market_snapshot(staged, historical, symbols, calendar, cutoff,
        tolerance=2e-6, feature_tolerance=max(FEATURE_LIMITS.values()))
    for symbol, record in checks.items():
        errors = record['max_absolute_feature_difference']
        if set(errors) != set(FEATURE_LIMITS):
            raise ValueError('The measured overlap features differ from the proposed limits')
        for feature, change in errors.items():
            if change > FEATURE_LIMITS[feature]:
                raise ValueError(f'{symbol}: supplemental tolerance exceeded for {feature}')
    return checks
