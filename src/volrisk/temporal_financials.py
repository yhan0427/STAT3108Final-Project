"""Versioned financial feature construction for a separately controlled temporal run."""
import copy

import pandas as pd

from .fundamentals import align_snapshots, make_snapshots
from .fundamentals_v3 import EXTRA, V3_FEATURES, extra_snapshot
from .fundamentals import TAGS, flatten_facts


def build_temporal_financials(payload, origins, *, cik, cutoff, entity_start=None):
    """Rebuild the frozen V3 schema with an explicit source cutoff and issuer."""
    if int(payload['cik']) != int(cik):
        raise ValueError('SEC Company Facts issuer mismatch')
    cutoff = pd.Timestamp(cutoff).date().isoformat()
    origins = pd.DatetimeIndex(pd.to_datetime(origins, errors='raise'))
    if origins.empty or origins.hasnans or origins.has_duplicates or not origins.is_monotonic_increasing:
        raise ValueError('Financial origins require a unique chronological calendar')
    if origins.max() > pd.Timestamp(cutoff):
        raise ValueError('Financial origin exceeds frozen cutoff')
    lower = pd.Timestamp(entity_start).date().isoformat() if entity_start else '0001-01-01'
    bounded = copy.deepcopy(payload)
    for taxonomy in bounded.get('facts', {}).values():
        for concept in taxonomy.values():
            for unit, rows in concept.get('units', {}).items():
                concept['units'][unit] = [
                    row for row in rows
                    if lower <= (row.get('filed') or '') <= cutoff
                    and (row.get('end') or '9999-12-31') <= cutoff
                ]
    snapshots = make_snapshots(bounded, latest=cutoff)
    facts = flatten_facts(bounded, {**TAGS, **EXTRA})
    alternatives = pd.DataFrame([
        extra_snapshot(facts, row.filing_date, row.report_end) for row in snapshots.itertuples()
    ])
    snapshots = pd.concat([snapshots.reset_index(drop=True), alternatives], axis=1)
    aligned = align_snapshots(origins, snapshots)
    aligned.loc[aligned.filing_age_days.gt(180), V3_FEATURES[:-1]] = float('nan')
    if (aligned.filing_date >= aligned.date).any():
        raise ValueError('A filing reached an origin on or before disclosure')
    return aligned[['date', 'filing_date', *V3_FEATURES]]
