"""Conservative experimental SEC quarter-fact selection; no data acquisition."""
import math
import pandas as pd


def first_reported_quarters(payload, concept, unit, cutoff, *, min_days=70, max_days=105):
    """Return earliest unambiguous filed facts per exact start/end pair.

    This is a candidate extraction primitive, not a validated fiscal-quarter
    panel. No Q4 derivation, alternate-tag substitution, split adjustment,
    announcement-time inference or issuer-identity correction is performed.
    Conflicting values from the same earliest filing are rejected rather than
    resolved by order. Availability is the filing date, not period end.
    """
    cutoff = pd.Timestamp(cutoff)
    records = []
    facts = payload.get('facts', {}).get('us-gaap', {}).get(concept, {}).get('units', {}).get(unit, [])
    for fact in facts:
        try:
            start, end, filed = (pd.Timestamp(fact[k]) for k in ('start', 'end', 'filed'))
            value = fact['val']
            accession = fact['accn']
        except (KeyError, TypeError, ValueError):
            continue
        if (pd.isna(start) or pd.isna(end) or pd.isna(filed) or
                fact.get('form') not in {'10-Q', '10-K', '10-Q/A', '10-K/A'} or
                not isinstance(accession, str) or not accession or
                isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or
                not min_days <= (end - start).days + 1 <= max_days or
                filed < end or filed > cutoff or end > cutoff):
            continue
        records.append({'start': start, 'end': end, 'filed': filed,
                        'accession': accession, 'value': float(value), 'form': fact['form']})
    columns = ['start', 'end', 'filed', 'accession', 'value', 'form']
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records).sort_values(['start', 'end', 'filed', 'accession'])
    output = []
    for _, group in frame.groupby(['start', 'end'], sort=True):
        earliest = group.loc[group.filed.eq(group.filed.min())]
        if earliest.value.nunique() != 1:
            raise ValueError('Conflicting values on earliest filing date; inspect originals')
        output.append(earliest.iloc[0].to_dict())
    return pd.DataFrame(output, columns=columns).reset_index(drop=True)
