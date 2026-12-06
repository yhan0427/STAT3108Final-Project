"""Conservative experimental SEC quarter-fact selection; no data acquisition."""
import math
import pandas as pd


def first_reported_quarters(payload, concept, unit, cutoff, *, min_days=70, max_days=105,
                            max_filing_lag_days=None, skip_conflicts=False):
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
        if max_filing_lag_days is not None and (filed - end).days > max_filing_lag_days:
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
            if skip_conflicts:
                continue
            raise ValueError('Conflicting values on earliest filing date; inspect originals')
        output.append(earliest.iloc[0].to_dict())
    return pd.DataFrame(output, columns=columns).reset_index(drop=True)


def add_derived_net_income_q4(payload, direct, cutoff, *, as_of_overlap=False, source_start=None):
    """Derive a missing fourth quarter from same-start annual and nine-month facts.

    The annual filing and eligible nine-month filing must be original forms.
    Availability is the annual filing date. Use the latest unambiguous nine-month
    value disclosed strictly earlier. Preserve both accession IDs for review.
    """
    cutoff = pd.Timestamp(cutoff)
    source_start = pd.Timestamp(source_start) if source_start else None
    data = payload.get('facts', {}).get('us-gaap', {}).get('NetIncomeLoss', {}).get('units', {}).get('USD', [])
    fiscal_years, nine_months = [], []
    for row in data:
        if row.get('form') not in {'10-K', '10-Q'} or not all(row.get(k) for k in ['start', 'end', 'filed', 'accn']):
            continue
        value = row.get('val')
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            continue
        start, end, filed = (pd.Timestamp(row[k]) for k in ['start', 'end', 'filed'])
        if not start < end <= filed <= cutoff or (source_start is not None and start < source_start):
            continue
        days = (end - start).days + 1
        fact = {'start': start, 'end': end, 'filed': filed, 'value': value, 'accession': row['accn']}
        if row['form'] == '10-K' and 350 <= days <= 380 and (filed - end).days <= 120:
            fiscal_years.append(fact)
        elif row['form'] == '10-Q' and 255 <= days <= 290:
            nine_months.append(fact)
    existing = direct.copy()
    existing['construction'] = 'direct'
    existing['supporting_accession'] = None
    generated = []
    used = set()
    for annual in sorted(fiscal_years, key=lambda row: (row['filed'], row['accession'])):
        key = annual['start'], annual['end']
        if key in used:
            continue
        if any((other['start'], other['end'], other['filed']) == (*key, annual['filed'])
               and other['value'] != annual['value'] for other in fiscal_years):
            continue
        predecessors = [row for row in nine_months if row['start'] == annual['start']
                        and row['filed'] < annual['filed'] and 70 <= (annual['end'] - row['end']).days <= 105]
        if len({row['end'] for row in predecessors}) != 1:
            continue
        latest = max(row['filed'] for row in predecessors)
        candidates = [row for row in predecessors if row['filed'] == latest]
        if len({row['value'] for row in candidates}) != 1:
            continue
        prior = min(candidates, key=lambda row: row['accession'])
        start = prior['end'] + pd.Timedelta(days=1)
        exact = existing.start.eq(start) & existing.end.eq(annual['end'])
        if (exact & existing.filed.le(annual['filed'])).any():
            continue
        overlap = existing.start.le(annual['end']) & existing.end.ge(start) & ~exact
        if as_of_overlap:
            overlap &= existing.filed.le(annual['filed'])
        if overlap.any():
            continue
        existing = existing.loc[~exact]
        generated.append({'start': start, 'end': annual['end'], 'filed': annual['filed'],
            'accession': annual['accession'], 'value': float(annual['value'] - prior['value']),
            'form': '10-K', 'construction': 'annual_minus_nine_months',
            'supporting_accession': prior['accession']})
        used.add(key)
    if generated:
        existing = pd.concat([existing, pd.DataFrame(generated)], ignore_index=True)
    return existing.sort_values(['start', 'end']).reset_index(drop=True)
