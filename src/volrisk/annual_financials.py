"""Point-in-time annual financial evidence from archived SEC Company Facts."""
from collections import defaultdict
from datetime import date
import gzip
import json
import math

ARCHIVE = 'results/DEMO_ANNUAL_FINANCIALS_V1.json.gz'
CONCEPTS = {
    'revenue': ('RevenueFromContractWithCustomerExcludingAssessedTax', 'Revenues', 'SalesRevenueNet'),
    'operating_income': ('OperatingIncomeLoss',),
    'net_income': ('NetIncomeLoss',),
    'operating_cash': ('NetCashProvidedByUsedInOperatingActivities',),
    'capex': ('PaymentsToAcquirePropertyPlantAndEquipment',),
}


def extract_annual(payload, first_period, cutoff):
    """Select original full-year facts, and retain the actual filing and concept."""
    facts = payload.get('facts', {}).get('us-gaap', {})
    groups = defaultdict(list)
    for metric, concepts in CONCEPTS.items():
        for rank, concept in enumerate(concepts):
            for row in facts.get(concept, {}).get('units', {}).get('USD', []):
                if row.get('form') != '10-K' or not row.get('accn'):
                    continue
                try:
                    start, end, filed = (date.fromisoformat(row[key]) for key in ('start', 'end', 'filed'))
                    value = row['val']
                except (KeyError, ValueError, TypeError):
                    continue
                if (not first_period <= start < end <= filed <= cutoff or
                        not 349 <= (end - start).days <= 379 or (filed - end).days > 120 or
                        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                    continue
                groups[(start, end, metric)].append((filed, rank, value, row['accn'], concept))
    periods = defaultdict(dict)
    for (start, end, metric), rows in groups.items():
        filed, rank, *_ = min(rows)
        first = [row for row in rows if row[:2] == (filed, rank)]
        if len({row[2] for row in first}) != 1:
            continue
        _, _, value, accession, concept = min(first)
        periods[(start, end)][metric] = dict(value=value, filed=filed.isoformat(), accession=accession, concept=concept)
    counts = defaultdict(int)
    for _, end in periods:
        counts[end] += 1
    return [dict(start=start.isoformat(), end=end.isoformat(), metrics=metrics)
            for (start, end), metrics in sorted(periods.items(), key=lambda item: item[0][::-1])
            if counts[end] == 1]


def extract_shares(payload, cutoff):
    """Cover-page share counts (dei) with the date each became public."""
    rows = payload.get('facts', {}).get('dei', {}).get('EntityCommonStockSharesOutstanding', {})
    output = {}
    for row in rows.get('units', {}).get('shares', []):
        try:
            end, filed = date.fromisoformat(row['end']), date.fromisoformat(row['filed'])
            value = row['val']
        except (KeyError, ValueError, TypeError):
            continue
        if filed > cutoff or isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            continue
        # A filing can report several share classes on one date; their counts are summed.
        key = (filed.isoformat(), end.isoformat(), row.get('accn'))
        output[key] = output.get(key, 0) + value
    return [dict(filed=filed, end=end, accession=accn, value=value)
            for (filed, end, accn), value in sorted(output.items())]


def _read_archive(root):
    path = root / ARCHIVE
    if not path.is_file():
        return {}
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def load_annual(root):
    return _read_archive(root).get('issuers', {})


def load_shares(root):
    return _read_archive(root).get('shares', {})


def shares_as_of(records, day):
    """Latest share count filed strictly before the selected date."""
    known = [row for row in records if row['filed'] < day]
    return known[-1] if known else None


def annual_as_of(records, day, limit=5):
    periods = []
    for row in records:
        metrics = {key: value for key, value in row['metrics'].items() if value['filed'] < day}
        if metrics:
            # Keep cash flow and capex independent unless the source and fiscal duration agree.
            cash, capex = metrics.get('operating_cash'), metrics.get('capex')
            if cash and capex and cash['accession'] == capex['accession'] and capex['value'] >= 0:
                metrics['free_cash_flow'] = dict(cash, value=cash['value'] - capex['value'],
                                                 concept='Operating cash flow less reported capex')
            periods.append(dict(row, metrics=metrics))
    return periods[-limit:]
