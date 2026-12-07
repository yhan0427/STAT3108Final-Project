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
                fy = row.get('fy') if isinstance(row.get('fy'), int) else None
                groups[(start, end, metric)].append((filed, rank, value, row['accn'], concept, fy))
    periods = defaultdict(dict)
    labels = defaultdict(lambda: defaultdict(int))  # the company's own fiscal-year label (dei fiscal year focus)
    for (start, end, metric), rows in groups.items():
        filed, rank, *_ = min(rows)
        first = [row for row in rows if row[:2] == (filed, rank)]
        if len({row[2] for row in first}) != 1:
            continue
        _, _, value, accession, concept, fy = min(first, key=lambda row: row[:5])
        periods[(start, end)][metric] = dict(value=value, filed=filed.isoformat(), accession=accession, concept=concept)
        if fy:
            labels[(start, end)][fy] += 1
    counts = defaultdict(int)
    for _, end in periods:
        counts[end] += 1
    def label(key):
        votes = labels.get(key)
        return max(votes, key=votes.get) if votes else None

    return [dict(start=start.isoformat(), end=end.isoformat(), metrics=metrics,
                 **({'fiscal_year': label((start, end))} if label((start, end)) else {}))
            for (start, end), metrics in sorted(periods.items(), key=lambda item: item[0][::-1])
            if counts[end] == 1]


def _share_rows(rows, cutoff, basis, forms=None):
    output = {}
    for row in rows:
        try:
            end, filed = date.fromisoformat(row['end']), date.fromisoformat(row['filed'])
            value = row['val']
        except (KeyError, ValueError, TypeError):
            continue
        if (filed > cutoff or isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0 or
                (forms and row.get('form') not in forms)):
            continue
        key = (filed.isoformat(), end.isoformat(), row.get('accn'))
        if basis == 'cover':
            # A cover page can list several share classes on one date; their counts are summed.
            output[key] = output.get(key, 0) + value
        else:
            output.setdefault(key, value)
    return [dict(filed=filed, end=end, accession=accn, value=value, basis=basis)
            for (filed, end, accn), value in sorted(output.items())]


def extract_shares(payload, cutoff):
    """Share counts with the date each became public.

    Cover-page counts (dei) are preferred. Weighted diluted shares from 10-K/10-Q income statements are kept
    as a fallback for issuers whose classes are not totalled on the cover page.
    """
    facts = payload.get('facts', {})
    cover = facts.get('dei', {}).get('EntityCommonStockSharesOutstanding', {}).get('units', {}).get('shares', [])
    diluted = (facts.get('us-gaap', {}).get('WeightedAverageNumberOfDilutedSharesOutstanding', {})
               .get('units', {}).get('shares', []))
    rows = _share_rows(cover, cutoff, 'cover') + _share_rows(diluted, cutoff, 'diluted', {'10-K', '10-Q'})
    return sorted(rows, key=lambda row: (row['filed'], row['basis'] != 'cover'))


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


def shares_as_of(records, day, max_age_days=200):
    """Latest recent share count filed strictly before the selected date, preferring the cover page."""
    known = [row for row in records if row['filed'] < day and
             (date.fromisoformat(day) - date.fromisoformat(row['end'])).days <= max_age_days]
    for basis in ('cover', 'diluted'):
        rows = [row for row in known if row.get('basis', 'cover') == basis]
        if rows:
            return rows[-1]
    return None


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
