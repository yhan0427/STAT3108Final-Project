"""Inventory potential quarterly SEC facts; no target selection, modeling or 2026 market data."""
from pathlib import Path
import json
import sys
import math

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json

CUTOFF = '2025-12-31'
TAGS = {'net_income': ('NetIncomeLoss', 'USD'), 'diluted_eps': ('EarningsPerShareDiluted', 'USD/shares')}


def candidate_facts(payload, concept, unit):
    rows = []
    for x in payload.get('facts', {}).get('us-gaap', {}).get(concept, {}).get('units', {}).get(unit, []):
        if not x.get('filed') or x['filed'] > CUTOFF or not x.get('start') or not x.get('end') or x['end'] > CUTOFF:
            continue
        if x.get('form') not in ('10-Q', '10-K', '10-Q/A', '10-K/A') or not x.get('accn'):
            continue
        try:
            start, end = pd.Timestamp(x['start']), pd.Timestamp(x['end'])
            days = (end - start).days + 1
        except (TypeError, ValueError):
            continue
        value = x.get('val')
        if (70 <= days <= 105 and x['filed'] >= x['end'] and
                isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)):
            rows.append(x)
    return rows


def main():
    readiness = read_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json')
    entities = {r['ticker']: r for r in read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies'] if r['status'] == 'ready'}
    universes = readiness['candidate_existing_evaluation_universes']
    destination = ROOT / 'results/EARNINGS_SOURCE_COVERAGE_V1.json'
    if destination.exists():
        raise FileExistsError('Preserve completed inventory; version changes')
    rows = []
    for cohort, symbols in universes.items():
        for symbol in symbols:
            entity = entities.get(symbol)
            if not entity:
                rows.append({'cohort': cohort, 'ticker': symbol, 'status': 'missing_entity'})
                continue
            path = ROOT / entity['source_path']
            if not path.exists() or sha256(path) != entity['source_sha256']:
                raise ValueError(f'Missing/changed SEC source for {symbol}')
            payload = read_json(path)
            if int(payload['cik']) != int(entity['cik']):
                raise ValueError(f'CIK mismatch for {symbol}')
            row = {'cohort': cohort, 'ticker': symbol, 'cik': entity['cik'], 'status': 'available', 'source_sha256': entity['source_sha256']}
            for name, (concept, unit) in TAGS.items():
                facts = candidate_facts(payload, concept, unit)
                periods = {(f['start'], f['end']) for f in facts if f['end'] >= '2015-01-01'}
                row[name + '_unique_periods_2015_2025'] = len(periods)
                row[name + '_reported_facts_2015_2025'] = sum(f['end'] >= '2015-01-01' for f in facts)
            rows.append(row)
    report = pd.DataFrame(rows)
    summary = {name: {'firms_with_any_candidate': int(report[name + '_unique_periods_2015_2025'].fillna(0).gt(0).sum()),
                      'median_unique_periods': float(report[name + '_unique_periods_2015_2025'].median())} for name in TAGS}
    report.to_csv(ROOT / 'results/EARNINGS_SOURCE_COVERAGE_V1.csv', index=False)
    write_json(destination, {'created_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'roster_sha256': sha256(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json'),
        'firms': len(rows), 'sources_available': int(report.status.eq('available').sum()),
        'tags': TAGS, 'summary': summary, 'cutoff_filed_and_period_end': CUTOFF,
        'scope': 'Candidate as-filed 70–105 day facts in original SEC caches, not validated quarterly labels. Multiple filings and restatements are counted; unique start/end pairs need not be independent fiscal quarters. No entity-spell adjustment, Q4 derivation, announcement-time inference, estimate data or modeling. No 2026 market data.'})
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
