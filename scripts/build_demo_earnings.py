"""Build the reference-universe historical earnings replay from SEC filing facts."""
import argparse
from collections import Counter, defaultdict
from datetime import date
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from evaluate_earnings_volatility_pilot import issuance_rows
from volrisk.acquire import fetch_json
from volrisk.earnings_forecast import FEATURES, consecutive_examples
from volrisk.earnings_labels import add_derived_net_income_q4, first_reported_quarters
from volrisk.demo_earnings import ARCHIVE, CATALOGUE, FIRST_DATE, METRICS, REFERENCE_DATE
from volrisk.io import read_json, sha256

def quarters_from_source(payload, lower, cutoff):
    direct = first_reported_quarters(payload, 'NetIncomeLoss', 'USD', cutoff,
                                     max_filing_lag_days=120, skip_conflicts=True)
    quarters = add_derived_net_income_q4(payload, direct, cutoff, as_of_overlap=True,
                                         source_start=lower)
    return quarters.loc[quarters.start.ge(pd.Timestamp(lower))].sort_values(['filed', 'end', 'start'])


def observed_history(quarters):
    """For each release, retain a unique contiguous chain ending at the latest quarter."""
    known = defaultdict(list)
    latest_end = pd.Timestamp.min
    for filed, updates in quarters.groupby('filed', sort=True):
        for row in updates.to_dict('records'):
            known[row['end']].append(row)
            latest_end = max(latest_end, row['end'])
        if updates.end.max() != latest_end:
            continue
        latest = known[latest_end]
        if len(latest) != 1:
            yield filed, None
            continue
        chain = list(latest)
        while len(chain) < 5:
            predecessor = known.get(chain[-1]['start'] - pd.Timedelta(days=1), [])
            if len(predecessor) != 1:
                break
            chain.append(predecessor[0])
        yield filed, pd.DataFrame(chain[::-1])


def fallback_records(payload, lower, ticker, cutoff):
    """Keep alternate accounting targets explicit and outside the model's training panel."""
    concepts = {'common': 'NetIncomeLossAvailableToCommonStockholdersBasic',
                'consolidated': 'ProfitLoss'}
    rows = []
    for key, tag in concepts.items():
        facts = first_reported_quarters(payload, tag, 'USD', cutoff, max_filing_lag_days=120,
                                       skip_conflicts=True)
        for row in facts.loc[facts.start.ge(pd.Timestamp(lower))].itertuples(index=False):
            rows.append((row, key, 'alternate_metric_persistence', 1))
    if ticker == 'PSKY':
        # The original November 2025 filing separates the post-merger successor period.
        # Extend its observed 54-day rate to 91 days without crossing the merger.
        rows_source = first_reported_quarters(payload, 'NetIncomeLoss', 'USD', cutoff,
                                              min_days=54, max_days=54, max_filing_lag_days=120,
                                              skip_conflicts=True)
        successor = rows_source.loc[rows_source.start.eq(pd.Timestamp('2025-08-08')) &
                                    rows_source.accession.eq('0002041610-25-000044')]
        rows.extend((row, 'parent', 'successor_run_rate', 91 / 54)
                    for row in successor.itertuples(index=False))
    for row, key, method, multiplier in rows:
        issued = row.filed + pd.Timedelta(days=1)
        if pd.Timestamp(FIRST_DATE) <= issued <= pd.Timestamp(cutoff):
            yield issued, {
                'issued_on': str(issued.date()), 'latest_fiscal_end': str(row.end.date()),
                'latest_filing_date': str(row.filed.date()), 'accession': row.accession,
                'method': method, 'metric': METRICS[key], 'forecast_usd': row.value * multiplier,
                'last_quarter_usd': row.value, 'trailing_mean_usd': None,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--fetch-missing', action='store_true',
                      help='Acquire SEC Company Facts absent from the existing financial audit')
    mode.add_argument('--audit-cutoff', metavar='YYYY-MM-DD',
                      help='Rebuild through an earlier cutoff and compare with the published archive')
    args = parser.parse_args()
    cutoff = args.audit_cutoff or REFERENCE_DATE
    try:
        canonical = date.fromisoformat(cutoff).isoformat()
    except ValueError:
        parser.error('Cutoff must be an ISO date within the earnings replay')
    if not FIRST_DATE <= cutoff <= REFERENCE_DATE or cutoff != canonical:
        parser.error('Cutoff must be an ISO date within the earnings replay')
    user_agent = ''
    if args.fetch_missing:
        user_agent = read_json(ROOT / '.local.json')['sec_user_agent']
        if '@' not in user_agent:
            raise ValueError('Provide an SEC contact in .local.json')
    roster = pd.read_csv(ROOT / CATALOGUE)
    primary = roster.loc[roster.primary_company_security]
    training_config = pd.read_csv(ROOT / 'config/multimodal-100-v1.csv')
    training = set(training_config.loc[training_config.role.eq('training_company'), 'ticker'])
    sources = {int(row['cik']): row for row in
               read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies']}
    spells = read_json(ROOT / 'config/entity-spells-transfer-v1.json')['spells']
    forecasts, alternatives, features, labels, hashes, unavailable = {}, defaultdict(list), [], [], {}, {}
    for security in primary.itertuples(index=False):
        cik, ticker, issuer = security.cik, security.ticker, security.issuer_id
        source = sources.get(cik)
        path = ROOT / (source['source_path'] if source else f'data/raw/demo-earnings-sec-v1/{issuer}.json')
        if not path.exists() and not source and user_agent:
            path.parent.mkdir(parents=True, exist_ok=True)
            fetch_json(f'https://data.sec.gov/api/xbrl/companyfacts/{issuer}.json', path, user_agent)
            time.sleep(.25)
        if not path.exists():
            unavailable[issuer] = 'SEC filing source unavailable'
            continue
        digest = sha256(path)
        if source and digest != source['source_sha256']:
            raise ValueError(f'SEC snapshot checksum mismatch: {ticker}')
        payload = read_json(path)
        if int(payload['cik']) != cik:
            raise ValueError(f'SEC issuer mismatch: {ticker}')
        hashes[issuer] = digest
        lower = max('2010-01-01', spells.get(ticker, {}).get('start', '2010-01-01'))
        if ticker == 'PSKY':
            lower = '2025-08-07'
        alternatives[issuer].extend(fallback_records(payload, lower, ticker, cutoff))
        quarters = quarters_from_source(payload, lower, cutoff)
        for filed, chain in observed_history(quarters):
            issued = filed + pd.Timedelta(days=1)
            if chain is None:
                if pd.Timestamp(FIRST_DATE) <= issued <= pd.Timestamp(cutoff):
                    forecasts[(issuer, issued)] = {'issued_on': str(issued.date()), 'method': 'unavailable'}
                continue
            latest = chain.iloc[-1]
            previous = consecutive_examples(chain, issuer) if len(chain) == 5 and ticker in training else None
            if previous is not None and not previous.empty:
                labels.extend(previous.to_dict('records'))
            if not pd.Timestamp(FIRST_DATE) <= issued <= pd.Timestamp(cutoff):
                continue
            values = chain.value.tail(4).to_numpy(dtype=float)
            forecasts[(issuer, issued)] = {
                'issued_on': str(issued.date()), 'latest_fiscal_end': str(latest.end.date()),
                'latest_filing_date': str(latest.filed.date()), 'accession': latest.accession,
                'supporting_accession': latest.supporting_accession if pd.notna(latest.supporting_accession) else None,
                'method': 'quarterly_persistence', 'metric': METRICS['parent'],
                'forecast_usd': float(latest.value),
                'last_quarter_usd': float(latest.value),
                'trailing_mean_usd': float(values.mean()) if len(values) == 4 else None,
            }
            if len(values) == 4 and issued >= pd.Timestamp('2021-09-01'):
                features.extend(issuance_rows(chain.tail(4), issuer))
    panel = pd.DataFrame(labels)
    if not panel.empty and panel.duplicated(['ticker', 'target_end']).any():
        panel = panel.sort_values('target_filed').drop_duplicates(['ticker', 'target_end'])
    origin_groups = pd.DataFrame(features).groupby('earnings_origin') if features and labels else ()
    for issued, group in origin_groups:
        available = panel.loc[panel.origin.lt(issued) & panel.target_filed.lt(issued)]
        if len(available) < 100:
            continue
        model = make_pipeline(StandardScaler(), Ridge(alpha=10))
        model.fit(available[FEATURES], available.actual)
        estimates = model.predict(group[FEATURES]) * group.scale_usd
        for issuer, estimate in zip(group.ticker, estimates):
            if (issuer, issued) in forecasts:
                forecasts[issuer, issued].update(method='expanding_ridge', forecast_usd=float(estimate),
                    last_training_filing=str(available.target_filed.max().date()))
    by_issuer = {}
    for (issuer, _), record in sorted(forecasts.items()):
        by_issuer.setdefault(issuer, []).append(record)
    for issuer, fallback in alternatives.items():
        candidates = fallback + [(pd.Timestamp(row['issued_on']), row) for row in by_issuer.get(issuer, [])]
        priorities = {METRICS['parent']: 2, METRICS['common']: 1, METRICS['consolidated']: 0}
        by_date = {}
        for issued, row in candidates:
            by_date.setdefault(issued, []).append(row)
        emitted, current = [], None
        for issued, rows in sorted(by_date.items()):
            available = [row for row in rows if row['method'] != 'unavailable']
            if not available:
                if current and current['metric'] == METRICS['parent']:
                    emitted.append(rows[0])
                    current = None
                continue
            rank = lambda row: (row['latest_fiscal_end'], priorities[row['metric']])
            best = max(available, key=rank)
            if current is None or rank(best) > rank(current):
                emitted.append(best)
                current = best
        if emitted:
            by_issuer[issuer] = emitted
    path = ROOT / ARCHIVE
    if args.audit_cutoff:
        with gzip.open(path, 'rt', encoding='utf-8') as baseline:
            full = json.load(baseline)
        if full['source_sha256'] != hashes or full['roster_sha256'] != sha256(ROOT / CATALOGUE):
            raise ValueError('Audit inputs differ from the published archive')
        expected = {issuer: subset for issuer, rows in full['forecasts'].items()
                    if (subset := [row for row in rows if row['issued_on'] <= cutoff])}
        if expected != by_issuer:
            changed = sorted(issuer for issuer in set(expected) | set(by_issuer)
                             if expected.get(issuer) != by_issuer.get(issuer))
            raise ValueError(f'Cutoff audit changed predictions for {len(changed)} issuers: {changed}')
        print(cutoff, sum(map(len, by_issuer.values())), 'archived rows matched across',
              len(by_issuer), 'issuers')
        return
    output = {'reference_date': cutoff, 'roster_sha256': sha256(ROOT / CATALOGUE),
              'builder_sha256': sha256(Path(__file__)), 'source_sha256': hashes,
              'unavailable': unavailable, 'forecasts': by_issuer}
    content = json.dumps(output, separators=(',', ':'), allow_nan=False).encode()
    path.write_bytes(gzip.compress(content, mtime=0))
    print(len(roster), 'securities;', len(primary), 'issuers;', len(hashes), 'sources;')
    print(sum(map(len, by_issuer.values())), 'archived rows across', len(by_issuer), 'issuers;',
          Counter(rows[-1]['method'] for rows in by_issuer.values()))


if __name__ == '__main__':
    main()
