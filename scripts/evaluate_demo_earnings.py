"""Evaluate published quarterly earnings forecasts against matched historical baselines."""
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_demo_earnings import quarters_from_source, observed_history
from volrisk.demo_earnings import ARCHIVE, CATALOGUE, REFERENCE_DATE
from volrisk.io import read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
START = '2024-01-01'


def metrics(rows):
    scores = {}
    for method in ['ridge', 'last_quarter', 'trailing_mean']:
        usd_error = rows[method] - rows.actual
        scaled_absolute = (usd_error / rows.scale).abs()
        scores[method] = {
            'mean_absolute_error_scaled': float(scaled_absolute.mean()),
            'mean_absolute_error_scaled_equal_issuer': float(scaled_absolute.groupby(rows.issuer).mean().mean()),
            'root_mean_squared_error_scaled': float(np.sqrt(((usd_error / rows.scale) ** 2).mean())),
            'mean_absolute_error_usd': float(usd_error.abs().mean()),
        }
    return {'origins': len(rows), 'issuers': rows.issuer.nunique(), 'models': scores}


def main():
    with gzip.open(ROOT / ARCHIVE, 'rt', encoding='utf-8') as source:
        archive = json.load(source)
    if archive['roster_sha256'] != sha256(ROOT / CATALOGUE):
        raise ValueError('Published earnings roster differs')
    roster = pd.read_csv(ROOT / CATALOGUE)
    fitting = pd.read_csv(ROOT / 'config/multimodal-100-v1.csv')
    fitting_tickers = set(fitting.loc[fitting.role.eq('training_company'), 'ticker'])
    fitting_issuers = set(roster.loc[roster.ticker.isin(fitting_tickers), 'issuer_id'])
    sources = {int(row['cik']): row for row in
               read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies']}
    spells = read_json(ROOT / 'config/entity-spells-transfer-v1.json')['spells']
    rows, unmatched = [], Counter()
    for security in roster.loc[roster.primary_company_security].itertuples(index=False):
        issuer = security.issuer_id
        if issuer in fitting_issuers:
            continue
        candidates = [row for row in archive['forecasts'].get(issuer, [])
                      if row['method'] == 'expanding_ridge' and row['issued_on'] >= START]
        if not candidates:
            continue
        source = sources.get(security.cik)
        path = ROOT / (source['source_path'] if source else f'data/raw/demo-earnings-sec-v1/{issuer}.json')
        if sha256(path) != archive['source_sha256'].get(issuer):
            raise ValueError(f'SEC snapshot differs from the demo source: {security.ticker}')
        payload = read_json(path)
        if int(payload['cik']) != security.cik:
            raise ValueError(f'SEC issuer mismatch: {security.ticker}')
        lower = max('2010-01-01', spells.get(security.ticker, {}).get('start', '2010-01-01'))
        quarters = quarters_from_source(payload, lower, REFERENCE_DATE)
        histories = {filed: chain for filed, chain in observed_history(quarters) if chain is not None}
        for row in candidates:
            issued = pd.Timestamp(row['issued_on'])
            current_end = pd.Timestamp(row['latest_fiscal_end'])
            history = histories[pd.Timestamp(row['latest_filing_date'])].tail(4)
            values = history.value.to_numpy(dtype=float)
            if (len(history) != 4 or history.end.iloc[-1] != current_end
                    or float(values[-1]) != row['last_quarter_usd']
                    or not np.isclose(values.mean(), row['trailing_mean_usd'])
                    or not pd.Timestamp(row['last_training_filing']) < issued):
                raise ValueError(f'Forecast input audit failed: {issuer} / {issued.date()}')
            targets = quarters.loc[quarters.start.eq(current_end + pd.Timedelta(days=1))]
            if len(targets) != 1:
                unmatched['no unique next quarter within cutoff'] += 1
                continue
            target = targets.iloc[0]
            if not issued <= target.end < target.filed <= pd.Timestamp(REFERENCE_DATE):
                unmatched['target not strictly forward'] += 1
                continue
            rows.append({'issuer': issuer, 'issued': issued, 'target_end': target.end,
                         'ridge': row['forecast_usd'], 'last_quarter': row['last_quarter_usd'],
                         'trailing_mean': row['trailing_mean_usd'], 'actual': target.value,
                         'scale': float(np.abs(values).mean())})
    scored = pd.DataFrame(rows)
    if scored.duplicated(['issuer', 'target_end']).any() or not scored.scale.gt(0).all():
        raise ValueError('Duplicate labels or invalid normalization')
    result = {
        'evaluation': 'Historical reference-roster exposures to earnings; paired issuer-quarter error',
        'archive_sha256': sha256(ROOT / ARCHIVE),
        'runner_sha256': sha256(Path(__file__)),
        'first_issue_date': START, 'last_label_filing_date': REFERENCE_DATE,
        'excluded_fitting_issuers': len(fitting_issuers), 'unmatched_ridge_predictions': dict(unmatched),
        'all': metrics(scored),
        'by_issuance_year': {str(year): metrics(part) for year, part in scored.groupby(scored.issued.dt.year)},
        'scope': 'Scores published parent-net-income Ridge forecasts for reference-roster issuers outside the fitting set. '
                 'Requires one contiguous future 70–105-day target quarter with a filing by the cutoff. '
                 'All methods share issuer-quarters and are scaled by mean absolute net income in the four input quarters. '
                 'Proxy, run-rate and late/unmatched forecasts are excluded. Uses the same SEC snapshot vintage and extraction '
                 'rules as the application; issuer selection conditions on the 2025 reference roster and longer filing histories. '
                 'Results are descriptive historical replay, not an independent time holdout. No 2026 market data used.',
    }
    write_json(ROOT / 'results' / 'DEMO_EARNINGS_EVALUATION_V1.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
