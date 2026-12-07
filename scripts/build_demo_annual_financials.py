"""Build the compact annual-report archive from the existing verified SEC snapshots."""
import csv
from datetime import date
import gzip
import json
from pathlib import Path

from volrisk.annual_financials import ARCHIVE, extract_annual, extract_shares
from volrisk.demo_earnings import CATALOGUE, REFERENCE_DATE
from volrisk.io import read_json, sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    audit = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')
    sources = {int(row['cik']): row for row in audit['companies']}
    spells = read_json(ROOT / 'config/entity-spells-transfer-v1.json')['spells']
    reports, shares = {}, {}
    with (ROOT / CATALOGUE).open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['primary_company_security'].lower() != 'true':
                continue
            cik, issuer, ticker = int(row['cik']), row['issuer_id'], row['ticker']
            source = sources.get(cik)
            path = ROOT / (source['source_path'] if source else f'data/raw/demo-earnings-sec-v1/{issuer}.json')
            if not path.is_file():
                continue
            digest = sha256(path)
            if source and source['source_sha256'] != digest:
                raise ValueError(f'SEC source checksum mismatch for {ticker}')
            payload = read_json(path)
            if int(payload['cik']) != cik:
                raise ValueError(f'SEC issuer mismatch for {ticker}')
            start = '2025-08-07' if ticker == 'PSKY' else spells.get(ticker, {}).get('start', '2010-01-01')
            periods = extract_annual(payload, date.fromisoformat(max('2015-01-01', start)),
                                     date.fromisoformat(REFERENCE_DATE))
            if periods:
                reports[issuer] = periods
            counts = extract_shares(payload, date.fromisoformat(REFERENCE_DATE))
            if counts:
                shares[issuer] = counts
    output = {'reference_date': REFERENCE_DATE, 'issuers': reports, 'shares': shares}
    (ROOT / ARCHIVE).write_bytes(gzip.compress(json.dumps(output, ensure_ascii=False, sort_keys=True,
                                                          separators=(',', ':')).encode(), mtime=0))
    print(f'{len(reports)} issuers, {sum(map(len, reports.values()))} annual periods')


if __name__ == '__main__':
    main()
