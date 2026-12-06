"""Cross-check candidate ticker, equity share class and exchange from SEC 10-K covers."""
from collections import defaultdict
from pathlib import Path
import sys
import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json

FIELDS = {'dei:entitycentralindexkey', 'dei:tradingsymbol',
          'dei:security12btitle', 'dei:securityexchangename'}


def main():
    warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)
    output = ROOT / 'results/TEMPORAL_SECURITY_COVERS_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed cover audit')
    location = ROOT / 'data/processed/temporal-filings-v1'
    manifest = location / 'manifest.json'
    review = ROOT / 'results/TEMPORAL_FILING_REVIEW_V1.json'
    if sha256(manifest) != read_json(review)['manifest_sha256']:
        raise ValueError('Collected annual report registry changed')
    reference = ROOT / 'config/full-cohort-v1.csv'
    roster = pd.read_csv(reference).set_index('ticker')
    if not roster.index.is_unique:
        raise ValueError('Ticker reference is ambiguous')
    records = []
    for doc in read_json(manifest)['documents']:
        ticker, accession = doc['ticker'], doc['accession']
        file = location / f'{accession}.html'
        if sha256(file) != doc['html_sha256']:
            raise ValueError('Filing source changed')
        if int(roster.loc[ticker, 'cik']) != doc['cik']:
            raise ValueError('Reference issuer differs from filing issuer')
        html = BeautifulSoup(file.read_bytes(), 'lxml')
        matches = defaultdict(lambda: defaultdict(set))
        for element in html.find_all(attrs={'name': lambda name: name and name.lower() in FIELDS}):
            context, field = element.get('contextref'), element['name'].lower().split(':')[1]
            matches[context][field].add(element.get_text(' ', strip=True))
        candidates = [fields for fields in matches.values() if ticker in fields.get('tradingsymbol', set())]
        cik_values = set().union(*(row.get('entitycentralindexkey', set()) for row in matches.values()))
        issuer_match = str(doc['cik']).zfill(10) in cik_values
        if len(candidates) != 1 or not issuer_match:
            raise ValueError(f'Missing or ambiguous ticker/issuer: {ticker}')
        selected = candidates[0]
        titles = selected.get('security12btitle', set())
        exchanges = selected.get('securityexchangename', set())
        if not titles or not exchanges:
            # Some issuers tag each field in the same visible cover row with
            # different XBRL contexts, including common and debt listings.
            symbols = [element for element in html.find_all(attrs={'name': lambda value:
                       value and value.lower() == 'dei:tradingsymbol'})
                       if element.get_text(' ', strip=True) == ticker]
            if len(symbols) == 1 and symbols[0].find_parent('tr') is not None:
                row = symbols[0].find_parent('tr')
                def values(field):
                    return {x.get_text(' ', strip=True) for x in row.find_all(attrs={'name': lambda value:
                            value and value.lower() == field})}
                titles, exchanges = values('dei:security12btitle'), values('dei:securityexchangename')
        if len(titles) != 1 or not all(any(word in title.lower() for word in ['common', 'registered shares', 'ordinary', 'beneficial'])
                                      and 'preferred' not in title.lower() for title in titles) or len(exchanges) != 1:
            raise ValueError(f'Ambiguous equity cover: {ticker}, {titles}, {exchanges}')
        records.append({'ticker': ticker, 'cik': doc['cik'], 'accession': accession,
            'provider_symbol_candidate': str(roster.loc[ticker, 'provider_symbol']),
            'title': next(iter(titles)), 'exchange': next(iter(exchanges)),
            'filing_date': doc['filing_date'], 'filing_sha256': doc['html_sha256'],
            'source': doc['document_url']})
    if len(records) != 38 or len({r['ticker'] for r in records}) != 38:
        raise ValueError('Incomplete fixed cohort')
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'reference_roster_sha256': sha256(reference), 'issuer_count': len(records), 'covers': records,
        'market_outcomes_2026_accessed': False,
        'scope': 'Matches the fixed issuer, equity class, stock symbol and exchange in 38 source cover pages. This confirms listed security identity on filing dates. It does not independently certify vendor mapping, corporate-event treatment or continuous trading.'})
    print('Verified', len(records), 'cover pages')


if __name__ == '__main__':
    main()
