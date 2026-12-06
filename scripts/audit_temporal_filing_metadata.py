"""Inventory cached SEC metadata for the candidate holdout without reading prices."""
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.filings import annual_records
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    output = ROOT / 'results/TEMPORAL_FILING_METADATA_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed metadata inventory')
    plan_path = ROOT / 'config/temporal-2026-candidate-v2.json'
    plan = read_json(plan_path)
    rosters = read_json(ROOT / plan['roster_source'])[plan['roster_key']]
    roster_path = ROOT / 'config/full-cohort-v1.csv'
    cohort = pd.read_csv(roster_path).set_index('ticker')
    if not cohort.index.is_unique:
        raise ValueError('Ambiguous reference ticker mapping')
    cutoff = plan['outcome_cutoff_inclusive']
    records = []
    for name, symbols in rosters.items():
        for symbol in symbols:
            company = cohort.loc[symbol]
            cik = int(company.cik)
            path = ROOT / 'data/raw/sec-submissions-v1' / f'CIK{cik:010d}.json'
            digest = sha256(path)
            if digest != read_json(path.with_suffix('.source.json'))['sha256']:
                raise ValueError(f'Submission metadata changed for {symbol}')
            source = read_json(path)
            if int(source['cik']) != cik:
                raise ValueError(f'Issuer mismatch for {symbol}')
            recent = source['filings']['recent']
            documents = annual_records(source, cik, earliest='2026-01-01', cutoff=cutoff)
            originals = [row for row in documents if row['primary_text_candidate']]
            notices = [{'accession': accession, 'filed': day, 'form': form, 'items': items}
                       for accession, day, form, items in zip(recent['accessionNumber'],
                           recent['filingDate'], recent['form'], recent.get('items', [''] * len(recent['form'])), strict=True)
                       if '2026-01-01' <= day <= cutoff and
                       (form.startswith('25') or (form == '8-K' and '3.01' in items.split(',')))]
            records.append({'cohort': name, 'symbol': symbol, 'cik': cik,
                'provider_symbol_candidate': company.provider_symbol, 'sec_tickers': source.get('tickers', []),
                'sec_exchanges': source.get('exchanges', []), 'source_sha256': digest,
                'original_10k_metadata': originals, 'selected_listing_notice_leads': notices})
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'candidate_config_sha256': sha256(plan_path), 'reference_roster_sha256': sha256(roster_path),
        'issuers_checked': len(records),
        'candidates_found': sum(len(r['original_10k_metadata']) for r in records),
        'listing_notice_leads': sum(len(r['selected_listing_notice_leads']) for r in records),
        'issuer_metadata': records, 'market_outcomes_2026_accessed': False,
        'scope': 'Inventory of original 10-K metadata and selected listing-notice leads in hash-verified cached SEC recent submissions. A current ticker match is insufficient to establish continuous security identity during the window. No filing extraction, source completeness certification, forecast scoring or market data access.'})
    print('Checked', len(records), 'issuer caches. Original 10-Ks:',
          sum(len(r['original_10k_metadata']) for r in records), 'listing leads:',
          sum(len(r['selected_listing_notice_leads']) for r in records))


if __name__ == '__main__':
    main()
