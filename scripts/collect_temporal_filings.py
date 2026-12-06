"""Collect the candidate holdout's SEC annual reports without accessing market prices."""
from pathlib import Path
import sys
import time
import warnings

import requests
from bs4 import XMLParsedAsHTMLWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.mda import extract_mda


def main():
    warnings.filterwarnings('ignore', category=XMLParsedAsHTMLWarning)
    meta = ROOT / 'results/TEMPORAL_FILING_METADATA_V1.json'
    config = ROOT / 'config/mda-extractor-v6.json'
    if sha256(ROOT / 'src/volrisk/mda.py') != read_json(config)['source_sha256']:
        raise ValueError('Frozen extractor changed')
    plan = {'source_metadata_sha256': sha256(meta), 'extractor_config_sha256': sha256(config),
            'script_sha256': sha256(Path(__file__))}
    destination = ROOT / 'data/processed/temporal-filings-v1'
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Collection plan changed')
    if not path.exists():
        write_json(path, plan)
    agent = read_json(ROOT / '.local.json')['sec_user_agent']
    if '@' not in agent:
        raise ValueError('Identifying SEC contact required')
    records = []
    with requests.Session() as session:
        session.headers['User-Agent'] = agent
        for issuer in read_json(meta)['issuer_metadata']:
            for doc in issuer['original_10k_metadata']:
                accession = doc['accession']
                saved = destination / f'{accession}.json'
                if saved.exists():
                    record = read_json(saved)
                    for kind in ['html', 'text']:
                        if kind + '_sha256' in record and sha256(destination / f'{accession}.{kind}') != record[kind + '_sha256']:
                            raise ValueError('Saved filing artifact changed')
                    records.append(record)
                    continue
                url = doc['document_url']
                if not url.startswith(f"https://www.sec.gov/Archives/edgar/data/{int(issuer['cik'])}/{accession.replace('-', '')}/"):
                    raise ValueError('Document URL is outside expected SEC accession')
                response = session.get(url, timeout=45)
                response.raise_for_status()
                if not response.url.startswith('https://www.sec.gov/Archives/edgar/data/') or 'html' not in response.headers.get('Content-Type', '').lower():
                    raise ValueError('Unexpected source response')
                html = destination / f'{accession}.html'
                html.write_bytes(response.content)
                extracted = extract_mda(response.content)
                section = extracted.pop('text')
                record = {'ticker': issuer['symbol'], 'cik': issuer['cik'], **doc,
                    'retrieved_utc': utc_now(), 'html_sha256': sha256(html),
                    'extraction_status': extracted.get('status'), 'word_count': extracted.get('section_words'),
                    'start_heading': extracted.get('start_heading'), 'end_heading': extracted.get('end_heading'),
                    'review_status': 'pending' if section else 'extraction_abstained'}
                if section:
                    text = destination / f'{accession}.text'
                    text.write_text(section)
                    record['text_sha256'] = sha256(text)
                write_json(saved, record)
                records.append(record)
                print(len(records), issuer['symbol'], record['review_status'], flush=True)
                time.sleep(.4)
    write_json(destination / 'manifest.json', {'plan': plan, 'documents': records,
        'market_outcomes_2026_accessed': False, 'scope': 'Unreviewed MD&A candidates. No FinBERT encoding, price acquisition or model fitting.'})


if __name__ == '__main__':
    main()
