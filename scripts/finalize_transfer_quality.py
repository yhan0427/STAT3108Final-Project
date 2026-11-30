"""Seal the inspected transfer sections before any new-company forecast scoring."""
from pathlib import Path
import sys
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now


def main():
    directory = ROOT / 'data/processed/text-quality-transfer-20-v1'
    sample_path = directory / 'review_excerpts.json'
    sample = read_json(sample_path)
    ledger_path = directory / 'partial_decisions.json'
    ledger = read_json(ledger_path)
    if not ledger['review_complete'] or ledger['review_excerpts_sha256'] != sha256(sample_path):
        raise ValueError('Incomplete or changed transfer inspection')
    documents = sample['documents']
    if sorted(r['index'] for r in ledger['documents']) != list(range(len(documents))):
        raise ValueError('Missing/duplicate transfer decisions')
    manifest_path = ROOT / 'data/processed/text-transfer-20-v1/manifest.json'
    if sha256(manifest_path) != sample['plan']['manifest_sha256']:
        raise ValueError('Frozen transfer corpus changed')
    decisions = []
    for decision in ledger['documents']:
        row = documents[decision['index']]
        if row['accession'] != decision['accession'] or row['text_sha256'] != decision['text_sha256']:
            raise ValueError('Wrong transfer document decision')
        decisions.append({**decision, 'ticker': row['ticker'], 'filing_date': row['filing_date'], 'quality_flags': row['quality_flags']})
    manifest = read_json(manifest_path)
    candidates = [r for r in manifest['documents'] if r['status'] == 'candidate_needs_review']
    reviewed = {r['accession']: r['decision'] for r in decisions}
    for row in candidates:
        if (row['filing_date'] >= '2020-01-01' or row.get('quality_flags')) and row['accession'] not in reviewed:
            raise ValueError('Potentially active or flagged section not inspected')
        path = ROOT / row['text_path']
        if sha256(path) != row['text_sha256']:
            raise ValueError('Changed transfer section')
        body = path.read_text().lower()
        if 'report of independent' in body and 'we have audited' in body:
            raise ValueError('Unresolved formal attestation contamination')
    counts = Counter(r['decision'] for r in decisions)
    report = {'completed_utc': utc_now(), 'review_complete': True,
        'manifest_sha256': sha256(manifest_path), 'sample_sha256': sha256(sample_path),
        'decision_ledger_sha256': sha256(ledger_path), 'source_sha256': sha256(Path(__file__)),
        'candidate_documents': len(candidates), 'inspected_documents': len(decisions), 'decisions': dict(counts),
        'quality_scope': 'All potentially active2022-2025 candidate documents(filed2020+) and every flagged older section inspected by agent boundary/interior review. Older unflagged metadata-only sections not individually certified. Supplementary full-candidate formal attestation screen found no unresolved matches.',
        'scope_decisions': 'All13 CDW spans excluded because missed Disclosures of Market Risks headings include substantive Item7A. NI2021/22Item8fallbacks contain only brief MD&A cross-references,no independent risk narrative; accepted with boilerplate limitation. No parser repair or performance-based source selection.',
        'identity_scope': 'Structural decisions separate from GE/LIN business/security guards. GE/LINearlier sections can be structurally valid but identity-ineligible.',
        'documents': decisions, 'fitted_anything': False, 'forecast_outcomes_scored': False,
        'market_outcomes_2026_accessed': False}
    write_json(ROOT / 'results/TEXT_TRANSFER_REVIEW_20_V1.json', report)
    print('Inspection sealed:', len(decisions), dict(counts), '; candidates', len(candidates))


if __name__ == '__main__':
    main()
