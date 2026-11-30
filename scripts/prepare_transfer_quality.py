"""All potentially usable2022+ sections plus flagged older transfer documents."""
from pathlib import Path
import sys
import warnings

import pandas as pd
from bs4 import XMLParsedAsHTMLWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256
from volrisk.mda import visible_text


def main():
    warnings.simplefilter('ignore', XMLParsedAsHTMLWarning)
    manifest_path = ROOT / 'data/processed/text-transfer-20-v1/manifest.json'
    audit = read_json(ROOT / 'results/TEXT_TRANSFER_20_AUDIT_V1.json')
    if not audit['complete'] or sha256(manifest_path) != audit['local_manifest_sha256']:
        raise ValueError('Complete immutable transfer collection first')
    manifest = read_json(manifest_path)
    candidates = pd.DataFrame(manifest['documents'])
    candidates = candidates.loc[candidates.status.eq('candidate_needs_review')].copy()
    candidates['quality_flags'] = candidates.quality_flags.fillna('')
    sample = candidates.loc[candidates.filing_date.ge('2020-01-01') | candidates.quality_flags.ne('')].sort_values(['ticker', 'filing_date', 'accession'])
    output = ROOT / 'results/TEXT_TRANSFER_QUALITY_SAMPLE_20_V1.csv'
    sample.to_csv(output, index=False)
    destination = ROOT / 'data/processed/text-quality-transfer-20-v1'
    plan = {'manifest_sha256': sha256(manifest_path), 'sample_sha256': sha256(output),
        'registered_policy_sha256': sha256(ROOT / 'config/multimodal-transfer-20-v1.json'),
        'source_sha256': sha256(Path(__file__)), 'selected': len(sample),
        'selection': 'All candidate filings2020-2025 plus every flagged older candidate. Pre2020sections cannot have valid550day content in2022+,but their source-age/length metadata remain preserved.'}
    plan_path = destination / 'plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Changed transfer quality selection')
    write_json(plan_path, plan)
    excerpts = []
    for row in sample.astype(object).where(sample.notna(), None).to_dict('records'):
        source, path = ROOT / row['document_path'], ROOT / row['text_path']
        if sha256(source) != row['document_sha256'] or sha256(path) != row['text_sha256']:
            raise ValueError('Changed transfer report/section')
        full = visible_text(source.read_bytes())
        body = path.read_text()
        if full[int(row['start_char']):int(row['end_char'])].strip() != body:
            raise ValueError('Transfer source-offset mismatch')
        middle = len(body) // 2
        excerpts.append({**row, 'before': full[max(0, int(row['start_char']) - 80):int(row['start_char'])],
            'start': body[:180], 'middle': body[middle:middle + 120], 'tail': body[-100:],
            'after': full[int(row['end_char']):int(row['end_char']) + 260]})
    write_json(destination / 'review_excerpts.json', {'plan': plan, 'documents': excerpts})
    print('Selected', len(sample), 'of', len(candidates), 'candidate sections; flags', int(sample.quality_flags.ne('').sum()))


if __name__ == '__main__':
    main()
