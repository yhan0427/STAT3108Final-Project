"""Replay the candidate document join against both historical feature panels."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_text import align_temporal_documents

CASES = [
    ('multimodal-100-v1', 'text-corpus-100-v1', 'TEXT_CORPUS_REVIEW_100_V1', 'entity-spells-v1'),
    ('multimodal-transfer-20-v1', 'text-transfer-20-v1', 'TEXT_TRANSFER_REVIEW_20_V1', 'entity-spells-transfer-v1'),
]


def main():
    output = ROOT / 'results/TEMPORAL_TEXT_REHEARSAL_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed rehearsal')
    cutoff = pd.Timestamp('2025-12-31')
    counts = {}
    for panel_name, corpus_name, review_name, policy_name in CASES:
        folder = ROOT / 'data/processed' / panel_name
        manifest = read_json(folder / 'manifest.json')
        for name in ['panel.pkl', 'documents.pkl']:
            if sha256(folder / name) != manifest['files'][name]:
                raise ValueError('Historical artifact changed')
        review = ROOT / 'results' / f'{review_name}.json'
        corpus = ROOT / 'data/processed' / corpus_name / 'manifest.json'
        policy = ROOT / 'config' / f'{policy_name}.json'
        if (sha256(review) != manifest['quality_review_sha256']
                or sha256(corpus) != read_json(review)['manifest_sha256']
                or sha256(policy) != manifest['entity_policy_sha256']):
            raise ValueError('Document registry or policy changed')
        panel = pd.read_pickle(folder / 'panel.pkl')
        docs = pd.read_pickle(folder / 'documents.pkl')
        originals = pd.DataFrame(read_json(corpus)['documents'])
        for name, dates in [('panel', panel.date), ('documents', docs.filing_date),
                            ('original filings', originals.filing_date)]:
            if pd.to_datetime(dates).max() > cutoff:
                raise ValueError(f'Out-of-range historical {name}')
        spells = read_json(policy)['spells']
        columns = ['source_document_id', 'text_document_id', 'text_age_days',
                   'text_log_tokens', 'text_available', 'newer_original_unavailable']
        for ticker, group in panel.groupby('ticker'):
            if group.issuer_id.nunique() != 1:
                raise ValueError(f'Issuer ambiguous for {ticker}')
            local_docs = docs.loc[docs.ticker.eq(ticker)]
            local_filings = originals.loc[originals.ticker.eq(ticker)]
            rebuilt = align_temporal_documents(group.date, local_docs, local_filings,
                issuer_id=group.issuer_id.iloc[0], cutoff=cutoff,
                entity_start=spells.get(ticker, {}).get('start'))
            np.testing.assert_allclose(rebuilt[columns].to_numpy(), group[columns].to_numpy(),
                rtol=0, atol=1e-10, equal_nan=True, err_msg=ticker)
        counts[panel_name] = {'rows': len(panel), 'companies': panel.ticker.nunique(),
                              'manifest_sha256': sha256(folder / 'manifest.json')}
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'join_sha256': sha256(ROOT / 'src/volrisk/temporal_text.py'), 'cohorts': counts,
        'market_outcomes_2026_accessed': False,
        'scope': 'Historical metadata and document ID joins from cached, reviewed registries. No new filings, encoder execution, model fit or holdout registration.'})
    print(counts)


if __name__ == '__main__':
    main()
