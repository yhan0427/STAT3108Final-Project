"""Join reviewed historical and newer filing vectors using only the frozen PCA."""
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_text import align_temporal_documents


def main():
    output = ROOT / 'results/TEMPORAL_TEXT_INPUTS_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed text staging')
    settings = read_json(ROOT / 'config/temporal-2026-candidate-v2.json')
    roster = read_json(ROOT / settings['roster_source'])[settings['roster_key']]
    inventory = read_json(ROOT / settings['model_inventory'])
    end = settings['reference_calendar']['last_scheduled_origin']
    dates = pd.bdate_range(settings['evaluation_start'], end).difference(pd.DatetimeIndex(
        settings['reference_calendar']['expected_closed_dates_through_cutoff']))
    history = ROOT / 'data/processed'
    pca_path = history / 'multimodal-100-v1/training_document_pca.joblib'
    if sha256(pca_path) != inventory['pca_sha256']:
        raise ValueError('Frozen PCA changed')
    pca = joblib.load(pca_path)
    encoder_dir = history / 'temporal-finbert-v1'
    receipt = encoder_dir / 'receipt.json'
    encoder = read_json(receipt)
    review_path = ROOT / 'results/TEMPORAL_FILING_REVIEW_V1.json'
    review = read_json(review_path)
    collection = history / 'temporal-filings-v1/manifest.json'
    if sha256(review_path) != encoder['plan']['review_sha256'] or sha256(collection) != review['manifest_sha256']:
        raise ValueError('New collection/review no longer matches encoder')
    approved = {r['accession'] for r in review['decisions'] if r['decision'] == 'accept'}
    if approved != {r['accession'] for r in encoder['documents']}:
        raise ValueError('Encoder omitted or added documents')
    current = pd.DataFrame(read_json(collection)['documents'])
    new_documents = pd.DataFrame(encoder['documents'])
    cases = [('original', 'multimodal-100-v1', 'text-corpus-100-v1', 'TEXT_CORPUS_REVIEW_100_V1'),
             ('transfer', 'multimodal-transfer-20-v1', 'text-transfer-20-v1', 'TEXT_TRANSFER_REVIEW_20_V1')]
    rows, vectors, count = [], [], 0
    for cohort, panel, corpus, old_review in cases:
        directory = history / panel
        manifest = read_json(directory / 'manifest.json')
        original = history / corpus / 'manifest.json'
        old_review_path = ROOT / 'results' / f'{old_review}.json'
        if (sha256(old_review_path) != manifest['quality_review_sha256']
                or sha256(original) != read_json(old_review_path)['manifest_sha256']):
            raise ValueError('Historical original filing inventory changed')
        for filename in ['documents.pkl', 'document_vectors.npz']:
            if sha256(directory / filename) != manifest['files'][filename]:
                raise ValueError('Historical encoding artifact changed')
        docs = pd.read_pickle(directory / 'documents.pkl')
        old_vectors = np.load(directory / 'document_vectors.npz')['reduced']
        old_filings = pd.DataFrame(read_json(original)['documents'])
        policy = read_json(ROOT / settings['entity_policies'][cohort])['spells']
        for ticker in roster[cohort]:
            old = docs.loc[docs.ticker.eq(ticker)].copy()
            new = new_documents.loc[new_documents.ticker.eq(ticker)].copy()
            reports = current.loc[current.ticker.eq(ticker)].copy()
            issuers = {f'CIK{cik:010d}' for cik in reports.cik}
            if len(issuers) != 1:
                raise ValueError('Missing or ambiguous current issuer inventory')
            issuer = issuers.pop()
            for document in new.itertuples():
                file = encoder_dir / f'{document.accession}.npy'
                if sha256(file) != document.embedding_sha256:
                    raise ValueError('Changed embedding')
            if len(new):
                array = np.stack([np.load(encoder_dir / f'{a}.npy', allow_pickle=False) for a in new.accession])
                projected = pca.transform(array.astype(np.float64)).astype(np.float32)
            else:
                projected = np.empty((0, 32), dtype=np.float32)
            mixed = np.concatenate([old_vectors[old.document_id.to_numpy(dtype=int)], projected])
            accepted = pd.concat([old, new.assign(issuer_id=issuer)], ignore_index=True)
            accepted['document_id'] = np.arange(count, count + len(accepted))
            count += len(accepted)
            vectors.append(mixed)
            filings = pd.concat([old_filings.loc[old_filings.ticker.eq(ticker)],
                                 reports.assign(issuer_id=issuer)], ignore_index=True)
            joined = align_temporal_documents(dates, accepted, filings, issuer_id=issuer,
                cutoff=end, entity_start=policy.get(ticker, {}).get('start'))
            rows.append(joined.assign(cohort=cohort, ticker=ticker, issuer_id=issuer))
    destination = history / 'temporal-text-inputs-v1'
    destination.mkdir()
    joined = pd.concat(rows, ignore_index=True)
    joined.to_csv(destination / 'origins.csv', index=False)
    np.save(destination / 'reduced.npy', np.concatenate(vectors))
    summary = joined.groupby('cohort').text_available.agg(['count', 'sum']).astype(int).to_dict(orient='index')
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'encoder_receipt_sha256': sha256(receipt), 'pca_sha256': sha256(pca_path), 'cohorts': summary,
        'output_sha256': {name: sha256(destination / name) for name in ['origins.csv', 'reduced.npy']},
        'market_outcomes_2026_accessed': False,
        'scope': 'Candidate text inputs on scheduled dates, assembled from review-bound filings with frozen encoding and PCA. No fit, price, realized target or forecast score.'})
    print(summary)


if __name__ == '__main__':
    main()
