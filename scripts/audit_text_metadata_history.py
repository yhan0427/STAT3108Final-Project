"""Independently reconstruct text metadata on both pre-2026 historical panels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    output = ROOT / 'results/TEXT_METADATA_AUDIT_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed audit')
    cases = [
        ('multimodal-100-v1', 'text-corpus-100-v1', 'results/TEXT_CORPUS_REVIEW_100_V1.json', 'config/entity-spells-v1.json'),
        ('multimodal-transfer-20-v1', 'text-transfer-20-v1', 'results/TEXT_TRANSFER_REVIEW_20_V1.json', 'config/entity-spells-transfer-v1.json'),
    ]
    summaries = {}
    for name, corpus_name, review_name, spell_name in cases:
        folder = ROOT / 'data/processed' / name
        manifest = read_json(folder / 'manifest.json')
        for filename in ['panel.pkl', 'documents.pkl']:
            if sha256(folder / filename) != manifest['files'][filename]:
                raise ValueError('Changed panel or document registry')
        review = ROOT / review_name
        corpus = ROOT / 'data/processed' / corpus_name / 'manifest.json'
        if sha256(review) != manifest['quality_review_sha256'] or sha256(corpus) != read_json(review)['manifest_sha256']:
            raise ValueError('Changed corpus or quality review')
        if sha256(ROOT / spell_name) != manifest['entity_policy_sha256']:
            raise ValueError('Changed entity policy')
        spells = read_json(ROOT / spell_name)['spells']
        panel, docs = pd.read_pickle(folder / 'panel.pkl'), pd.read_pickle(folder / 'documents.pkl')
        original = pd.DataFrame(read_json(corpus)['documents'])
        if panel.date.max() >= pd.Timestamp('2026-01-01') or pd.to_datetime(original.filing_date).max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Historical audit refuses 2026 inputs')
        if not np.array_equal(docs.document_id, np.arange(len(docs))):
            raise ValueError('Noncanonical document registry')
        total = 0
        for ticker, group in panel.groupby('ticker', sort=False):
            group = group.sort_values('date').reset_index(drop=True)
            if group.issuer_id.nunique() != 1:
                raise ValueError('Issuer changes within ticker')
            candidates = docs.loc[docs.ticker.eq(ticker)].copy()
            if len(candidates) and not candidates.issuer_id.eq(group.issuer_id.iloc[0]).all():
                raise ValueError('Cross-issuer source documents')
            candidates['filing_date'] = pd.to_datetime(candidates.filing_date)
            all_dates = pd.to_datetime(original.loc[original.ticker.eq(ticker), 'filing_date']).drop_duplicates()
            start = spells.get(ticker, {}).get('start')
            if start:
                candidates = candidates.loc[candidates.filing_date.ge(pd.Timestamp(start))]
                all_dates = all_dates.loc[all_dates.ge(pd.Timestamp(start))]
            left = pd.DataFrame({'date': group.date})
            if len(candidates):
                candidates = candidates.sort_values(['filing_date', 'report_period', 'accession'])
                expected = pd.merge_asof(left, candidates[['filing_date', 'document_id', 'content_tokens']], left_on='date', right_on='filing_date', direction='backward', allow_exact_matches=False)
                expected_ids = expected.document_id.fillna(-1).astype(int).to_numpy()
                age = (expected.date - expected.filing_date).dt.days.to_numpy(dtype=float)
                tokens = np.log1p(expected.content_tokens.to_numpy(dtype=float))
            else:
                expected_ids = np.full(len(group), -1); age = np.full(len(group), np.nan); tokens = age.copy()
            if not np.array_equal(expected_ids, group.source_document_id.to_numpy()):
                raise ValueError('Source document differs from latest past accepted document')
            np.testing.assert_allclose(age, group.text_age_days, rtol=0, atol=1e-10, equal_nan=True)
            np.testing.assert_allclose(tokens, group.text_log_tokens, rtol=0, atol=1e-10, equal_nan=True)
            valid = (expected_ids >= 0) & (age <= 550)
            if not np.array_equal(np.where(valid, expected_ids, -1), group.text_document_id.to_numpy()) or not np.array_equal(valid, group.text_available.to_numpy().astype(bool)):
                raise ValueError('Text staleness/availability mismatch')
            if len(all_dates):
                original_dates = pd.DataFrame({'latest': all_dates}).sort_values('latest')
                latest = pd.merge_asof(left, original_dates, left_on='date', right_on='latest', direction='backward', allow_exact_matches=False).latest
                latest_accepted = pd.to_datetime(expected.filing_date) if len(candidates) else pd.Series(pd.NaT, index=left.index)
                expected_flag = latest.notna() & (latest_accepted.isna() | latest.gt(latest_accepted))
            else:
                expected_flag = pd.Series(False, index=left.index)
            if not np.array_equal(expected_flag.to_numpy(), group.newer_original_unavailable.to_numpy().astype(bool)):
                raise ValueError('Newer original-filing metadata mismatch')
            total += len(group)
        summaries[name] = {'rows_checked': total, 'companies': panel.ticker.nunique(), 'manifest_sha256': sha256(folder / 'manifest.json'), 'corpus_manifest_sha256': sha256(corpus)}
    write_json(output, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)), 'cohorts': summaries,
        'market_outcomes_2026_accessed': False,
        'scope': 'Reconstructs historical panel text source IDs, age, token length, staleness and newer-original-unavailable flag from hash-bound local accepted-document and original-filing registries. Checks internal joins, not completeness/authenticity of source filings, extraction correctness, PCA vector mapping, training leakage elsewhere or 2026 readiness.'})
    print(summaries)


if __name__ == '__main__':
    main()
