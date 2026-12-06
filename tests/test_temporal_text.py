import pandas as pd
import pytest

from volrisk.temporal_text import align_temporal_documents


def test_text_join_excludes_same_day_and_future_filings_and_expires_body():
    documents = pd.DataFrame({'issuer_id': ['CIK1', 'CIK1'], 'accession': ['a', 'b'],
        'filing_date': ['2024-06-01', '2025-01-02'], 'report_period': ['2023-12-31', '2024-12-01'],
        'document_id': [0, 1], 'content_tokens': [23, 44]})
    filing = pd.Timestamp('2024-06-01')
    dates = [filing, filing + pd.Timedelta(days=1), pd.Timestamp('2025-01-02'),
             filing + pd.Timedelta(days=550), filing + pd.Timedelta(days=551)]
    result = align_temporal_documents(dates, documents.iloc[:1], documents,
        issuer_id='CIK1', cutoff=dates[-1])
    assert result.text_document_id.tolist() == [-1, 0, 0, 0, -1]
    assert result.source_document_id.tolist() == [-1, 0, 0, 0, 0]
    assert result.newer_original_unavailable.tolist() == [0, 0, 0, 1, 1]
    with pytest.raises(ValueError, match='Cross-issuer'):
        align_temporal_documents(dates, documents.iloc[:1], documents.assign(issuer_id='CIK2'),
            issuer_id='CIK1', cutoff=dates[-1])
    duplicate_day = pd.concat([documents, documents.iloc[[1]].assign(accession='c')])
    with pytest.raises(ValueError, match='timestamp review'):
        align_temporal_documents(dates, documents, duplicate_day, issuer_id='CIK1', cutoff=dates[-1])
