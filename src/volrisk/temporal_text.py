"""Point-in-time joins for the frozen text feature schema."""
import numpy as np
import pandas as pd


def align_temporal_documents(origins, accepted, filings, *, issuer_id, cutoff, entity_start=None):
    """Align verified accepted 10-Ks and the full filing registry for one issuer."""
    dates = pd.DatetimeIndex(pd.to_datetime(origins, errors='raise'))
    cutoff = pd.Timestamp(cutoff)
    if dates.empty or dates.hasnans or dates.has_duplicates or not dates.is_monotonic_increasing or dates.max() > cutoff:
        raise ValueError('Invalid or out-of-scope text origins')
    lower = pd.Timestamp(entity_start) if entity_start else pd.Timestamp.min
    for registry in [accepted, filings]:
        if len(registry) and (registry.issuer_id.isna().any() or not registry.issuer_id.eq(issuer_id).all()):
            raise ValueError('Cross-issuer document registry')
    docs = accepted.copy()
    reported = filings.copy()
    docs['filing_date'] = pd.to_datetime(docs.filing_date, errors='raise')
    reported['filing_date'] = pd.to_datetime(reported.filing_date, errors='raise')
    for registry in [docs, reported]:
        if registry.filing_date.isna().any() or registry.accession.isna().any() or registry.accession.duplicated().any():
            raise ValueError('Incomplete or duplicate filing registry')
    docs = docs.loc[docs.filing_date.between(lower, cutoff)]
    reported = reported.loc[reported.filing_date.between(lower, cutoff)]
    if reported.filing_date.duplicated().any():
        raise ValueError('Multiple original filings on one date require timestamp review')
    lookup = reported.set_index('accession').filing_date
    if not docs.accession.isin(lookup.index).all() or not np.array_equal(
            docs.filing_date.to_numpy(dtype='datetime64[D]'),
            lookup.reindex(docs.accession).to_numpy(dtype='datetime64[D]')):
        raise ValueError('Accepted document date disagrees with original registry')
    if docs.document_id.isna().any() or docs.document_id.duplicated().any() or (docs.document_id < 0).any() or (docs.document_id % 1 != 0).any():
        raise ValueError('Invalid accepted document IDs')
    tokens = docs.content_tokens.to_numpy(dtype=float)
    if not np.isfinite(tokens).all() or (tokens <= 0).any():
        raise ValueError('Invalid accepted token counts')
    left = pd.DataFrame({'date': dates})
    docs = docs.sort_values(['filing_date', 'report_period', 'accession'])
    # Normalize datetime units so empty registries and Pandas versions agree.
    left['date'] = left.date.astype('datetime64[ns]')
    doc_dates = docs.filing_date.to_numpy(dtype='datetime64[ns]')
    docs = docs.assign(filing_date=doc_dates)
    merged = pd.merge_asof(left, docs[['filing_date', 'document_id', 'content_tokens']],
        left_on='date', right_on='filing_date', allow_exact_matches=False)
    latest = pd.DataFrame({'latest': np.sort(reported.filing_date.unique()).astype('datetime64[ns]')})
    latest = pd.merge_asof(left, latest, left_on='date', right_on='latest', allow_exact_matches=False).latest
    age = (merged.date - merged.filing_date).dt.days
    available = merged.document_id.notna() & age.le(550)
    source = merged.document_id.fillna(-1).astype(int)
    return left.assign(text_filing_date=merged.filing_date, source_document_id=source,
        text_document_id=source.where(available, -1), text_age_days=age.astype(float),
        text_log_tokens=np.log1p(merged.content_tokens.astype(float)), text_available=available.astype(float),
        newer_original_unavailable=(latest.notna() & (merged.filing_date.isna() | latest.gt(merged.filing_date))).astype(float))
