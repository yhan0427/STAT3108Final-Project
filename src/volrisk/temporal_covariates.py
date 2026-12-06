"""Read and validate the fixed accounting and text inputs before evaluation."""
from io import BytesIO
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .fundamentals_v3 import V3_FEATURES
from .io import read_json
from .transfer import TEXT_METADATA


def _verified_bytes(path, expected):
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'Covariate checksum changed: {path}')
    return BytesIO(content)


def candidate_calendar(settings):
    """Return the declared scheduled sessions and complete forecast origins."""
    reference = settings['reference_calendar']
    days = pd.bdate_range(settings['evaluation_start'], settings['outcome_cutoff_inclusive'])
    days = days.difference(pd.DatetimeIndex(reference['expected_closed_dates_through_cutoff']))
    window = settings['target_horizon_sessions'] + settings['execution_lag_sessions']
    origins = days[:-window]
    if (window <= 0 or origins.empty or len(days) != reference['scheduled_sessions_through_cutoff']
            or days[-1] != pd.Timestamp(settings['outcome_cutoff_inclusive'])
            or origins[-1] != pd.Timestamp(reference['last_scheduled_origin'])):
        raise ValueError('Candidate calendar does not match its declared endpoints')
    return days, origins


def load_candidate_covariates(root, settings, roster, origins):
    """Check exact panel keys, issuer IDs, filing ages and immutable local inputs."""
    root = Path(root)
    financial_report = read_json(root / 'results/TEMPORAL_2026_FINANCIAL_INPUTS_V1.json')
    text_report = read_json(root / 'results/TEMPORAL_TEXT_INPUTS_V1.json')
    structured = root / 'data/processed/temporal-filings-v1/structured_features.csv'
    text_root = root / 'data/processed/temporal-text-inputs-v1'
    financial = pd.read_csv(_verified_bytes(structured, financial_report['structured_features_sha256']),
        parse_dates=['date', 'filing_date'])
    textual = pd.read_csv(_verified_bytes(text_root / 'origins.csv', text_report['output_sha256']['origins.csv']),
        parse_dates=['date', 'text_filing_date'])
    vectors = np.load(_verified_bytes(text_root / 'reduced.npy', text_report['output_sha256']['reduced.npy']),
        allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[1] != 32 or not np.isfinite(vectors).all():
        raise ValueError('Invalid frozen text projection')
    keys = ['cohort', 'ticker', 'date']
    expected = {(cohort, ticker, date) for cohort, tickers in roster.items() for ticker in tickers
                for date in origins}
    for name, rows in [('financial', financial), ('text', textual)]:
        if len(rows) != len(expected) or set(rows[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f'{name} contains missing, duplicate or unexpected origins')
    mapping = pd.read_csv(root / 'config/full-cohort-v1.csv', usecols=['ticker', 'issuer_id']).set_index('ticker')
    if not mapping.index.is_unique or not textual.issuer_id.eq(textual.ticker.map(mapping.issuer_id)).all():
        raise ValueError('Text issuer mapping changed')
    for rows, date_col, age_col in [(financial, 'filing_date', 'filing_age_days'),
                                    (textual, 'text_filing_date', 'text_age_days')]:
        age = (rows.date - rows[date_col]).dt.days
        if (age.dropna() <= 0).any() or not np.array_equal(age, rows[age_col], equal_nan=True):
            raise ValueError('Issuer disclosure must be strictly earlier than forecast')
    stale = financial.filing_age_days.gt(settings['financial_staleness_days']) | financial.filing_date.isna()
    if financial.loc[stale, V3_FEATURES[:-1]].notna().any().any() or np.isinf(financial[V3_FEATURES]).any().any():
        raise ValueError('Invalid financial feature or stale content retained')
    identifiers = textual[['source_document_id', 'text_document_id']].to_numpy(dtype=float)
    if (not np.isfinite(identifiers).all() or (identifiers % 1 != 0).any()
            or (identifiers < -1).any() or (identifiers >= len(vectors)).any()):
        raise ValueError('Invalid text document coordinates')
    source = textual.source_document_id.ge(0)
    available = source & textual.text_age_days.le(settings['text_staleness_days'])
    if (not np.array_equal(source, textual.text_filing_date.notna())
            or not np.array_equal(source, textual.text_log_tokens.notna())
            or not np.array_equal(available.astype(float), textual.text_available)
            or not np.array_equal(textual.source_document_id.where(available, -1), textual.text_document_id)
            or np.isinf(textual[TEXT_METADATA]).any().any()
            or not textual.newer_original_unavailable.isin([0, 1]).all()):
        raise ValueError('Text availability does not match filing age and coordinates')
    for column in ['source_document_id', 'text_document_id']:
        owned = textual.loc[textual[column].ge(0)].groupby(column).issuer_id.nunique()
        if (owned > 1).any():
            raise ValueError('Document coordinate appears under multiple issuers')
    columns = ['text_document_id', *TEXT_METADATA]
    panel = financial.merge(textual[keys + columns], on=keys, validate='one_to_one')
    return panel, vectors
