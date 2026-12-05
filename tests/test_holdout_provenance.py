import pandas as pd
import pytest
from volrisk.holdout_provenance import validate_origin_provenance


def case():
    calendar = pd.bdate_range('2024-01-01', periods=40)
    f = pd.DataFrame([{'date': calendar[5], 'issuer_id': 'one',
        'financial_filing_date': calendar[4], 'financial_content_present': 1, 'text_filing_date': calendar[3],
        'text_issuer_id': 'one', 'text_available': 1,
        'target_start': calendar[7], 'target_end': calendar[26]}])
    return f, calendar


def test_correct_target_and_strict_filing_dates():
    frame, cal = case()
    assert validate_origin_provenance(frame, cal)['target_windows_checked'] == 1
    for field in ['financial_filing_date', 'text_filing_date']:
        bad = frame.copy(); bad.loc[0, field] = frame.date.iloc[0]
        with pytest.raises(ValueError, match='Same-day'):
            validate_origin_provenance(bad, cal)
    frame.loc[0, 'target_start'] = cal[6]
    with pytest.raises(ValueError, match='Target window'):
        validate_origin_provenance(frame, cal)


def test_financial_content_must_have_recent_disclosure():
    frame, cal = case()
    frame.loc[0, 'financial_filing_date'] = pd.NaT
    with pytest.raises(ValueError, match='Financial content'):
        validate_origin_provenance(frame, cal)
    frame.loc[0, 'financial_content_present'] = 0
    assert validate_origin_provenance(frame, cal)['financial_dates_checked'] == 0


def test_document_identity_staleness_and_missing_text():
    frame, cal = case()
    bad = frame.copy(); bad.loc[0, 'text_issuer_id'] = 'other'
    with pytest.raises(ValueError, match='belongs'):
        validate_origin_provenance(bad, cal)
    bad = frame.copy(); bad.loc[0, 'text_filing_date'] = pd.Timestamp('2020-01-01')
    with pytest.raises(ValueError, match='stale'):
        validate_origin_provenance(bad, cal)
    frame.loc[0, ['text_available', 'text_filing_date', 'text_issuer_id']] = [0, pd.NaT, None]
    assert validate_origin_provenance(frame, cal)['usable_text_checked'] == 0
