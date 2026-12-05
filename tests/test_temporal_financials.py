import pandas as pd
import pytest

from volrisk.temporal_financials import build_temporal_financials


def test_late_revision_and_same_day_filing_do_not_reach_earlier_origins():
    def fact(value, filing, accession):
        return {'end': '2025-12-31', 'val': value, 'filed': filing,
                'form': '10-K', 'accn': accession}

    payload = {'cik': 123, 'facts': {'us-gaap': {
        'Assets': {'units': {'USD': [fact(100, '2026-02-02', 'a'),
                                    fact(200, '2026-04-01', 'b')]}},
        'StockholdersEquity': {'units': {'USD': [fact(50, '2026-02-02', 'a')]}},
    }}}
    dates = ['2026-02-02', '2026-02-03', '2026-04-01', '2026-04-02']
    run = build_temporal_financials(payload, dates, cik=123, cutoff='2026-04-02')
    assert pd.isna(run.parent_equity_to_assets.iloc[0])
    assert run.parent_equity_to_assets.iloc[1:].tolist() == [.5, .5, .25]
    before_revision = build_temporal_financials(payload, dates[:3], cik=123, cutoff='2026-04-01')
    pd.testing.assert_frame_equal(before_revision, run.iloc[:3])
    with pytest.raises(ValueError, match='issuer mismatch'):
        build_temporal_financials(payload, dates, cik=124, cutoff='2026-04-02')


def test_entity_boundary_and_staleness_preserve_age_only():
    def fact(value, filing, report):
        return {'end': report, 'val': value, 'filed': filing,
                'form': '10-Q', 'accn': filing}

    facts = [fact(100, '2025-08-01', '2025-06-30'), fact(100, '2025-11-01', '2025-09-30')]
    payload = {'cik': 123, 'facts': {'us-gaap': {
        'Assets': {'units': {'USD': facts}},
        'CashAndCashEquivalentsAtCarryingValue': {'units': {'USD': [
            fact(40, '2025-08-01', '2025-06-30'), fact(50, '2025-11-01', '2025-09-30')]}},
    }}}
    dates = [pd.Timestamp('2025-09-01'), pd.Timestamp('2025-11-02'),
             pd.Timestamp('2025-11-01') + pd.Timedelta(days=180),
             pd.Timestamp('2025-11-01') + pd.Timedelta(days=181)]
    result = build_temporal_financials(payload, dates, cik=123,
        cutoff='2026-05-01', entity_start='2025-09-01')
    assert pd.isna(result.cash_to_assets.iloc[0])
    assert result.cash_to_assets.iloc[1:3].tolist() == [.5, .5]
    assert pd.isna(result.cash_to_assets.iloc[3])
    assert result.filing_age_days.iloc[3] == 181
