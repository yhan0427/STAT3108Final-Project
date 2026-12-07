from datetime import date
import gzip
import json
from pathlib import Path

import pytest

from volrisk.demo_earnings import ARCHIVE, CATALOGUE, EarningsReplay, REFERENCE_DATE
from volrisk.earnings_labels import add_derived_net_income_q4, first_reported_quarters
from volrisk.io import sha256


def test_earnings_replay_uses_only_issued_forecasts_and_issuer_identity(tmp_path):
    roster = tmp_path / CATALOGUE
    roster.parent.mkdir()
    roster.write_text('ticker,company,issuer_id,sector\nAAA,Co,CIK1,T\nAAAB,Co,CIK1,T\nBBB,Other,CIK2,T\n')
    archive = tmp_path / ARCHIVE
    archive.parent.mkdir()
    record = {'issued_on': '2025-11-15', 'latest_fiscal_end': '2025-09-30',
              'forecast_usd': 100, 'method': 'expanding_ridge'}
    archive.write_bytes(gzip.compress(json.dumps({
        'roster_sha256': sha256(roster), 'reference_date': REFERENCE_DATE,
        'forecasts': {'CIK1': [record]}, 'unavailable': {}
    }).encode()))
    replay = EarningsReplay(tmp_path)
    assert replay.company('AAA', '2025-11-14')['status'] == 'unavailable'
    with pytest.raises(ValueError):
        replay.company('AAA', '2026-01-01')
    assert replay.company('AAA', '2025-11-15')['forecast_usd'] == 100
    assert replay.company('AAAB', '2025-11-15')['forecast_usd'] == 100
    summary = replay.portfolio([{'ticker': 'AAAB', 'weight': 0.4}, {'ticker': 'BBB', 'weight': 0.6}],
                               REFERENCE_DATE)
    assert summary['covered_weight'] == 0.4
    assert summary['covered_count'] == 1
    assert replay.catalogue()['reference_date_forecasts'] == 2


def test_q4_derivation_obeys_entity_boundary_and_future_overlap():
    facts = [
        {'start': '2024-01-01', 'end': '2024-09-30', 'filed': '2024-11-01',
         'val': 60, 'accn': 'q3', 'form': '10-Q'},
        {'start': '2024-01-01', 'end': '2024-12-31', 'filed': '2025-02-01',
         'val': 100, 'accn': 'fy', 'form': '10-K'},
        {'start': '2024-09-28', 'end': '2024-12-31', 'filed': '2025-02-10',
         'val': 99, 'accn': 'future', 'form': '10-K'},
    ]
    payload = {'facts': {'us-gaap': {'NetIncomeLoss': {'units': {'USD': facts}}}}}
    direct = first_reported_quarters(payload, 'NetIncomeLoss', 'USD', '2025-12-31')
    guarded = add_derived_net_income_q4(payload, direct, '2025-12-31', as_of_overlap=True,
                                        source_start='2024-04-02')
    assert guarded.construction.tolist() == ['direct']
    unguarded = add_derived_net_income_q4(payload, direct, '2025-12-31', as_of_overlap=True)
    assert unguarded.loc[unguarded.construction.ne('direct'), 'value'].tolist() == [40]


def test_demo_archive_never_contains_future_dated_inputs():
    root = Path(__file__).resolve().parents[1]
    if not (root / ARCHIVE).exists():
        pytest.skip('Earnings archive is generated separately')
    replay = EarningsReplay(root)
    assert len(replay.securities) == 503
    assert replay.catalogue()['reference_date_forecasts'] == 503
    comparisons = {ticker: replay.company_analysis(replay.company(ticker, REFERENCE_DATE))
                   for ticker in replay.securities}
    assert len([row for row in comparisons.values() if row['status'] == 'available']) == 502
    assert comparisons['PSKY']['status'] == 'unavailable'
    assert comparisons['GOOG'] == comparisons['GOOGL']
    for issuer, rows in replay.forecasts.items():
        assert replay.dates[issuer] == sorted(set(replay.dates[issuer]))
        for row in rows:
            issued = row['issued_on']
            assert issued <= REFERENCE_DATE
            if row['method'] == 'unavailable':
                continue
            assert row['latest_fiscal_end'] <= row['latest_filing_date'] < issued
            assert (date.fromisoformat(issued) - date.fromisoformat(row['latest_filing_date'])).days == 1
            if row['method'] == 'expanding_ridge':
                assert row['last_training_filing'] < issued
