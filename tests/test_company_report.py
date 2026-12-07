from datetime import date
import io
from pathlib import Path

from volrisk.annual_financials import annual_as_of, extract_annual, load_annual
from volrisk.company_report import build_company_report, report_evidence
from volrisk.demo_earnings import EarningsReplay


def test_annual_evidence_respects_filing_date_and_full_year_duration():
    original = {'form': '10-K', 'start': '2023-01-01', 'end': '2023-12-31',
                'filed': '2024-02-20', 'val': 120, 'accn': '0000000001-24-000001'}
    amendment = dict(original, form='10-K/A', filed='2024-02-25', val=777)
    quarter = dict(original, start='2023-10-01', val=40)
    payload = {'facts': {'us-gaap': {'NetIncomeLoss': {'units': {'USD': [original, amendment, quarter]}}}}}
    rows = extract_annual(payload, date(2020, 1, 1), date(2025, 12, 31))
    assert annual_as_of(rows, '2024-02-20') == []
    published = annual_as_of(rows, '2024-02-21')
    assert len(published) == 1
    assert published[0]['metrics']['net_income']['value'] == 120


def test_report_evidence_and_pdf_handle_complete_and_short_period_issuers():
    root = Path(__file__).resolve().parents[1]
    replay = EarningsReplay(root)
    annual = load_annual(root)
    for ticker, has_annual in [('AAPL', True), ('PSKY', False)]:
        earnings = replay.company(ticker, '2025-12-31')
        years = annual_as_of(annual.get(earnings['issuer_id'], []), earnings['date'])
        payload = {'earnings': earnings, 'risk': {'status': 'unavailable'}}
        evidence = report_evidence(replay, payload, years)
        assert bool(evidence['annual']) is has_annual
        if has_annual:
            assert len(evidence['annual']) == 5
            assert evidence['prior']['issued_on'] < earnings['latest_filing_date']
            assert evidence['prior']['actual_usd'] == earnings['last_quarter_usd']
            ratios = {row['label']: row for row in evidence['annual_indicators']}
            assert set(ratios) == {'Revenue growth', 'Operating margin', 'Operating cash / revenue'}
            metrics = years[-1]['metrics']
            assert ratios['Operating margin']['value'] == f"{metrics['operating_income']['value']/metrics['revenue']['value']:.1%}"
        else:
            assert evidence['prior'] is None
            assert not evidence['quarters']
            assert not evidence['annual_indicators']
        pdf = io.BytesIO(build_company_report(replay, payload, years))
        assert pdf.read(5) == b'%PDF-'


def test_hosted_workspace_requires_credentials_and_exact_mutation_origin():
    from base64 import b64encode
    from volrisk.server import WorkspaceAccess

    password = 'example-test-password-not-a-secret'
    access = WorkspaceAccess('https://research.example.org', password)
    headers = {'Host': 'research.example.org'}
    assert not access.permits(headers, 8766, 'token', False)
    headers['Authorization'] = 'Basic ' + b64encode(f'research:{password}'.encode()).decode()
    assert access.permits(headers, 8766, 'token', False)
    assert not access.permits(headers, 8766, 'token', True)
    headers.update({'Origin': 'https://research.example.org', 'X-Workspace-Token': 'token'})
    assert access.permits(headers, 8766, 'token', True)
    headers['Origin'] = 'https://different.example.org'
    assert not access.permits(headers, 8766, 'token', True)
    headers['Host'] = '127.0.0.1:8766'
    assert not access.permits(headers, 8766, 'token', False)


def test_company_volatility_states_calibration_and_target_window():
    from volrisk.server import Workspace

    root = Path(__file__).resolve().parents[1]
    server = Workspace(('127.0.0.1', 0), root)
    try:
        held = server.company_context('META', '2025-11-28')['risk']
        assert held['status'] == 'available'
        assert held['calibrated'] and held['comparable'] and held['window'] == 't+2 to t+21'
        early = server.company_context('AAPL', '2025-11-28')['risk']
        assert early['model'].endswith('preliminary study')
        assert not early['calibrated'] and not early['comparable'] and early['window'] == 't+1 to t+20'
        assert 'uncalibrated' in early['basis']
    finally:
        server.server_close()
