import io
from pathlib import Path

import pypdf

from volrisk.annual_financials import annual_as_of, load_annual, load_shares, shares_as_of
from volrisk.company_report import build_company_report
from volrisk.demo_earnings import EarningsReplay
from volrisk.research import MarketPanel, research_summary

ROOT = Path(__file__).resolve().parents[1]
DAY = '2025-11-28'


def summary_for(ticker, risk=None):
    replay, annual, shares = EarningsReplay(ROOT), load_annual(ROOT), load_shares(ROOT)
    earnings = replay.company(ticker, DAY)
    years = annual_as_of(annual.get(earnings['issuer_id'], []), DAY)
    payload = {'earnings': earnings, 'risk': risk or {'status': 'unavailable'}}
    summary, group = research_summary(MarketPanel(ROOT), annual, shares, payload, years)
    return replay, payload, years, summary, group


def test_research_summary_is_point_in_time_and_descriptive():
    _, _, years, summary, _ = summary_for('AAPL')
    tags = {item['area']: item['tag'] for item in summary['verdict']}
    assert set(tags) == {'Growth', 'Profitability', 'Cash generation', 'Price risk'}
    assert all(tag in {'Strong', 'Steady', 'Watch', 'Calm', 'Moderate', 'Elevated', 'No data'} for tag in tags.values())
    value = summary['valuation']
    assert value['price_date'] <= DAY and value['shares_as_of'] < DAY
    assert 1e12 < value['market_cap'] < 1e13
    risk = summary['risk']
    assert 0 <= risk['percentile'] <= 1 and risk['universe'] > 400
    assert risk['bad_month_usd'] > risk['typical_usd'] > 0
    assert summary['peers']['table'][0]['ticker'] == 'AAPL'


def test_uncalibrated_forecast_is_not_used_for_dollar_risk_and_banks_skip_cash_ratio():
    _, _, _, summary, _ = summary_for('JPM', {'status': 'available', 'forecast': 0.9, 'comparable': False})
    assert summary['risk']['source'] == 'recent 20-day volatility'
    cash = next(item for item in summary['verdict'] if item['area'] == 'Cash generation')
    assert cash['tag'] == 'No data'


def test_stale_share_counts_are_ignored():
    rows = [{'filed': '2011-05-06', 'end': '2011-04-29', 'value': 1, 'accession': 'a', 'basis': 'cover'}]
    assert shares_as_of(rows, DAY) is None


def test_pdf_leads_with_the_research_overview():
    replay, payload, years, summary, group = summary_for('AAPL')
    pdf = pypdf.PdfReader(io.BytesIO(build_company_report(replay, payload, years, None, summary, group)))
    first = pdf.pages[0].extract_text()
    assert len(pdf.pages) == 5
    assert 'The verdict in 30 seconds' in first and 'Key data' in first and 'bad-month scenario' in first
    assert '·' not in first


def test_overview_figures_carry_their_source_filings():
    _, _, _, summary, _ = summary_for('AAPL')
    sources = summary['sources']
    assert summary['issuer'].startswith('CIK')
    for area in ('Growth', 'Profitability', 'Cash generation', 'Market value', 'P/E'):
        assert sources[area], area
    filed = [fact for facts in sources.values() for fact in facts if fact.get('form') == '10-K']
    assert filed and all(fact['filed'] < DAY and fact['accession'] for fact in filed)


def test_one_year_beta_is_point_in_time_and_sourced():
    _, _, _, summary, _ = summary_for('AAPL')
    assert 0.3 < summary['beta'] < 3
    assert 'Beta (1 year)' in summary['sources']
    assert all('beta' in row for row in summary['peers']['table'])
