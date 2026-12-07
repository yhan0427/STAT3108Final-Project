"""Build a source-linked earnings briefing from the archived replay."""
from bisect import bisect_right
from datetime import date
from io import BytesIO
import re
from xml.sax.saxutils import escape

SHORT_PERIOD = {'successor_run_rate', 'unavailable'}
METHODS = {
    'expanding_ridge': 'Expanding-window Ridge',
    'quarterly_persistence': 'Last-quarter persistence',
    'alternate_metric_persistence': 'Last-quarter persistence on the available accounting measure',
    'successor_run_rate': '54-day successor period scaled to 91 days',
}
ANNUAL_LABELS = {
    'revenue': 'Revenue', 'operating_income': 'Operating income',
    'net_income': 'Net income attributable to parent', 'operating_cash': 'Operating cash flow',
    'free_cash_flow': 'Operating cash flow less reported capital expenditure',
}
ANNUAL_INDICATORS = (
    ('revenue', 'Revenue growth', None),
    ('operating_income', 'Operating margin', 'revenue'),
    ('operating_cash', 'Operating cash / revenue', 'revenue'),
)


def filing_url(issuer, accession):
    if re.fullmatch(r'CIK[0-9]+', issuer) and re.fullmatch(r'\d{10}-\d{2}-\d{6}', accession or ''):
        return f"https://www.sec.gov/Archives/edgar/data/{int(issuer[3:])}/{accession.replace('-', '')}/{accession}-index.htm"
    return None


def company_evidence(replay, outlook):
    """Return comparable reporting periods, stopping at scope or calendar breaks."""
    if outlook['status'] != 'available' or outlook['method'] in SHORT_PERIOD:
        return [], None
    issuer = outlook['issuer_id']
    stop = bisect_right(replay.dates.get(issuer, []), outlook['date'])
    history = [outlook]
    for row in reversed(replay.forecasts.get(issuer, [])[:stop - 1]):
        latest = history[-1]
        if row['method'] in SHORT_PERIOD or row.get('metric') != outlook['metric']:
            break
        gap = (date.fromisoformat(latest['latest_fiscal_end']) - date.fromisoformat(row['latest_fiscal_end'])).days
        if gap == 0:
            continue
        if not 75 <= gap <= 110:
            break
        history.append(row)
        if len(history) == 8:
            break
    previous = history[1] if len(history) > 1 else None
    if previous and previous['issued_on'] >= outlook['latest_filing_date']:
        previous = None
    return list(reversed(history)), previous


def usd(value, compact=False):
    if value is None:
        return 'Unavailable'
    sign = '−' if value < 0 else ''
    amount = abs(value)
    if not compact:
        return f'{sign}${amount:,.0f}'
    for scale, unit in ((1e9, 'bn'), (1e6, 'm'), (1e3, 'k')):
        if amount >= scale:
            return f'{sign}${amount / scale:,.2f}{unit}'
    return f'{sign}${amount:,.0f}'


def annual_indicators(annual):
    """Summarize only comparable year pairs and same-filing financial ratios."""
    if not annual:
        return []
    latest = annual[-1]
    previous = annual[-2] if len(annual) > 1 else None
    if previous and not 350 <= (date.fromisoformat(latest['end']) - date.fromisoformat(previous['end'])).days <= 380:
        previous = None

    def ratio(row, numerator, denominator):
        if not row:
            return None, None
        a, b = row['metrics'].get(numerator), row['metrics'].get(denominator)
        if not a or not b or b['value'] <= 0 or a['accession'] != b['accession']:
            return None, None
        return a['value'] / b['value'], (a['concept'], b['concept'])

    output = []
    for numerator, label, denominator in ANNUAL_INDICATORS:
        if denominator:
            current, concepts = ratio(latest, numerator, denominator)
            earlier, prior_concepts = ratio(previous, numerator, denominator)
            if current is None:
                continue
            change = (f'{100*(current-earlier):+.1f} pp vs prior year'
                      if earlier is not None and concepts == prior_concepts else 'Comparable prior year unavailable')
            output.append({'label': label, 'value': f'{current:.1%}', 'detail': change})
        elif previous:
            a, b = latest['metrics'].get(numerator), previous['metrics'].get(numerator)
            if a and b and a['concept'] == b['concept'] and b['value'] > 0 and a['value'] >= 0:
                growth = a['value'] / b['value'] - 1
                output.append({'label': label, 'value': f'{growth:+.1%}',
                               'detail': f"{usd(b['value'], True)} to {usd(a['value'], True)}"})
    return output


def report_evidence(replay, payload, annual):
    """Share the financial evidence and conclusions between the web report and PDF."""
    earnings = payload['earnings']
    history, prior = company_evidence(replay, earnings)
    if prior:
        prior = {
            'issued_on': prior['issued_on'], 'forecast_usd': prior['forecast_usd'],
            'actual_usd': earnings['last_quarter_usd'],
            'difference_usd': earnings['last_quarter_usd'] - prior['forecast_usd'],
            'benchmark_usd': prior.get('trailing_mean_usd'),
        }
    trends = []
    if len(annual) >= 2:
        latest, previous = annual[-1], annual[-2]
        if 350 <= (date.fromisoformat(latest['end']) - date.fromisoformat(previous['end'])).days <= 380:
            for key, label in ANNUAL_LABELS.items():
                a, b = latest['metrics'].get(key), previous['metrics'].get(key)
                if not a or not b or a['concept'] != b['concept']:
                    continue
                delta = a['value'] - b['value']
                comparison = f"{usd(b['value'], True)} to {usd(a['value'], True)}"
                if delta:
                    direction = 'increased' if delta > 0 else 'decreased'
                    trends.append(f"{label} {direction} by {usd(abs(delta), True)} ({comparison}).")
                else:
                    trends.append(f"{label} was unchanged at {usd(a['value'], True)}.")
    return {'annual': annual, 'annual_labels': ANNUAL_LABELS, 'annual_trends': trends, 'prior': prior,
            'annual_indicators': annual_indicators(annual),
            'quarters': [{'end': row['latest_fiscal_end'], 'filed': row['latest_filing_date'],
                          'value': row['last_quarter_usd'],
                          'source': filing_url(earnings['issuer_id'], row.get('accession'))}
                         for row in history]}


def build_company_report(replay, payload, annual=(), brief=None):
    """Render the same financial report with vector charts and SEC links."""
    from reportlab.lib.colors import HexColor
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Paragraph

    earnings = payload['earnings']
    risk = payload['risk']
    history, prior = company_evidence(replay, earnings)
    evidence = report_evidence(replay, payload, annual)
    available = earnings['status'] == 'available'
    actual = earnings.get('last_quarter_usd') if available else None
    estimate = earnings.get('forecast_usd') if available else None
    short = earnings.get('method') == 'successor_run_rate'
    ink, blue, slate, teal, light, line = map(
        HexColor, ('#102645', '#254a78', '#47607d', '#087d82', '#edf4fa', '#c4d5e6'))
    white = HexColor('#ffffff')
    output = BytesIO()
    pdf = canvas.Canvas(output, pagesize=(612, 792), pageCompression=1)
    pdf.setTitle(f"{earnings['ticker']} | Earnings research brief | {earnings['date']}")
    pdf.setAuthor('Portfolio Risk Lab')
    pdf.setSubject('Historical SEC filing evidence and next-quarter forecast review')
    pages = 2 + bool(annual) + bool(brief)

    def text(x, y, value, size=10, color=ink, bold=False):
        pdf.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        pdf.setFillColor(color)
        pdf.drawString(x, y, str(value))

    def paragraph(x, top, value, size=10, color=slate, width=524):
        style = ParagraphStyle('brief', fontName='Helvetica', fontSize=size, leading=size * 1.36, textColor=color)
        block = Paragraph(escape(str(value)), style)
        _, height = block.wrap(width, 720)
        block.drawOn(pdf, x, top - height)
        return top - height

    def frame(page, section, heading):
        pdf.setFillColor(ink)
        pdf.rect(0, 651, 612, 141, fill=1, stroke=0)
        pdf.setFillColor(teal)
        pdf.rect(44, 646, 58, 5, fill=1, stroke=0)
        text(44, 757, f"PORTFOLIO RISK LAB   /   {section}", 10, HexColor('#b7dbee'), True)
        text(44, 718, earnings['ticker'] + '  |  ' + heading,
             29, white, True)
        paragraph(44, 699, earnings['company'], 13, white)
        text(44, 665, f"HISTORICAL AS OF {earnings['date']}   /   {earnings['sector'].upper()}", 9, white)
        pdf.setStrokeColor(line)
        pdf.line(44, 51, 568, 51)
        text(44, 33, 'HAN RESEARCH  /  STAT UN3108  /  SEC EDGAR HISTORICAL REPLAY', 8, slate)
        text(534, 33, f'{page} / {pages}', 8, slate)

    def chart(title, top, rows):
        text(44, top, title, 14, ink, True)
        top -= 24
        if not rows:
            return paragraph(44, top, 'Comparable values are unavailable for this historical selection.')
        values = [value for _, value, _ in rows]
        low, high = min(0, *values), max(0, *values)
        span = (high - low) or 1
        start, width = 189, 265
        zero = start + width * (-low / span)
        pdf.setStrokeColor(line)
        pdf.line(zero, top - 24 * len(rows) + 6, zero, top + 12)
        for index, (label, value, color) in enumerate(rows):
            y = top - index * 24
            text(44, y, label, 9, slate)
            end = start + width * ((value - low) / span)
            pdf.setFillColor(color)
            pdf.rect(min(zero, end), y - 2, max(0.8, abs(end - zero)), 9, fill=1, stroke=0)
            text(471, y, usd(value, True), 9, ink, True)
        return top - 24 * len(rows)

    frame(1, 'COMPANY RESEARCH', 'Earnings brief')
    text(44, 609, '01   /   Executive readout', 13, blue, True)
    if available:
        metric = earnings['metric']
        method = METHODS.get(earnings['method'], earnings['method'])
        summary = (f"The next-quarter estimate is {usd(estimate, True)} for {metric.lower()}. "
                   f"The underlying figure for the period ended {earnings['latest_fiscal_end']} "
                   f"was {usd(actual, True)} and was filed on {earnings['latest_filing_date']}.")
        if short:
            summary += ' The 54-day successor period is shown for context; full-quarter comparisons are unavailable.'
        else:
            delta = estimate - actual
            if delta:
                summary += f" The estimate is {usd(abs(delta), True)} {'above' if delta > 0 else 'below'} that reported quarter."
            else:
                summary += ' The estimate equals that reported quarter.'
    else:
        method = 'Unavailable'
        summary = earnings['reason']
    paragraph(44, 590, summary)
    tiles = [
        ('NEXT-QUARTER ESTIMATE', usd(estimate, True)),
        ('REPORTED PERIOD', usd(actual, True)),
        ('20-SESSION VOLATILITY', f"{risk['forecast']:.1%}" if risk['status'] == 'available' else 'Unavailable'),
    ]
    for index, (label, value) in enumerate(tiles):
        x = 44 + 178 * index
        pdf.setFillColor(light)
        pdf.roundRect(x, 451, 168, 57, 7, fill=1, stroke=0)
        text(x + 10, 489, label, 8, slate, True)
        text(x + 10, 466, value, 17, ink, True)
    if risk['status'] == 'available':
        note = (f"{'Calibrated' if risk.get('calibrated') else 'Uncalibrated'} · "
                f"{risk.get('window', 'n/a')} · trailing {risk['trailing']:.1%}")
        text(366, 457, note, 6.5, slate if risk.get('comparable', True) else HexColor('#a35a00'), True)

    benchmark = earnings.get('trailing_mean_usd') if available else None
    rows = ([('Next-quarter estimate', estimate, teal), ('Latest reported quarter', actual, blue)]
            if available and not short else [])
    if rows and benchmark is not None:
        rows.append(('Trailing four-quarter mean', benchmark, blue))
    chart('Forecast benchmarks  /  USD', 420, rows)
    text(44, 292, 'What was known before the latest filing?', 14, ink, True)
    if prior:
        surprise = actual - prior['forecast_usd']
        note = (f"The archived estimate issued {prior['issued_on']} for the following quarter was "
                f"{usd(prior['forecast_usd'], True)}. The reported value differs by {usd(surprise, True)} "
                "(reported minus forecast). The prior quarter and the latest quarter share the accounting scope.")
        if prior.get('trailing_mean_usd') is not None:
            note += f" The contemporaneous four-quarter mean was {usd(prior['trailing_mean_usd'], True)}."
    else:
        note = 'The archive has no directly preceding comparable forecast issued before this filing.'
    paragraph(44, 273, note)
    text(44, 184, 'Checks for the analyst', 14, ink, True)
    review_y = 165
    if len(history) >= 5:
        year_ago = history[-5]
        gap = (date.fromisoformat(earnings['latest_fiscal_end']) - date.fromisoformat(year_ago['latest_fiscal_end'])).days
        if 350 <= gap <= 380:
            change = actual - year_ago['last_quarter_usd']
            review_y = paragraph(44, review_y, f"Year-over-year earnings change: {usd(change, True)} versus "
                                 f"{usd(year_ago['last_quarter_usd'], True)} in the comparable fiscal period.") - 7
    paragraph(44, review_y, 'Review the earnings release or filing for one-time items and changes in segment mix. Confirm '
              'reporting duration and accounting scope before interpreting any change. The archive does not encode '
              'broker consensus or the operational causes of earnings changes.')
    pdf.showPage()

    if annual:
        frame(2, 'FISCAL YEAR REVIEW', 'Annual financials')
        paragraph(44, 620, 'Fiscal year ends and originally filed USD values. A dash indicates unavailable coverage. '
                  'Fiscal year labels link to the 10-K used for the first available figure in that column.')
        indicators = evidence['annual_indicators']
        if indicators:
            for index, indicator in enumerate(indicators):
                x = 44 + 178 * index
                pdf.setFillColor(light)
                pdf.roundRect(x, 528, 168, 57, 7, fill=1, stroke=0)
                text(x+10, 570, indicator['label'].upper(), 8, slate, True)
                text(x+10, 548, indicator['value'], 16, ink, True)
                text(x+10, 536, indicator['detail'], 7, slate)
        table_top = 505 if indicators else 563
        columns = [220 + i * (345 / len(annual)) for i in range(len(annual))]
        for x, row in zip(columns, annual):
            text(x, table_top, row['end'], 8, blue, True)
            first = next(iter(row['metrics'].values()))
            url = filing_url(earnings['issuer_id'], first['accession'])
            if url:
                pdf.linkURL(url, (x, table_top - 2, x + 54, table_top + 12), relative=0)
        for index, (key, label) in enumerate(ANNUAL_LABELS.items()):
            y = table_top - 24 - index * 22
            if key == 'free_cash_flow':
                label = 'Operating cash flow less capex'
            text(44, y, label, 9, ink, True)
            for x, row in zip(columns, annual):
                fact = row['metrics'].get(key)
                text(x, y, usd(fact['value'], True) if fact else '—', 8, slate)
                if fact and (url := filing_url(earnings['issuer_id'], fact['accession'])):
                    pdf.linkURL(url, (x, y - 3, x + 55, y + 9), relative=0)
            pdf.setStrokeColor(line)
            pdf.line(44, y - 9, 568, y - 9)
        chart('Annual reported net income  /  USD', 353,
              [(r['end'], r['metrics']['net_income']['value'], blue)
               for r in annual if 'net_income' in r['metrics']])
        text(44, 195, 'Latest year compared with the preceding year', 13, ink, True)
        y = 177
        for item in evidence['annual_trends'] or ['Comparable year-over-year pairs are unavailable.']:
            y = paragraph(44, y, item, 9) - 4
        if indicators:
            paragraph(44, y - 6, 'Operating margin and operating cash intensity divide the respective filing amount '
                      'by annual revenue from the same 10-K. Year-over-year changes require matching accounting concepts.', 8)
        pdf.showPage()

    frame(2 + bool(annual), 'RESEARCH APPENDIX', 'Evidence and method')
    chart('Reported earnings history  /  USD', 609,
          [(r['latest_fiscal_end'], r['last_quarter_usd'], blue) for r in history])
    for index, row in enumerate(history):
        url = filing_url(earnings['issuer_id'], row.get('accession'))
        if url:
            y = 585 - index * 24
            pdf.linkURL(url, (44, y - 2, 107, y + 10), relative=0)
    text(44, 367, 'Forecast and coverage', 14, ink, True)
    coverage = (f"Method: {method}. Estimates use only information available by the replay date. "
                "A filing enters the archive the following calendar day. Volatility, where available, uses the "
                "saved annualized forecast over the next 20 sessions and is a separate model output.")
    if risk['status'] == 'available' and risk.get('basis'):
        coverage += f" Volatility source: {risk['model']}. {risk['basis']}"
    if not annual:
        coverage += " No eligible original full-year 10-K had entered the archive by this date."
    paragraph(44, 348, coverage, 9)
    text(44, 271, 'SEC filing sources', 14, ink, True)

    sources = []
    for label, row in [('Latest filing', earnings), ('Prior forecast input', prior)]:
        if not row:
            continue
        for field, suffix in [('accession', ''), ('supporting_accession', ' (supporting)')]:
            accession = row.get(field)
            url = filing_url(earnings['issuer_id'], accession)
            if url and url not in [entry[2] for entry in sources]:
                sources.append((label + suffix, accession, url))
    if not sources:
        paragraph(44, 249, 'No matched SEC filing was available for this selection.')
    for i, (label, accession, url) in enumerate(sources):
        y = 247 - i * 19
        text(44, y, f'{label}  /  {accession}', 10, teal, True)
        pdf.linkURL(url, (44, y - 2, 540, y + 10), relative=0)

    text(44, 146, 'Interpretation', 14, ink, True)
    paragraph(44, 127, 'Historical archived estimates are analytical baselines. Coverage and accounting scope '
              'vary across issuers and dates. Historical and predicted measures are displayed separately. '
              'Source: SEC EDGAR Company Facts and Portfolio Risk Lab historical replay.')
    pdf.showPage()
    if brief:
        frame(pages, 'AI ANALYST COMMENTARY', 'Research interpretation')
        paragraph(44, 620, 'Model-generated interpretation. Verify against the figures and SEC filings in this report. '
                  'E3: volatility. E8/E9: earnings and comparisons. E10: fiscal year review. E11: quarterly history.', 9)
        y = 579
        sections = [
            ('Executive interpretation', [brief['summary']]),
            ('Findings', [f"{item['text']}  [{', '.join(item['evidence_ids'])}]" for item in brief['findings']]),
            ('Follow-up questions', brief['next_steps']),
            ('Evidence limits', brief['limitations']),
        ]
        for title, items in sections:
            text(44, y, title, 12, ink, True)
            y -= 15
            for item in items:
                y = paragraph(44, y, item, 9) - 5
            y -= 13
        pdf.showPage()
    pdf.save()
    return output.getvalue()
