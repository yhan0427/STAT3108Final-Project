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
    for scale, unit in ((1e12, 'T'), (1e9, 'B'), (1e6, 'M'), (1e3, 'K')):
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


def build_company_report(replay, payload, annual=(), brief=None, research=None, group=None, market=None):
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
    pdf.setTitle(f"{earnings['ticker']} | Research report | {earnings['date']}")
    pdf.setAuthor('Portfolio Risk Lab')
    pdf.setSubject('Historical SEC filing evidence and next-quarter forecast review')
    lead = 1 if research else 0
    trend_images = []
    if research and annual:
        from .research import cash_chart, fundamentals_chart
        trend_images = [image for image in (fundamentals_chart(annual), cash_chart(annual)) if image]
    pages = 2 + bool(annual) + lead + bool(trend_images)

    def text(x, y, value, size=10, color=ink, bold=False):
        pdf.setFont('Helvetica-Bold' if bold else 'Helvetica', size)
        pdf.setFillColor(color)
        pdf.drawString(x, y, str(value))

    def paragraph(x, top, value, size=10, color=slate, width=524, bold=False):
        style = ParagraphStyle('brief', fontName='Helvetica-Bold' if bold else 'Helvetica', fontSize=size,
                               leading=size * 1.36, textColor=color)
        block = Paragraph(escape(str(value)), style)
        _, height = block.wrap(width, 720)
        block.drawOn(pdf, x, top - height)
        return top - height

    def measure(value, size=10, width=524, bold=False):
        style = ParagraphStyle('m', fontName='Helvetica-Bold' if bold else 'Helvetica', fontSize=size, leading=size * 1.36)
        return Paragraph(escape(str(value)), style).wrap(width, 720)[1]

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
        text(44, 33, 'PORTFOLIO RISK LAB  /  SEC EDGAR + DAILY PRICES  /  HISTORICAL REPLAY  /  NOT INVESTMENT ADVICE', 8, slate)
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

    gold = HexColor('#b08a4a')

    def chart_height(spec):
        series = len(spec['series'])
        return 22 + (14 if series > 1 else 0) + len(spec['labels']) * (series * 10 + 8) + 16

    def agent_chart(spec, top):
        """Same chart as the web page; every value comes from the cited evidence card."""
        unit = spec['unit']
        fmt = (lambda v: f'{v:.1f}%') if unit == '%' else (lambda v: f"{'-' if v < 0 else ''}${abs(v):.1f}B") if unit == '$B' \
            else (lambda v: f'{v:.1f} pp') if unit == 'pp' else (lambda v: f'{v:.1f}x') if unit == 'x' else str
        colors = [blue, gold]
        text(44, top - 10, f"Chart {spec['id']}: {spec['title']}", 10, ink, True)
        y = top - 24
        if len(spec['series']) > 1:
            for i, s in enumerate(spec['series']):
                pdf.setFillColor(colors[i % 2])
                pdf.rect(190 + i * 120, y - 1, 8, 8, fill=1, stroke=0)
                text(202 + i * 120, y, s['name'], 8, slate)
            y -= 14
        values = [v for s in spec['series'] for v in s['values']]
        low, high = min(0, *values), max(0, *values)
        span = (high - low) or 1
        start, width = 190, 300
        x = lambda v: start + width * (v - low) / span
        first = y + 8
        for r, label in enumerate(spec['labels']):
            text(44, y - 2 - (len(spec['series']) - 1) * 5, str(label), 8, slate)
            for i, s in enumerate(spec['series']):
                v = s['values'][r]
                pdf.setFillColor(colors[i % 2])
                pdf.rect(min(x(0), x(v)), y - 2, max(0.8, abs(x(v) - x(0))), 8, fill=1, stroke=0)
                text(x(max(0, v)) + 4, y - 1, fmt(v), 7.5, ink, True)
                y -= 10
            y -= 8
        pdf.setStrokeColor(line)
        pdf.line(x(0), y + 6, x(0), first)
        text(44, y - 2, (spec.get('note', '') + ' ' if spec.get('note') else '') + f"Source: {spec['evidence_id']}.", 7.5, slate)

    analysis_pages = []
    if brief:
        blocks = []   # (height, draw(top), keep_with_next)
        def block_text(value, size=9.5, color=slate, bold=False, gap=4, keep=False):
            h = measure(value, size, 524, bold)
            blocks.append((h + gap, lambda top, v=value: paragraph(44, top, v, size, color, 524, bold), keep))
        def block_title(value):
            blocks.append((24, lambda top, v=value: text(44, top - 13, v, 13, blue, True), True))
        charts = list(brief.get('charts') or [])
        block_text('Each finding lists the evidence cards it rests on: E3 volatility, E8 and E9 earnings, E10 annual '
                   'financials, E11 quarterly history, E12 business verdict and valuation, E13 sector peers.', 8.5, slate, gap=10)
        block_title('Summary')
        block_text(brief['summary'], 10, ink, gap=12)
        block_title('Findings')
        for item in brief['findings']:
            # One finding is one block, so its heading, text and evidence line never split across pages.
            parts = ([(item['heading'], 10.5, ink, True, 2)] if item.get('heading') else []) + [
                (item['text'], 9.5, slate, False, 1), ('Evidence: ' + ', '.join(item['evidence_ids']), 8, teal, False, 10)]
            def draw_finding(top, parts=parts):
                for value, size, color, bold, gap in parts:
                    top = paragraph(44, top, value, size, color, 524, bold) - gap
            blocks.append((sum(measure(v, z, 524, b) + g for v, z, _, b, g in parts), draw_finding, False))
            for spec in [c for c in charts if c['evidence_id'] in item['evidence_ids']]:
                charts.remove(spec)
                blocks.append((chart_height(spec), lambda top, sp=spec: agent_chart(sp, top), False))
        for spec in charts:
            blocks.append((chart_height(spec), lambda top, sp=spec: agent_chart(sp, top), False))
        for title, items in (('Next steps', brief['next_steps']), ('Limits', brief['limitations'])):
            if items:
                block_title(title)
                for entry in items:
                    block_text('\u2022  ' + entry, 9.5, slate, gap=4)
        page, room = [], 0
        top_y, bottom_y = 625, 66
        for index, (height, draw, keep) in enumerate(blocks):
            need = height + (blocks[index + 1][0] if keep and index + 1 < len(blocks) else 0)
            if page and room - need < bottom_y:
                analysis_pages.append(page)
                page = []
            if not page:
                room = top_y
            page.append((height, draw))
            room -= height
        if page:
            analysis_pages.append(page)
    pages += len(analysis_pages)

    def overview_page():
        tones = {'Strong': ('#e3f4ee', '#0b6b50'), 'Steady': ('#e8eef7', '#254a78'),
                 'Watch': ('#fbefdc', '#8a5300'), 'None': ('#eef0f3', '#5c6675')}
        frame(1, 'COMPANY RESEARCH', 'Research report')
        text(44, 618, 'The verdict in 30 seconds', 13, blue, True)
        paragraph(44, 610, research['headline'], 12, ink)
        for index, item in enumerate(research['verdict']):
            x, top = 44 + 267 * (index % 2), 568 - 66 * (index // 2)
            fill, fg = map(HexColor, tones.get(item.get('tone'), tones['None']))
            pdf.setFillColor(light)
            pdf.roundRect(x, top - 60, 257, 60, 7, fill=1, stroke=0)
            text(x + 10, top - 15, item['area'], 9.5, ink, True)
            pdf.setFillColor(fill)
            width = pdf.stringWidth(item['tag'], 'Helvetica-Bold', 8) + 14
            pdf.roundRect(x + 247 - width, top - 19, width, 14, 4, fill=1, stroke=0)
            text(x + 254 - width, top - 15, item['tag'], 8, fg, True)
            paragraph(x + 10, top - 22, item['sentence'], 8, slate, 237)
        value = research.get('valuation') or {}
        ret = research.get('one_year_return')
        tiles = [
            (f"LAST CLOSE{'  ' + value['price_date'] if value else ''}", f"${value['price']:,.2f}" if value else '—'),
            ('MARKET VALUE', usd(value.get('market_cap'), True) if value else '—'),
            ('P/E', f"{value['pe']:.1f}x" if value.get('pe') else '—'),
            ('P/S', f"{value['ps']:.1f}x" if value.get('ps') else '—'),
            ('1-YEAR RETURN', f"{ret:+.1%}" if ret is not None else '—'),
            ('BETA, 1 YEAR', f"{research['beta']:.2f}" if research.get('beta') is not None else '—'),
        ]
        text(44, 422, 'Key data', 13, blue, True)
        for index, (label, shown) in enumerate(tiles):
            x = 44 + 88.6 * index
            pdf.setFillColor(light)
            pdf.roundRect(x, 368, 83, 44, 6, fill=1, stroke=0)
            text(x + 7, 399, label if pdf.stringWidth(label, 'Helvetica-Bold', 6.5) < 72 else label.split('  ')[0], 6.5, slate, True)
            text(x + 8, 378, shown, 13, ink, True)
        risk_view = research.get('risk')
        text(44, 346, 'What could a month look like?', 13, blue, True)
        if risk_view:
            stake = risk_view['stake']
            paragraph(44, 338, f"On ${stake:,.0f} invested, a typical month moves about ±${risk_view['typical_usd']:,.0f}. "
                      f"A bad-month scenario under the model's assumptions loses about ${risk_view['bad_month_usd']:,.0f} "
                      f"(5% level, normal approximation). Based on {risk_view['source']} of {risk_view['annual']:.1%} a year.",
                      9.5, ink)
            if risk_view.get('percentile') is not None:
                left, width, y = 44, 360, 292
                for step in range(30):
                    shade = HexColor(['#d5ece6', '#e6edf5', '#f6e5cf'][min(2, step // 10)])
                    pdf.setFillColor(shade)
                    pdf.rect(left + width * step / 30, y, width / 30 + 0.3, 8, fill=1, stroke=0)
                mark = left + width * risk_view['percentile']
                pdf.setFillColor(teal)
                pdf.circle(mark, y + 4, 5.5, fill=1, stroke=0)
                text(left, y - 12, f"Calmest of {risk_view['universe']} companies (Dec 2025 S&P 500 list)", 7, slate)
                text(left + width - pdf.stringWidth('Most volatile', 'Helvetica', 7), y - 12, 'Most volatile', 7, slate)
                text(416, y + 6, f"Recent volatility {risk_view['trailing']:.1%}", 8, ink, True)
                if risk_view.get('market_median') is not None:
                    text(416, y - 5, f"List median {risk_view['market_median']:.1%}", 8, slate)
        else:
            paragraph(44, 338, 'Recent daily prices are unavailable for this security.', 10)
        peers = research.get('peers')
        text(44, 256, f"How it compares with {peers['count']} {peers['sector']} companies" if peers else 'Peer comparison',
             13, blue, True)
        if peers:
            rank = peers['rank']
            parts = [f"{label} #{rank[key]['position']}/{rank[key]['of']}" for key, label in
                     (('growth', 'revenue growth'), ('margin', 'operating margin'), ('vol', 'calmest price'),
                      ('pe', 'lowest P/E')) if rank.get(key)]
            paragraph(44, 248, 'Sector rank: ' + ', '.join(parts) + f". Closest peers by {peers['size_basis']}.", 8.5)
            columns = [(44, 'TICKER'), (92, 'COMPANY'), (272, 'REV. GROWTH'), (334, 'OP. MARGIN'), (396, '20-DAY VOL.'), (458, 'BETA'), (510, 'P/E')]
            y = 218
            for x, label in columns:
                text(x, y, label, 7, slate, True)
            median = peers['median']
            rows = [(row['ticker'], row['company'], row, row['self']) for row in peers['table']]
            rows.append(('', 'Sector median', median, False))
            for ticker, company, row, mine in rows:
                y -= 15
                if mine:
                    pdf.setFillColor(light)
                    pdf.rect(40, y - 4, 532, 14, fill=1, stroke=0)
                bold = mine or ticker == ''
                text(44, y, ticker, 8.5, ink, bold)
                text(92, y, company if len(company) <= 30 else company[:29] + '…', 8.5, ink, bold)
                for x, key, kind in ((272, 'growth', 'pct'), (334, 'margin', 'pct'), (396, 'vol', 'pct'), (458, 'beta', 'num'), (510, 'pe', 'x')):
                    v = row.get(key)
                    shown = ('—' if v is None else f'{v:+.1%}' if key == 'growth' else f'{v:.1%}' if kind == 'pct'
                             else f'{v:.2f}' if kind == 'num' else f'{v:.1f}x')
                    text(x, y, shown, 8.5, ink, bold)
        y_note = 90
        notes = research.get('notes', [])
        if value and value.get('shares_basis') == 'diluted weighted average':
            notes = notes + ['Share count for this issuer is the diluted weighted average from its latest 10-K/10-Q, '
                             'because its cover page does not total all share classes.']
        paragraph(44, y_note, ' '.join(notes) + ' Tags are descriptive rules, not buy or sell recommendations.', 7, slate)
        pdf.showPage()

    if research:
        overview_page()
    frame(1 + lead, 'COMPANY RESEARCH', 'Earnings brief')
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
        note = (f"{'Calibrated' if risk.get('calibrated') else 'Uncalibrated'}, "
                f"{risk.get('window', 'n/a')}, trailing {risk['trailing']:.1%}")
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
        frame(2 + lead, 'FISCAL YEAR REVIEW', 'Annual financials')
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

    if trend_images:
        from reportlab.lib.utils import ImageReader
        from .research import GLOSSARY
        frame(3 + lead, 'FISCAL YEAR REVIEW', 'Business trends')
        captions = ['Is revenue growing, and is profitability holding up?',
                    'Is operating cash flow keeping up with reported profit?']
        top = 620
        for caption, image in zip(captions, trend_images):
            text(44, top, caption, 12, blue, True)
            reader = ImageReader(BytesIO(image))
            width, height = reader.getSize()
            shown = 524 * height / width
            pdf.drawImage(reader, 44, top - 10 - shown, width=524, height=shown)
            top -= 10 + shown + 12
        paragraph(44, top + 10, 'Originally filed 10-K values. Margin uses operating income and revenue from the same '
                  'filing; years without a matching pair are left out.', 7.5)
        text(44, top - 22, 'Glossary', 12, blue, True)
        y = top - 36
        for term, meaning in GLOSSARY:
            text(44, y - 8, term, 8, ink, True)
            y = paragraph(150, y, meaning, 8, slate, 418) - 3
        pdf.showPage()

    frame(2 + bool(annual) + lead + bool(trend_images), 'RESEARCH APPENDIX', 'Evidence and method')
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
    for number, page in enumerate(analysis_pages):
        frame(pages - len(analysis_pages) + number + 1, 'RESEARCH ANALYSIS', 'Analysis')
        top = 625
        for height, draw in page:
            draw(top)
            top -= height
        pdf.showPage()
    pdf.save()
    return output.getvalue()
