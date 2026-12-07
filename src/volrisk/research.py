"""Plain-language research summary: verdict, risk in dollars, sector peers and valuation.

Everything here is computed from data available on the selected date: prices up to that
day's close, SEC facts filed strictly before it, and saved model forecasts for that date.
"""
from bisect import bisect_right
import csv
from datetime import date
from io import BytesIO
import math
import statistics
import threading

from .annual_financials import annual_as_of, shares_as_of

UNIVERSE = 'config/universe-2025-reconstructed.csv'
TRADING_DAYS = 252
MONTH = 21
BAD_MONTH_Z = 1.645  # one-in-twenty under a normal approximation
STAKE = 10_000


class MarketPanel:
    """Daily prices for the reference universe, loaded once on first use."""

    def __init__(self, root):
        self.root = root
        with (root / UNIVERSE).open(newline='') as stream:
            self.securities = {row['ticker']: row for row in csv.DictReader(stream)}
        self._prices = None
        self._lock = threading.Lock()
        self._vol_cache = {}
        self._market = None

    def prices(self):
        with self._lock:
            if self._prices is None:
                loaded = {}
                for ticker, row in self.securities.items():
                    path = self.root / 'data/raw/market' / f"{row['provider_symbol']}.csv"
                    if not path.is_file():
                        continue
                    dates, close, adj, split = [], [], [], []
                    with path.open(newline='') as stream:
                        for item in csv.DictReader(stream):
                            try:
                                c, a = float(item['close']), float(item['adj_close'])
                            except (TypeError, ValueError):
                                continue
                            if not (math.isfinite(c) and math.isfinite(a)) or c <= 0 or a <= 0:
                                continue
                            dates.append(item['date'][:10])
                            close.append(c)
                            adj.append(a)
                            split.append(float(item.get('stock_splits') or 0))
                    if dates:
                        loaded[ticker] = (dates, close, adj, split)
                self._prices = loaded
            return self._prices

    def _upto(self, ticker, day):
        series = self.prices().get(ticker)
        if not series:
            return None, 0
        return series, bisect_right(series[0], day)

    def last_close(self, ticker, day):
        series, stop = self._upto(ticker, day)
        if not stop:
            return None
        return {'date': series[0][stop - 1], 'close': series[1][stop - 1]}

    def history(self, ticker, day, sessions=TRADING_DAYS):
        series, stop = self._upto(ticker, day)
        if not stop:
            return [], []
        start = max(0, stop - sessions)
        return series[0][start:stop], series[1][start:stop]

    def trailing_vol(self, ticker, day, sessions=20):
        series, stop = self._upto(ticker, day)
        if stop < sessions + 1:
            return None
        adj = series[2][stop - sessions - 1:stop]
        returns = [math.log(b / a) for a, b in zip(adj, adj[1:])]
        return statistics.stdev(returns) * math.sqrt(TRADING_DAYS)

    def one_year_return(self, ticker, day):
        series, stop = self._upto(ticker, day)
        if stop < TRADING_DAYS + 1:
            return None
        return series[2][stop - 1] / series[2][stop - 1 - TRADING_DAYS] - 1

    def split_factor(self, ticker, after, day):
        """Product of stock splits effective after `after` and on or before `day`."""
        series = self.prices().get(ticker)
        if not series:
            return 1.0
        factor = 1.0
        for when, ratio in zip(series[0], series[3]):
            if after < when <= day and ratio > 0:
                factor *= ratio
        return factor

    def market_returns(self):
        """Equal-weighted mean daily log return across all listed companies, by date (cached)."""
        with self._lock:
            if self._market is not None:
                return self._market
        sums, counts = {}, {}
        for dates, _, adj, _ in self.prices().values():
            for day, a, b in zip(dates[1:], adj, adj[1:]):
                r = math.log(b / a)
                if abs(r) < 1:  # drop obviously broken price jumps
                    sums[day] = sums.get(day, 0.0) + r
                    counts[day] = counts.get(day, 0) + 1
        market = {day: sums[day] / counts[day] for day in sums if counts[day] >= 50}
        with self._lock:
            self._market = market
        return market

    def beta(self, ticker, day, sessions=TRADING_DAYS):
        """One-year beta against the equal-weighted average of the list, using prices on or before `day`."""
        series, stop = self._upto(ticker, day)
        if stop < sessions + 1:
            return None
        market = self.market_returns()
        dates, adj = series[0][stop - sessions - 1:stop], series[2][stop - sessions - 1:stop]
        pairs = [(math.log(b / a), market[d]) for d, a, b in zip(dates[1:], adj, adj[1:]) if d in market]
        if len(pairs) < sessions * 0.8:
            return None
        own, mkt = zip(*pairs)
        var = statistics.variance(mkt)
        return statistics.covariance(own, mkt) / var if var > 0 else None

    def vol_cross_section(self, day):
        with self._lock:
            cached = self._vol_cache.get(day)
        if cached is not None:
            return cached
        values = {}
        for ticker in self.prices():
            vol = self.trailing_vol(ticker, day)
            last = self.last_close(ticker, day)
            # Only names that actually traded within a week of the date.
            if vol is not None and last and (date.fromisoformat(day) - date.fromisoformat(last['date'])).days <= 7:
                values[ticker] = vol
        with self._lock:
            self._vol_cache[day] = values
            while len(self._vol_cache) > 32:
                self._vol_cache.pop(next(iter(self._vol_cache)))
        return values


def fundamentals(annual):
    """Numeric growth, margin and cash ratios using the same comparability rules as the report."""
    out = {'revenue': None, 'net_income': None, 'growth': None, 'margin': None, 'cash_ratio': None,
           'fiscal_end': None}
    if not annual:
        return out
    latest = annual[-1]
    metrics = latest['metrics']
    out['fiscal_end'] = latest['end']
    revenue = metrics.get('revenue')
    out['revenue'] = revenue['value'] if revenue else None
    out['net_income'] = metrics['net_income']['value'] if 'net_income' in metrics else None

    def same_filing_ratio(key):
        a = metrics.get(key)
        if a and revenue and revenue['value'] > 0 and a['accession'] == revenue['accession']:
            return a['value'] / revenue['value']
        return None

    out['margin'] = same_filing_ratio('operating_income')
    out['cash_ratio'] = same_filing_ratio('operating_cash')
    if len(annual) > 1:
        previous = annual[-2]
        gap = (date.fromisoformat(latest['end']) - date.fromisoformat(previous['end'])).days
        before = previous['metrics'].get('revenue')
        if (350 <= gap <= 380 and revenue and before and revenue['concept'] == before['concept']
                and before['value'] > 0 and revenue['value'] >= 0):
            out['growth'] = revenue['value'] / before['value'] - 1
    return out


def valuation(panel, ticker, issuer, shares_all, numbers, day):
    price = panel.last_close(ticker, day)
    count = shares_as_of(shares_all.get(issuer, []), day)
    if not price or not count:
        return None
    # Share counts are as of the cover date; later splits are applied so units match the price.
    shares = count['value'] * panel.split_factor(ticker, count['end'], price['date'])
    cap = price['close'] * shares
    income, revenue = numbers.get('net_income'), numbers.get('revenue')
    # Guard against share counts in a different class unit than the traded price (for example Class A equivalents).
    if revenue and revenue > 0 and not 0.05 <= cap / revenue <= 100:
        return None
    return {'price': price['close'], 'price_date': price['date'], 'shares': shares,
            'shares_as_of': count['end'], 'shares_accession': count['accession'], 'market_cap': cap,
            'shares_basis': 'cover page' if count.get('basis', 'cover') == 'cover' else 'diluted weighted average',
            'pe': cap / income if income and income > 0 else None,
            'ps': cap / revenue if revenue and revenue > 0 else None}


def percentile(value, population):
    if value is None or not population:
        return None
    below = sum(1 for item in population if item < value)
    return below / len(population)


def _tag(value, strong, steady):
    if value is None:
        return None
    return 'Strong' if value >= strong else 'Steady' if value >= steady else 'Watch'


def verdict(numbers, risk, sector=None):
    items = []
    growth, margin, cash = numbers['growth'], numbers['margin'], numbers['cash_ratio']
    tag = _tag(growth, 0.08, 0.0)
    items.append({'area': 'Growth', 'tag': tag or 'No data', 'sentence': (
        'Revenue comparison across two comparable fiscal years is unavailable.' if tag is None else
        f"Revenue {'grew' if growth >= 0 else 'shrank'} {abs(growth):.0%} in the latest fiscal year"
        + (' — faster than a typical large company.' if tag == 'Strong' else
           ' — modest, roughly in line with the economy.' if tag == 'Steady' else
           ' — check whether this is a one-off or a trend.'))})
    tag = _tag(margin, 0.20, 0.05)
    items.append({'area': 'Profitability', 'tag': tag or 'No data', 'sentence': (
        'An operating margin is not reported in a comparable form (common for banks and insurers).'
        if tag is None else
        f"It keeps about {max(margin, 0) * 100:.0f} cents of operating profit from each $1 of sales."
        if margin >= 0 else 'Operating costs exceeded sales in the latest fiscal year.')})
    if sector == 'Financials':
        cash = None  # lending and deposits dominate bank operating cash flow; the ratio is not meaningful
    tag = _tag(cash, 0.15, 0.05)
    items.append({'area': 'Cash generation', 'tag': tag or 'No data', 'sentence': (
        'Not meaningful for banks and insurers, whose operating cash flow mixes in lending and deposits.'
        if sector == 'Financials' else
        'Operating cash flow relative to sales is unavailable.' if tag is None else
        f"Day-to-day operations brought in about {cash * 100:.0f} cents of cash per $1 of sales."
        if cash >= 0 else 'Operations used more cash than they produced.')})
    if risk:
        tone = {'Calm': 'Strong', 'Moderate': 'Steady', 'Elevated': 'Watch'}[risk['label']]
        items.append({'area': 'Price risk', 'tag': risk['label'], 'tone': tone, 'sentence': (
            f"A typical month moves about ±{risk['monthly']:.0%}. Recent swings were "
            + (f"calmer than {1 - risk['percentile']:.0%}" if risk['percentile'] < 0.5 else
               f"larger than {risk['percentile']:.0%}") + f" of the {risk['universe']} companies on the Dec 31, 2025 S&P 500 list that traded that day."
            if risk['percentile'] is not None else
            f"A typical month moves about ±{risk['monthly']:.0%}.")})
    else:
        items.append({'area': 'Price risk', 'tag': 'No data', 'sentence': 'Recent prices are unavailable.'})
    for item in items:
        item.setdefault('tone', item['tag'] if item['tag'] in {'Strong', 'Steady', 'Watch'} else 'None')
    scored = [item for item in items[:3] if item['tag'] in {'Strong', 'Steady', 'Watch'}]
    strong = sum(item['tag'] == 'Strong' for item in scored)
    watch = sum(item['tag'] == 'Watch' for item in scored)
    if not scored:
        headline = 'Reported financial history is too thin for a business summary; rely on the filings.'
    elif len(scored) == 1:
        headline = 'Only part of the reported financials compare cleanly for this type of business.'
    elif watch == 0 and strong >= 2:
        headline = 'Financially strong business on the reported numbers.'
    elif watch >= 2:
        headline = 'Several reported financial measures need a closer look.'
    else:
        headline = 'Mixed but generally steady reported financials.'
    if risk:
        headline += {'Calm': ' The stock has been calmer than most.',
                     'Moderate': ' Price swings are about average.',
                     'Elevated': ' Expect bigger-than-average price swings.'}[risk['label']]
    return headline, items


def risk_block(panel, ticker, day, model_risk):
    trailing = panel.trailing_vol(ticker, day)
    usable = model_risk.get('status') == 'available' and model_risk.get('comparable', True)
    forecast = model_risk.get('forecast') if usable else None
    annual_vol = forecast if forecast is not None else trailing
    if annual_vol is None:
        return None
    population = list(panel.vol_cross_section(day).values())
    pct = percentile(trailing, population) if trailing is not None else None
    monthly = annual_vol * math.sqrt(MONTH / TRADING_DAYS)
    label = 'Moderate' if pct is None else 'Calm' if pct < 1 / 3 else 'Moderate' if pct < 2 / 3 else 'Elevated'
    return {'annual': annual_vol, 'source': 'model forecast' if forecast is not None else 'recent 20-day volatility',
            'model': model_risk.get('model') if forecast is not None else None,
            'comparable_model': model_risk.get('comparable', True) if forecast is not None else None,
            'trailing': trailing, 'monthly': monthly, 'typical_usd': STAKE * (math.exp(monthly) - 1),
            'bad_month_usd': STAKE * (1 - math.exp(-BAD_MONTH_Z * monthly)),
            'percentile': pct, 'market_median': statistics.median(population) if population else None,
            'universe': len(population), 'label': label, 'stake': STAKE}


def peers(panel, annual_all, shares_all, ticker, day, limit=6):
    me = panel.securities.get(ticker)
    if not me:
        return None
    rows = []
    vols = panel.vol_cross_section(day)
    for other, row in panel.securities.items():
        if row['sector'] != me['sector'] or row['primary_company_security'].lower() != 'true' and other != ticker:
            continue
        numbers = fundamentals(annual_as_of(annual_all.get(row['issuer_id'], []), day))
        value = valuation(panel, other, row['issuer_id'], shares_all, numbers, day)
        rows.append({'ticker': other, 'company': row['company'], 'self': other == ticker,
                     'growth': numbers['growth'], 'margin': numbers['margin'], 'vol': vols.get(other),
                     'beta': panel.beta(other, day),
                     'revenue': numbers['revenue'], 'pe': value['pe'] if value else None,
                     'market_cap': value['market_cap'] if value else None})

    def median(key):
        values = [row[key] for row in rows if row[key] is not None]
        return statistics.median(values) if values else None

    def rank(key, higher_is_better=True):
        mine = next((row[key] for row in rows if row['self']), None)
        values = [row[key] for row in rows if row[key] is not None]
        if mine is None or not values:
            return None
        better = sum(1 for v in values if (v > mine if higher_is_better else v < mine))
        return {'position': better + 1, 'of': len(values)}

    mine = next((row for row in rows if row['self']), None)
    size = (mine or {}).get('market_cap') or (mine or {}).get('revenue')
    key = 'market_cap' if (mine or {}).get('market_cap') else 'revenue'
    others = [row for row in rows if not row['self'] and row[key]]
    if size:
        others.sort(key=lambda row: abs(math.log(row[key] / size)) if row[key] > 0 else 99)
    table = ([mine] if mine else []) + others[:limit - 1]
    return {'sector': me['sector'], 'count': len(rows), 'table': table, 'all': rows,
            'median': {k: median(k) for k in ('growth', 'margin', 'vol', 'pe', 'beta')},
            'rank': {'growth': rank('growth'), 'margin': rank('margin'),
                     'vol': rank('vol', higher_is_better=False), 'pe': rank('pe', higher_is_better=False)},
            'size_basis': 'market value' if key == 'market_cap' else 'revenue'}


FACT_LABELS = {'revenue': 'Revenue', 'net_income': 'Net income', 'operating_income': 'Operating income',
               'operating_cash': 'Operating cash flow'}


def _fact(record, key):
    fact = record['metrics'].get(key) if record else None
    if not fact:
        return None
    return {'label': f"{FACT_LABELS[key]}, fiscal year ended {record['end']}", 'value': fact['value'], 'unit': 'usd',
            'form': '10-K', 'filed': fact.get('filed'), 'accession': fact.get('accession'), 'concept': fact.get('concept')}


def sources(annual, numbers, value, risk, day, one_year=None, panel_beta=None):
    """The SEC facts and price data behind each overview figure, so every number can be traced."""
    latest = annual[-1] if annual else None
    previous = annual[-2] if annual and len(annual) > 1 else None
    pick = lambda *items: [item for item in items if item]
    out = {
        'Growth': pick(_fact(latest, 'revenue'), _fact(previous, 'revenue')) if numbers.get('growth') is not None else [],
        'Profitability': pick(_fact(latest, 'operating_income'), _fact(latest, 'revenue')) if numbers.get('margin') is not None else [],
        'Cash generation': pick(_fact(latest, 'operating_cash'), _fact(latest, 'revenue')) if numbers.get('cash_ratio') is not None else [],
        'Price risk': [{'label': f"Daily closing prices through {day}", 'unit': 'note',
                        'value': f"{risk['source']}, {risk['annual'] * 100:.1f}% a year"}] if risk else [],
    }
    beta = panel_beta
    if beta is not None:
        out['Beta (1 year)'] = [{'label': f'Daily returns over 252 trading days through {day}, against the equal-weighted average of the Dec 31, 2025 S&P 500 list', 'unit': 'note',
                                  'value': f'{beta:.2f}, moves about {beta:.1f}x the average stock'}]
    if one_year is not None:
        out['1-year return'] = [{'label': f'Adjusted closing prices, 252 trading days through {day}', 'unit': 'note',
                                  'value': f'{one_year * 100:+.1f}% including dividends'}]
    if value:
        price = {'label': 'Closing price', 'value': value['price'], 'unit': 'price', 'filed': value['price_date']}
        shares = {'label': f"Shares outstanding ({value['shares_basis']}) as of {value['shares_as_of']}",
                  'value': value['shares'], 'unit': 'shares', 'accession': value['shares_accession']}
        out['Last close'] = [price]
        out['Market value'] = [price, shares]
        out['P/E'] = pick(price, shares, _fact(latest, 'net_income')) if value.get('pe') else []
        out['P/S'] = pick(price, shares, _fact(latest, 'revenue')) if value.get('ps') else []
    return out


def research_summary(panel, annual_all, shares_all, payload, annual):
    earnings = payload['earnings']
    ticker, day, issuer = earnings['ticker'], earnings['date'], earnings.get('issuer_id')
    numbers = fundamentals(annual)
    risk = risk_block(panel, ticker, day, payload.get('risk', {}))
    headline, items = verdict(numbers, risk, earnings.get('sector'))
    value = valuation(panel, ticker, issuer, shares_all, numbers, day) if issuer else None
    group = peers(panel, annual_all, shares_all, ticker, day)
    beta = panel.beta(ticker, day)
    return {'headline': headline, 'verdict': items, 'numbers': numbers, 'risk': risk, 'valuation': value,
            'issuer': issuer, 'beta': beta,
            'sources': sources(annual, numbers, value, risk, day, panel.one_year_return(ticker, day), beta),
            'one_year_return': panel.one_year_return(ticker, day),
            'peers': {k: v for k, v in group.items() if k != 'all'} if group else None,
            'notes': ['Dollar figures assume a $10,000 position. The bad-month scenario is a model estimate at the 5% level '
              'under a normal approximation; real losses can be larger.',
                      'Valuation uses the closing price on or before the date and the latest cover-page share '
                      'count filed before it; it ignores other share classes not on the cover page.',
                      'Peer medians use companies in the same GICS sector of the 2025 reference roster.']}, group


GLOSSARY = [
    ('Volatility', 'How much the price typically swings, scaled to a year. 20% means a typical year moves about ±20%.'),
    ('Typical month', 'One standard deviation of a 21-trading-day return: roughly two months in three fall inside it.'),
    ('Bad-month scenario', 'A downside scenario under the model\'s assumptions (normal approximation, 5% level). Not a loss limit.'),
    ('Beta', 'How much the stock moved with the average stock on the list over the past year. 1.2 means about 1.2x the moves.'),
    ('Operating margin', 'Operating profit divided by sales, both from the same annual filing.'),
    ('Market value', 'Share price times shares outstanding: what the stock market says the company is worth.'),
    ('P/E', 'Market value divided by the last full year of net income: years of current profit the price pays for.'),
    ('P/S', 'Market value divided by annual sales; useful when profits are small or negative.'),
    ('10-K / 10-Q', 'Annual and quarterly reports filed with the SEC. Reported financial figures here link to their filing.'),
]


# --------------------------------------------------------------------------- charts

def _pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': '#c4d5e6',
                         'axes.labelcolor': '#47607d', 'xtick.color': '#47607d', 'ytick.color': '#47607d',
                         'axes.spines.top': False, 'axes.spines.right': False})
    return plt


def _png(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format='png', dpi=200, bbox_inches='tight', facecolor='white')
    import matplotlib.pyplot as plt
    plt.close(fig)
    return buffer.getvalue()


def price_chart(panel, ticker, day, risk):
    dates, closes = panel.history(ticker, day)
    if len(dates) < 20:
        return None
    plt = _pyplot()
    from datetime import timedelta
    x = [date.fromisoformat(d) for d in dates]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.plot(x, closes, color='#254a78', lw=1.4)
    if risk:
        last, end = closes[-1], x[-1]
        steps = list(range(0, MONTH + 1))
        days = [end + timedelta(days=round(s * 365 / TRADING_DAYS)) for s in steps]
        sigma = risk['annual']
        for z, alpha in ((BAD_MONTH_Z, 0.12), (1.0, 0.25)):
            upper = [last * math.exp(z * sigma * math.sqrt(s / TRADING_DAYS)) for s in steps]
            lower = [last * math.exp(-z * sigma * math.sqrt(s / TRADING_DAYS)) for s in steps]
            ax.fill_between(days, lower, upper, color='#087d82', alpha=alpha, lw=0)
        ax.axvline(end, color='#c4d5e6', lw=0.8, ls='--')
        ax.text(days[-1], last * math.exp(BAD_MONTH_Z * sigma * math.sqrt(MONTH / TRADING_DAYS)),
                ' next month\n range', color='#087d82', fontsize=7, va='bottom', ha='right')
    ax.set_ylabel('Share price (USD)')
    ax.grid(axis='y', color='#edf4fa')
    fig.autofmt_xdate()
    return _png(fig)


def fundamentals_chart(annual):
    rows = [(r['end'][:4], r['metrics'].get('revenue'), r['metrics'].get('operating_income')) for r in annual]
    rows = [(y, rev['value'], op['value'] / rev['value'] if op and op['accession'] == rev['accession'] and rev['value'] > 0 else None)
            for y, rev, op in rows if rev]
    if len(rows) < 2:
        return None
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    years = [r[0] for r in rows]
    ax.bar(years, [r[1] / 1e9 for r in rows], color='#254a78', width=0.55, label='Revenue ($bn)')
    ax.set_ylabel('Revenue ($bn)')
    margins = [(y, m) for y, _, m in rows if m is not None]
    if margins:
        twin = ax.twinx()
        twin.plot([y for y, _ in margins], [m * 100 for _, m in margins], color='#087d82', marker='o', lw=1.6)
        twin.set_ylim(min(0, min(m for _, m in margins) * 100), max(m for _, m in margins) * 100 * 1.25)
        twin.set_ylabel('Operating margin (%)', color='#087d82')
        twin.spines['top'].set_visible(False)
        twin.tick_params(axis='y', colors='#087d82')
    ax.set_xlabel('Fiscal year (end)')
    return _png(fig)


def peer_chart(group):
    if not group:
        return None
    rows = group['all']
    specs = [('growth', 'Revenue growth', 100, '%'), ('margin', 'Operating margin', 100, '%'),
             ('vol', 'Volatility (20-day)', 100, '%')]
    specs = [s for s in specs if sum(row[s[0]] is not None for row in rows) >= 3]
    if not specs:
        return None
    plt = _pyplot()
    fig, axes = plt.subplots(len(specs), 1, figsize=(7.2, 0.75 * len(specs) + 0.3))
    axes = axes if len(specs) > 1 else [axes]
    for ax, (key, label, scale, unit) in zip(axes, specs):
        values = [row[key] * scale for row in rows if row[key] is not None and not row['self']]
        lo, hi = sorted(values)[max(0, len(values) // 50)], sorted(values)[-1 - len(values) // 50]
        clipped = [min(max(v, lo), hi) for v in values]
        ax.scatter(clipped, [0] * len(clipped), s=22, color='#c4d5e6', alpha=0.9, lw=0)
        mine = next((row[key] for row in rows if row['self']), None)
        if mine is not None:
            ax.scatter([min(max(mine * scale, lo), hi)], [0], s=70, color='#087d82', zorder=3)
        ax.axvline(statistics.median(values), color='#47607d', lw=0.8, ls=':')
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_title(label, loc='left', fontsize=8, color='#102645', pad=2)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}{unit}'))
    fig.tight_layout(h_pad=0.6)
    return _png(fig)


def cash_chart(annual):
    """Net income next to operating cash flow: does cash keep up with reported profit?"""
    rows = []
    for row in annual:
        income, cash = row['metrics'].get('net_income'), row['metrics'].get('operating_cash')
        if income and cash:
            rows.append((row['end'][:4], income['value'] / 1e9, cash['value'] / 1e9))
    if len(rows) < 2:
        return None
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    xs = range(len(rows))
    ax.bar([x - 0.18 for x in xs], [r[1] for r in rows], width=0.36, color='#254a78', label='Net income')
    ax.bar([x + 0.18 for x in xs], [r[2] for r in rows], width=0.36, color='#087d82', label='Operating cash flow')
    ax.set_xticks(list(xs), [r[0] for r in rows])
    ax.axhline(0, color='#c4d5e6', lw=0.8)
    ax.set_ylabel('USD billions')
    ax.set_xlabel('Fiscal year (end)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    ax.grid(axis='y', color='#edf4fa')
    return _png(fig)
