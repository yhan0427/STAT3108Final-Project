"""Charts for Research Agent answers, built only from server evidence cards.

The model never supplies numbers for a chart. It may only choose chart ids from the catalog
built here; every plotted value is copied from an evidence card.
"""
import math

# Display names as in portfolio.STRATEGIES (not imported: portfolio imports copilot, which imports this module).
STRATEGIES = {'buy_hold': 'Buy & hold', 'fixed_half': 'Fixed 50% equity', 'historical': 'Historical-risk rule',
              'forecast': 'Forecast-risk rule', 'fixed_validation': 'Validation-fixed equity'}

MAX_ROWS = 12
MAX_CHOSEN = 4


def _num(value, scale=1.0):
    try:
        v = float(value) * scale
    except (TypeError, ValueError):
        return None
    return round(v, 2) if math.isfinite(v) else None


def _chart(evidence_id, title, unit, labels, series, note=None):
    """Keep only rows where every series has a value; cap long lists by the first series."""
    rows = [(label, [s_values[i] for _, s_values in series]) for i, label in enumerate(labels)]
    rows = [(label, values) for label, values in rows if all(v is not None for v in values)]
    if not rows:
        return None
    if len(rows) > MAX_ROWS:
        rows = sorted(rows, key=lambda r: abs(r[1][0]), reverse=True)[:MAX_ROWS]
        note = (note + ' ' if note else '') + f'Largest {MAX_ROWS} shown.'
    spec = {'evidence_id': evidence_id, 'title': title, 'unit': unit, 'labels': [r[0] for r in rows],
            'series': [{'name': name, 'values': [r[1][k] for r in rows]} for k, (name, _) in enumerate(series)]}
    if note:
        spec['note'] = note
    return spec


def _portfolio(cards):
    out = []
    decision = cards.get('E2', {}).get('data') or {}
    holdings = decision.get('holdings') if isinstance(decision, dict) else None
    if holdings and 'historical' in decision and 'forecast' in decision:
        tickers = [h['ticker'] for h in holdings]
        historical = decision['historical'].get('risk_contributions') or []
        if len(historical) == len(holdings):
            out.append(_chart('E2', 'Share of portfolio risk by holding', '%', tickers,
                              [('Forecast rule', [_num(h.get('risk_contribution'), 100) for h in holdings]),
                               ('Historical rule', [_num(v, 100) for v in historical])]))
        out.append(_chart('E2', 'Forecast volatility by holding, annualized', '%', tickers,
                          [('Forecast', [_num(h.get('forecast_volatility'), 100) for h in holdings])]))
        out.append(_chart('E2', 'Stock share under each rule', '%', ['Historical rule', 'Forecast rule'],
                          [('Stock share', [_num(decision['historical'].get('equity_fraction'), 100),
                                            _num(decision['forecast'].get('equity_fraction'), 100)])]))
    earnings = cards.get('E8', {}).get('data') or {}
    rows = [h for h in (earnings.get('holdings') or []) if h.get('status') == 'available']
    if rows:
        out.append(_chart('E8', 'Next-quarter net income: forecast vs latest quarter', '$B', [h['ticker'] for h in rows],
                          [('Forecast', [_num(h.get('forecast_usd'), 1e-9) for h in rows]),
                           ('Latest quarter', [_num(h.get('last_quarter_usd'), 1e-9) for h in rows])]))
    revealed = cards.get('E7', {}).get('data') or {}
    strategies = revealed.get('strategies') if isinstance(revealed, dict) else None
    if strategies:
        names = list(strategies)
        labels = [STRATEGIES.get(n, n.replace('_', ' ').capitalize())
                  for n in names]
        note = 'Hindsight: outcomes after the forecast date.'
        out.append(_chart('E7', 'Total return by strategy', '%', labels,
                          [('Total return', [_num(strategies[n].get('total_return'), 100) for n in names])], note))
        out.append(_chart('E7', 'Realized volatility by strategy', '%', labels,
                          [('Realized volatility', [_num(strategies[n].get('realized_volatility'), 100) for n in names])], note))
    return out


def _metric(period, name, scale=1e-9):
    return _num(((period.get('metrics') or {}).get(name) or {}).get('value'), scale)


def _company(cards):
    out = []
    risk = cards.get('E3', {}).get('data') or {}
    verdict = cards.get('E12', {}).get('data') or {}
    price = verdict.get('price_risk') or {}
    if risk.get('status') == 'available':
        labels, values = ['Forecast', 'Recent'], [_num(risk.get('forecast'), 100), _num(risk.get('trailing'), 100)]
        if price.get('market_median') is not None:
            labels.append('S&P 500 median')
            values.append(_num(price['market_median'], 100))
        out.append(_chart('E3', 'Volatility: forecast vs recent, annualized', '%', labels, [('Volatility', values)]))
    annual = (cards.get('E10', {}).get('data') or {}).get('periods') or []
    if annual:
        years = [f"FY{p.get('fiscal_year')}" for p in annual]
        out.append(_chart('E10', 'Revenue and operating income by fiscal year', '$B', years,
                          [('Revenue', [_metric(p, 'revenue') for p in annual]),
                           ('Operating income', [_metric(p, 'operating_income') for p in annual])]))
        out.append(_chart('E10', 'Net income and operating cash flow by fiscal year', '$B', years,
                          [('Net income', [_metric(p, 'net_income') for p in annual]),
                           ('Operating cash flow', [_metric(p, 'operating_cash') for p in annual])]))
        margins = []
        for p in annual:
            revenue, income = _metric(p, 'revenue', 1), _metric(p, 'operating_income', 1)
            margins.append(_num(income / revenue, 100) if revenue and income is not None else None)
        out.append(_chart('E10', 'Operating margin by fiscal year', '%', years, [('Operating margin', margins)]))
    history = cards.get('E11', {}).get('data') or {}
    quarters = history.get('quarters') or []
    if quarters:
        out.append(_chart('E11', 'Reported quarterly net income', '$B', [q.get('end') for q in quarters],
                          [('Net income', [_num(q.get('value'), 1e-9) for q in quarters])]))
    prior = history.get('prior') or {}
    if prior.get('forecast_usd') is not None and prior.get('actual_usd') is not None:
        out.append(_chart('E11', 'Last archived forecast vs what was reported', '$B', ['Archived forecast', 'Reported'],
                          [('Net income', [_num(prior['forecast_usd'], 1e-9), _num(prior['actual_usd'], 1e-9)])]))
    earnings = cards.get('E8', {}).get('data') or {}
    if earnings.get('status') == 'available':
        out.append(_chart('E8', 'Next-quarter net income vs reported quarters', '$B',
                          ['Forecast', 'Latest quarter', 'Four-quarter average'],
                          [('Net income', [_num(earnings.get('forecast_usd'), 1e-9), _num(earnings.get('last_quarter_usd'), 1e-9),
                                           _num(earnings.get('trailing_mean_usd'), 1e-9)])]))
    peers = cards.get('E13', {}).get('data') or {}
    table, median = peers.get('table') or [], peers.get('median') or {}
    me = next((row for row in table if row.get('self')), None)
    if me and median:
        names = [('growth', 'Revenue growth'), ('margin', 'Operating margin'), ('vol', 'Recent volatility')]
        out.append(_chart('E13', f"{me['ticker']} vs sector median", '%', [label for _, label in names],
                          [(me['ticker'], [_num(me.get(k), 100) for k, _ in names]),
                           ('Sector median', [_num(median.get(k), 100) for k, _ in names])]))
        out.append(_chart('E13', f"P/E vs sector median", 'x', [me['ticker'], 'Sector median'],
                          [('P/E', [_num(me.get('pe')), _num(median.get('pe'))])]))
    if len(table) > 1:
        tickers = [row['ticker'] for row in table]
        spec = _chart('E13', 'Similar-size sector peers: growth and margin', '%', tickers,
                      [('Revenue growth', [_num(row.get('growth'), 100) for row in table]),
                       ('Operating margin', [_num(row.get('margin'), 100) for row in table])])
        if spec and me and me['ticker'] in spec['labels'] and len(spec['labels']) >= 3:
            out.append(spec)
    return out


def _watchlist(cards):
    out = []
    watch = cards.get('E2', {}).get('data')
    if isinstance(watch, list) and watch and 'forecast_volatility_pct' in watch[0]:
        out.append(_chart('E2', 'Watchlist volatility: forecast vs recent', '%', [w['ticker'] for w in watch],
                          [('Forecast', [_num(w.get('forecast_volatility_pct')) for w in watch]),
                           ('Recent', [_num(w.get('trailing_volatility_pct')) for w in watch])]))
    spread = cards.get('E4', {}).get('data')
    if isinstance(spread, list) and spread:
        out.append(_chart('E4', 'Largest disagreements between models', 'pp', [s['ticker'] for s in spread],
                          [('Forecast spread', [_num(s.get('forecast_spread_pp')) for s in spread])]))
    return out


def chart_catalog(evidence):
    """Return the charts this evidence supports, each with a stable id (C1, C2, ...)."""
    cards = {card['id']: card for card in evidence}
    e2 = cards.get('E2', {}).get('data')
    if isinstance(e2, dict) and 'holdings' in e2:
        specs = _portfolio(cards)
    elif isinstance(e2, list):
        specs = _watchlist(cards)
    else:
        specs = _company(cards)
    specs = [s for s in specs if s]
    for i, spec in enumerate(specs, 1):
        spec['id'] = f'C{i}'
    return specs


def resolve(chosen, catalog):
    """Keep the model's valid, distinct choices in its order; unknown ids are dropped."""
    by_id = {spec['id']: spec for spec in catalog}
    picked = []
    for chart_id in chosen if isinstance(chosen, list) else []:
        if chart_id in by_id and by_id[chart_id] not in picked:
            picked.append(by_id[chart_id])
    return picked[:MAX_CHOSEN]
