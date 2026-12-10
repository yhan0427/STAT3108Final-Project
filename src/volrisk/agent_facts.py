"""Plain-language comparisons computed from portfolio evidence cards.

The Research Agent may not write numbers, so it describes rankings in words and can misread a long list of decimals.
These statements are worked out here, in code, and sent with the evidence so the model repeats them instead of ranking
the numbers itself. They use no digits and cite the card each one rests on.
"""

RULES = {'forecast': 'the forecast rule', 'historical': 'the historical rule', 'buy_hold': 'buy-and-hold',
         'fixed_validation': 'the fixed stock share', 'fixed_half': 'the fixed half-stock mix'}
CLOSE, LARGE = 0.10, 0.50  # Relative gaps: within CLOSE reads as close to, beyond LARGE as much higher or lower.


def compare(value, base):
    """Words for value against a positive base."""
    gap = value / base - 1
    if abs(gap) <= CLOSE:
        return 'close to'
    return ('much ' if abs(gap) > LARGE else '') + ('higher' if gap > 0 else 'lower') + ' than'


def _versus(value, base):
    return {'close to': 'about the same'}.get(compare(value, base), compare(value, base).removesuffix(' than'))


def _ranked(values):
    return sorted(values, key=values.get, reverse=True)


def _risk(decision):
    if not isinstance(decision, dict) or not decision.get('holdings'):
        return []
    tickers = [h['ticker'] for h in decision['holdings']]
    out = []
    for rule in ('forecast', 'historical'):
        shares = decision[rule].get('risk_contributions')
        if shares and len(tickers) >= 4:
            out.append(f"Under {RULES[rule]}'s estimate, share of portfolio risk from largest to smallest: "
                       f"{', '.join(_ranked(dict(zip(tickers, shares))))}.")
    vols = {h['ticker']: h['forecast_volatility'] for h in decision['holdings'] if h.get('forecast_volatility') is not None}
    if len(vols) >= 4:
        out.append(f"Forecast volatility by holding from highest to lowest: {', '.join(_ranked(vols))}.")
    forecast, historical = decision['forecast'], decision['historical']
    out.append(f"The forecast volatility of the portfolio is {compare(forecast['volatility'], historical['volatility'])} "
               'its historical volatility.')
    gap = forecast['equity_fraction'] - historical['equity_fraction']
    out.append('On this date the forecast rule holds '
               + ('the same stock share as' if abs(gap) < .005 else 'more stock than' if gap > 0 else 'less stock and more cash than')
               + ' the historical rule.')
    return out


def _earnings(data):
    out, repeated = [], []
    for h in (data or {}).get('holdings', []):
        forecast, last, mean = h.get('forecast_usd'), h.get('last_quarter_usd'), h.get('trailing_mean_usd')
        if 'persistence' in str(h.get('method', '')):
            repeated.append(h['ticker'])
            continue
        if None in (forecast, last) or forecast <= 0 or last <= 0:
            continue
        text = f"{h['ticker']}: forecast net income is {compare(forecast, last)} its latest reported quarter"
        if mean is not None and mean > 0:
            text += f" and {compare(forecast, mean)} its recent average"
        out.append(text + '.')
    if repeated:
        out.append(f"Forecasts that only repeat the latest reported result, so they say nothing about change: {', '.join(repeated)}.")
    return out


def _coverage(rows):
    missing = [r['ticker'] for r in rows or [] if not r.get('text_available')]
    return [f"Holdings without current filing text: {', '.join(missing)}."] if missing else []


def _outcomes(data):
    strategies = {k: v for k, v in ((data or {}).get('strategies') or {}).items() if k in RULES}
    if len(strategies) < 2:
        return []
    out = []
    for key, name, words in (('mean_equity_fraction', 'Average stock share', 'highest to lowest'),
                             ('realized_volatility', 'Realized volatility', 'highest to lowest'),
                             ('total_return', 'Total return', 'highest to lowest'),
                             ('sharpe_zero_rate', 'Return per unit of risk (zero cash rate)', 'highest to lowest'),
                             ('turnover', 'Turnover', 'highest to lowest'),
                             ('cost_initial_capital', 'Trading cost', 'highest to lowest'),
                             ('risk_target_mae', 'Closeness to the volatility target on average', 'closest to farthest')):
        values = {RULES[k]: v[key] for k, v in strategies.items() if v.get(key) is not None}
        if len(values) == len(strategies):
            out.append(f"{name} over the full period, from {words}: {', then '.join(_ranked(values)[::-1] if key == 'risk_target_mae' else _ranked(values))}.")
    falls = {RULES[k]: abs(v['max_drawdown']) for k, v in strategies.items() if v.get('max_drawdown') is not None}
    if len(falls) == len(strategies):
        out.append(f"Largest drop over the full period, from deepest to shallowest: {', then '.join(_ranked(falls))}.")
    for other in ('fixed_validation', 'fixed_half', 'historical'):
        if 'forecast' in strategies and other in strategies:
            f, o = strategies['forecast'], strategies[other]
            parts = [f"{name} {_versus(f[key], o[key])}" for key, name in
                     (('realized_volatility', 'realized volatility'), ('mean_equity_fraction', 'average stock share'),
                      ('total_return', 'total return')) if f[key] > 0 and o[key] > 0]
            if parts:
                out.append(f"Against {RULES[other]}, the forecast rule had: {'; '.join(parts)}.")
    return out


def portfolio_comparisons(evidence):
    """Checked comparisons by card id, for portfolio contexts only; empty for anything else."""
    cards = {e['id']: e['data'] for e in evidence}
    decision = cards.get('E2')
    if not (isinstance(decision, dict) and 'forecast' in decision and 'historical' in decision):
        return {}
    found = {'E2': _risk(decision), 'E4': _coverage(cards.get('E4')), 'E7': _outcomes(cards.get('E7')),
             'E8': _earnings(cards.get('E8'))}
    return {card: lines for card, lines in found.items() if lines}
