import re

from volrisk.agent_facts import compare, portfolio_comparisons


def evidence(reveal=True):
    shares = [.1, .4, .2, .3]
    cards = [{'id': 'E2', 'data': {
        'forecast': {'volatility': .12, 'equity_fraction': .8, 'risk_contributions': shares},
        'historical': {'volatility': .09, 'equity_fraction': 1., 'risk_contributions': shares[::-1]},
        'holdings': [{'ticker': t, 'forecast_volatility': v} for t, v in zip('ABCD', (.2, .3, .1, .4))]}},
        {'id': 'E4', 'data': [{'ticker': 'A', 'text_available': False}, {'ticker': 'B', 'text_available': True}]},
        {'id': 'E8', 'data': {'holdings': [
            {'ticker': 'A', 'method': 'expanding_ridge', 'forecast_usd': 12e9, 'last_quarter_usd': 3e9, 'trailing_mean_usd': 14e9},
            {'ticker': 'B', 'method': 'alternate_metric_persistence', 'forecast_usd': 1e9, 'last_quarter_usd': 1e9},
            {'ticker': 'C', 'method': 'expanding_ridge', 'forecast_usd': -1e9, 'last_quarter_usd': 1e9}]}}]
    if reveal:
        base = {'total_return': .08, 'sharpe_zero_rate': .4, 'turnover': 1., 'cost_initial_capital': .001, 'risk_target_mae': .03}
        cards.append({'id': 'E7', 'data': {'strategies': {
            'forecast': {**base, 'realized_volatility': .12, 'mean_equity_fraction': .85, 'max_drawdown': -.13},
            'fixed_validation': {**base, 'realized_volatility': .096, 'mean_equity_fraction': .65, 'max_drawdown': -.11}}}})
    return cards


def test_comparisons_match_the_numbers_and_use_no_digits():
    found = portfolio_comparisons(evidence())
    assert 'B, D, C, A.' in found['E2'][0] and 'C, B, D, A.' not in found['E2'][1]
    assert found['E8'][0] == 'A: forecast net income is much higher than its latest reported quarter and lower than its recent average.'
    assert found['E8'][1].endswith(': B.') and len(found['E8']) == 2
    assert found['E7'][-1] == ('Against the fixed stock share, the forecast rule had: realized volatility higher; '
                               'average stock share higher; total return about the same.')
    assert any('deepest to shallowest: the forecast rule, then the fixed' in line for line in found['E7'])
    assert not re.search(r'\d', ' '.join(line for lines in found.values() for line in lines))


def test_hidden_outcomes_stay_hidden_and_other_contexts_get_nothing():
    found = portfolio_comparisons(evidence(reveal=False))
    assert 'E7' not in found and 'fixed' not in str(found)
    assert portfolio_comparisons([{'id': 'E2', 'data': [{'ticker': 'A'}]}]) == {}
    assert portfolio_comparisons([{'id': 'E3', 'data': {}}]) == {}


def test_compare_words():
    assert [compare(v, 1) for v in (1.05, 1.2, 2, .8, .3)] == [
        'close to', 'higher than', 'much higher than', 'lower than', 'much lower than']
