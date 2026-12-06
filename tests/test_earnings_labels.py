import pytest
from volrisk.earnings_labels import first_reported_quarters


def payload(rows):
    return {'facts': {'us-gaap': {'NetIncomeLoss': {'units': {'USD': rows}}}}}


def fact(value, filed, **other):
    return {'start': '2024-01-01', 'end': '2024-03-31', 'filed': filed,
            'form': '10-Q', 'accn': 'first', 'val': value, **other}


def test_earliest_report_is_not_replaced_by_later_restatement():
    rows = [fact(100, '2024-05-02'), fact(120, '2024-08-02', accn='later')]
    data = first_reported_quarters(payload(rows), 'NetIncomeLoss', 'USD', '2024-12-31')
    assert len(data) == 1 and data.iloc[0].value == 100
    assert str(data.iloc[0].filed.date()) == '2024-05-02'
    assert first_reported_quarters(payload(rows), 'NetIncomeLoss', 'USD', '2024-04-30').empty


def test_inconsistent_same_day_values_cannot_be_silently_selected():
    rows = [fact(100, '2024-05-02'), fact(110, '2024-05-02', accn='other')]
    with pytest.raises(ValueError, match='Conflicting'):
        first_reported_quarters(payload(rows), 'NetIncomeLoss', 'USD', '2024-12-31')


def test_cumulative_flow_and_future_filing_are_excluded():
    rows = [fact(10, '2024-05-02', start='2023-01-01'), fact(30, '2025-01-01')]
    assert first_reported_quarters(payload(rows), 'NetIncomeLoss', 'USD', '2024-12-31').empty


def test_q4_first_available_value_cannot_be_displaced_by_later_direct_disclosure():
    from volrisk.earnings_labels import add_derived_net_income_q4
    rows = [
        fact(60, '2024-11-01', end='2024-09-30', accn='nine'),
        fact(100, '2025-02-15', end='2024-12-31', form='10-K', accn='year'),
        fact(44, '2025-04-15', start='2024-10-01', end='2024-12-31', accn='later'),
    ]
    data = payload(rows)
    direct = first_reported_quarters(data, 'NetIncomeLoss', 'USD', '2025-12-31')
    result = add_derived_net_income_q4(data, direct, '2025-12-31')
    assert len(result) == 1
    assert result.iloc[0].value == 40
    assert result.iloc[0].accession == 'year'
    assert result.iloc[0].supporting_accession == 'nine'
