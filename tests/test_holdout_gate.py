import pandas as pd
import pytest
from volrisk.holdout_gate import validate_balanced_origins


def make_panel():
    dates = pd.bdate_range('2025-12-01', periods=60)
    frame = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'ticker']).to_frame(index=False)
    frame['feature_ready'] = True
    return dates, frame


def test_maturity_respects_next_close_and_full_twenty_day_target():
    dates, frame = make_panel()
    result = validate_balanced_origins(frame, ['A', 'B'], dates[15], dates[50], dates)
    assert result['dates'][-1] == dates[29]
    assert result['last_target_end'] == dates[50]
    assert result['origins'] == 30


def test_gate_rejects_missing_firm_or_unready_features():
    dates, frame = make_panel()
    with pytest.raises(ValueError, match='Missing company-date'):
        validate_balanced_origins(frame.drop(index=30), ['A', 'B'], dates[15], dates[50], dates)
    frame.loc[frame.date.eq(dates[20]) & frame.ticker.eq('A'), 'feature_ready'] = False
    with pytest.raises(ValueError, match='lacks required'):
        validate_balanced_origins(frame, ['A', 'B'], dates[15], dates[50], dates)


def test_missing_entire_session_cannot_silently_shift_target_window():
    dates, frame = make_panel()
    frame = frame.loc[frame.date.ne(dates[25])]
    with pytest.raises(ValueError, match='reference calendar'):
        validate_balanced_origins(frame, ['A', 'B'], dates[15], dates[50], dates)
