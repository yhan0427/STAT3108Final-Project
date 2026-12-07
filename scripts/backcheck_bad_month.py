"""Back-check the app's dollar risk scenarios against realized 21-trading-day returns.

The app turns an annual volatility sigma into a month scale m = sigma * sqrt(21/252) and shows
  typical month: a log return inside +-m
  bad-month scenario: a log return below -1.645 m (normal approximation, 5% level).
This script counts how often realized returns fell outside those bands on saved study dates.

Estimators
  app_trailing: stdev of the last 20 daily log returns (ddof=1) * sqrt(252), computed from prices
                exactly as the app does (research.MarketPanel.trailing_vol). No fitting involved.
  Ridge60_calibrated, LSTM60_calibrated: saved full-cohort forecasts, reported only on held companies
                in 2024-25, because calibration was fitted on 2022-23 training companies.

Every origin date is a 21-day window that overlaps its neighbours, so rates are also reported for
non-overlapping windows (every 21st study date per company). Companies come from the fixed Dec 31, 2025
roster (survivor sample). Rates are descriptive, not a test of the normal approximation.
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MONTH, YEAR, Z = 21, 252, 1.645
SCALE = math.sqrt(MONTH / YEAR)


def outcomes():
    predictions = pd.read_csv(ROOT / 'results/aligned/full-cohort-v1/predictions.csv', parse_dates=['date'],
                              usecols=['date', 'ticker', 'role', 'split', 'Ridge60_calibrated', 'LSTM60_calibrated'])
    frames = []
    for ticker, group in predictions.groupby('ticker'):
        path = ROOT / 'data/raw/market' / f'{ticker}.csv'
        if not path.is_file():
            continue
        prices = pd.read_csv(path, parse_dates=['date']).set_index('date')['adj_close']
        prices = prices[prices > 0].sort_index()
        log_price = np.log(prices)
        daily = log_price.diff()
        trailing = daily.rolling(20).std(ddof=1) * math.sqrt(YEAR)
        forward = log_price.shift(-MONTH) - log_price
        group = group.sort_values('date').copy()
        group['app_trailing'] = trailing.reindex(group.date).to_numpy()
        group['r21'] = forward.reindex(group.date).to_numpy()
        group['order'] = np.arange(len(group))
        frames.append(group)
    return pd.concat(frames).dropna(subset=['r21'])


def rates(frame, column):
    rows = frame.dropna(subset=[column])
    month = rows[column] * SCALE
    z = rows['r21'] / month
    spaced = rows[rows['order'] % MONTH == 0]
    z_spaced = spaced['r21'] / (spaced[column] * SCALE)
    return {'windows': int(len(rows)), 'companies': int(rows.ticker.nunique()),
            'bad_month_rate': float((z < -Z).mean()), 'inside_typical_rate': float((z.abs() < 1).mean()),
            'non_overlapping_windows': int(len(spaced)),
            'non_overlapping_bad_month_rate': float((z_spaced < -Z).mean()),
            'non_overlapping_inside_typical_rate': float((z_spaced.abs() < 1).mean())}


def main():
    data = outcomes()
    early = data[(data.split == 'validation') & (data.role == 'training_company')]
    late = data[(data.split == 'test') & (data.role == 'held_company')]
    rows = [
        {'estimator': 'Recent 20-day volatility (app)', 'period': '2022-23', 'sample': 'training companies', **rates(early, 'app_trailing')},
        {'estimator': 'Recent 20-day volatility (app)', 'period': '2024-25', 'sample': 'held companies', **rates(late, 'app_trailing')},
        {'estimator': 'Ridge, calibrated', 'period': '2024-25', 'sample': 'held companies', **rates(late, 'Ridge60_calibrated')},
        {'estimator': 'LSTM, calibrated', 'period': '2024-25', 'sample': 'held companies', **rates(late, 'LSTM60_calibrated')},
    ]
    out = {'nominal_bad_month_rate': 0.05, 'nominal_inside_typical_rate': 0.6827, 'horizon_trading_days': MONTH,
           'rows': rows, 'notes': __doc__.strip()}
    (ROOT / 'results/BAD_MONTH_BACKCHECK_V1.json').write_text(json.dumps(out, indent=2) + '\n')
    lines = ['# Back-check of the dollar risk scenarios', '', __doc__.strip(), '',
             '| Estimator | Period | Sample | Windows | Bad-month rate | Inside typical | Non-overlapping windows | Bad-month rate | Inside typical |',
             '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        lines.append(f"| {row['estimator']} | {row['period']} | {row['sample']} ({row['companies']}) | {row['windows']:,} | "
                     f"{row['bad_month_rate']:.1%} | {row['inside_typical_rate']:.1%} | {row['non_overlapping_windows']:,} | "
                     f"{row['non_overlapping_bad_month_rate']:.1%} | {row['non_overlapping_inside_typical_rate']:.1%} |")
    lines += ['', 'Nominal values under the normal approximation: 5.0% bad-month rate, 68.3% inside the typical range.', '']
    (ROOT / 'results/BAD_MONTH_BACKCHECK_V1.md').write_text('\n'.join(lines))
    print('\n'.join(lines[-8:]))


if __name__ == '__main__':
    main()
