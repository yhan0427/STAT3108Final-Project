"""Historical next-quarter earnings evidence for the application."""
from bisect import bisect_right
import csv
from datetime import date
import gzip
import json

from .io import sha256

REFERENCE_DATE = '2025-12-31'
FIRST_DATE = '2020-01-01'
MAX_FISCAL_AGE_DAYS = 165
CATALOGUE = 'config/universe-2025-reconstructed.csv'
ARCHIVE = 'results/DEMO_EARNINGS_V1.json.gz'
TARGET = 'Next fiscal quarter US GAAP net income attributable to parent (USD)'
METRICS = {'parent': 'Net income attributable to parent',
           'common': 'Net income available to common stockholders',
           'consolidated': 'Consolidated net income including noncontrolling interests'}


class EarningsReplay:
    def __init__(self, root):
        with (root / CATALOGUE).open(newline='') as source:
            self.securities = {row['ticker']: {key: row[key] for key in
                               ('ticker', 'company', 'issuer_id', 'sector')} for row in csv.DictReader(source)}
        self.forecasts = {}
        self.dates = {}
        self.unavailable = {}
        if (root / ARCHIVE).exists():
            with gzip.open(root / ARCHIVE, 'rt', encoding='utf-8') as source:
                archive = json.load(source)
            if archive['roster_sha256'] != sha256(root / CATALOGUE):
                raise ValueError('Earnings forecast universe differs from the reference catalogue')
            if archive['reference_date'] != REFERENCE_DATE:
                raise ValueError('Unexpected earnings archive date')
            self.forecasts = archive['forecasts']
            self.unavailable = archive['unavailable']
            self.dates = {issuer: [row['issued_on'] for row in rows]
                          for issuer, rows in self.forecasts.items()}

    def catalogue(self):
        return {'reference_date': REFERENCE_DATE, 'first_date': FIRST_DATE, 'target': TARGET,
                'issuers': len({row['issuer_id'] for row in self.securities.values()}),
                'reference_date_forecasts': sum(
                    self.company(ticker, REFERENCE_DATE)['status'] == 'available'
                    for ticker in self.securities),
                'securities': list(self.securities.values())}

    def company(self, ticker, day):
        if (not isinstance(day, str) or len(day) != 10 or
                date.fromisoformat(day).isoformat() != day or not FIRST_DATE <= day <= REFERENCE_DATE):
            raise ValueError('Choose an earnings date within the historical replay')
        if ticker not in self.securities:
            return {'ticker': ticker, 'date': day, 'status': 'unavailable',
                    'reason': 'This ticker is not in the S&P 500 list used here (Dec 31, 2025)'}
        security = self.securities[ticker]
        issuer = security['issuer_id']
        pos = bisect_right(self.dates.get(issuer, []), day)
        base = dict(security, date=day, target=TARGET)
        if not pos:
            return dict(base, status='unavailable', reason=self.unavailable.get(
                issuer, 'No eligible quarter filing available on this date'))
        forecast = self.forecasts[issuer][pos - 1]
        if forecast['method'] == 'unavailable':
            return dict(base, status='unavailable', reason='Conflicting fiscal periods for latest filing')
        fiscal_age = (date.fromisoformat(day) - date.fromisoformat(forecast['latest_fiscal_end'])).days
        if fiscal_age > MAX_FISCAL_AGE_DAYS:
            return dict(base, status='unavailable', reason='Latest eligible fiscal quarter is too old',
                        latest_fiscal_end=forecast['latest_fiscal_end'])
        base['target'] = f"Next fiscal quarter {forecast.get('metric', METRICS['parent'])} (USD)"
        return dict(base, status='available', **forecast)

    def company_analysis(self, outlook):
        """Compare estimates with amounts from the same accounting scope and duration."""
        if outlook['status'] != 'available':
            return {'status': 'unavailable', 'reason': outlook['reason']}
        if outlook['method'] == 'successor_run_rate':
            return {'status': 'unavailable',
                    'reason': 'The post-merger filing covers a short period; a full-quarter comparison is unavailable.'}
        estimate = outlook['forecast_usd']
        latest = outlook['last_quarter_usd']
        trailing = outlook.get('trailing_mean_usd')
        return {
            'status': 'available', 'metric': outlook['metric'],
            'versus_latest_quarter_usd': estimate - latest,
            'versus_trailing_four_quarter_mean_usd': estimate - trailing if trailing is not None else None,
            'forecast_is_loss': estimate < 0,
            'latest_quarter_is_loss': latest < 0,
            'interpretation': 'Forecast minus the reported comparison amount, in USD. A persistence forecast reuses '
                              'the comparison amount by construction. These comparisons do not identify causal drivers.',
        }

    def portfolio(self, holdings, day):
        companies = [dict(self.company(row['ticker'], day), weight=row['weight']) for row in holdings]
        covered = [row for row in companies if row['status'] == 'available']
        return {'date': day, 'target': TARGET, 'holdings': companies,
                'covered_weight': sum(row['weight'] for row in covered), 'covered_count': len(covered),
                'qualifier': 'Coverage uses pre-allocation stock weights. Issuer estimates can have different accounting scopes.'}
