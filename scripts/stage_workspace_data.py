"""Stage the existing web replay inputs, without copying secrets or raw SEC data."""
import argparse
import csv
from pathlib import Path
import shutil

from volrisk.annual_financials import ARCHIVE as ANNUAL_ARCHIVE
from volrisk.copilot import PROTOCOLS
from volrisk.demo_earnings import ARCHIVE, CATALOGUE

BASE = (
    CATALOGUE, ARCHIVE, ANNUAL_ARCHIVE, 'config/robustness-v2.json', 'results/ROBUSTNESS_V2.csv',
    *(f'results/robustness/v2/{name}/predictions.csv' for name in PROTOCOLS),
)
MATCHED_PREDICTIONS = 'results/financial/multimodal-age-v1/predictions.csv'
MATCHED = (
    MATCHED_PREDICTIONS,
    'results/MULTIMODAL_AGE_100_AUDIT_V1.json', 'config/multimodal-portfolio-v1.json',
)
OPTIONAL = (
    MATCHED,
    ('results/financial/matched-timestral-v1/predictions.csv', 'results/MATCHED_TIMESTRAL_AUDIT_V1.json'),
    ('data/processed/multimodal-100-v1/manifest.json', 'data/processed/multimodal-100-v1/panel.pkl'),
    ('results/aligned/full-cohort-v1/predictions.csv',),
)


def deployment_inputs(root):
    inputs = set(BASE)
    prediction_tables = {f'results/robustness/v2/{name}/predictions.csv'
                         for name in PROTOCOLS if name != 'unseen_companies'}
    for files in OPTIONAL:
        if any((root / name).is_file() for name in files):
            inputs.update(files)
    prediction_tables.add(MATCHED_PREDICTIONS)
    missing = sorted(name for name in inputs if not (root / name).is_file())
    if missing:
        raise ValueError('Missing replay assets: ' + ', '.join(missing))
    tickers = set()
    for name in sorted(inputs & prediction_tables):
        with (root / name).open(newline='') as stream:
            rows = csv.DictReader(stream)
            if name == MATCHED_PREDICTIONS:
                tickers.update(row['ticker'] for row in rows
                               if row['role'] == 'held_company' and row['split'] == 'test')
            else:
                tickers.update(row['ticker'] for row in rows)
    for ticker in tickers:
        if not ticker or any(c not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-' for c in ticker):
            raise ValueError(f'Unexpected market symbol: {ticker!r}')
        name = f'data/raw/market/{ticker}.csv'
        if not (root / name).is_file():
            raise ValueError(f'Missing required replay price file: {name}')
        inputs.add(name)
    return sorted(inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='New directory for the private runtime data')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        files = deployment_inputs(root)
        args.destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    for name in files:
        target = args.destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target)
    print(f'Staged {len(files)} replay assets in {args.destination}')


if __name__ == '__main__':
    main()
