"""Stage known pre-2026 market and Company Facts inputs for one rehearsal."""
from pathlib import Path
import argparse
import shutil
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_snapshot import verify_market_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    dest = args.destination.resolve()
    if dest.exists():
        raise FileExistsError(dest)
    cutoff = '2025-12-31'
    inventory = read_json(ROOT / 'results/FINAL_VALIDATION_READINESS_V1.json')
    symbols = sorted(s for group in inventory['candidate_existing_evaluation_universes'].values() for s in group)
    index = pd.read_csv(ROOT / 'config/full-cohort-v1.csv').set_index('ticker')
    securities = {s: {'cik': int(index.loc[s, 'cik']), 'provider_symbol': str(index.loc[s, 'provider_symbol'])} for s in symbols}
    facts = read_json(ROOT / 'results/FINANCIAL_COVERAGE_AUDIT_V1.json')['companies']
    sources = {x['ticker']: x for x in facts if x['status'] == 'ready'}
    history = ROOT / 'data/raw/market'
    with tempfile.TemporaryDirectory(prefix='.rehearsal-', dir=dest.parent) as temporary:
        stage = Path(temporary) / 'bundle'
        (stage / 'market').mkdir(parents=True)
        (stage / 'financial').mkdir()
        for symbol in [*symbols, 'SPY']:
            path = history / f'{symbol}.csv'
            dates = pd.read_csv(path, usecols=['date'], parse_dates=['date']).date
            if dates.empty or dates.isna().any() or dates.max() > pd.Timestamp(cutoff):
                raise ValueError('Historical staging cannot copy price history past 2025')
            shutil.copyfile(path, stage / 'market' / path.name)
        calendar = pd.read_csv(history / 'SPY.csv', usecols=['date'], parse_dates=['date']).date
        checks = verify_market_snapshot(stage / 'market', history, [*symbols, 'SPY'], calendar, cutoff)
        financial = {}
        for symbol in symbols:
            info = sources[symbol]
            path = ROOT / info['source_path']
            if sha256(path) != info['source_sha256'] or int(read_json(path)['cik']) != securities[symbol]['cik']:
                raise ValueError(f'Historical financial source changed for {symbol}')
            destination = stage / 'financial' / f'{symbol}.json'
            shutil.copyfile(path, destination)
            financial[symbol] = sha256(destination)
        write_json(stage / 'receipt.json', {'kind': 'historical_rehearsal', 'cutoff': cutoff,
            'created_utc': utc_now(), 'securities': securities, 'financial': financial,
            'market': {symbol: row['sha256'] for symbol, row in checks.items()}})
        stage.rename(dest)
    print('Staged', len(symbols), 'issuers in', dest)


if __name__ == '__main__':
    main()
