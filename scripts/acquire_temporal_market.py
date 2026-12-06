"""Acquire the fixed candidate market snapshot only after protocol registration."""
from pathlib import Path
import argparse
import sys
import time

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from run_temporal_holdout import CONFIG, REGISTRATION
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_covariates import candidate_calendar
from volrisk.temporal_snapshot import verify_market_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    registration_path = ROOT / REGISTRATION
    registration = read_json(registration_path)
    if registration['status'] != 'frozen' or registration['planned_configuration'] != CONFIG:
        raise ValueError('Final procedure needs a frozen registration before acquisition')
    pinned = registration['sha256']
    if not {CONFIG, 'scripts/acquire_temporal_market.py', 'src/volrisk/temporal_snapshot.py'}.issubset(pinned):
        raise ValueError('Acquisition sources are missing from the frozen registration')
    for name, digest in pinned.items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Frozen input changed: {name}')
    settings = read_json(ROOT / CONFIG)
    roster = read_json(ROOT / settings['roster_source'])[settings['roster_key']]
    symbols = {symbol for tickers in roster.values() for symbol in tickers} | {'SPY'}
    providers = registration['market_provider_symbols']
    if set(providers) != symbols or len(set(providers.values())) != len(symbols):
        raise ValueError('Invalid frozen provider-to-security mapping')
    historic = ROOT / 'data/raw/market'
    dest = args.destination.resolve()
    if not dest.is_relative_to(ROOT / 'data/raw/temporal-2026-market'):
        raise ValueError('Use the separate ignored temporal market directory')
    if dest == historic.resolve():
        raise ValueError('Use a separate immutable snapshot')
    schedule, _ = candidate_calendar(settings)
    old_calendar = pd.DatetimeIndex(pd.read_csv(historic / 'SPY.csv', usecols=['date'], parse_dates=['date']).date)
    if old_calendar.max() != pd.Timestamp('2025-12-31'):
        raise ValueError('Historical reference calendar has an unexpected boundary')
    start = old_calendar[0].date().isoformat()
    stop = (schedule[-1] + pd.Timedelta(days=1)).date().isoformat()
    dest.mkdir(parents=True, exist_ok=True)
    identity = {'registration_sha256': sha256(registration_path),
        'provider': 'Yahoo Finance via yfinance', 'provider_symbols': providers,
        'start_inclusive': start, 'end_exclusive': stop, 'auto_adjust': False}
    metadata = dest / 'acquisition.json'
    if metadata.exists() and read_json(metadata) != identity:
        raise ValueError('Acquisition scope changed. Preserve the existing snapshot.')
    if not metadata.exists():
        if any(dest.iterdir()):
            raise ValueError('Cannot adopt an unregistered destination')
        write_json(metadata, identity)
    if (dest / 'receipt.json').exists():
        raise FileExistsError('Preserve completed snapshot')
    yf.set_tz_cache_location(str(ROOT / 'data/raw/yfinance-temporal-cache'))
    for symbol, provider in sorted(providers.items()):
        path = dest / f'{symbol}.csv'
        sidecar = path.with_suffix('.source.json')
        if path.exists() or sidecar.exists():
            record = read_json(sidecar)
            if record['sha256'] != sha256(path) or record['provider_symbol'] != provider:
                raise ValueError('Partial or changed market file')
            continue
        frame = yf.Ticker(provider).history(start=start, end=stop, auto_adjust=False, actions=True, raise_errors=True)
        if frame.empty or 'Adj Close' not in frame:
            raise ValueError(f'Missing vendor price series for {symbol}')
        frame.index = frame.index.tz_localize(None).normalize()
        frame.index.name = 'date'
        frame.rename(columns=lambda name: name.lower().replace(' ', '_')).to_csv(path)
        write_json(sidecar, {'provider_symbol': provider, 'sha256': sha256(path), 'retrieved_utc': utc_now()})
        print(f'Staged {symbol}', flush=True)
        time.sleep(.2)
    checks = verify_market_snapshot(dest, historic, sorted(symbols), old_calendar.append(schedule), schedule[-1],
        tolerance=settings['overlapping_adjusted_return_tolerance'],
        feature_tolerance=settings['overlapping_market_feature_tolerance'])
    write_json(dest / 'receipt.json', {'acquisition': identity, 'completed_utc': utc_now(), 'checks': checks})


if __name__ == '__main__':
    main()
