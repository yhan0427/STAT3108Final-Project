"""Stage issuer-bound SEC accounting snapshots for the candidate temporal run."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.acquire import fetch_json
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    roster = ROOT / 'results/TEMPORAL_FILING_METADATA_V1.json'
    dest = ROOT / 'data/raw/temporal-financial-v1'
    dest.mkdir(parents=True, exist_ok=True)
    plan = {'issuer_inventory_sha256': sha256(roster), 'script_sha256': sha256(Path(__file__)),
            'acquirer_sha256': sha256(ROOT / 'src/volrisk/acquire.py')}
    plan_path = dest / 'plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Source plan changed. Use another version.')
    if not plan_path.exists():
        write_json(plan_path, plan)
    output = dest / 'receipt.json'
    if output.exists():
        raise FileExistsError('Preserve completed source receipt')
    agent = read_json(ROOT / '.local.json')['sec_user_agent']
    if '@' not in agent:
        raise ValueError('Identifying SEC contact required')
    sources = {}
    for row in read_json(roster)['issuer_metadata']:
        ticker, cik = row['symbol'], row['cik']
        url = f'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json'
        path = dest / f'{ticker}.json'
        payload = fetch_json(url, path, agent)
        info = read_json(path.with_suffix('.source.json'))
        digest = sha256(path)
        if int(payload['cik']) != cik or info['url'] != url or info['sha256'] != digest:
            raise ValueError(f'Mismatched accounting source: {ticker}')
        sources[ticker] = {'cik': cik, 'sha256': digest, 'retrieved_utc': info['retrieved_utc']}
        print(len(sources), ticker, flush=True)
    write_json(output, {'created_utc': utc_now(), 'plan': plan, 'sources': sources,
        'market_outcomes_2026_accessed': False,
        'scope': 'Issuer-bound SEC Company Facts inputs. Filter at calculation time by filing cutoff. No market prices or realized volatility.'})


if __name__ == '__main__':
    main()
