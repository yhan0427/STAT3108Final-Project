"""Align the staged 2026 accounting inputs against scheduled dates without market data."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_financials import build_temporal_financials


def main():
    output = ROOT / 'results/TEMPORAL_2026_FINANCIAL_INPUTS_V1.json'
    if output.exists():
        raise FileExistsError('Preserve completed input audit')
    source_dir = ROOT / 'data/raw/temporal-financial-v1'
    receipt_path = source_dir / 'receipt.json'
    receipt = read_json(receipt_path)
    config = ROOT / 'config/temporal-2026-candidate-v2.json'
    plan = read_json(config)
    calendar = plan['reference_calendar']
    dates = pd.bdate_range(plan['evaluation_start'], plan['outcome_cutoff_inclusive']).difference(
        pd.DatetimeIndex(calendar['expected_closed_dates_through_cutoff']))
    origins = dates[:-(plan['target_horizon_sessions'] + plan['execution_lag_sessions'])]
    if (len(dates) != calendar['scheduled_sessions_through_cutoff'] or
            origins[-1].date().isoformat() != calendar['last_scheduled_origin']):
        raise ValueError('Candidate calendar changed')
    rosters = read_json(ROOT / plan['roster_source'])[plan['roster_key']]
    if set(receipt['sources']) != {ticker for cohort in rosters.values() for ticker in cohort}:
        raise ValueError('Accounting receipt does not cover the fixed roster')
    summaries, frames = {}, []
    for name, tickers in rosters.items():
        spells = read_json(ROOT / plan['entity_policies'][name])['spells']
        for ticker in tickers:
            entry = receipt['sources'][ticker]
            file = source_dir / f'{ticker}.json'
            if sha256(file) != entry['sha256']:
                raise ValueError(f'Changed Company Facts for {ticker}')
            features = build_temporal_financials(read_json(file), origins, cik=entry['cik'],
                cutoff=origins[-1], entity_start=spells.get(ticker, {}).get('start'))
            if np.isinf(features[V3_FEATURES].to_numpy()).any():
                raise ValueError(f'Infinite feature for {ticker}')
            summaries[ticker] = {'cohort': name, 'origins': len(features),
                'origins_with_filing': int(features.filing_date.notna().sum()),
                'available_by_feature': features[V3_FEATURES].notna().sum().to_dict()}
            frames.append(features.assign(cohort=name, ticker=ticker))
        print(name, 'prepared', len(tickers), 'issuers', flush=True)
    panel = ROOT / 'data/processed/temporal-filings-v1/structured_features.csv'
    if panel.exists():
        raise FileExistsError('Preserve compiled input panel')
    pd.concat(frames, ignore_index=True).to_csv(panel, index=False)
    write_json(output, {'checked_utc': utc_now(), 'script_sha256': sha256(Path(__file__)),
        'candidate_config_sha256': sha256(config), 'receipt_sha256': sha256(receipt_path),
        'structured_features_sha256': sha256(panel), 'issuers': len(summaries), 'origins_per_issuer': len(origins),
        'coverage': summaries, 'market_outcomes_2026_accessed': False,
        'scope': 'Calendar-based accounting inputs only. No market session or security continuity certification, 2026 price, label, model fitting or forecast evaluation.'})


if __name__ == '__main__':
    main()
