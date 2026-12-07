"""Run a separately authorized and registered numerical-tolerance sensitivity."""
from io import BytesIO
from pathlib import Path
import hashlib
import json
import sys
from tempfile import NamedTemporaryFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from run_temporal_holdout import GROUPS, summarize
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_covariates import candidate_calendar, load_candidate_covariates
from volrisk.temporal_inference import attach_temporal_targets, predict_temporal_cohorts
from volrisk.temporal_registration import load_frozen_registration
from volrisk.temporal_supplemental import FEATURE_LIMITS, verify_supplemental_snapshot

AMENDMENT = 'config/temporal-2026-supplemental-registration.json'
STOPPED = 'results/TEMPORAL_2026_SNAPSHOT_STOP_V1.json'


def main():
    amendment_path = ROOT / AMENDMENT
    if not amendment_path.exists():
        raise ValueError('Supplemental evaluation has no separately authorized registration')
    amendment = read_json(amendment_path)
    if amendment.get('status') != 'authorized_frozen':
        raise ValueError('Supplemental evaluation has no separately authorized registration')
    original_path, original, settings = load_frozen_registration(ROOT)
    paths = ['scripts/run_temporal_supplemental.py', 'src/volrisk/temporal_supplemental.py', STOPPED,
             'docs/TEMPORAL_SUPPLEMENTAL_PROPOSAL.md']
    if (amendment['original_registration_sha256'] != sha256(original_path)
            or amendment['feature_limits'] != FEATURE_LIMITS or amendment['return_limit'] != 2e-6
            or set(amendment['sha256']) != set(paths)):
        raise ValueError('Supplemental registration disagrees with its reviewed scope')
    for name in paths:
        if sha256(ROOT / name) != amendment['sha256'][name]:
            raise ValueError('Supplemental evidence or source changed')
    output = ROOT / 'results/TEMPORAL_2026_SUPPLEMENTAL_V1.json'
    started = ROOT / 'results/TEMPORAL_2026_SUPPLEMENTAL_STARTED_V1.json'
    if output.exists() or started.exists():
        raise FileExistsError('Preserve prior supplemental execution; audit it before any retry')
    stopped = read_json(ROOT / STOPPED)
    if stopped['registration_sha256'] != sha256(original_path) or stopped['market_outcomes_2026_scored']:
        raise ValueError('Unexpected original evaluation status')
    snapshot = ROOT / 'data/raw/temporal-2026-market/v1'
    for symbol, entry in stopped['per_symbol'].items():
        if sha256(snapshot / f'{symbol}.csv') != entry['staged_sha256']:
            raise ValueError('Staged source differs from the stopped snapshot')
    inventory = read_json(ROOT / settings['roster_source'])
    roster = inventory[settings['roster_key']]
    schedule, origins = candidate_calendar(settings)
    covariates, vectors = load_candidate_covariates(ROOT, settings, roster, origins)
    historical = ROOT / 'data/raw/market'
    old_calendar = pd.DatetimeIndex(pd.read_csv(historical / 'SPY.csv', usecols=['date'], parse_dates=['date']).date)
    calendar = old_calendar.append(schedule)
    symbols = sorted(original['market_provider_symbols'])
    if set(symbols) != set(stopped['per_symbol']):
        raise ValueError('Vendor snapshot roster differs')
    validated = verify_supplemental_snapshot(snapshot, historical, symbols, calendar, schedule[-1])

    def market(symbol):
        raw = (snapshot / f'{symbol}.csv').read_bytes()
        if hashlib.sha256(raw).hexdigest() != validated[symbol]['sha256']:
            raise ValueError('Price bytes changed after the snapshot check')
        return pd.read_csv(BytesIO(raw), parse_dates=['date']).set_index('date')

    spells = {cohort: read_json(ROOT / name)['spells'] for cohort, name in settings['entity_policies'].items()}
    models = read_json(ROOT / settings['model_inventory'])['frozen_models']
    forecasts = predict_temporal_cohorts(ROOT, market, spells, roster, origins, covariates, vectors, GROUPS, models)
    with started.open('x') as receipt:
        json.dump({'started_utc': utc_now(), 'separate_registration_sha256': sha256(amendment_path),
                   'original_registration_sha256': sha256(original_path),
                   'status': 'started_before_target_construction'}, receipt, indent=2)
        receipt.write('\n')
    evaluated = attach_temporal_targets(forecasts, market, origins, schedule[-1], calendar)
    price = pd.DataFrame({symbol: market(symbol).adj_close for symbol in symbols})
    contrasts, scores, portfolios = summarize(settings, evaluated, price)
    result = {'completed_utc': utc_now(), 'separate_registration_sha256': sha256(amendment_path),
        'original_registration_sha256': sha256(original_path), 'snapshot_checks': validated,
        'forecasts_evaluated': sum(map(len, evaluated.values())), 'forecast_scores': scores,
        'contrasts': contrasts, 'portfolio_scores': portfolios,
        'scope': 'Supplemental evaluation with source tolerances amended after the original snapshot failure and before held-period scores. Original frozen study stopped. Models, sample, outcome window and decisions remained fixed.'}
    with NamedTemporaryFile(dir=output.parent, prefix=f'.{output.name}.', delete=False) as handle:
        temporary = Path(handle.name)
    try:
        write_json(temporary, result)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
