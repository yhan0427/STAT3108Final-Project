"""Score new-company transfer with frozen parent weights, scalers, PCA and calibration."""
from pathlib import Path
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now
from volrisk.metrics import forecast_metrics, qlike, block_bootstrap
from volrisk.transfer import frozen_inputs, frozen_predictions


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--register-only',action='store_true')
    args=parser.parse_args()
    policy_path = ROOT / 'config/multimodal-transfer-20-v1.json'
    policy = read_json(policy_path)
    for path, expected in policy['frozen_models'].items():
        if sha256(ROOT / path) != expected:
            raise ValueError('Frozen parent estimator/preprocessing changed')
    for name, key in [('MULTIMODAL_100_AUDIT_V1.json', 'parent_main_audit_sha256'),
                      ('MULTIMODAL_AGE_100_AUDIT_V1.json', 'parent_age_audit_sha256')]:
        if sha256(ROOT / 'results' / name) != policy[key]:
            raise ValueError('Parent calibration or specification changed')
    main_audit = read_json(ROOT / 'results/MULTIMODAL_100_AUDIT_V1.json')
    for module, expected in main_audit['registered_plan']['implementation_hashes'].items():
        if sha256(ROOT / f'src/volrisk/{module}.py') != expected:
            raise ValueError('Frozen estimator/metric implementation changed')
    data_dir = ROOT / 'data/processed/multimodal-transfer-20-v1'
    manifest = read_json(data_dir / 'manifest.json')
    for name, expected in manifest['files'].items():
        if sha256(data_dir / name) != expected:
            raise ValueError('Changed transfer feature artifact')
    if manifest['fitted_anything'] or manifest['parent_pca_sha256'] != policy['pca_sha256']:
        raise ValueError('Unfrozen transfer representation')
    panel = pd.read_pickle(data_dir / 'panel.pkl')
    documents = pd.read_pickle(data_dir / 'documents.pkl')
    matrices = np.load(data_dir / 'document_vectors.npz')
    if panel.date.max() >= pd.Timestamp('2026-01-01') or not panel.role.eq('held_company').all():
        raise ValueError('Sealed data or wrong company role')
    old = pd.read_csv(ROOT / 'config/multimodal-100-v1.csv')
    if set(old.ticker) & set(panel.ticker):
        raise ValueError('Transfer cohort overlaps original multimodal cohort')
    indices = panel.index[panel.split.isin(['validation', 'test']) & panel.context_ready.eq(True)].to_numpy()
    if not np.array_equal(panel.loc[indices, 'ticker'], panel.loc[indices - 59, 'ticker']):
        raise ValueError('Cross-company context')
    ids = panel.text_document_id.to_numpy(dtype=int)
    valid = ids >= 0
    referenced = documents.iloc[ids[valid]].reset_index(drop=True)
    origins = panel.loc[valid].reset_index(drop=True)
    age = (origins.date - pd.to_datetime(referenced.filing_date)).dt.days
    if not age.between(1, 550).all() or not np.array_equal(referenced.issuer_id, origins.issuer_id):
        raise ValueError('Future/stale/cross-company document assignment')
    destination = ROOT / 'results/financial/transfer-20-v1'
    destination.mkdir(parents=True, exist_ok=True)
    if (destination / 'COMPLETED.json').exists():
        raise FileExistsError('Preserve completed transfer evaluation')
    plan = {'source_sha256': sha256(Path(__file__)), 'policy_sha256': sha256(policy_path),
        'data_manifest_sha256': sha256(data_dir / 'manifest.json'),
        'transfer_module_sha256': sha256(ROOT / 'src/volrisk/transfer.py'),
        'fitting': 'None; every estimator,transform and calibration reused unchanged',
        'market_outcomes_2026_accessed': False}
    plan_path = destination / 'registered_plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Transfer evaluation contract changed')
    write_json(plan_path, plan)
    if args.register_only:
        print('Registered transfer evaluation; no forecasts or scores generated',flush=True)
        return
    preprocessing = joblib.load(ROOT / 'results/financial/multimodal-100-v1/preprocessing.joblib')
    market, static = frozen_inputs(panel, preprocessing, matrices['reduced'])
    groups = list(main_audit['registered_plan']['masks']) + ['filing_age']
    predictions = frozen_predictions(ROOT, market, static, indices, groups, policy['frozen_models'])
    base = panel.loc[indices, ['date', 'ticker', 'sector', 'role', 'split', 'target', 'target_end', 'rv20', 'text_available']].copy()
    base['date'] = base.date.dt.strftime('%Y-%m-%d')
    for name, values in predictions.items():
        base[name] = values
    cached = pd.read_csv(ROOT / 'results/financial/transfer-controls-20-v1/predictions.csv')
    aligned = base[['date', 'ticker', *predictions]].merge(cached, on=['date', 'ticker'], suffixes=('', '_cached'), validate='one_to_one')
    errors = {name: float(np.max(np.abs(aligned[name] - aligned[name + '_cached'])))
              for name in predictions if name in cached}
    if len(aligned) != len(base) or max(errors.values()) > 2e-6:
        raise ValueError('Early frozen controls do not reconcile')
    base['Persistence'] = base.rv20
    base['Persistence_calibrated'] = base.Persistence * main_audit['calibration']['Persistence']
    models = ['Persistence', 'Persistence_calibrated', *predictions]
    base.to_csv(destination / 'predictions.csv', index=False)
    evaluation = base.loc[base.split.eq('test')]
    scores, periods, companies, intervals = [], [], [], {}
    for name in models:
        scores.append({'model': name, 'companies': evaluation.ticker.nunique(),
                       **forecast_metrics(evaluation.target, evaluation[name], evaluation.Persistence)})
        for year, part in evaluation.groupby(evaluation.date.str[:4]):
            periods.append({'model': name, 'year': year, **forecast_metrics(part.target, part[name], part.Persistence)})
        for ticker, part in evaluation.groupby('ticker'):
            companies.append({'model': name, 'ticker': ticker, 'sector': part.sector.iloc[0],
                              **forecast_metrics(part.target, part[name], part.Persistence)})
    for backbone in ['Ridge', 'LSTM']:
        for suffix in ['', '_calibrated']:
            for comparison in policy['primary']:
                a, b = comparison.split('-minus-')
                first, second = f'{backbone}_{a}{suffix}', f'{backbone}_{b}{suffix}'
                daily = pd.DataFrame({'date': evaluation.date, 'difference': qlike(evaluation.target, evaluation[first]) - qlike(evaluation.target, evaluation[second])}).groupby('date').difference.mean()
                intervals[first + '-minus-' + second] = {str(n): block_bootstrap(daily, n, 1000) for n in [20, 60]}
    pd.DataFrame(scores).to_csv(ROOT / 'results/MULTIMODAL_TRANSFER_20_V1.csv', index=False)
    pd.DataFrame(periods).to_csv(ROOT / 'results/MULTIMODAL_TRANSFER_PERIODS_20_V1.csv', index=False)
    pd.DataFrame(companies).to_csv(ROOT / 'results/MULTIMODAL_TRANSFER_COMPANIES_20_V1.csv', index=False)
    write_json(ROOT / 'results/MULTIMODAL_TRANSFER_AUDIT_20_V1.json', {'completed_utc': utc_now(),
        'plan': plan, 'companies': evaluation.ticker.nunique(), 'evaluation_origins': len(evaluation),
        'text_available_fraction': float(evaluation.text_available.mean()),
        'early_control_max_difference': max(errors.values()), 'past_only_document_assignments_checked': int(valid.sum()),
        'paired_intervals': intervals, 'predictions_sha256': sha256(destination / 'predictions.csv'),
        'fitted_anything': False, 'calibrated_on_transfer_companies': False,
        'market_outcomes_2026_accessed': False})
    write_json(destination / 'COMPLETED.json', {'completed_utc': utc_now()})
    print(pd.DataFrame(scores).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
