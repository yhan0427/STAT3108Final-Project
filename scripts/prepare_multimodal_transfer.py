"""Freeze additional held issuers for prediction-only company transfer, not refitting."""
from pathlib import Path
from math import floor
import hashlib
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now


def main():
    path = ROOT / 'config/multimodal-transfer-20-v1.csv'
    if path.exists():
        raise FileExistsError('Preserve transfer selection')
    parent = ROOT / 'config/full-cohort-v1.csv'
    previous = ROOT / 'config/multimodal-100-v1.csv'
    roster = pd.read_csv(parent)
    seen = pd.read_csv(previous)
    data_path = ROOT / 'data/processed/financial-entity-v1/panel.pkl'
    panel = pd.read_pickle(data_path)
    pool = roster.loc[roster.ticker.isin(panel.ticker) & roster.role.eq('held_company')
                      & ~roster.ticker.isin(seen.ticker) & ~roster.prior_development.astype(bool)].copy()
    sizes = pool.groupby('sector').size().to_dict()
    raw = {s: (20 - len(sizes)) * n / len(pool) for s, n in sizes.items()}
    quotas = {s: 1 + floor(raw[s]) for s in sizes}
    for sector in sorted(sizes, key=lambda s: (-(raw[s] - floor(raw[s])), s))[:20 - sum(quotas.values())]:
        quotas[sector] += 1
    pool['sample_rank'] = pool.issuer_id.map(lambda x: hashlib.sha256(('multimodal-transfer-20-v1:' + x).encode()).hexdigest())
    cohort = pd.concat([pool.loc[pool.sector.eq(s)].sort_values('sample_rank').head(n) for s, n in sorted(quotas.items())])
    if len(cohort) != 20 or cohort.issuer_id.nunique() != 20 or set(cohort.ticker) & set(seen.ticker):
        raise ValueError('Invalid transfer selection')
    cohort.to_csv(path, index=False)
    frozen_dir = ROOT / 'results/financial/multimodal-100-v1'
    model_paths = [frozen_dir / 'preprocessing.joblib',
        *sorted(frozen_dir.glob('LSTM_*.pt')), *sorted(frozen_dir.glob('Ridge_*.joblib'))]
    age_dir = ROOT / 'results/financial/multimodal-age-v1'
    model_paths += sorted(age_dir.glob('LSTM_*.pt')) + sorted(age_dir.glob('Ridge_*.joblib'))
    config = {'registered_utc': utc_now(), 'roster_sha256': sha256(path), 'source_sha256': sha256(Path(__file__)),
        'parent_roster_sha256': sha256(parent), 'excluded_previous_cohort_sha256': sha256(previous),
        'parent_entity_panel_sha256': sha256(data_path), 'eligible_pool': len(pool),
        'selection': '20 retained nonfinancial held-role issuers outside the100-issuer text study and original preliminary development sample. Minimumone per sector,proportional largest remainder quotas,alphabetical ties and fixed issuer SHA. No text-availability,forecast-loss or target-based filter/replacement.',
        'sector_quotas': quotas,
        'frozen_models': {str(p.relative_to(ROOT)): sha256(p) for p in model_paths},
        'pca_sha256': sha256(ROOT / 'data/processed/multimodal-100-v1/training_document_pca.joblib'),
        'parent_main_audit_sha256': sha256(ROOT / 'results/MULTIMODAL_100_AUDIT_V1.json'),
        'parent_age_audit_sha256': sha256(ROOT / 'results/MULTIMODAL_AGE_100_AUDIT_V1.json'),
        'fitting': 'NONE. Use frozen80-company model weights,imputation/clipping/scaling,target transformation,PCA,and non-held validation calibration. Additional companies cannot fit or select anything.',
        'documents': 'Original10-Ks2013-2025; same frozen v6 parser,strict filing-date joins,550-day staleness and documented identity guard. Never delete a company for missing text.',
        'quality_protocol': 'Review every candidate that could supply a valid2022-2025 text input (filing>=2020) plus all flagged older candidates. Check formal auditor contamination and embedded standalone Item7A. Older documents cannot have valid550day content in2022+,but retain filing-age/token-length metadata. No source/encoder changes based on forecast outcomes.',
        'primary': ['financial-minus-filing_age','text-minus-text_control','all-minus-financial_text_control','all-minus-market'],
        'reporting': 'Same raw/calibrated procedure metrics,years,company diagnostics and20/60whole-date intervals. Report eligibility and all missingness,with no substitution.',
        'scope': 'Company transfer beyond this multimodal cohort,using already-inspected calendar periods. These firms were previously in full-market development; not wholly untouched equities or fresh temporal confirmation.',
        'market_outcomes_2026_accessed': False}
    write_json(path.with_suffix('.json'), config)
    print(cohort[['ticker', 'sector']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
