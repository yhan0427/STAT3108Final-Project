"""Shared source inventory for the candidate temporal acquisition and scoring."""
from pathlib import Path

from .io import read_json, sha256

CONFIG = 'config/temporal-2026-candidate-v2.json'
REGISTRATION = 'config/temporal-2026-registration.json'

CORE = {
    CONFIG, 'requirements-lock.txt', 'requirements-foundation-lock.txt',
    'config/full-cohort-v1.csv', 'config/finbert-v1.json', 'config/mda-extractor-v6.json',
    'results/TEMPORAL_SECURITY_COVERS_V1.json', 'results/TEMPORAL_FILING_METADATA_V1.json',
    'results/TEMPORAL_FILING_REVIEW_V1.json', 'results/TEMPORAL_2026_FINANCIAL_INPUTS_V1.json',
    'results/TEMPORAL_TEXT_INPUTS_V1.json', 'results/TEMPORAL_INFERENCE_REHEARSAL_V1.json',
    'results/MULTIMODAL_100_AUDIT_V1.json', 'results/MULTIMODAL_AGE_100_AUDIT_V1.json',
    'data/processed/temporal-filings-v1/manifest.json',
    'data/processed/temporal-filings-v1/structured_features.csv',
    'data/processed/temporal-text-inputs-v1/origins.csv',
    'data/processed/temporal-text-inputs-v1/reduced.npy',
    'data/processed/temporal-finbert-v1/receipt.json',
    'data/raw/temporal-financial-v1/receipt.json',
    'scripts/acquire_temporal_market.py', 'scripts/run_temporal_holdout.py',
    'scripts/collect_temporal_companyfacts.py', 'scripts/collect_temporal_filings.py',
    'scripts/encode_temporal_filings.py', 'scripts/stage_temporal_text_features.py',
    'scripts/rehearse_temporal_2026_financial_inputs.py', 'scripts/audit_temporal_security_covers.py',
    'src/volrisk/acquire.py', 'src/volrisk/aligned.py', 'src/volrisk/dataset.py',
    'src/volrisk/entity_spells.py', 'src/volrisk/filings.py', 'src/volrisk/fundamentals.py',
    'src/volrisk/fundamentals_v3.py', 'src/volrisk/holdout_scoring.py', 'src/volrisk/io.py',
    'src/volrisk/mda.py', 'src/volrisk/metrics.py', 'src/volrisk/models.py',
    'src/volrisk/panel_bootstrap.py', 'src/volrisk/portfolio.py', 'src/volrisk/snapshot_checks.py',
    'src/volrisk/stream_ridge.py', 'src/volrisk/temporal.py', 'src/volrisk/temporal_covariates.py',
    'src/volrisk/temporal_financials.py', 'src/volrisk/temporal_inference.py', 'src/volrisk/temporal_market.py',
    'src/volrisk/temporal_registration.py', 'src/volrisk/temporal_snapshot.py',
    'src/volrisk/temporal_text.py', 'src/volrisk/text_embeddings.py', 'src/volrisk/transfer.py',
}


def required_files(root, settings):
    root = Path(root)
    inventory = read_json(root / settings['roster_source'])
    roster = inventory[settings['roster_key']]
    symbols = {ticker for tickers in roster.values() for ticker in tickers} | {'SPY'}
    portfolio = settings['portfolio']
    return CORE | {
        settings['roster_source'], settings['model_inventory'], *settings['entity_policies'].values(),
        portfolio['original_audit'], portfolio['transfer_audit'], portfolio['supplemental_age_controls'],
        *inventory['artifact_sha256'], *(f'data/raw/market/{symbol}.csv' for symbol in symbols),
    }


def load_frozen_registration(root):
    """Verify one complete frozen input inventory before accessing candidate prices."""
    root = Path(root)
    path = root / REGISTRATION
    registration = read_json(path)
    if registration['status'] != 'frozen' or registration['planned_configuration'] != CONFIG:
        raise ValueError('Temporal input access requires a frozen registration')
    pinned = registration['sha256']
    if pinned.get(CONFIG) != sha256(root / CONFIG):
        raise ValueError('Registered configuration changed')
    settings = read_json(root / CONFIG)
    missing = required_files(root, settings) - set(pinned)
    if missing:
        raise ValueError('Incomplete registration: ' + ', '.join(sorted(missing)))
    for name, expected in pinned.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha256(root / name) != expected:
            raise ValueError(f'Frozen input changed or invalid: {name}')
    roster_source = read_json(root / settings['roster_source'])
    roster = roster_source[settings['roster_key']]
    symbols = {ticker for tickers in roster.values() for ticker in tickers}
    covers = read_json(root / 'results/TEMPORAL_SECURITY_COVERS_V1.json')['covers']
    providers = {entry['ticker']: entry['provider_symbol_candidate'] for entry in covers}
    if len(covers) != len(symbols) or set(providers) != symbols:
        raise ValueError('Security cover evidence does not match the fixed roster')
    if registration['market_provider_symbols'] != {**providers, 'SPY': 'SPY'}:
        raise ValueError('Registered provider mapping disagrees with its reference evidence')
    return path, registration, settings
