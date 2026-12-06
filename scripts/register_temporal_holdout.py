"""Freeze the approved temporal procedure before requesting held-period prices."""
from importlib.metadata import version
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, sha256, utc_now, write_json
from volrisk.temporal_covariates import candidate_calendar, load_candidate_covariates
from volrisk.temporal_registration import CONFIG, REGISTRATION, load_frozen_registration, required_files


def main():
    path = ROOT / REGISTRATION
    if path.exists():
        raise FileExistsError('Preserve the original registration')
    settings = read_json(ROOT / CONFIG)
    inventory = read_json(ROOT / settings['roster_source'])
    roster = inventory[settings['roster_key']]
    _, origins = candidate_calendar(settings)
    frame, _ = load_candidate_covariates(ROOT, settings, roster, origins)
    if len(frame) != 7144 or len(origins) != 188:
        raise ValueError('Unexpected candidate panel size')
    for name, digest in inventory['artifact_sha256'].items():
        if sha256(ROOT / name) != digest:
            raise ValueError(f'Original fitted artifact changed: {name}')
    identity = ROOT / 'results/TEMPORAL_SECURITY_COVERS_V1.json'
    covers = read_json(identity)['covers']
    providers = {r['ticker']: r['provider_symbol_candidate'] for r in covers}
    if len(covers) != 38 or set(providers) != {t for c in roster.values() for t in c}:
        raise ValueError('Incomplete candidate security cover checks')
    if any(t != s for t, s in providers.items()):
        raise ValueError('A changed vendor symbol needs an explicit pre-outcome continuity decision')
    files = required_files(ROOT, settings) | {str(Path(__file__).relative_to(ROOT)),
        'docs/TEMPORAL_SOURCE_PREFLIGHT.md', 'docs/FINAL_VALIDATION_CANDIDATE.md'}
    registration = {'status': 'frozen', 'registered_utc': utc_now(), 'planned_configuration': CONFIG,
        'authorization': 'User authorized opening once readiness checks pass, before registration.',
        'model_fitting': 'none', 'market_provider_symbols': {**providers, 'SPY': 'SPY'},
        'security_policy': 'Issuer cover pages bind the listed equity. Continue the same modeled share class through a documented one-for-one conversion or a subsidiary sale with continuing common equity. Require historical adjusted-return and complete feature overlap and the fixed calendar. Stop on identity ambiguity or a failed snapshot check. No ticker replacement, date-window change, stitching or tolerance adjustment after access.',
        'known_events': 'DDOG one-for-one common conversion, OXY/IP/YUM business transactions, META/SMCI preferred issuance, RVTY notes delisting and TTD committee-compliance notice reviewed before registration. Cover and event evidence is limited, with no independent provider continuity claim.',
        'environment': {'python': sys.version.split()[0], **{p: version(p) for p in
            ['pandas', 'numpy', 'scikit-learn', 'torch', 'joblib', 'yfinance']}},
        'sha256': {name: sha256(ROOT / name) for name in sorted(files)}}
    write_json(path, registration)
    load_frozen_registration(ROOT)
    print('Registered', len(files), 'pinned inputs before market access.')


if __name__ == '__main__':
    main()
