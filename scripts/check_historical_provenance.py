"""Run versioned provenance checks on existing pre-2026 held-company panels."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.fundamentals_v3 import V3_FEATURES
from volrisk.holdout_provenance import validate_origin_provenance
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    destination = ROOT / 'results/HISTORICAL_PROVENANCE_CHECK_V1.json'
    if destination.exists():
        raise FileExistsError('Preserve completed provenance check')
    market = ROOT / 'data/raw/market/SPY.csv'
    dates = pd.to_datetime(pd.read_csv(market, usecols=['date'])['date'])
    if dates.max() >= pd.Timestamp('2026-01-01'):
        raise ValueError('Historical check refuses sealed market calendar')
    counts = {}
    for name in ['multimodal-100-v1', 'multimodal-transfer-20-v1']:
        folder = ROOT / 'data/processed' / name
        manifest = read_json(folder / 'manifest.json')
        for file in ['panel.pkl', 'documents.pkl']:
            if sha256(folder / file) != manifest['files'][file]:
                raise ValueError('Changed cached panel or document registry')
        panel, docs = pd.read_pickle(folder / 'panel.pkl'), pd.read_pickle(folder / 'documents.pkl')
        if panel.date.max() >= pd.Timestamp('2026-01-01') or pd.to_datetime(docs.filing_date).max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Historical check refuses 2026 inputs')
        subset = panel.loc[panel.role.eq('held_company') & panel.split.eq('test') & panel.context_ready].copy()
        ids = subset.text_document_id.to_numpy(dtype=int)
        if (ids < -1).any() or (ids >= len(docs)).any() or not np.array_equal(docs.document_id, np.arange(len(docs))):
            raise ValueError('Invalid document registry IDs')
        subset['text_filing_date'] = pd.NaT
        subset['text_issuer_id'] = None
        valid = ids >= 0
        subset.loc[valid, 'text_filing_date'] = pd.to_datetime(docs.iloc[ids[valid]].filing_date).to_numpy()
        subset.loc[valid, 'text_issuer_id'] = docs.iloc[ids[valid]].issuer_id.to_numpy()
        if not np.array_equal(valid, subset.text_available.eq(1)):
            raise ValueError('Text availability disagrees with document IDs')
        subset['financial_content_present'] = subset[V3_FEATURES[:-1]].notna().any(axis=1).astype(int)
        counts[name] = validate_origin_provenance(subset, dates)
    write_json(destination, {'checked_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'validator_sha256': sha256(ROOT / 'src/volrisk/holdout_provenance.py'),
        'calendar_sha256': sha256(market), 'cohorts': counts, 'market_outcomes_2026_accessed': False,
        'scope': 'Historical held-company rows from two cached, hash-verified panels; compare disclosure dates, usable text issuer/staleness and declared target windows against SPY calendar. Does not prove fact vintage, extraction quality, actual prices or 2026 readiness.'})
    print(counts)


if __name__ == '__main__':
    main()
