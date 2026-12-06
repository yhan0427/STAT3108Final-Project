"""Encode only reviewed candidate 10-K sections with the frozen FinBERT assets."""
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embed_finbert_pilot import encode
from volrisk.io import read_json, sha256, utc_now, write_json


def main():
    directory = ROOT / 'data/processed/temporal-filings-v1'
    manifest = directory / 'manifest.json'
    review = ROOT / 'results/TEMPORAL_FILING_REVIEW_V1.json'
    decisions = read_json(review)
    if not decisions['review_complete'] or decisions['manifest_sha256'] != sha256(manifest):
        raise ValueError('A complete review bound to this collection is required')
    documents = read_json(manifest)['documents']
    ledger = {row['accession']: row for row in decisions['decisions']}
    if set(ledger) != {row['accession'] for row in documents} or len(ledger) != len(documents):
        raise ValueError('Review does not cover the collected documents')
    approved = []
    for row in documents:
        decision = ledger[row['accession']]
        if decision['decision'] not in {'accept', 'exclude', 'abstain'}:
            raise ValueError('Unknown filing decision')
        if decision['decision'] == 'accept':
            source = directory / f"{row['accession']}.text"
            if sha256(source) != row['text_sha256'] or decision['text_sha256'] != row['text_sha256']:
                raise ValueError('Accepted text does not match review')
            approved.append((row, source))
    if not approved:
        raise ValueError('No reviewed candidates')
    cfg = read_json(ROOT / 'config/finbert-v1.json')
    model_path = ROOT / f"data/models/finbert-{cfg['revision'][:7]}"
    model_artifacts = {p.name: sha256(p) for p in model_path.iterdir() if p.is_file()}
    if model_artifacts != read_json(ROOT / 'data/processed/finbert-corpus-100-v1/plan.json')['model_artifacts']:
        raise ValueError('Frozen model assets changed')
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).eval()
    destination = ROOT / 'data/processed/temporal-finbert-v1'
    destination.mkdir(parents=True, exist_ok=True)
    plan = {'review_sha256': sha256(review), 'script_sha256': sha256(Path(__file__)),
        'pooling_sha256': sha256(ROOT / 'src/volrisk/text_embeddings.py'),
        'encoder_sha256': sha256(ROOT / 'scripts/embed_finbert_pilot.py'), 'model_artifacts': model_artifacts}
    plan_path = destination / 'plan.json'
    if plan_path.exists() and read_json(plan_path) != plan:
        raise ValueError('Encoder plan changed')
    if not plan_path.exists():
        write_json(plan_path, plan)
    receipt = destination / 'receipt.json'
    if receipt.exists():
        raise FileExistsError('Preserve completed encoding')
    encoded = []
    for row, source in approved:
        accession = row['accession']
        path = destination / f'{accession}.npy'
        meta = path.with_suffix('.json')
        if meta.exists():
            record = read_json(meta)
            if (record['embedding_sha256'] != sha256(path) or record['text_sha256'] != row['text_sha256']):
                raise ValueError('Cached encoding changed')
        else:
            vector, _, info = encode(source.read_text(), tokenizer, model, 4)
            if vector.shape != (768,) or not np.isfinite(vector).all():
                raise ValueError('Invalid FinBERT representation')
            np.save(path, vector)
            record = {'accession': accession, 'cik': row['cik'], 'ticker': row['ticker'],
                'filing_date': row['filing_date'], 'report_period': row['report_period'],
                'embedding_sha256': sha256(path), 'text_sha256': row['text_sha256'], **info}
            write_json(meta, record)
        encoded.append(record)
        print(len(encoded), row['ticker'], flush=True)
    write_json(receipt, {'created_utc': utc_now(), 'plan': plan, 'documents': encoded,
        'market_outcomes_2026_accessed': False})


if __name__ == '__main__':
    main()
