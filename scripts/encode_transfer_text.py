"""Frozen stateless encoding for additional held companies; never refit PCA or models."""
from pathlib import Path
import argparse
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from embed_finbert_pilot import encode
from volrisk.io import read_json, write_json, sha256, utc_now


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow', action='store_true')
    args = parser.parse_args()
    corpus_dir = ROOT / 'data/processed/text-transfer-20-v1'
    cfg_path = ROOT / 'config/finbert-v1.json'
    cfg = read_json(cfg_path)
    model_dir = ROOT / f"data/models/finbert-{cfg['revision'][:7]}"
    parent = read_json(ROOT / 'data/processed/finbert-corpus-100-v1/plan.json')
    artifacts = {p.name: sha256(p) for p in model_dir.iterdir() if p.is_file()}
    if artifacts != parent['model_artifacts']:
        raise ValueError('Parent FinBERT artifacts changed')
    destination = ROOT / 'data/processed/finbert-transfer-20-v1'
    destination.mkdir(parents=True, exist_ok=True)
    plan = {'config_sha256': sha256(cfg_path), 'corpus_plan_sha256': sha256(corpus_dir / 'plan.json'),
        'parent_encoder_plan_sha256': sha256(ROOT / 'data/processed/finbert-corpus-100-v1/plan.json'),
        'source_sha256': sha256(Path(__file__)), 'pooling_sha256': sha256(ROOT / 'src/volrisk/text_embeddings.py'),
        'encoding_backend_sha256': sha256(ROOT / 'scripts/embed_finbert_pilot.py'),
        'model_artifacts': artifacts, 'batch_size': 4, 'threads': 4, 'device': 'cpu',
        'scope': 'Frozen encoding only; no PCA fit,forecast training,calibration or2026price access. Flagged documents wait for explicit quality decisions; ordinary encoding is not approval for forecasting.'}
    path = destination / 'plan.json'
    if path.exists() and read_json(path) != plan:
        raise ValueError('Transfer encoder contract changed')
    write_json(path, plan)
    torch.set_num_threads(4)
    torch.manual_seed(7)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True,
        trust_remote_code=False, use_safetensors=True)
    model.requires_grad_(False)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    while True:
        corpus = read_json(corpus_dir / 'manifest.json')
        collection = read_json(ROOT / 'results/TEXT_TRANSFER_20_AUDIT_V1.json')
        review_path = ROOT / 'results/TEXT_TRANSFER_REVIEW_20_V1.json'
        decisions = {r['accession']: r['decision'] for r in read_json(review_path)['documents']} if review_path.exists() else {}
        candidates = [r for r in corpus['documents'] if r['status'] == 'candidate_needs_review']
        ledger, blocked = [], []
        for row in candidates:
            if row['filing_date'] > '2025-12-31':
                raise ValueError('Disallowed disclosure')
            if decisions.get(row['accession']) == 'exclude' or (row.get('quality_flags') and decisions.get(row['accession']) != 'accept'):
                blocked.append(row['accession'])
                continue
            text = ROOT / row['text_path']
            if sha256(text) != row['text_sha256']:
                raise ValueError('Changed transfer source')
            output = destination / f"{row['accession']}.npz"
            metadata = output.with_suffix('.json')
            if output.exists():
                record = read_json(metadata)
                if sha256(output) != record['embedding_sha256'] or record['text_sha256'] != row['text_sha256']:
                    raise ValueError('Changed cached transfer embedding')
            else:
                vector, probabilities, details = encode(text.read_text(), tokenizer, model, 4)
                if vector.shape != (768,) or not np.isfinite(vector).all():
                    raise ValueError('Invalid frozen representation')
                np.savez(output, embedding=vector, sentiment_probabilities=probabilities)
                record = {k: row[k] for k in ['ticker', 'cik', 'issuer_id', 'role', 'sector', 'accession', 'filing_date', 'report_period', 'text_path', 'text_sha256', 'document_sha256', 'quality_flags']}
                record.update(details, embedding_path=str(output.relative_to(ROOT)), embedding_sha256=sha256(output), encoder_revision=cfg['revision'])
                write_json(metadata, record)
                print('ENCODED', row['ticker'], row['accession'], len(ledger) + 1, flush=True)
            ledger.append(record)
        write_json(destination / 'manifest.json', {'plan': plan, 'documents': ledger, 'blocked': blocked})
        write_json(ROOT / 'results/FINBERT_TRANSFER_20_V1.json', {'updated_utc': utc_now(),
            'documents_computed': len(ledger), 'candidate_documents': len(candidates), 'blocked_by_review': len(blocked),
            'collection_complete': collection['complete'], 'local_manifest_sha256': sha256(destination / 'manifest.json'),
            'parent_encoder_plan_sha256': plan['parent_encoder_plan_sha256'], 'pca_fitted': False,
            'forecast_models_fitted': False, 'market_outcomes_2026_accessed': False})
        if not args.follow or collection['complete']:
            print('QUEUE EXHAUSTED', len(ledger), 'blocked', len(blocked), flush=True)
            break
        time.sleep(10)


if __name__ == '__main__':
    main()
