"""Prediction-only reuse of the matched experiment; no estimator fitting methods."""
from pathlib import Path

import joblib
import numpy as np
import torch

from .dataset import MARKET_FEATURES
from .fundamentals_v3 import V3_FEATURES
from .io import read_json, sha256
from .models import VolatilityLSTM, Sequences, predict_network


TEXT_METADATA = ['text_age_days', 'text_log_tokens', 'text_available', 'newer_original_unavailable']


def frozen_inputs(panel, preprocessing, reduced=None):
    market = preprocessing['market'].transform(panel[MARKET_FEATURES])
    static = np.zeros((len(panel), 52), dtype=np.float32)
    static[:, :16] = preprocessing['financial'].transform(panel[V3_FEATURES], missing=True)
    if reduced is not None:
        ids = panel.text_document_id.to_numpy(dtype=int)
        valid = ids >= 0
        static[:, 16:20] = preprocessing['text_metadata'].transform(panel[TEXT_METADATA])
        if valid.any():
            if ids[valid].max() >= len(reduced):
                raise ValueError('Invalid transfer document coordinate')
            static[valid, 20:] = preprocessing['text_components'].transform(reduced[ids[valid]])
    return market, static


def frozen_predictions(root, market, static, indices, groups, expected_hashes):
    root = Path(root)
    parent = root / 'results/financial/multimodal-100-v1'
    age = root / 'results/financial/multimodal-age-v1'
    main = read_json(root / 'results/MULTIMODAL_100_AUDIT_V1.json')
    age_audit = read_json(root / 'results/MULTIMODAL_AGE_100_AUDIT_V1.json')
    preprocessing_path = parent / 'preprocessing.joblib'
    if sha256(preprocessing_path) != expected_hashes[str(preprocessing_path.relative_to(root))]:
        raise ValueError('Frozen preprocessing changed')
    preprocessing = joblib.load(preprocessing_path)
    cfg = main['registered_plan']['config']
    masks = {**main['registered_plan']['masks'], 'filing_age': age_audit['policy']['mask']}
    if static.shape != (len(market), 52) or len(indices) == 0:
        raise ValueError('Invalid transfer dimensions')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    output = {}
    for group in groups:
        directory = age if group == 'filing_age' else parent
        controlled = static * np.asarray(masks[group], dtype=np.float32)
        ridge = directory / f'Ridge_{group}.joblib'
        if sha256(ridge) != expected_hashes[str(ridge.relative_to(root))]:
            raise ValueError('Frozen Ridge changed')
        output[f'Ridge_{group}'] = np.exp(np.clip(joblib.load(ridge).predict(market, indices, static=controlled), -18, 5))
        members = []
        for seed in cfg['seeds']:
            path = directory / f'LSTM_{group}_{seed}.pt'
            if sha256(path) != expected_hashes[str(path.relative_to(root))]:
                raise ValueError('Frozen neural weights changed')
            model = VolatilityLSTM(market.shape[1], 52, cfg['lstm']['hidden_size'])
            model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            dataset = Sequences(market, controlled, np.zeros(len(market), dtype=np.float32), indices, 60)
            prediction = predict_network(model, dataset) * preprocessing['y_std'] + preprocessing['y_mean']
            members.append(np.exp(np.clip(prediction, -18, 5)))
        output[f'LSTM_{group}'] = np.mean(members, axis=0)
        calibration = age_audit['calibration'] if group == 'filing_age' else main['calibration']
        for name in [f'Ridge_{group}', f'LSTM_{group}']:
            output[name + '_calibrated'] = output[name] * calibration[name]
    return output
