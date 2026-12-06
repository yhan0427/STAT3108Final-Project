import hashlib
import json

import pytest

from volrisk.temporal_sources import TemporalSources


def test_staged_reader_rejects_changed_bytes_and_wrong_issuer(tmp_path):
    securities = {'A': {'cik': 1, 'provider_symbol': 'A'}}
    (tmp_path / 'financial').mkdir()
    fact = tmp_path / 'financial/A.json'
    fact.write_text('{"cik": 1}')
    receipt = {'cutoff': '2025-12-31', 'securities': securities,
               'market': {'A': 'unused', 'SPY': 'unused'},
               'financial': {'A': hashlib.sha256(fact.read_bytes()).hexdigest()}}
    path = tmp_path / 'receipt.json'
    path.write_text(json.dumps(receipt))
    source = TemporalSources(tmp_path, '2025-12-31', securities)
    assert source.financial('A')['cik'] == 1
    fact.write_text('{"cik": 2}')
    with pytest.raises(ValueError, match='Changed financial snapshot'):
        source.financial('A')
    receipt['financial']['A'] = hashlib.sha256(fact.read_bytes()).hexdigest()
    path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match='issuer mismatch'):
        TemporalSources(tmp_path, '2025-12-31', securities).financial('A')
