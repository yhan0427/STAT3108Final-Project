"""Read one validated temporal input bundle without splicing source vintages."""
from io import BytesIO
from pathlib import Path
import hashlib
import json

import pandas as pd

from .io import read_json


class TemporalSources:
    """Bind market and accounting bytes to the same receipt and issuer roster."""

    def __init__(self, directory, cutoff, securities):
        self.directory = Path(directory).resolve()
        self.receipt = read_json(self.directory / 'receipt.json')
        self.cutoff = pd.Timestamp(cutoff)
        self.securities = securities
        if self.receipt['cutoff'] != self.cutoff.date().isoformat():
            raise ValueError('Snapshot cutoff differs from evaluation cutoff')
        if self.receipt['securities'] != securities:
            raise ValueError('Snapshot issuer or security roster changed')
        if set(self.receipt['market']) != (set(securities) | {'SPY'}):
            raise ValueError('Missing or unexpected market source')
        if set(self.receipt['financial']) != set(securities):
            raise ValueError('Missing or unexpected accounting source')

    def _read(self, category, symbol, extension):
        path = self.directory / category / f'{symbol}.{extension}'
        if path.resolve() != path:
            raise ValueError('Source must be a file in its own snapshot')
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != self.receipt[category][symbol]:
            raise ValueError(f'Changed {category} snapshot for {symbol}')
        return content

    def market(self, symbol):
        frame = pd.read_csv(BytesIO(self._read('market', symbol, 'csv')),
                            parse_dates=['date']).set_index('date')
        dates = frame.index
        if (frame.empty or dates.hasnans or dates.has_duplicates or
                not dates.is_monotonic_increasing or dates[-1] != self.cutoff):
            raise ValueError(f'Market snapshot date boundary failed for {symbol}')
        return frame

    def financial(self, symbol):
        payload = json.loads(self._read('financial', symbol, 'json'))
        if int(payload['cik']) != self.securities[symbol]['cik']:
            raise ValueError(f'Financial snapshot issuer mismatch for {symbol}')
        return payload
