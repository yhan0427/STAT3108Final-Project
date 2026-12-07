"""Measure the offline claim extractor against hand-labeled sentences.

A predicted claim counts as correct when metric, fiscal year and value (after unit conversion) all match a
labeled claim in the same sentence. Writes results/FACTCHECK_EXTRACTOR_V1.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from volrisk.fact_check import extract_claims_offline, normalize  # noqa: E402


def key(metric, year, value, unit):
    return metric, int(year), round(normalize(value, unit), 6)


def evaluate(cases):
    hits = predicted = labeled = 0
    misses, extras = [], []
    for case in cases:
        truth = [key(*claim) for claim in case['claims']]
        found = [key(c['metric'], c['fiscal_year'], c['value'], c['unit']) for c in extract_claims_offline(case['text'])]
        remaining = list(truth)
        for item in found:
            if item in remaining:
                remaining.remove(item)
                hits += 1
            else:
                extras.append({'text': case['text'], 'claim': item})
        misses += [{'text': case['text'], 'claim': item} for item in remaining]
        predicted += len(found)
        labeled += len(truth)
    return {'sentences': len(cases), 'labeled_claims': labeled, 'predicted_claims': predicted, 'correct': hits,
            'precision': hits / predicted if predicted else None, 'recall': hits / labeled if labeled else None,
            'missed': misses, 'false_positives': extras}


def main():
    cases = json.loads((ROOT / 'results/factcheck_labeled_claims_v1.json').read_text())['cases']
    result = evaluate(cases)
    result['scope'] = ('Offline pattern extractor only (used when no API key is set). The model-based extractor '
                       'is not evaluated here. 25 hand-written sentences; a small check, not a benchmark.')
    (ROOT / 'results/FACTCHECK_EXTRACTOR_V1.json').write_text(json.dumps(result, indent=2, default=list) + '\n')
    print({k: result[k] for k in ('sentences', 'labeled_claims', 'predicted_claims', 'correct', 'precision', 'recall')})
    for kind in ('missed', 'false_positives'):
        for item in result[kind]:
            print(kind, item['claim'], '|', item['text'])


if __name__ == '__main__':
    main()
