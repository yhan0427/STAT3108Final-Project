"""Post-result empirical company/date weighting sensitivity; no refitting."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now
from volrisk.metrics import qlike
from volrisk.panel_bootstrap import panel_draws


def main():
    directory = ROOT / 'results'
    destination = directory / 'COMPANY_DATE_SENSITIVITY_V1.json'
    if destination.exists():
        raise FileExistsError('Preserve completed sensitivity; version revisions')
    contrasts = [(backbone, a, b) for backbone in ['Ridge', 'LSTM'] for a, b in
                 [('financial', 'filing_age'), ('text', 'text_control'), ('all', 'financial_text_control')]]
    sources = [
        ('original19', 'results/financial/multimodal-age-v1/predictions.csv', 'MULTIMODAL_AGE_100_AUDIT_V1.json'),
        ('additional19', 'results/financial/transfer-20-v1/predictions.csv', 'MULTIMODAL_TRANSFER_AUDIT_20_V1.json'),
    ]
    panels, inputs, calendars, tickers = [], {}, [], {}
    for name, filename, audit_name in sources:
        path = ROOT / filename
        digest = sha256(path)
        if digest != read_json(directory / audit_name)['predictions_sha256']:
            raise ValueError('Changed completed forecasts')
        frame = pd.read_csv(path, parse_dates=['date', 'target_end'])
        frame = frame.loc[frame.role.eq('held_company') & frame.split.eq('test')].copy()
        if frame.date.max() >= pd.Timestamp('2026-01-01') or frame.target_end.max() >= pd.Timestamp('2026-01-01'):
            raise ValueError('Sealed outcomes not allowed')
        if frame.duplicated(['ticker', 'date']).any():
            raise ValueError('Duplicate origins')
        arrays = []
        for backbone, a, b in contrasts:
            frame['difference'] = qlike(frame.target, frame[f'{backbone}_{a}_calibrated']) - qlike(frame.target, frame[f'{backbone}_{b}_calibrated'])
            pivot = frame.pivot(index='date', columns='ticker', values='difference').sort_index().sort_index(axis=1)
            if pivot.isna().any().any():
                raise ValueError('Unbalanced panel; do not silently change estimand')
            arrays.append(pivot.to_numpy())
        panels.append(np.stack(arrays, axis=-1))
        calendars.append(pivot.index)
        tickers[name] = list(pivot.columns)
        inputs[filename] = digest
    if not calendars[0].equals(calendars[1]) or set(tickers['original19']) & set(tickers['additional19']):
        raise ValueError('Need shared dates and distinct companies')
    rows = []
    for block in [20, 60]:
        for resample in [False, True]:
            cohort_draws, pooled = panel_draws(panels, block, replicates=10000, seed=7, resample_companies=resample)
            draws = [cohort_draws[:, 0], cohort_draws[:, 1], pooled]
            means = [p.mean(axis=(0, 1)) for p in panels]
            means.append(np.mean(means, axis=0))
            for scope, sample, observed in zip(['original19', 'additional19', 'pooled38'], draws, means):
                for i, (backbone, first, second) in enumerate(contrasts):
                    low, high = np.quantile(sample[:, i], [.025, .975])
                    row = {'scope': scope, 'backbone': backbone, 'first': first, 'second': second,
                           'block_sessions': block, 'company_resampling': resample,
                           'mean_qlike_difference': observed[i], 'ci95_low': low, 'ci95_high': high}
                    # Limited two-contrast family, pooled only. Exploratory selection
                    # is not erased by this within-family Bonferroni adjustment.
                    if scope == 'pooled38' and first == 'financial':
                        family_low, family_high = np.quantile(sample[:, i], [.0125, .9875])
                        row.update(family97_5_low=family_low, family97_5_high=family_high)
                    rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(directory / 'COMPANY_DATE_SENSITIVITY_V1.csv', index=False)
    checks = {'dates': len(calendars[0]), 'companies': {n: len(t) for n, t in tickers.items()},
              'balanced': True, 'same_calendar': True, 'replicates': 10000, 'seed': 7}
    write_json(destination, {'completed_utc': utc_now(), 'source_sha256': sha256(Path(__file__)),
        'implementation_sha256': sha256(ROOT / 'src/volrisk/panel_bootstrap.py'),
        'input_sha256': inputs, 'checks': checks, 'tickers': tickers,
        'scope': 'Post-result fixed-model sensitivity. Same circular date draw shared across all firms and both cohorts; company draws fixed through time and independent within cohorts. Equal-company within cohort, equal-cohort pooled weighting. Nonrandom reference-cohort selection and prior adaptive development prevent representative-population or confirmatory claims. No refit or 2026 data.',
        'family_intervals': '97.5% marginal percentile intervals for the two pooled financial-minus-age backbone contrasts provide a Bonferroni-style two-comparison diagnostic. This does not adjust the full exploratory study or make it preregistered.',
        'market_outcomes_2026_accessed': False})
    lines = ['# Company and date weighting sensitivity', '',
        'Question: do the existing information increments survive perturbing company composition as well as market dates?', '',
        f'Both saved evaluation cohorts form balanced {len(calendars[0])}-date ×19-company panels, with38 distinct firms. No model is retrained. Circular date blocks are shared across firms and cohorts; independent company counts are sampled within each cohort and held fixed through time. The pooled estimand gives each cohort equal weight. All results below are post-result sensitivities on inspected2024–2025 data, not a fresh holdout or representative-company inference.', '',
        '## Pooled contrasts: 60-session blocks', '',
        '| Backbone | Added information / control | Mean ΔQLIKE | Dates only95% | Companies + dates95% |',
        '|---|---|---:|---|---|']
    subset = table.loc[table.scope.eq('pooled38') & table.block_sessions.eq(60)]
    for backbone, first, second in contrasts:
        case = subset.loc[subset.backbone.eq(backbone) & subset['first'].eq(first)].set_index('company_resampling')
        a, b = case.loc[False], case.loc[True]
        lines.append(f'| {backbone} | {first} vs {second} | {a.mean_qlike_difference:+.6f} | [{a.ci95_low:+.6f}, {a.ci95_high:+.6f}] | [{b.ci95_low:+.6f}, {b.ci95_high:+.6f}] |')
    lines += ['', 'Negative differences favor added information. The CSV retains both cohorts separately, both block lengths and both resampling modes, including unfavorable findings.', '',
        '## Financial-minus-age within each cohort', '',
        '| Cohort | Backbone | Company +60-date95% interval |', '|---|---|---|']
    individual = table.loc[table.scope.ne('pooled38') & table.company_resampling & table.block_sessions.eq(60) & table['first'].eq('financial')]
    for r in individual.itertuples():
        lines.append(f'| {r.scope} | {r.backbone} | [{r.ci95_low:+.6f}, {r.ci95_high:+.6f}] |')
    lines += ['', 'Both individual-cohort Ridge intervals cross zero once company weights vary. The pooled Ridge interval remains below zero under this empirical sensitivity, but the limited-family interval below is close to zero. LSTM financial-minus-age is uncertain under company/date resampling, even though its date-only pooled interval is positive. These differences qualify claims about company generalization; fixed-cohort date intervals answer a narrower question.', '',
        '## Financial-minus-age: limited two-contrast family', '',
        '| Backbone | Company +60-date97.5% interval |', '|---|---|']
    family = subset.loc[subset.company_resampling & subset['first'].eq('financial')]
    for r in family.itertuples():
        lines.append(f'| {r.backbone} | [{r.family97_5_low:+.6f}, {r.family97_5_high:+.6f}] |')
    lines += ['', 'These wider marginal intervals use a Bonferroni-style adjustment for only the two pooled financial-minus-age comparisons. They do not adjust all exploratory analyses, account for model retraining, make companies randomly sampled from the market or restore untouched evaluation status. Company resampling measures sensitivity to the empirical firm mixture; rare sectors and reference/provider selection remain limitations. Do not select whichever resampling mode or block length gives a favorable interval.2026 remains sealed.']
    (directory / 'COMPANY_DATE_SENSITIVITY_V1.md').write_text('\n'.join(lines) + '\n')
    print(table.loc[table.scope.eq('pooled38') & table.company_resampling & table.block_sessions.eq(60)].to_string(index=False))


if __name__ == '__main__':
    main()
