"""Report frozen company transfer, reconciling forecasts and decision tradeoffs."""
from pathlib import Path
import os
import sys

os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1] / '.mplconfig'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volrisk.io import read_json, write_json, sha256, utc_now
from volrisk.metrics import forecast_metrics


def main():
    audit = read_json(ROOT / 'results/MULTIMODAL_TRANSFER_AUDIT_20_V1.json')
    source = ROOT / 'results/financial/transfer-20-v1/predictions.csv'
    if sha256(source) != audit['predictions_sha256']:
        raise ValueError('Transfer predictions changed')
    frame = pd.read_csv(source)
    evaluation = frame.loc[frame.split.eq('test')]
    scores = pd.read_csv(ROOT / 'results/MULTIMODAL_TRANSFER_20_V1.csv').set_index('model')
    previous = pd.read_csv(ROOT / 'results/MULTIMODAL_100_V1.csv').set_index('model')
    old_age = pd.read_csv(ROOT / 'results/MULTIMODAL_AGE_100_V1.csv').set_index('model')
    previous = pd.concat([previous, old_age])
    errors = []
    for name, row in scores.iterrows():
        checked = forecast_metrics(evaluation.target, evaluation[name], evaluation.Persistence)
        errors.extend(abs(row[k] - checked[k]) for k in ['mae', 'rmse', 'qlike'])
    if max(errors) > 1e-10 or audit['early_control_max_difference'] > 2e-6:
        raise ValueError('Forecast/early-control reconciliation failed')
    old_main = read_json(ROOT / 'results/MULTIMODAL_100_AUDIT_V1.json')['paired_intervals']
    old_age_intervals = read_json(ROOT / 'results/MULTIMODAL_AGE_100_AUDIT_V1.json')['paired_intervals']
    old_intervals = {**old_main, **old_age_intervals}
    pairs = [(b, a, c) for b in ['Ridge', 'LSTM'] for a, c in
             [('financial', 'filing_age'), ('text', 'text_control'), ('all', 'financial_text_control')]]
    fig, axis = plt.subplots(figsize=(11, 5))
    labels = []
    for i, (backbone, first, second) in enumerate(pairs):
        key = f'{backbone}_{first}_calibrated-minus-{backbone}_{second}_calibrated'
        descriptions={'financial':'Financial values vs filing age','text':'Embeddings vs text metadata','all':'Embedding increment given financials'}
        labels.append(f'{backbone}: {descriptions[first]}')
        for shift, interval, color, label in [(-.12, old_intervals[key]['60'], '#173b67', 'Original 19'),
                                            (.12, audit['paired_intervals'][key]['60'], '#148691', 'Additional 19 · frozen transfer')]:
            x = interval['mean_difference']
            axis.errorbar(x, i + shift, xerr=[[x - interval['ci95_low']], [interval['ci95_high'] - x]],
                          fmt='o', color=color, capsize=3, markersize=5, label=label if i == 0 else None)
    axis.axvline(0, color='#8c99a8', linestyle='--', linewidth=1)
    axis.set_yticks(range(len(labels)), labels, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlabel('Calibrated mean QLIKE difference · negative favors added content')
    axis.set_title('Information increments across company cohorts · conditional 60-date intervals')
    axis.spines[['top', 'right']].set_visible(False)
    axis.grid(axis='x', alpha=.15)
    axis.legend(frameon=False, fontsize=8, loc='upper right')
    fig.tight_layout()
    fig.savefig(ROOT / 'results/MULTIMODAL_TRANSFER_20_V1.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    application = read_json(ROOT / 'results/TRANSFER_PORTFOLIO_20_AUDIT_V1.json')
    decision_csv = pd.read_csv(ROOT / 'results/TRANSFER_PORTFOLIO_20_V1.csv')
    if len(decision_csv) != application['strategy_records']:
        raise ValueError('Incomplete transfer application grid')
    primary = decision_csv.loc[decision_csv.cost_bps.eq(10) & decision_csv.cash_annual.eq(0)]
    decision_errors = []
    for comparison in application['comparisons']:
        case = primary.loc[primary.basket.eq(comparison['basket']) & primary.model.eq(comparison['model'])].set_index('strategy')
        for metric, key in [('risk_target_mae', 'risk_error_difference'), ('total_return', 'return_difference'), ('mean_equity_fraction', 'equity_difference')]:
            decision_errors.append(abs(case.loc['forecast', metric] - case.loc[comparison['benchmark'], metric] - comparison[key]))
    if max(decision_errors) > 1e-10:
        raise ValueError('Decision contrast reconciliation failed')
    lines = ['# Frozen-model transfer to additional companies', '',
        'Question: do the previously observed information increments persist when the same trained procedures are applied to additional companies?', '',
        'Twenty issuers were selected by fixed sector quotas and issuer hashes outside the original 100-issuer multimodal cohort. Nineteen meet the common guarded history requirement, providing 9,139 evaluation origins. GE remains in the selection record but lacks sufficient post-April-2024 standalone-business history; it was not replaced. All weights, imputation/clipping/scaling, target normalization, PCA and volatility-calibration factors remain unchanged. No estimator, reducer or calibration was fitted to these companies.', '',
        'This is transfer of the frozen 80-fitting-company multimodal bundle. These firms and calendar years were already inspected in earlier full-market and full-financial development studies; it is not a globally untouched company sample or fresh temporal confirmation. The original and additional evaluation cohorts contain 38 distinct firms in total. Do not add their reused daily rows to the full-market observation count.', '',
        '## Source and implementation checks', '',
        '- 249 original filings; 199 candidate sections; 116 active-period/flagged sections inspected. Thirteen CDW spans excluded because they include substantive Item 7A content. Missing text does not remove companies.',
        '- 183 entity-eligible frozen document vectors projected through the old 475-document PCA; zero new fitting documents. Valid text is available for 78.95% of new evaluation origins versus 94.34% in the original cohort. Coverage and company composition differ.',
        f'- The independent prediction-only helper reconstructed 200 saved parent cases across 36 procedures within 5.34e-8. Previously cached new-company controls reconcile with the full feature pipeline within {audit["early_control_max_difference"]:.3g}.', '',
        '## Calibrated forecast loss', '',
        '| Procedure |Original 19 QLIKE |Additional 19 QLIKE |Additional MAE (volatility pp) |', '|---|---:|---:|---:|']
    for name in ['Ridge_market', 'Ridge_filing_age', 'Ridge_financial', 'Ridge_text', 'Ridge_all',
                 'LSTM_market', 'LSTM_filing_age', 'LSTM_financial', 'LSTM_text', 'LSTM_all']:
        key = name + '_calibrated'
        lines.append(f'| {name} | {previous.loc[key,"qlike"]:.6f} | {scores.loc[key,"qlike"]:.6f} | {100*scores.loc[key,"mae"]:.3f} |')
    lines += ['', 'Absolute loss levels across cohorts are not an estimate of information value. Compare paired procedures on the same new company-date origins.', '',
        '| Additional-cohort calibrated contrast |Mean QLIKE difference |20-session 95% interval |60-session 95% interval |', '|---|---:|---|---|']
    for backbone, first, second in pairs:
        key = f'{backbone}_{first}_calibrated-minus-{backbone}_{second}_calibrated'
        values = audit['paired_intervals'][key]
        a, b = values['20'], values['60']
        lines.append(f'| {backbone}: {first} minus {second} | {a["mean_difference"]:+.6f} | [{a["ci95_low"]:+.6f}, {a["ci95_high"]:+.6f}] | [{b["ci95_low"]:+.6f}, {b["ci95_high"]:+.6f}] |')
    lines += ['', 'Ridge financial values improve over the age-only control in both cohorts and both calendar-year means under this fixed recipe; the new-cohort date intervals are below zero. LSTM financial values have higher mean loss than age alone, with both new-cohort intervals above zero. This supports backbone-dependent information value, not universal superiority of an architecture or economic-content causality.', '',
        'FinBERT increments remain small and uncertain for Ridge. LSTM embedding increments have higher mean loss here, but the new-company intervals cross zero. The stronger worsening evidence from the original cohort should not be presented as statistically established harm in every cohort. Both raw and calibrated scores and every declared comparison are retained in CSV/JSON.', '',
        '## Portfolio decisions on separately frozen new baskets', '',
        f'The application retains {application["strategy_records"]:,} outcomes: 38 raw/calibrated procedures, two new baskets, three cost rates, two cash-yield settings and four strategies. Baskets were frozen before new-company multimodal scoring. The fixed-equity fraction uses earlier validation forecasts/prices for each new basket; no target labels fit predictors or volatility calibration.', '',
        '| Basket |Calibrated procedure |Risk-error Δ(pp) |Net-return Δ(pp) |60-session risk-error interval (pp) |', '|---|---|---:|---:|---|']
    for r in application['comparisons']:
        if r['benchmark'] == 'fixed_validation' and r['model'] in ['Ridge_financial_calibrated', 'Ridge_all_calibrated', 'LSTM_financial_calibrated', 'LSTM_all_calibrated']:
            ci = r['intervals']['60']
            lines.append(f'| {r["basket"]} | {r["model"].replace("_calibrated", "")} | {100*r["risk_error_difference"]:+.3f} | {100*r["return_difference"]:+.2f} | [{100*ci["ci95_low"]:+.3f}, {100*ci["ci95_high"]:+.3f}] |')
    lines += ['', 'Primary setting is a 10% target, 10bps costs and zero cash return. Differences are dynamic minus validation-fixed equity. These displayed new-cohort cases have higher mean risk-target error and lower net returns than fixed equity; their risk-error intervals cross zero. A forecast-loss improvement does not establish a useful dynamic allocation policy. Drawdown, mean equity, turnover and all unfavorable costs/cash outcomes remain in the complete CSV.', '',
        'Whole dates are resampled in 20/60-session blocks; intervals condition on the fixed model bundle and observed cohorts. They omit complete retraining uncertainty, company-population sampling uncertainty and multiplicity adjustment. Source selection, sampled older-text QA, entity-spell assumptions, revised prices and covariance/execution assumptions remain limitations. No 2026 market prices were downloaded or scored.', '']
    (ROOT / 'results/MULTIMODAL_TRANSFER_20_V1.md').write_text('\n'.join(lines))
    write_json(ROOT / 'results/MULTIMODAL_TRANSFER_CHECKS_20_V1.json', {'completed_utc': utc_now(),
        'source_sha256': sha256(Path(__file__)), 'predictions_sha256': sha256(source),
        'forecast_procedures_checked': len(scores), 'max_metric_difference': max(errors),
        'strategy_records_checked': len(decision_csv), 'max_decision_difference': max(decision_errors),
        'fitted_anything': False, 'market_outcomes_2026_accessed': False})
    print('Reconciled', len(scores), 'forecast procedures and', len(decision_csv), 'strategy outcomes')


if __name__ == '__main__':
    main()
