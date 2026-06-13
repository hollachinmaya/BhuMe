#!/usr/bin/env python3
"""
Stage 3/4 Validation — Confidence Calibration Check
====================================================
Compares all 3 stages on the example-truth plots and
visualises confidence distribution + per-truth breakdown.

Run:
    uv run validate_confidence.py data/malatavadi_kolhapur
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import geopandas as gpd

from bhume import load, score, write_predictions
from bhume.baseline import global_median_shift

OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


def iou(a, b):
    if a is None or b is None or a.is_empty or b.is_empty:
        return 0.0
    u = a.union(b).area
    return float(a.intersection(b).area / u) if u > 0 else 0.0


def main(village_dir):
    village = load(village_dir)
    if village.example_truths is None:
        print('No example truths. Exiting.')
        return

    # ── Baseline ─────────────────────────────────────────────────────────────
    baseline_preds = global_median_shift(village)
    sc_baseline = score(baseline_preds, village)
    print('=== BASELINE (global median shift, flat confidence=0.5) ===')
    print(sc_baseline)
    print()

    # ── Our solution ──────────────────────────────────────────────────────────
    pred_path = Path(village_dir) / 'predictions.geojson'
    if not pred_path.exists():
        print(f'predictions.geojson not found at {pred_path}')
        print('Run: uv run solve.py data/malatavadi_kolhapur first')
        return

    our_preds = gpd.read_file(pred_path)
    our_preds['plot_number'] = our_preds['plot_number'].astype(str)
    our_preds = our_preds.set_index('plot_number', drop=False)
    sc_ours = score(our_preds, village)
    print('=== OUR SOLUTION (dual xcorr + multi-signal confidence) ===')
    print(sc_ours)
    print()

    # ── Per-truth detailed breakdown ──────────────────────────────────────────
    utm_zone = 'EPSG:32643'  # approximate UTM for Kolhapur
    truth_u  = village.example_truths.to_crs(utm_zone)
    off_u    = village.plots.to_crs(utm_zone)

    try:
        our_u = our_preds.to_crs(utm_zone)
        base_u = baseline_preds.to_crs(utm_zone)
    except Exception as e:
        print(f'CRS conversion error: {e}')
        return

    print('Per-truth plot breakdown:')
    print(f'{"Plot":>8} | {"Official IoU":>12} | {"Baseline IoU":>12} | '
          f'{"Ours IoU":>10} | {"Our Conf":>9} | {"Our Status":>10}')
    print('-' * 75)

    records = []
    for pn in village.example_truths.index:
        t   = truth_u.loc[pn, 'geometry']
        o   = off_u.loc[pn, 'geometry']
        iou_off  = iou(o, t)

        iou_base = 0.0
        if pn in base_u.index:
            iou_base = iou(base_u.loc[pn, 'geometry'], t)

        iou_ours, conf_ours, status_ours = 0.0, 'N/A', 'N/A'
        if pn in our_u.index:
            row = our_preds.loc[pn]
            status_ours = str(row.get('status', 'N/A'))
            conf_ours   = float(row.get('confidence', 0.0))
            if status_ours == 'corrected':
                iou_ours = iou(our_u.loc[pn, 'geometry'], t)
            else:
                iou_ours = iou_off  # flagged = keep official

        print(f'{pn:>8} | {iou_off:>12.3f} | {iou_base:>12.3f} | '
              f'{iou_ours:>10.3f} | {conf_ours:>9.3f} | {status_ours:>10}')
        records.append({'pn': pn, 'iou_off': iou_off, 'iou_base': iou_base,
                        'iou_ours': iou_ours, 'conf': conf_ours,
                        'status': status_ours})

    # ── Confidence distribution chart ─────────────────────────────────────────
    if our_preds is not None and 'confidence' in our_preds.columns:
        confs = our_preds['confidence'].dropna().values
        statuses = our_preds['status'].values

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Confidence Score Analysis — Malatavadi', fontsize=14, fontweight='bold')

        # 1: histogram of all confidence values
        ax = axes[0]
        corr_confs = our_preds.loc[our_preds['status'] == 'corrected', 'confidence'].dropna()
        flag_confs = our_preds.loc[our_preds['status'] == 'flagged',   'confidence'].dropna()
        ax.hist(corr_confs, bins=30, alpha=0.7, color='steelblue', label=f'Corrected ({len(corr_confs)})')
        ax.hist(flag_confs, bins=30, alpha=0.7, color='coral',     label=f'Flagged ({len(flag_confs)})')
        ax.axvline(0.20, color='red', lw=1.5, ls='--', label='Flag threshold (0.20)')
        ax.set_xlabel('Confidence score')
        ax.set_ylabel('Number of plots')
        ax.set_title('Confidence Distribution\n(all 2508 plots)')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 2: per-truth comparison bar chart
        ax2 = axes[1]
        labels = [r['pn'] for r in records]
        x = np.arange(len(labels))
        w = 0.28
        ax2.bar(x - w, [r['iou_off']  for r in records], w, label='Official',  color='gray',      alpha=0.8)
        ax2.bar(x,     [r['iou_base'] for r in records], w, label='Baseline',  color='steelblue', alpha=0.8)
        ax2.bar(x + w, [r['iou_ours'] for r in records], w, label='Our method',color='limegreen',  alpha=0.8)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, rotation=15)
        ax2.set_ylabel('IoU score')
        ax2.set_title('IoU Comparison per Truth Plot\n(higher = better)')
        ax2.axhline(0.5, color='red', lw=1, ls='--', label='Accurate threshold')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3, axis='y')
        ax2.set_ylim(0, 1)

        # 3: confidence vs method tier
        method_groups = {}
        for _, row in our_preds.iterrows():
            note = str(row.get('method_note', ''))
            method = note.split(' ')[0] if note else 'unknown'
            conf = float(row.get('confidence', 0))
            if method not in method_groups:
                method_groups[method] = []
            method_groups[method].append(conf)

        ax3 = axes[2]
        method_labels = list(method_groups.keys())
        method_means  = [np.mean(v) for v in method_groups.values()]
        method_stds   = [np.std(v)  for v in method_groups.values()]
        colors = ['limegreen' if 'agree' in l else
                  'steelblue' if 'canny' in l else
                  'orange'    if 'bnd'   in l else
                  'lightgray' for l in method_labels]
        bars = ax3.bar(range(len(method_labels)), method_means, color=colors,
                       yerr=method_stds, capsize=4, edgecolor='black', alpha=0.85)
        ax3.set_xticks(range(len(method_labels)))
        ax3.set_xticklabels([l.replace('_xcorr', '\nxcorr').replace('global_', 'global\n')
                             for l in method_labels], fontsize=8)
        ax3.set_ylabel('Mean Confidence ± std')
        ax3.set_title('Confidence by Alignment Method\n(agree > canny > bnd > global)')
        ax3.set_ylim(0, 1)
        ax3.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        out = OUTPUT_DIR / '07_confidence_analysis.png'
        plt.savefig(out, dpi=120, bbox_inches='tight')
        plt.close()
        print(f'\nConfidence analysis chart saved → {out}')

    # ── Summary table ─────────────────────────────────────────────────────────
    print('\n')
    print('┌─────────────────────────────────────────────────────────┐')
    print('│            STAGE COMPARISON SUMMARY                     │')
    print('├──────────────────────┬──────────────┬───────────────────┤')
    print('│ Metric               │   Baseline   │   Our Solution    │')
    print('├──────────────────────┼──────────────┼───────────────────┤')
    print(f'│ Median IoU           │    {sc_baseline.median_iou_pred or "N/A":>7}   │       '
          f'{sc_ours.median_iou_pred or "N/A":>7}         │')
    print(f'│ Improvement over off │    {sc_baseline.median_improvement or "N/A":>7}   │       '
          f'{sc_ours.median_improvement or "N/A":>7}         │')
    print(f'│ Spearman calibration │       —      │       '
          f'{sc_ours.spearman_conf_vs_iou or "N/A":>7}         │')
    print(f'│ AUC calibration      │    {sc_baseline.auc_accurate_vs_conf or "N/A":>7}   │       '
          f'{sc_ours.auc_accurate_vs_conf or "N/A":>7}         │')
    print('└──────────────────────┴──────────────┴───────────────────┘')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/malatavadi_kolhapur')
