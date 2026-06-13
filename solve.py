#!/usr/bin/env python3
"""
solve.py — Full End-to-End BhuMe Boundary Alignment Pipeline
=============================================================
Combines alignment (Stage 2), confidence scoring (Stage 3),
and flagging (Stage 4) into a single runnable script.

Usage:
    uv run solve.py data/malatavadi_kolhapur [--verbose]

Output:
    data/<village>/predictions.geojson   (contract-valid, ready for submission)
    output/scorecard_<village>.txt       (self-score summary)

Pipeline:
    1. Load village bundle
    2. Compute global median shift from example truths
    3. Per-plot: dual xcorr (Canny imagery + boundaries.tif)
    4. Per-plot: multi-signal confidence score
    5. Per-plot: flagging decision
    6. Assemble predictions GeoDataFrame and write
    7. Self-score and report
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from shapely.affinity import translate as shp_translate
from shapely.ops import transform as shp_transform
from pyproj import Transformer

from bhume import load, score, write_predictions
from align import AlignConfig, ShiftResult, compute_global_shift, estimate_all
from confidence import ConfidenceConfig, compute_all_confidences
from flag import FlagConfig, decide_flags

OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────── helpers ─────────────────────────────────────────

def _utm_crs(geom) -> str:
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def _to_crs(geom_4326, target_crs: str):
    tf = Transformer.from_crs('EPSG:4326', target_crs, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)


def build_predictions(
    village,
    shift_results: dict[str, ShiftResult],
    confidences: dict[str, float],
    decisions: dict[str, str],
) -> gpd.GeoDataFrame:
    """
    Assemble the contract-valid predictions GeoDataFrame.
    For 'corrected' plots: apply the estimated shift.
    For 'flagged' plots: keep original geometry.
    """
    utm = _utm_crs(village.plots.geometry.iloc[0])
    official_u = village.plots.to_crs(utm)

    rows = []
    for pn in village.plots.index:
        status = decisions.get(pn, 'flagged')
        res    = shift_results.get(pn)
        conf   = confidences.get(pn, 0.1)
        geom_u = official_u.loc[pn, 'geometry']

        if status == 'corrected' and res is not None:
            shifted_u = shp_translate(geom_u, res.dx_m, res.dy_m)
            note = (f'{res.method} dx={res.dx_m:.1f}m dy={res.dy_m:.1f}m '
                    f'peak={res.peak_score:.3f} conf={conf:.2f}')
            rows.append({
                'plot_number': pn,
                'status': 'corrected',
                'confidence': round(conf, 4),
                'method_note': note,
                'geometry': shifted_u,
            })
        else:
            # flagged: return original geometry (in UTM, will be converted to 4326)
            rows.append({
                'plot_number': pn,
                'status': 'flagged',
                'confidence': round(conf, 4),
                'method_note': f'flagged conf={conf:.2f}',
                'geometry': geom_u,
            })

    preds_u = gpd.GeoDataFrame(rows, crs=utm)
    return preds_u.to_crs('EPSG:4326')


# ─────────────────────────── main pipeline ───────────────────────────────────

def run(village_dir: str, verbose: bool = True) -> None:
    t0 = time.time()
    print('=' * 60)
    print('BhuMe Boundary Alignment — solve.py')
    print('=' * 60)
    print(f'Village : {village_dir}')
    print()

    # ── Step 1: Load ─────────────────────────────────────────────────────────
    print('[1/6] Loading village bundle...')
    village = load(village_dir)
    n_plots = len(village.plots)
    n_truth = 0 if village.example_truths is None else len(village.example_truths)
    print(f'      {n_plots} plots | {n_truth} example truths | '
          f'boundaries={"yes" if village.boundaries_path else "no"}')

    if village.boundaries_path is None:
        print('ERROR: boundaries.tif not found — required for alignment.')
        sys.exit(1)

    # ── Step 2: Global shift ─────────────────────────────────────────────────
    print('\n[2/6] Computing global median shift...')
    global_dx, global_dy = compute_global_shift(village)
    print(f'      dx={global_dx:+.2f}m  dy={global_dy:+.2f}m')

    # ── Step 3: Per-plot alignment ───────────────────────────────────────────
    print(f'\n[3/6] Running per-plot alignment ({n_plots} plots)...')
    align_cfg = AlignConfig(
        pad_m=80.0,
        max_shift_m=12.0,
        outline_width_px=2,
        canny_low=20.0,
        canny_high=60.0,
        blur_sigma_bnd=1.5,
        blur_sigma_canny=1.0,
        min_peak_img=0.12,
        min_peak_bnd=0.18,
        agree_tol_m=5.0,
    )
    shift_results = estimate_all(village, cfg=align_cfg, verbose=verbose)

    # method summary
    method_counts: dict[str, int] = {}
    for r in shift_results.values():
        method_counts[r.method] = method_counts.get(r.method, 0) + 1
    print('\n      Method breakdown:')
    for m, c in sorted(method_counts.items(), key=lambda x: -x[1]):
        print(f'        {m:20s} {c:5d}  ({100*c/n_plots:.1f}%)')

    # ── Step 4: Confidence scoring ───────────────────────────────────────────
    print(f'\n[4/6] Computing confidence scores...')
    conf_cfg = ConfidenceConfig(
        w_peak=0.35,
        w_method=0.25,
        w_edge_cov=0.20,
        w_shift_cons=0.10,
        w_size=0.10,
        min_confidence=0.05,
        max_confidence=0.92,
        shift_penalty_scale=10.0,
        size_saturation_sqm=2000.0,
    )
    with rasterio.open(village.boundaries_path) as src_bnd:
        confidences = compute_all_confidences(
            shift_results, village, src_bnd,
            global_dx, global_dy,
            cfg=conf_cfg, verbose=verbose,
        )

    # ── Step 5: Flagging ─────────────────────────────────────────────────────
    print(f'\n[5/6] Flagging decisions...')
    flag_cfg = FlagConfig(
        conf_threshold=0.20,
        min_area_sqm=100.0,
        outlier_shift_sigma=2.5,
        max_abs_shift_m=50.0,
    )
    plot_numbers = list(village.plots.index)
    decisions = decide_flags(
        plot_numbers, confidences, shift_results,
        village, cfg=flag_cfg, verbose=verbose
    )

    # ── Step 6: Write predictions ────────────────────────────────────────────
    print(f'\n[6/6] Writing predictions...')
    preds = build_predictions(village, shift_results, confidences, decisions)
    out_path = write_predictions(Path(village_dir) / 'predictions.geojson', preds)
    print(f'      Written → {out_path}')

    # ── Self-score ────────────────────────────────────────────────────────────
    print()
    print('─' * 60)
    print('SELF-SCORE (on example truths):')
    print('─' * 60)
    if village.example_truths is not None:
        sc = score(preds, village)
        print(sc)

        # Save scorecard to file
        score_path = OUTPUT_DIR / f'scorecard_{village.slug}.txt'
        score_path.write_text(str(sc), encoding='utf-8')
        print(f'\n      Scorecard saved → {score_path}')
    else:
        print('      No example truths available for self-scoring.')

    elapsed = time.time() - t0
    print()
    print(f'Total time: {elapsed:.1f}s')
    print('=' * 60)


# ─────────────────────────── CLI ─────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='BhuMe boundary alignment — full pipeline')
    parser.add_argument(
        'village_dir',
        nargs='?',
        default='data/malatavadi_kolhapur',
        help='Path to the village data folder (default: data/malatavadi_kolhapur)')
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress per-plot progress messages')
    args = parser.parse_args()

    run(args.village_dir, verbose=not args.quiet)
