#!/usr/bin/env python3
"""
Stage 2 Diagnostic — Understand why xcorr is misbehaving
=========================================================
For the 3 example-truth plots, visualize:
  - The official outline overlaid on the boundary raster
  - The cross-correlation surface
  - What shift was estimated vs what the truth requires
  - The corrected position

Run:
    uv run diagnose_align.py data/malatavadi_kolhapur
"""

from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rasterio
from rasterio.windows import from_bounds
from pyproj import Transformer
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
from shapely.affinity import translate
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve

from bhume import load
from bhume.geo import open_imagery

OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


def _utm_crs(geom):
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def _geom_to_crs(geom_4326, target_crs: str):
    tf = Transformer.from_crs('EPSG:4326', target_crs, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)


def _read_window_padded(src, geom_src_crs, pad_m):
    minx, miny, maxx, maxy = geom_src_crs.bounds
    left, bottom, right, top = minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m
    dl, db, dr, dt = src.bounds
    left, bottom, right, top = max(left, dl), max(bottom, db), min(right, dr), min(top, dt)
    if right <= left or top <= bottom:
        return None, None
    window = from_bounds(left, bottom, right, top, transform=src.transform)
    data = src.read(window=window)
    return data, src.window_transform(window)


def _rasterize_outline(geom_crs, win_tf, shape, lw=3):
    from scipy.ndimage import binary_dilation
    H, W = shape
    mask = np.zeros((H, W), dtype=bool)
    geoms = list(geom_crs.geoms) if hasattr(geom_crs, 'geoms') else [geom_crs]
    for g in geoms:
        if not isinstance(g, Polygon):
            continue
        coords = np.array(g.exterior.coords)
        cols = (coords[:, 0] - win_tf.c) / win_tf.a
        rows = (coords[:, 1] - win_tf.f) / win_tf.e
        for i in range(len(cols) - 1):
            n = max(int(abs(cols[i+1]-cols[i]) + abs(rows[i+1]-rows[i])) * 3 + 1, 2)
            for c, r in zip(np.linspace(cols[i], cols[i+1], n),
                            np.linspace(rows[i], rows[i+1], n)):
                ri, ci = int(round(r)), int(round(c))
                if 0 <= ri < H and 0 <= ci < W:
                    mask[ri, ci] = True
    r = lw
    ys, xs = np.ogrid[-r:r+1, -r:r+1]
    kernel = (xs**2 + ys**2 <= r**2)
    return binary_dilation(mask, structure=kernel).astype(np.float32)


def draw_outline_on_img(ax, geom_crs, win_tf, color, label, lw=2):
    geoms = list(geom_crs.geoms) if hasattr(geom_crs, 'geoms') else [geom_crs]
    labelled = False
    for g in geoms:
        if not isinstance(g, Polygon):
            continue
        coords = np.array(g.exterior.coords)
        cols = (coords[:, 0] - win_tf.c) / win_tf.a
        rows = (coords[:, 1] - win_tf.f) / win_tf.e
        ax.plot(cols, rows, color=color, lw=lw, label=label if not labelled else None)
        labelled = True


def diagnose_plot(pn, village, src_img, src_bnd, truth_geom_4326,
                  pad_m=60, blur_sigma=2.0, max_shift_m=40, lw=3, ax_row=None):
    geom_4326 = village.plot(pn)
    bnd_crs = str(src_bnd.crs)

    geom_bnd = _geom_to_crs(geom_4326, bnd_crs)
    truth_bnd = _geom_to_crs(truth_geom_4326, bnd_crs)

    bnd_data, bnd_tf = _read_window_padded(src_bnd, geom_bnd, pad_m)
    if bnd_data is None:
        print(f'  Plot {pn}: boundary window out of bounds')
        return

    bnd_arr = bnd_data[0].astype(np.float32)
    H, W = bnd_arr.shape
    bnd_smooth = gaussian_filter(bnd_arr, sigma=blur_sigma)

    outline = _rasterize_outline(geom_bnd, bnd_tf, (H, W), lw)

    res_x = abs(bnd_tf.a)
    res_y = abs(bnd_tf.e)
    max_px_x = int(max_shift_m / res_x) + 1
    max_px_y = int(max_shift_m / res_y) + 1

    def _norm(a):
        std = a.std()
        return (a - a.mean()) / std if std > 1e-6 else a * 0.0

    s = _norm(bnd_smooth)
    t = _norm(outline)
    corr = fftconvolve(s, t[::-1, ::-1], mode='full')
    cy = outline.shape[0] - 1
    cx = outline.shape[1] - 1
    r0 = max(0, cy - max_px_y)
    r1 = min(corr.shape[0], cy + max_px_y + 1)
    c0 = max(0, cx - max_px_x)
    c1 = min(corr.shape[1], cx + max_px_x + 1)
    sub = corr[r0:r1, c0:c1]
    peak_idx = np.unravel_index(sub.argmax(), sub.shape)
    norm_factor = float(np.sqrt((s**2).sum() * (t**2).sum()))
    peak_score = float(np.clip(sub[peak_idx] / norm_factor if norm_factor > 1e-6 else 0, 0, 1))
    dy_px = float((r0 + peak_idx[0]) - cy)
    dx_px = float((c0 + peak_idx[1]) - cx)
    dx_m = dx_px * res_x
    dy_m = -dy_px * res_y

    # truth shift in boundary CRS pixels
    off_c = geom_bnd.centroid
    tr_c = truth_bnd.centroid
    true_dx_bnd = tr_c.x - off_c.x
    true_dy_bnd = tr_c.y - off_c.y
    true_dx_px = true_dx_bnd / res_x
    true_dy_px = -true_dy_bnd / res_y

    print(f'\n  Plot {pn}:')
    print(f'    Estimated shift : dx={dx_m:+.2f}m  dy={dy_m:+.2f}m  peak={peak_score:.3f}')
    print(f'    True shift      : dx={true_dx_bnd:+.2f}m  dy={true_dy_bnd:+.2f}m')
    print(f'    Boundary size   : {H}×{W} px  res={res_x:.2f}m/px')
    print(f'    Max search      : ±{max_px_x}px×{max_px_y}px')
    print(f'    Outline px sum  : {outline.sum():.0f}')

    # --- Plot ---
    if ax_row is not None:
        ax1, ax2, ax3, ax4 = ax_row

        # 1: boundary raster + outlines
        ax1.imshow(bnd_smooth, cmap='hot', aspect='auto')
        draw_outline_on_img(ax1, geom_bnd, bnd_tf, 'red', 'Official', lw=2)
        draw_outline_on_img(ax1, truth_bnd, bnd_tf, 'lime', 'Truth', lw=2)
        ax1.set_title(f'Plot {pn}\nBoundary raster + outlines')
        ax1.legend(fontsize=7)

        # 2: rasterized outline
        ax2.imshow(outline, cmap='Blues', aspect='auto')
        ax2.set_title('Rasterized official outline')

        # 3: cross-correlation surface
        sub_disp = sub.copy()
        ax3.imshow(sub_disp, cmap='viridis', aspect='auto')
        ax3.plot(peak_idx[1], peak_idx[0], 'r*', ms=12, label=f'Peak (est)\ndx={dx_m:.1f}m dy={dy_m:.1f}m')
        # mark the true shift location
        true_sub_r = int(round(true_dy_px + max_px_y))
        true_sub_c = int(round(true_dx_px + max_px_x))
        if 0 <= true_sub_r < sub_disp.shape[0] and 0 <= true_sub_c < sub_disp.shape[1]:
            ax3.plot(true_sub_c, true_sub_r, 'g^', ms=10, label=f'True shift\ndx={true_dx_bnd:.1f}m dy={true_dy_bnd:.1f}m')
        ax3.set_title(f'XCorr surface (peak={peak_score:.3f})')
        ax3.legend(fontsize=6)

        # 4: satellite image with official vs estimated corrected
        img_data, img_tf = _read_window_padded(src_img, _geom_to_crs(geom_4326, str(src_img.crs)), pad_m)
        if img_data is not None:
            rgb = np.transpose(img_data[:3], (1, 2, 0))
            ax4.imshow(rgb, aspect='auto')
            img_crs = str(src_img.crs)
            draw_outline_on_img(ax4, _geom_to_crs(geom_4326, img_crs), img_tf, 'red', 'Official', lw=2)
            draw_outline_on_img(ax4, _geom_to_crs(truth_geom_4326, img_crs), img_tf, 'lime', 'Truth', lw=2)
        ax4.set_title('Satellite: Official(red) vs Truth(green)')

        for ax in ax_row:
            ax.axis('off')


def main(village_dir):
    village = load(village_dir)
    if village.example_truths is None:
        print('No example truths available.')
        return

    pns = list(village.example_truths.index)
    n = len(pns)
    fig, axes = plt.subplots(n, 4, figsize=(20, 6 * n))
    fig.suptitle('Stage 2 Alignment Diagnostics — Malatavadi', fontsize=14, fontweight='bold')

    if n == 1:
        axes = [axes]

    with open_imagery(village.imagery_path) as src_img, \
         rasterio.open(village.boundaries_path) as src_bnd:
        for i, pn in enumerate(pns):
            truth_geom = village.example_truths.loc[pn, 'geometry']
            diagnose_plot(pn, village, src_img, src_bnd, truth_geom,
                         pad_m=60, blur_sigma=2.0, max_shift_m=40,
                         ax_row=axes[i])

    plt.tight_layout()
    out = OUTPUT_DIR / '05_align_diagnostics.png'
    plt.savefig(out, dpi=100, bbox_inches='tight')
    plt.close()
    print(f'\nDiagnostic image saved → {out}')


if __name__ == '__main__':
    village_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/malatavadi_kolhapur'
    main(village_dir)
