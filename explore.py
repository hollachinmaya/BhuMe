#!/usr/bin/env python3
"""
Stage 1 — Data Exploration
===========================
Visualises the misalignment between official plot boundaries and real
field positions visible in the satellite imagery.

Outputs:
  - output/01_patch_with_outline.png   : official boundary overlaid on satellite image
  - output/02_truth_vs_official.png    : truth vs official for each example-truth plot
  - output/03_shift_analysis.png       : histogram & scatter of per-plot (dx, dy) shifts
  - output/04_boundary_hints.png       : what the boundaries.tif looks like for a plot

Run:
    uv run explore.py data/malatavadi_kolhapur
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.collections import PatchCollection
import rasterio
from shapely.geometry import mapping
from pyproj import Transformer

from bhume import load, patch_for_plot
from bhume.geo import open_imagery, geom_to_imagery_crs

OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────── helpers ────────────────────────────────────────

def _utm_for(geom):
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def _draw_geom_on_ax(ax, geom_img_crs, color, label, lw=2):
    """Draw a shapely geometry (already in image CRS) as a matplotlib patch."""
    from shapely.geometry import MultiPolygon, Polygon
    geoms = list(geom_img_crs.geoms) if hasattr(geom_img_crs, 'geoms') else [geom_img_crs]
    for g in geoms:
        if isinstance(g, Polygon):
            coords = np.array(g.exterior.coords)
            ax.plot(coords[:, 0], coords[:, 1], color=color, lw=lw, label=label)
            label = None  # only label once


def _lonlat_geom_to_pixel(src, geom_4326):
    """Convert a lon/lat geometry to pixel coordinates for plotting on a patch image."""
    tf = Transformer.from_crs('EPSG:4326', src.crs, always_xy=True)
    from shapely.ops import transform as shp_transform
    geom_crs = shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)
    win_tf = src.transform

    def crs_to_pixel(x, y):
        col = (x - win_tf.c) / win_tf.a
        row = (y - win_tf.f) / win_tf.e
        return col, row

    from shapely.geometry import MultiPolygon, Polygon
    geoms = list(geom_crs.geoms) if hasattr(geom_crs, 'geoms') else [geom_crs]
    result = []
    for g in geoms:
        if isinstance(g, Polygon):
            coords = np.array(g.exterior.coords)
            px = np.array([crs_to_pixel(x, y) for x, y in coords])
            result.append(px)
    return result


def draw_outline_on_patch(ax, patch, geom_4326, color, label, lw=2):
    """Draw a lon/lat polygon outline on a patch's image axes."""
    # Recreate a fake "rasterio dataset" context from the patch transform
    class FakeSrc:
        crs = patch.crs
        transform = patch.transform

    src = FakeSrc()
    tf = Transformer.from_crs('EPSG:4326', patch.crs, always_xy=True)
    from shapely.ops import transform as shp_transform
    geom_crs = shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)

    from shapely.geometry import Polygon
    geoms = list(geom_crs.geoms) if hasattr(geom_crs, 'geoms') else [geom_crs]
    labelled = False
    for g in geoms:
        if isinstance(g, Polygon):
            coords = np.array(g.exterior.coords)
            # convert map coords → pixel
            win_tf = patch.transform
            px_x = (coords[:, 0] - win_tf.c) / win_tf.a
            px_y = (coords[:, 1] - win_tf.f) / win_tf.e
            lbl = label if not labelled else None
            ax.plot(px_x, px_y, color=color, lw=lw, label=lbl)
            labelled = True


# ─────────────────────────── charts ─────────────────────────────────────────

def plot_01_patch_with_outline(village):
    """Show official boundary overlaid on the satellite image for a few plots."""
    print('[1/4] Generating patch + official outline images...')

    # pick first 6 plots
    pns = list(village.plots.index[:6])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Official Boundary (red) vs Satellite Image\nMalatavadi — first 6 plots', fontsize=14, fontweight='bold')

    with open_imagery(village.imagery_path) as src:
        for ax, pn in zip(axes.flat, pns):
            geom = village.plot(pn)
            try:
                patch = patch_for_plot(src, geom, pad_m=20)
                ax.imshow(patch.image)
                draw_outline_on_patch(ax, patch, geom, color='red', label='Official', lw=2)
                ax.set_title(f'Plot {pn}  ({village.plots.loc[pn, "map_area_sqm"]:.0f} m²)', fontsize=9)
                ax.axis('off')
            except Exception as e:
                ax.set_title(f'Plot {pn} — error: {e}', fontsize=7)
                ax.axis('off')

    # legend
    handles = [mpatches.Patch(color='red', label='Official boundary')]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=11)
    plt.tight_layout()
    out = OUTPUT_DIR / '01_patch_with_outline.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'   saved → {out}')


def plot_02_truth_vs_official(village):
    """Show truth vs official boundary on satellite image for example-truth plots."""
    print('[2/4] Generating truth vs official overlay...')

    if village.example_truths is None:
        print('   No example truths — skipping.')
        return

    pns = list(village.example_truths.index)
    n = len(pns)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 6))
    if n == 1:
        axes = [axes]
    fig.suptitle('Truth (green) vs Official (red) — Example Plots\nMalatavadi', fontsize=14, fontweight='bold')

    with open_imagery(village.imagery_path) as src:
        for ax, pn in zip(axes, pns):
            geom_off = village.plot(pn)
            geom_truth = village.example_truths.loc[pn, 'geometry']
            try:
                patch = patch_for_plot(src, geom_truth, pad_m=30)
                ax.imshow(patch.image)
                draw_outline_on_patch(ax, patch, geom_off, color='red', label='Official', lw=2)
                draw_outline_on_patch(ax, patch, geom_truth, color='lime', label='Truth', lw=2)
                ax.set_title(f'Plot {pn}', fontsize=12)
                ax.axis('off')
            except Exception as e:
                ax.set_title(f'Plot {pn} — {e}', fontsize=8)

    handles = [
        mpatches.Patch(color='red', label='Official (misaligned)'),
        mpatches.Patch(color='lime', label='Truth (hand-aligned)'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=12)
    plt.tight_layout()
    out = OUTPUT_DIR / '02_truth_vs_official.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'   saved → {out}')


def plot_03_shift_analysis(village):
    """Compute and visualize per-plot (dx, dy) shifts from example truths."""
    print('[3/4] Shift analysis...')

    if village.example_truths is None:
        print('   No example truths — skipping.')
        return

    utm = _utm_for(village.example_truths.geometry.iloc[0])
    official_u = village.plots.to_crs(utm)
    truth_u = village.example_truths.to_crs(utm)

    shifts = []
    for pn in village.example_truths.index:
        if pn in official_u.index:
            o = official_u.loc[pn, 'geometry'].centroid
            t = truth_u.loc[pn, 'geometry'].centroid
            dx = t.x - o.x
            dy = t.y - o.y
            shifts.append({'plot': pn, 'dx': dx, 'dy': dy,
                           'distance': (dx**2 + dy**2)**0.5})

    if not shifts:
        print('   No overlapping plots — skipping.')
        return

    dxs = [s['dx'] for s in shifts]
    dys = [s['dy'] for s in shifts]
    dists = [s['distance'] for s in shifts]

    print(f'\n   ── Shift Statistics (from {len(shifts)} example-truth plots) ──')
    print(f'   dx : mean={np.mean(dxs):+.2f}m  median={np.median(dxs):+.2f}m  std={np.std(dxs):.2f}m')
    print(f'   dy : mean={np.mean(dys):+.2f}m  median={np.median(dys):+.2f}m  std={np.std(dys):.2f}m')
    print(f'   dist: mean={np.mean(dists):.2f}m  max={max(dists):.2f}m')
    print()
    for s in shifts:
        print(f'   Plot {s["plot"]:>10}: dx={s["dx"]:+.2f}m  dy={s["dy"]:+.2f}m  distance={s["distance"]:.2f}m')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Per-Plot Shift Analysis (Official → Truth)\nMalatavadi', fontsize=13, fontweight='bold')

    # scatter: dx vs dy
    ax = axes[0]
    ax.scatter(dxs, dys, s=100, color='steelblue', zorder=5, edgecolors='black')
    for s in shifts:
        ax.annotate(f'  {s["plot"]}', (s['dx'], s['dy']), fontsize=8)
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.axvline(0, color='gray', lw=0.8, ls='--')
    ax.axhline(np.median(dys), color='red', lw=1.5, ls='--', label=f'median dy={np.median(dys):+.1f}m')
    ax.axvline(np.median(dxs), color='orange', lw=1.5, ls='--', label=f'median dx={np.median(dxs):+.1f}m')
    ax.set_xlabel('dx (m) — East(+) / West(-)')
    ax.set_ylabel('dy (m) — North(+) / South(-)')
    ax.set_title('Shift vectors (each point = 1 truth plot)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # bar chart: total shift distances
    ax2 = axes[1]
    labels = [s['plot'] for s in shifts]
    ax2.bar(labels, dists, color='coral', edgecolor='black')
    ax2.set_xlabel('Plot number')
    ax2.set_ylabel('Total shift distance (m)')
    ax2.set_title('How far off is each plot? (metres)')
    ax2.axhline(np.median(dists), color='red', lw=1.5, ls='--',
                label=f'median={np.median(dists):.1f}m')
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    out = OUTPUT_DIR / '03_shift_analysis.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'   saved → {out}')


def plot_04_boundary_hints(village):
    """Show what the boundaries.tif (field-edge hints) looks like for some plots."""
    print('[4/4] Boundary hints visualization...')

    if not village.boundaries_path:
        print('   No boundaries.tif — skipping.')
        return

    pns = list(village.plots.index[:6])
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle('Boundary Hints (boundaries.tif) — Field Edge Signals\nMalatavadi — first 6 plots', fontsize=13, fontweight='bold')

    with rasterio.open(village.boundaries_path) as src:
        for ax, pn in zip(axes.flat, pns):
            geom = village.plot(pn)
            try:
                # reuse patch_for_plot logic but on boundaries.tif
                from bhume.geo import geom_to_imagery_crs
                from rasterio.windows import from_bounds
                g = geom_to_imagery_crs(src, geom)
                minx, miny, maxx, maxy = g.bounds
                pad = 20
                left, bottom, right, top = minx - pad, miny - pad, maxx + pad, maxy + pad
                dl, db, dr, dt = src.bounds
                left, bottom, right, top = max(left, dl), max(bottom, db), min(right, dr), min(top, dt)
                window = from_bounds(left, bottom, right, top, transform=src.transform)
                data = src.read(1, window=window)
                ax.imshow(data, cmap='hot', aspect='auto')
                ax.set_title(f'Plot {pn}  boundaries', fontsize=9)
                ax.axis('off')
            except Exception as e:
                ax.set_title(f'Plot {pn} — {e}', fontsize=7)
                ax.axis('off')

    plt.tight_layout()
    out = OUTPUT_DIR / '04_boundary_hints.png'
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f'   saved → {out}')


# ─────────────────────────── main ───────────────────────────────────────────

def main(village_dir: str) -> None:
    print(f'Loading village from: {village_dir}')
    village = load(village_dir)
    n_truth = 0 if village.example_truths is None else len(village.example_truths)
    print(f'  {len(village.plots)} plots · {n_truth} example truths · '
          f'boundaries={"yes" if village.boundaries_path else "none"}')
    print()

    plot_01_patch_with_outline(village)
    plot_02_truth_vs_official(village)
    plot_03_shift_analysis(village)
    plot_04_boundary_hints(village)

    print()
    print(f'All outputs saved to: {OUTPUT_DIR.resolve()}')


if __name__ == '__main__':
    village_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/malatavadi_kolhapur'
    main(village_dir)
