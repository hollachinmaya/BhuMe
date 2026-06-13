#!/usr/bin/env python3
"""
Stage 2 — Multi-Strategy Per-Plot Alignment (v2)
=================================================
Three strategies, applied in order of confidence:

Strategy A — Imagery Canny XCorr  (primary)
  Extracts edge map from the RGB satellite image using Canny edge detection.
  Cross-correlates the rasterized official outline against the edge map,
  searching ±max_shift_m around the global median.
  Uses the imagery (0.6m/px, dense) not the sparse boundaries.tif.

Strategy B — Boundaries XCorr  (secondary)
  Same xcorr but using the pre-computed boundaries.tif field-edge raster.
  Acts as a tie-breaker when both Strategy A and B agree.

Strategy C — Global Median Fallback
  If neither A nor B produces a confident peak, use the village global
  median shift from the example truths.

Exported:
  estimate_all(village, cfg)  → dict[str, ShiftResult]
  estimate_shift(...)         → ShiftResult
"""

from __future__ import annotations

import statistics
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter, sobel
from scipy.signal import fftconvolve
from shapely.affinity import translate as shp_translate
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import transform as shp_transform
from pyproj import Transformer


# ─────────────────────────── config ─────────────────────────────────────────

@dataclass
class AlignConfig:
    """Tunable parameters for the alignment algorithm."""
    pad_m: float = 80.0           # padding around plot for image window (metres)
    max_shift_m: float = 12.0    # search radius AROUND global median (metres)
    outline_width_px: int = 2     # rasterized outline ring thickness
    canny_low: float = 20.0       # Canny low threshold (0-255 range)
    canny_high: float = 60.0      # Canny high threshold
    blur_sigma_bnd: float = 1.5   # gaussian blur on boundaries.tif
    blur_sigma_canny: float = 1.0 # gaussian blur on Canny edge map
    min_peak_img: float = 0.12    # imagery xcorr peak threshold
    min_peak_bnd: float = 0.18    # boundary xcorr peak threshold
    agree_tol_m: float = 5.0      # A and B "agree" if their shifts are within this


# ─────────────────────────── result ─────────────────────────────────────────

@dataclass
class ShiftResult:
    plot_number: str
    dx_m: float
    dy_m: float
    distance_m: float
    peak_score: float       # best peak score used
    method: str             # 'canny_xcorr' | 'bnd_xcorr' | 'agree_xcorr' | 'global_median'
    error: str | None = None


# ─────────────────────────── helpers ─────────────────────────────────────────

def _utm_crs(geom) -> str:
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def _to_crs(geom_4326, target_crs: str):
    tf = Transformer.from_crs('EPSG:4326', target_crs, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)


def _read_window(src, geom_src_crs, pad_m: float):
    """Read a padded window around geom. Returns (array, win_transform) or None."""
    minx, miny, maxx, maxy = geom_src_crs.bounds
    left, bottom, right, top = (minx - pad_m, miny - pad_m,
                                  maxx + pad_m, maxy + pad_m)
    dl, db, dr, dt = src.bounds
    left, bottom, right, top = (max(left, dl), max(bottom, db),
                                  min(right, dr), min(top, dt))
    if right <= left or top <= bottom:
        return None, None
    win = from_bounds(left, bottom, right, top, transform=src.transform)
    h, w = int(round(win.height)), int(round(win.width))
    if h < 8 or w < 8:
        return None, None
    data = src.read(window=win)
    return data, src.window_transform(win)


def _rasterize_outline(geom_crs, win_tf, shape: tuple, lw: int = 2) -> np.ndarray:
    """Burn polygon exterior ring into a binary raster, then dilate by lw pixels."""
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
            n = max(int(abs(cols[i+1]-cols[i]) + abs(rows[i+1]-rows[i])) * 3 + 1, 3)
            for c, r in zip(np.linspace(cols[i], cols[i+1], n),
                            np.linspace(rows[i], rows[i+1], n)):
                ri, ci = int(round(r)), int(round(c))
                if 0 <= ri < H and 0 <= ci < W:
                    mask[ri, ci] = True
    if lw > 0:
        r = lw
        ys, xs = np.ogrid[-r:r+1, -r:r+1]
        kern = (xs**2 + ys**2 <= r**2)
        mask = binary_dilation(mask, structure=kern)
    return mask.astype(np.float32)


def _canny_edges(rgb: np.ndarray, low: float, high: float) -> np.ndarray:
    """
    Simple Canny-like edge detection on a uint8 RGB image (H, W, 3).
    Returns a float32 edge magnitude map in [0, 1].
    Uses Sobel gradients on the grayscale image.
    """
    gray = rgb.mean(axis=2).astype(np.float32)
    # slight blur before gradient
    gray = gaussian_filter(gray, sigma=1.0)
    sx = sobel(gray, axis=1)
    sy = sobel(gray, axis=0)
    mag = np.hypot(sx, sy)
    mag = mag / (mag.max() + 1e-8)
    # threshold
    edges = np.where(mag > (low / 255.0), mag, 0.0)
    edges = np.where(edges < (high / 255.0), edges * 0.3, edges)
    return edges.astype(np.float32)


def _xcorr_peak(signal: np.ndarray, template: np.ndarray,
                max_dy: int, max_dx: int) -> tuple[float, float, float]:
    """
    Normalised cross-correlation within ±(max_dy, max_dx) pixels.
    Returns (dy_px, dx_px, normalised_peak_score).
    Positive dy_px = outline must shift downward in pixel space (southward).
    """
    def _norm(a):
        s = a.std()
        return (a - a.mean()) / s if s > 1e-6 else np.zeros_like(a)

    s = _norm(signal.astype(np.float32))
    t = _norm(template.astype(np.float32))
    corr = fftconvolve(s, t[::-1, ::-1], mode='full')
    # zero-lag position
    cy, cx = template.shape[0] - 1, template.shape[1] - 1
    r0, r1 = max(0, cy - max_dy), min(corr.shape[0], cy + max_dy + 1)
    c0, c1 = max(0, cx - max_dx), min(corr.shape[1], cx + max_dx + 1)
    sub = corr[r0:r1, c0:c1]
    if sub.size == 0:
        return 0.0, 0.0, 0.0
    pi = np.unravel_index(sub.argmax(), sub.shape)
    peak_val = float(sub[pi])
    norm_f = float(np.sqrt((s**2).sum() * (t**2).sum()))
    score = float(np.clip(peak_val / norm_f if norm_f > 1e-6 else 0.0, 0.0, 1.0))
    dy_px = float((r0 + pi[0]) - cy)
    dx_px = float((c0 + pi[1]) - cx)
    return dy_px, dx_px, score


# ─────────────────────────── per-plot estimation ─────────────────────────────

def estimate_shift(
    plot_number: str,
    village,
    src_img: rasterio.DatasetReader,
    src_bnd: rasterio.DatasetReader,
    cfg: AlignConfig,
    global_dx_m: float = 0.0,
    global_dy_m: float = 0.0,
) -> ShiftResult:
    """Estimate the (dx, dy) shift for a single plot."""

    def _fallback(err=None):
        return ShiftResult(plot_number, global_dx_m, global_dy_m,
                           (global_dx_m**2 + global_dy_m**2)**0.5,
                           0.0, 'global_median', error=err)

    try:
        geom_4326 = village.plot(plot_number)
    except KeyError:
        return _fallback('unknown plot')

    # ── imagery window ──────────────────────────────────────────────────────
    img_crs = str(src_img.crs)
    geom_img = _to_crs(geom_4326, img_crs)
    # pre-shift by global median to centre the search window
    geom_img_pre = shp_translate(geom_img, global_dx_m, global_dy_m)
    img_data, img_tf = _read_window(src_img, geom_img_pre, cfg.pad_m)

    res_ix = abs(img_tf.a) if img_tf is not None else 1.0
    res_iy = abs(img_tf.e) if img_tf is not None else 1.0

    canny_score, canny_dx, canny_dy = 0.0, global_dx_m, global_dy_m
    if img_data is not None and img_tf is not None:
        rgb = np.transpose(img_data[:3], (1, 2, 0))
        H, W = rgb.shape[:2]
        edges = _canny_edges(rgb, cfg.canny_low, cfg.canny_high)
        edges_smooth = gaussian_filter(edges, sigma=cfg.blur_sigma_canny)

        # rasterize original outline in imagery pixel space
        outline_img = _rasterize_outline(geom_img, img_tf, (H, W), cfg.outline_width_px)

        max_px_ix = int(cfg.max_shift_m / res_ix) + 1
        max_px_iy = int(cfg.max_shift_m / res_iy) + 1

        dy_px, dx_px, canny_score = _xcorr_peak(
            edges_smooth, outline_img, max_px_iy, max_px_ix)
        canny_dx = global_dx_m + dx_px * res_ix
        canny_dy = global_dy_m + (-dy_px * res_iy)

    # ── boundary raster window ──────────────────────────────────────────────
    bnd_crs = str(src_bnd.crs)
    geom_bnd = _to_crs(geom_4326, bnd_crs)
    geom_bnd_pre = shp_translate(geom_bnd, global_dx_m, global_dy_m)
    bnd_data, bnd_tf = _read_window(src_bnd, geom_bnd_pre, cfg.pad_m)

    bnd_score, bnd_dx, bnd_dy = 0.0, global_dx_m, global_dy_m
    if bnd_data is not None and bnd_tf is not None:
        bnd_arr = bnd_data[0].astype(np.float32)
        H_b, W_b = bnd_arr.shape
        bnd_smooth = gaussian_filter(bnd_arr, sigma=cfg.blur_sigma_bnd)

        res_bx = abs(bnd_tf.a)
        res_by = abs(bnd_tf.e)
        max_px_bx = int(cfg.max_shift_m / res_bx) + 1
        max_px_by = int(cfg.max_shift_m / res_by) + 1

        outline_bnd = _rasterize_outline(geom_bnd, bnd_tf, (H_b, W_b), cfg.outline_width_px)
        dy_b, dx_b, bnd_score = _xcorr_peak(
            bnd_smooth, outline_bnd, max_px_by, max_px_bx)
        bnd_dx = global_dx_m + dx_b * res_bx
        bnd_dy = global_dy_m + (-dy_b * res_by)

    # ── decision logic ──────────────────────────────────────────────────────
    # Strategy 1: both signals agree → use canny result, boost confidence
    canny_ok = canny_score >= cfg.min_peak_img
    bnd_ok = bnd_score >= cfg.min_peak_bnd
    shift_agree = (
        abs(canny_dx - bnd_dx) <= cfg.agree_tol_m and
        abs(canny_dy - bnd_dy) <= cfg.agree_tol_m
    )

    if canny_ok and bnd_ok and shift_agree:
        best_dx = (canny_dx + bnd_dx) / 2
        best_dy = (canny_dy + bnd_dy) / 2
        score = max(canny_score, bnd_score)
        method = 'agree_xcorr'
    elif canny_ok:
        best_dx, best_dy, score, method = canny_dx, canny_dy, canny_score, 'canny_xcorr'
    elif bnd_ok:
        best_dx, best_dy, score, method = bnd_dx, bnd_dy, bnd_score, 'bnd_xcorr'
    else:
        return _fallback()

    dist = float(np.sqrt(best_dx**2 + best_dy**2))
    return ShiftResult(plot_number, best_dx, best_dy, dist, score, method)


# ─────────────────────────── batch ───────────────────────────────────────────

def compute_global_shift(village) -> tuple[float, float]:
    """Compute global median shift from example truths."""
    if village.example_truths is None:
        return 0.0, 0.0
    utm = _utm_crs(village.example_truths.geometry.iloc[0])
    official_u = village.plots.to_crs(utm)
    truth_u = village.example_truths.to_crs(utm)
    dxs, dys = [], []
    for pn in village.example_truths.index:
        if pn in official_u.index:
            o = official_u.loc[pn, 'geometry'].centroid
            t = truth_u.loc[pn, 'geometry'].centroid
            dxs.append(t.x - o.x)
            dys.append(t.y - o.y)
    if not dxs:
        return 0.0, 0.0
    return statistics.median(dxs), statistics.median(dys)


def estimate_all(village, cfg: AlignConfig | None = None,
                 verbose: bool = True) -> dict[str, ShiftResult]:
    """Run estimate_shift for every plot. Returns dict[plot_number -> ShiftResult]."""
    if cfg is None:
        cfg = AlignConfig()

    global_dx, global_dy = compute_global_shift(village)
    if verbose:
        print(f'Global median shift: dx={global_dx:+.2f}m  dy={global_dy:+.2f}m')
        print(f'Running dual-xcorr on {len(village.plots)} plots...')

    results: dict[str, ShiftResult] = {}
    n = len(village.plots)
    report_every = max(1, n // 10)

    with rasterio.open(village.imagery_path) as src_img, \
         rasterio.open(village.boundaries_path) as src_bnd:
        for i, pn in enumerate(village.plots.index):
            if verbose and i % report_every == 0:
                print(f'  [{i+1}/{n}] plot {pn}...')
            results[pn] = estimate_shift(
                pn, village, src_img, src_bnd, cfg,
                global_dx_m=global_dx, global_dy_m=global_dy)

    if verbose:
        counts = {}
        for r in results.values():
            counts[r.method] = counts.get(r.method, 0) + 1
        scores = [r.peak_score for r in results.values() if r.method != 'global_median']
        print()
        print('Done.')
        for m, c in sorted(counts.items()):
            print(f'  {m:20s}: {c} plots ({100*c/n:.1f}%)')
        if scores:
            print(f'  Peak scores (xcorr): mean={np.mean(scores):.3f}  '
                  f'min={np.min(scores):.3f}  max={np.max(scores):.3f}')
    return results


# ─────────────────────────── quick self-test ─────────────────────────────────

if __name__ == '__main__':
    import sys
    import geopandas as gpd
    from bhume import load, score, write_predictions

    village_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/malatavadi_kolhapur'
    village = load(village_dir)

    cfg = AlignConfig(pad_m=80, max_shift_m=12, min_peak_img=0.12, min_peak_bnd=0.18)
    results = estimate_all(village, cfg=cfg, verbose=True)

    # build GeoDataFrame and score
    utm = _utm_crs(village.plots.geometry.iloc[0])
    official_u = village.plots.to_crs(utm)

    rows = []
    for pn, res in results.items():
        geom_u = official_u.loc[pn, 'geometry']
        shifted = shp_translate(geom_u, res.dx_m, res.dy_m)
        rows.append({
            'plot_number': pn,
            'status': 'corrected',
            'confidence': float(np.clip(res.peak_score * 3.0, 0.05, 0.95)),
            'method_note': (f'{res.method} dx={res.dx_m:.1f}m dy={res.dy_m:.1f}m '
                            f'peak={res.peak_score:.3f}'),
            'geometry': shifted,
        })

    preds_u = gpd.GeoDataFrame(rows, crs=utm)
    preds = preds_u.to_crs('EPSG:4326')
    out_path = write_predictions(Path(village_dir) / 'predictions_stage2.geojson', preds)
    print(f'\nWrote → {out_path}')
    print()
    print(score(preds, village))
