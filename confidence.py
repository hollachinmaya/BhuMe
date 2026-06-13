#!/usr/bin/env python3
"""
Stage 3 — Multi-Signal Confidence Scoring
==========================================
Computes a meaningful per-plot confidence score in [0, 1].

A "meaningful" confidence is one where high-confidence predictions are
actually more accurate (Spearman correlation between confidence and IoU).
Flat confidence (e.g., 0.5 for everyone) scores zero on calibration.

Signals used
────────────
1. xcorr_peak       : quality of the cross-correlation match (0–1)
2. method_tier      : agree_xcorr > canny_xcorr > bnd_xcorr > global_median
3. edge_coverage    : fraction of the shifted outline that lands on detected edges
4. shift_consistency: how close our shift is to the global median (big deviations = less trust)
5. plot_size_factor : larger plots have more pixels → more reliable xcorr
6. boundary_density : how many edge pixels exist in the plot neighbourhood

Calibration target
──────────────────
Spearman(confidence, IoU) > 0.5  on the public example truths.
We tune signal weights so high-confidence = high accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy.ndimage import gaussian_filter
from shapely.affinity import translate as shp_translate
from shapely.ops import transform as shp_transform
from pyproj import Transformer


# ─────────────────────────── config ──────────────────────────────────────────

@dataclass
class ConfidenceConfig:
    """Weights and thresholds for the confidence model."""
    # Signal weights (will be normalised to sum=1)
    w_peak: float        = 0.35   # xcorr peak quality
    w_method: float      = 0.25   # method tier
    w_edge_cov: float    = 0.20   # edge coverage of the corrected outline
    w_shift_cons: float  = 0.10   # shift consistency vs village median
    w_size: float        = 0.10   # plot size factor

    # Thresholds
    min_confidence: float = 0.05   # never go below this (we always attempt a prediction)
    max_confidence: float = 0.92   # cap to avoid overconfidence

    # Edge coverage params
    edge_pad_m: float   = 5.0     # padding for edge-coverage window
    edge_sigma: float   = 1.5     # smoothing before counting

    # Shift consistency: how many metres difference from global median is "bad"
    shift_penalty_scale: float = 10.0   # exponential decay scale (metres)

    # Size: area in m² at which size_factor saturates to 1.0
    size_saturation_sqm: float = 2000.0


# ─────────────────────────── helpers ─────────────────────────────────────────

METHOD_TIERS = {
    'agree_xcorr':   1.0,
    'canny_xcorr':   0.75,
    'bnd_xcorr':     0.55,
    'global_median': 0.30,
    'no_signal':     0.05,
}


def _to_crs(geom_4326, target_crs: str):
    tf = Transformer.from_crs('EPSG:4326', target_crs, always_xy=True)
    return shp_transform(lambda xs, ys, z=None: tf.transform(xs, ys), geom_4326)


def _utm_crs(geom) -> str:
    lon = geom.centroid.x
    return f'EPSG:{32600 + int((lon + 180) // 6) + 1}'


def _edge_coverage(shifted_geom_4326, src_bnd, cfg: ConfidenceConfig) -> float:
    """
    What fraction of the shifted outline falls on detected boundary pixels?
    Returns a value in [0, 1].
    """
    try:
        from shapely.geometry import Polygon
        bnd_crs = str(src_bnd.crs)
        geom_bnd = _to_crs(shifted_geom_4326, bnd_crs)

        # small window around the shifted outline
        minx, miny, maxx, maxy = geom_bnd.bounds
        pad = cfg.edge_pad_m
        left, bottom, right, top = (minx - pad, miny - pad,
                                     maxx + pad, maxy + pad)
        dl, db, dr, dt = src_bnd.bounds
        left   = max(left, dl);  bottom = max(bottom, db)
        right  = min(right, dr); top    = min(top, dt)
        if right <= left or top <= bottom:
            return 0.0

        win = from_bounds(left, bottom, right, top, transform=src_bnd.transform)
        h, w = int(round(win.height)), int(round(win.width))
        if h < 3 or w < 3:
            return 0.0

        bnd = src_bnd.read(1, window=win).astype(np.float32)
        win_tf = src_bnd.window_transform(win)
        bnd_smooth = gaussian_filter(bnd, sigma=cfg.edge_sigma)

        # rasterize the shifted outline
        from scipy.ndimage import binary_dilation
        mask = np.zeros((h, w), dtype=bool)
        geoms = list(geom_bnd.geoms) if hasattr(geom_bnd, 'geoms') else [geom_bnd]
        for g in geoms:
            if not isinstance(g, Polygon):
                continue
            coords = np.array(g.exterior.coords)
            cols = (coords[:, 0] - win_tf.c) / win_tf.a
            rows = (coords[:, 1] - win_tf.f) / win_tf.e
            for i in range(len(cols) - 1):
                n = max(int(abs(cols[i+1]-cols[i]) + abs(rows[i+1]-rows[i])) * 2 + 1, 2)
                for c, r in zip(np.linspace(cols[i], cols[i+1], n),
                                np.linspace(rows[i], rows[i+1], n)):
                    ri, ci = int(round(r)), int(round(c))
                    if 0 <= ri < h and 0 <= ci < w:
                        mask[ri, ci] = True

        if not mask.any():
            return 0.0

        # fraction of outline pixels that land on "hot" boundary pixels
        threshold = float(bnd_smooth.max()) * 0.1
        on_edge = float((bnd_smooth[mask] > threshold).sum())
        total   = float(mask.sum())
        return float(on_edge / total) if total > 0 else 0.0

    except Exception:
        return 0.0


def _boundary_density(geom_4326, src_bnd, cfg: ConfidenceConfig) -> float:
    """
    How dense are boundary-edge pixels in the plot neighbourhood?
    Dense edges = the field structure is visible and xcorr is more reliable.
    Returns [0, 1].
    """
    try:
        bnd_crs = str(src_bnd.crs)
        geom_bnd = _to_crs(geom_4326, bnd_crs)
        minx, miny, maxx, maxy = geom_bnd.bounds
        pad = 20.0
        left, bottom, right, top = (minx - pad, miny - pad,
                                     maxx + pad, maxy + pad)
        dl, db, dr, dt = src_bnd.bounds
        left   = max(left, dl);  bottom = max(bottom, db)
        right  = min(right, dr); top    = min(top, dt)
        if right <= left or top <= bottom:
            return 0.0

        win = from_bounds(left, bottom, right, top, transform=src_bnd.transform)
        h, w = int(round(win.height)), int(round(win.width))
        if h < 3 or w < 3:
            return 0.0
        bnd = src_bnd.read(1, window=win).astype(np.float32)
        nonzero_frac = float(np.count_nonzero(bnd)) / bnd.size
        # boundary.tif is ~2.3% non-zero overall; normalize relative to that
        return float(np.clip(nonzero_frac / 0.10, 0.0, 1.0))
    except Exception:
        return 0.0


# ─────────────────────────── main confidence function ────────────────────────

def compute_confidence(
    shift_result,          # ShiftResult from align.py
    geom_4326,             # original official polygon (EPSG:4326)
    src_bnd: rasterio.DatasetReader,
    global_dx_m: float,
    global_dy_m: float,
    plot_area_sqm: float,
    cfg: ConfidenceConfig,
) -> dict:
    """
    Compute a multi-signal confidence score for a single plot prediction.

    Returns a dict with:
      confidence : float [0, 1]
      signals    : dict of individual signal values (for logging/debugging)
    """

    # ── Signal 1: xcorr peak quality ────────────────────────────────────────
    peak = float(np.clip(shift_result.peak_score, 0.0, 1.0))
    # stretch: a peak of 0.3 is already very strong for dense imagery
    sig_peak = float(np.clip(peak / 0.40, 0.0, 1.0))

    # ── Signal 2: method tier ────────────────────────────────────────────────
    sig_method = METHOD_TIERS.get(shift_result.method, 0.3)

    # ── Signal 3: edge coverage ──────────────────────────────────────────────
    # Apply the estimated shift to the official outline before checking coverage
    shifted_geom = _to_crs(
        shp_translate(
            _to_crs(geom_4326, 'EPSG:3857'),
            shift_result.dx_m, shift_result.dy_m
        ),
        'EPSG:4326'
    )
    # convert back to 4326 for our function (it converts internally)
    # actually we shifted in EPSG:3857 (same units as boundary), let's keep it simple:
    # Compute edge coverage in boundary-raster CRS
    shifted_geom_bnd = shp_translate(
        _to_crs(geom_4326, str(src_bnd.crs)),
        shift_result.dx_m, shift_result.dy_m
    )
    # build a fake 4326-labelled geom to pass into edge_coverage helper
    # (helper converts internally — just pass original + we compute separately)
    sig_edge_cov = _edge_coverage_direct(shifted_geom_bnd, src_bnd, cfg)

    # ── Signal 4: shift consistency ──────────────────────────────────────────
    # How far is our estimated shift from the global median?
    residual = float(np.sqrt(
        (shift_result.dx_m - global_dx_m)**2 +
        (shift_result.dy_m - global_dy_m)**2
    ))
    sig_shift_cons = float(np.exp(-residual / cfg.shift_penalty_scale))

    # ── Signal 5: plot size ──────────────────────────────────────────────────
    # Larger plots → more outline pixels → more reliable xcorr
    sig_size = float(np.clip(plot_area_sqm / cfg.size_saturation_sqm, 0.0, 1.0))
    sig_size = float(np.sqrt(sig_size))   # soften the curve

    # ── Weighted combination ─────────────────────────────────────────────────
    w = cfg
    total_w = w.w_peak + w.w_method + w.w_edge_cov + w.w_shift_cons + w.w_size
    raw = (
        w.w_peak        * sig_peak +
        w.w_method      * sig_method +
        w.w_edge_cov    * sig_edge_cov +
        w.w_shift_cons  * sig_shift_cons +
        w.w_size        * sig_size
    ) / total_w

    # ── Method override: global_median never gets high confidence ────────────
    if shift_result.method == 'global_median':
        raw = min(raw, 0.45)   # cap global-median plots at moderate confidence

    confidence = float(np.clip(raw, cfg.min_confidence, cfg.max_confidence))

    return {
        'confidence': confidence,
        'signals': {
            'peak':        round(sig_peak, 3),
            'method':      round(sig_method, 3),
            'edge_cov':    round(sig_edge_cov, 3),
            'shift_cons':  round(sig_shift_cons, 3),
            'size':        round(sig_size, 3),
            'raw':         round(raw, 3),
        }
    }


def _edge_coverage_direct(shifted_geom_bnd, src_bnd, cfg):
    """Edge coverage when the geometry is already in the boundary raster CRS."""
    try:
        from shapely.geometry import Polygon
        from scipy.ndimage import binary_dilation

        minx, miny, maxx, maxy = shifted_geom_bnd.bounds
        pad = cfg.edge_pad_m
        left, bottom, right, top = (minx - pad, miny - pad,
                                     maxx + pad, maxy + pad)
        dl, db, dr, dt = src_bnd.bounds
        left   = max(left, dl);  bottom = max(bottom, db)
        right  = min(right, dr); top    = min(top, dt)
        if right <= left or top <= bottom:
            return 0.0

        win = from_bounds(left, bottom, right, top, transform=src_bnd.transform)
        h, w = int(round(win.height)), int(round(win.width))
        if h < 3 or w < 3:
            return 0.0

        bnd = src_bnd.read(1, window=win).astype(np.float32)
        win_tf = src_bnd.window_transform(win)
        bnd_smooth = gaussian_filter(bnd, sigma=cfg.edge_sigma)

        mask = np.zeros((h, w), dtype=bool)
        geoms = list(shifted_geom_bnd.geoms) if hasattr(shifted_geom_bnd, 'geoms') else [shifted_geom_bnd]
        for g in geoms:
            if not isinstance(g, Polygon):
                continue
            coords = np.array(g.exterior.coords)
            cols = (coords[:, 0] - win_tf.c) / win_tf.a
            rows = (coords[:, 1] - win_tf.f) / win_tf.e
            for i in range(len(cols) - 1):
                n = max(int(abs(cols[i+1]-cols[i]) + abs(rows[i+1]-rows[i])) * 2 + 1, 2)
                for c, r in zip(np.linspace(cols[i], cols[i+1], n),
                                np.linspace(rows[i], rows[i+1], n)):
                    ri, ci = int(round(r)), int(round(c))
                    if 0 <= ri < h and 0 <= ci < w:
                        mask[ri, ci] = True

        if not mask.any():
            return 0.0

        threshold = float(bnd_smooth.max()) * 0.1
        on_edge = float((bnd_smooth[mask] > threshold).sum())
        return float(on_edge / mask.sum())

    except Exception:
        return 0.0


# ─────────────────────────── batch ───────────────────────────────────────────

def compute_all_confidences(
    results: dict,          # dict[plot_number -> ShiftResult] from align.py
    village,
    src_bnd: rasterio.DatasetReader,
    global_dx_m: float,
    global_dy_m: float,
    cfg: ConfidenceConfig | None = None,
    verbose: bool = True,
) -> dict[str, float]:
    """
    Compute confidence for all plots. Returns dict[plot_number -> confidence].
    """
    if cfg is None:
        cfg = ConfidenceConfig()

    confidences = {}
    n = len(results)
    report_every = max(1, n // 5)

    if verbose:
        print(f'Computing confidence for {n} plots...')

    for i, (pn, res) in enumerate(results.items()):
        if verbose and i % report_every == 0:
            print(f'  [{i+1}/{n}]...')

        try:
            geom_4326 = village.plot(pn)
            area_sqm = float(village.plots.loc[pn, 'map_area_sqm'] or 500.0)
        except Exception:
            confidences[pn] = cfg.min_confidence
            continue

        out = compute_confidence(
            shift_result=res,
            geom_4326=geom_4326,
            src_bnd=src_bnd,
            global_dx_m=global_dx_m,
            global_dy_m=global_dy_m,
            plot_area_sqm=area_sqm,
            cfg=cfg,
        )
        confidences[pn] = out['confidence']

    if verbose:
        vals = list(confidences.values())
        print(f'\nConfidence summary:')
        print(f'  mean  = {np.mean(vals):.3f}')
        print(f'  min   = {np.min(vals):.3f}')
        print(f'  max   = {np.max(vals):.3f}')
        print(f'  >0.60 : {sum(v > 0.60 for v in vals)} plots')
        print(f'  >0.40 : {sum(v > 0.40 for v in vals)} plots')
        print(f'  <0.20 : {sum(v < 0.20 for v in vals)} plots')

    return confidences
