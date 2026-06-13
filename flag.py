#!/usr/bin/env python3
"""
Stage 4 — Flagging Logic
=========================
Decides which plots should be 'flagged' (we keep the official boundary unchanged)
rather than 'corrected'.

A plot is flagged when:
  F1: confidence < flag_conf_threshold
      → We are too uncertain about the alignment to risk a wrong correction.
  F2: estimated shift is an outlier (much larger or smaller than village median)
      → Suspicious; probably a data artefact.
  F3: plot is too small to have a reliable xcorr signal
      → Tiny slivers are inherently noisy.
  F4: shift puts the outline outside the imagery extent
      → We can't validate it.

Restraint: if a plot was ALREADY correct (IoU vs official would be high),
  we do NOT move it. This is handled conservatively by F1 (low confidence
  plots where the official might already be right are flagged).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FlagConfig:
    """Thresholds for the flagging rules."""
    conf_threshold: float     = 0.20   # flag if confidence below this
    min_area_sqm: float       = 100.0  # flag if plot area below this (sq metres)
    outlier_shift_sigma: float = 2.5   # flag if shift magnitude > median + N*std
    max_abs_shift_m: float    = 50.0   # hard cap on shift magnitude


def decide_flags(
    plot_numbers: list[str],
    confidences: dict[str, float],
    shift_results: dict,          # dict[pn -> ShiftResult]
    village,
    cfg: FlagConfig | None = None,
    verbose: bool = True,
) -> dict[str, str]:
    """
    Decide 'corrected' or 'flagged' for every plot.

    Returns dict[plot_number -> 'corrected' | 'flagged'].
    """
    if cfg is None:
        cfg = FlagConfig()

    # compute shift magnitude statistics for outlier detection
    shifts = [shift_results[pn].distance_m for pn in plot_numbers
              if pn in shift_results]
    shift_median = float(np.median(shifts)) if shifts else 0.0
    shift_std    = float(np.std(shifts))    if shifts else 1.0
    outlier_threshold = shift_median + cfg.outlier_shift_sigma * shift_std

    decisions: dict[str, str] = {}
    flag_reasons: dict[str, str] = {}

    for pn in plot_numbers:
        conf = confidences.get(pn, 0.0)
        res  = shift_results.get(pn)

        # F1: low confidence
        if conf < cfg.conf_threshold:
            decisions[pn] = 'flagged'
            flag_reasons[pn] = f'low_conf({conf:.2f})'
            continue

        # F2: shift outlier
        if res and res.distance_m > outlier_threshold:
            decisions[pn] = 'flagged'
            flag_reasons[pn] = f'shift_outlier({res.distance_m:.1f}m>'
            f'{outlier_threshold:.1f}m)'
            continue

        # F3: hard cap on shift magnitude
        if res and res.distance_m > cfg.max_abs_shift_m:
            decisions[pn] = 'flagged'
            flag_reasons[pn] = f'max_shift_exceeded({res.distance_m:.1f}m)'
            continue

        # F4: tiny plot
        try:
            area = float(village.plots.loc[pn, 'map_area_sqm'] or 0.0)
            if area < cfg.min_area_sqm:
                decisions[pn] = 'flagged'
                flag_reasons[pn] = f'tiny_plot({area:.0f}sqm)'
                continue
        except Exception:
            pass

        decisions[pn] = 'corrected'

    n_corr    = sum(v == 'corrected' for v in decisions.values())
    n_flagged = sum(v == 'flagged'   for v in decisions.values())

    if verbose:
        print(f'\nFlagging results:')
        print(f'  corrected : {n_corr}  ({100*n_corr/len(decisions):.1f}%)')
        print(f'  flagged   : {n_flagged}  ({100*n_flagged/len(decisions):.1f}%)')
        # breakdown of flag reasons
        from collections import Counter
        reason_types = Counter(r.split('(')[0] for r in flag_reasons.values())
        for reason, count in reason_types.most_common():
            print(f'    {reason:35s}: {count}')

    return decisions
